"""65-Column Embodied Connectome Chess Architecture (RTX 5070 Blackwell + Ragnavoxel Compatible).

Represents each chess position as 65 FlyEM brain columns (6.3x shorter than 408-token text):
  - Columns 0..63: the 64 squares oriented from the side-to-move's perspective (matching
    ragnavoxel/src/humanity/ChessMind.cpp::seen(sq, mover) = sq ^ 56 for Black).
  - Column 64: global board state (material balance, phase, castling, check, 50-move clock).

Every column runs through the full living FlyEM connectome:
  - White-matter AxonalAttention (global 65x65 board geometry & sliding-piece rays)
  - Fused single-pass Dale's-law FlyEM sparse conductances (ec::spread_ei)
  - HumanCorticalExpansion (lobe-proportioned SwiGLU microcircuits)
  - High-density Sparse Mushroom Body (8x-64x Kenyon cells -> exact 5% APL -> DAN-gated MBON)

Joint superhuman training heads (Searchless Action-Value Distillation + MBON Sacrifice Rationale):
  1. Factored square-to-square Policy logits [B, 4096] + promotion [B, 4]
  2. Action-Value Q(s, a) win-probability head [B, 4096] (trains all legal moves per position!)
  3. WDL Value head [B, 3] -> calibrated win/draw/loss + scalar eval in [-1, +1]
  4. MBON Sacrifice / Daring Rationale head reading the 37 FlyEM MBON cell kinds
"""
import math
from dataclasses import dataclass, field

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .connectome import BrainHop, StaticHop, share_threshold
from .human_anatomy import cortical_region_groups
from .pattern import MushroomBody, PatternSynapses
from .plan import BRAIN, INNER

BOARD_COLS = 65     # 64 squares + 1 global state column
SQ_FEATS = 24       # per-square tactical + piece + coordinate features
PIECE_WORTH = {
    chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0,
    chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0,
}
PROMO_TYPES = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
PROMO_TO_IDX = {p: i for i, p in enumerate(PROMO_TYPES)}


def orient_sq(sq: int, turn: bool) -> int:
    """Canonical square index from mover's POV (matches ChessMind.cpp::seen)."""
    return sq if turn == chess.WHITE else (sq ^ 56)


def move_to_action(move: chess.Move, turn: bool) -> tuple[int, int]:
    """Map a chess.Move to (from_to_idx in 0..4095, promo_idx in 0..3; 0=Queen/none)."""
    f = orient_sq(move.from_square, turn)
    t = orient_sq(move.to_square, turn)
    p = PROMO_TO_IDX.get(move.promotion, 0) if move.promotion else 0
    return f * 64 + t, p


def cp_to_winprob(cp: float) -> float:
    """Smooth Stockfish-calibrated centipawn -> expected score in (0, 1)."""
    return 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, cp / 180.0))))


def cp_to_wdl(cp: float, phase: float = 0.5) -> tuple[float, float, float]:
    """Calibrated Win/Draw/Loss probabilities from Stockfish centipawns."""
    p_win = 1.0 / (1.0 + math.exp(-(cp - 100.0) / 140.0))
    p_loss = 1.0 / (1.0 + math.exp(-(-cp - 100.0) / 140.0))
    p_draw = max(0.0, 1.0 - p_win - p_loss)
    s = p_win + p_draw + p_loss
    return p_win / s, p_draw / s, p_loss / s


_SQ_COORDS = np.zeros((64, 3), dtype=np.float32)
for _sq in range(64):
    _r, _f = _sq >> 3, _sq & 7
    _SQ_COORDS[_sq, 0] = (_f - 3.5) / 3.5
    _SQ_COORDS[_sq, 1] = (_r - 3.5) / 3.5
    _SQ_COORDS[_sq, 2] = 1.0 if ((_r + _f) & 1) else 0.0

_KING_DIST = np.zeros((64, 64), dtype=np.float32)
for _s1 in range(64):
    _r1, _f1 = _s1 >> 3, _s1 & 7
    for _s2 in range(64):
        _r2, _f2 = _s2 >> 3, _s2 & 7
        _KING_DIST[_s1, _s2] = 1.0 - max(abs(_f1 - _f2), abs(_r1 - _r2)) / 7.0


def encode_board(board: chess.Board) -> np.ndarray:
    """Fast bitboard-accelerated encoder: chess.Board -> canonical [65, 24] float32 (mover's POV)."""
    feats = np.zeros((BOARD_COLS, SQ_FEATS), dtype=np.float32)
    us = board.turn
    them = not us
    flip = 0 if us == chess.WHITE else 56

    # Static geometry & king proximity (vectorized lookup)
    feats[:64, 16] = _SQ_COORDS[:, 0]
    feats[:64, 17] = _SQ_COORDS[:, 1]
    feats[:64, 21] = _SQ_COORDS[:, 2]

    my_king = board.king(us)
    opp_king = board.king(them)
    if opp_king is not None:
        feats[:64, 19] = _KING_DIST[opp_king ^ flip]
    if my_king is not None:
        feats[:64, 20] = _KING_DIST[my_king ^ flip]

    # Piece planes & attack maps computed per piece (only ~10-32 pieces, ~8x faster than 128 attackers_mask calls!)
    my_mat = 0.0
    opp_mat = 0.0
    non_pawn = 0.0
    att_us = np.zeros(64, dtype=np.float32)
    att_them = np.zeros(64, dtype=np.float32)

    for sq, p in board.piece_map().items():
        osq = sq ^ flip
        is_mine = (p.color == us)
        pt = p.piece_type
        feats[osq, (pt - 1) if is_mine else (5 + pt)] = 1.0
        w = PIECE_WORTH[pt]
        if is_mine:
            my_mat += w
        else:
            opp_mat += w
        if pt != chess.PAWN and pt != chess.KING:
            non_pawn += w
        if pt == chess.PAWN:
            rank = osq >> 3
            feats[osq, 18] = (rank / 6.0) if is_mine else ((7 - rank) / 6.0)
        # Scatter attacks from this piece's bitboard
        atk_bb = int(board.attacks_mask(sq))
        target_arr = att_us if is_mine else att_them
        while atk_bb:
            lsb = atk_bb & -atk_bb
            tsq = lsb.bit_length() - 1
            target_arr[tsq ^ flip] += 0.25
            atk_bb ^= lsb
        if board.is_pinned(p.color, sq):
            feats[osq, 22 if is_mine else 23] = 1.0

    np.clip(att_us, 0.0, 1.0, out=att_us)
    np.clip(att_them, 0.0, 1.0, out=att_them)
    feats[:64, 12] = att_us
    feats[:64, 13] = att_them
    # Undefended/hanging own piece indicator
    own_occ = feats[:64, :6].sum(axis=1) > 0.5
    feats[:64, 14] = ((att_them > att_us) & own_occ).astype(np.float32)

    ep = board.ep_square
    if ep is not None:
        feats[ep ^ flip, 15] = 1.0

    # Column 64: global position context
    g = feats[64]
    g[0] = max(-1.0, min(1.0, (my_mat - opp_mat) / 10.0))
    g[1] = min(1.0, non_pawn / 62.0)
    g[2] = 1.0 if board.is_check() else 0.0
    g[3] = 1.0 if board.has_kingside_castling_rights(us) else 0.0
    g[4] = 1.0 if board.has_queenside_castling_rights(us) else 0.0
    g[5] = 1.0 if board.has_kingside_castling_rights(them) else 0.0
    g[6] = 1.0 if board.has_queenside_castling_rights(them) else 0.0
    g[7] = min(1.0, board.halfmove_clock / 50.0)
    g[8] = 1.0 if us == chess.WHITE else -1.0
    g[9] = min(1.0, board.fullmove_number / 80.0)
    g[10] = 1.0
    return feats


def is_sacrifice_move(board: chess.Board, move: chess.Move) -> bool:
    """Fast tactical check matching Ragnavoxel's MoveSense.breaks() concept:
    does the mover put a piece on an enemy-attacked square worth more than what it captures?"""
    mover = board.piece_at(move.from_square)
    if mover is None or mover.piece_type == chess.KING:
        return False
    captured = board.piece_at(move.to_square)
    cap_val = PIECE_WORTH[captured.piece_type] if captured else (1.0 if board.is_en_passant(move) else 0.0)
    mover_val = PIECE_WORTH[mover.piece_type]
    if mover_val <= cap_val:
        return False
    board.push(move)
    attacked = board.is_attacked_by(board.turn, move.to_square)
    board.pop()
    return attacked


@dataclass
class ChessMindConfig:
    hops: int = 8                      # 8 serial living biophysical hops over 65 board columns
    rank: int = 192                    # cross-region white-matter association SwiGLU width
    cortical_rank: int = 512           # human regional cortical expansion budget (Nerves.cpp)
    d_attn: int = 512                  # white-matter axonal attention width
    heads: int = 8                     # 8 heads x 64 head_dim = 512
    entry: int = 512                   # square column entry width
    read: int = 512                    # readout hidden width
    move_dim: int = 128                # factored (from_sq, to_sq) bilinear policy/Q width
    pattern_hops: tuple = (2, 5, 7)    # 3 Mushroom Bodies for tactical/strategic pattern separation
    pattern: PatternSynapses = field(
        default_factory=lambda: PatternSynapses(density=8.0, claws=8, winners=0.05, compartments=128)
    )
    living: bool = True
    checkpoint: bool = False

    def to_dict(self):
        d = dict(self.__dict__)
        d["pattern"] = self.pattern.to_dict()
        d["pattern_hops"] = list(self.pattern_hops)
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        pat = dict(d["pattern"])
        d["pattern"] = PatternSynapses(**{k: v for k, v in pat.items() if k in PatternSynapses.__dataclass_fields__})
        d["pattern_hops"] = tuple(d["pattern_hops"])
        valid = {k: v for k, v in d.items() if k in ChessMindConfig.__dataclass_fields__}
        return ChessMindConfig(**valid)


class ChessConnectome(nn.Module):
    """Embodied Connectome specialized for superhuman chess over 65 canonical board columns."""

    def __init__(self, plan, config: ChessMindConfig):
        super().__init__()
        self.config = config
        self.kinds = plan.size[BRAIN]
        self.living = config.living
        region_groups = cortical_region_groups(plan, config.cortical_rank) if config.cortical_rank > 0 else None
        cells = np.array([plan.names[g].neurons for g in plan.of_part[BRAIN]]) if plan.names is not None else np.ones(self.kinds)

        if self.living:
            self.hops = nn.ModuleList(
                BrainHop(plan, config.rank, config.heads, config.d_attn, config.hops, field=None,
                         cells=cells, region_groups=region_groups)
                for _ in range(config.hops)
            )
        else:
            self.hops = nn.ModuleList(
                StaticHop(plan, config.rank, config.heads, config.d_attn, config.hops,
                          region_groups=region_groups)
                for _ in range(config.hops)
            )
        self.bodies = nn.ModuleDict({
            str(h): MushroomBody(plan, config.pattern, seed=2000 + h)
            for h in config.pattern_hops
        })
        inner = plan.kinds_of(BRAIN, [INNER])
        mbon = plan.mushroom_body()["mbon"]
        self.register_buffer("inner", torch.tensor(inner, dtype=torch.long))
        self.register_buffer("mbon", torch.tensor(mbon, dtype=torch.long))

        # 65-column board encoder -> brain INNER kinds
        self.sq_proj = nn.Linear(SQ_FEATS, config.entry)
        self.col_embed = nn.Embedding(BOARD_COLS, config.entry)
        nn.init.normal_(self.col_embed.weight, std=0.02)
        self.in_norm = nn.LayerNorm(config.entry)
        self.enter = nn.Linear(config.entry, len(self.inner), bias=False)
        nn.init.normal_(self.enter.weight, std=1.0 / math.sqrt(config.entry))

        # Final readout from brain membrane potentials
        self.final_gain = nn.Parameter(torch.ones(self.kinds))
        self.final_bias = nn.Parameter(torch.zeros(self.kinds))
        self.read = nn.Linear(self.kinds, config.read, bias=False)
        nn.init.normal_(self.read.weight, std=1.0 / math.sqrt(self.kinds))
        self.read_norm = nn.LayerNorm(config.read)

        # 1. Factored bilinear Policy head: Q_from(h[0..63]) @ K_to(h[0..63])^T -> [B, 64, 64]
        self.pol_from = nn.Linear(config.read, config.move_dim, bias=False)
        self.pol_to = nn.Linear(config.read, config.move_dim, bias=False)
        self.promo_head = nn.Linear(config.read, 4)

        # 2. Action-Value Q(s, a) head (Searchless Chess dense supervision across ALL legal moves!)
        self.q_from = nn.Linear(config.read, config.move_dim, bias=False)
        self.q_to = nn.Linear(config.read, config.move_dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(1))

        # 3. WDL Value head [Win, Draw, Loss]
        self.wdl_head = nn.Sequential(
            nn.Linear(config.read * 2, config.read // 2),
            nn.SiLU(),
            nn.Linear(config.read // 2, 3),
        )

        # 4. MBON Sacrifice / Daring Rationale head (reads the 37 FlyEM MBON kinds!)
        m_dim = 3 * len(mbon)
        self.daring_from = nn.Linear(len(mbon), 32, bias=False)
        self.daring_to = nn.Linear(len(mbon), 32, bias=False)
        self.daring_global = nn.Sequential(
            nn.LayerNorm(m_dim),
            nn.Linear(m_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def _enter_brain(self, board_feats: torch.Tensor) -> torch.Tensor:
        b = board_feats.shape[0]
        cols = torch.arange(BOARD_COLS, device=board_feats.device)
        emb = self.sq_proj(board_feats) + self.col_embed(cols)[None]
        e = self.enter(self.in_norm(emb))
        if len(self.inner) == self.kinds:
            return e
        x = e.new_zeros(b, BOARD_COLS, self.kinds)
        return x.index_copy(-1, self.inner, e)

    def final_rates(self, v: torch.Tensor) -> torch.Tensor:
        norm = v * torch.rsqrt(v.float().pow(2).mean(-1, keepdim=True) + 1e-5).to(v.dtype)
        return F.gelu(norm * self.final_gain.to(v.dtype) + self.final_bias.to(v.dtype))

    def forward(self, board_feats: torch.Tensor, language: float = 1.0, held: float = 1.0,
                loosen: float = 0.0, noisy=None):
        """board_feats: [B, 65, 24] -> dict(policy_logits [B, 4096], q_logits [B, 4096],
        wdl_logits [B, 3], promo_logits [B, 64, 4], daring_logits [B, 4096])."""
        if noisy is None:
            noisy = self.training
        x = self._enter_brain(board_feats)
        threshold = share_threshold(language)
        thresh_t = torch.as_tensor(threshold, device=x.device)
        state = {
            "held": torch.as_tensor(float(held), device=x.device),
            "noisy": noisy,
            "loosen": float(loosen),
            "generator": None,
            "record": None,
        }
        for h, hop in enumerate(self.hops):
            body = self.bodies[str(h)] if str(h) in self.bodies else None
            if self.config.checkpoint and self.training:
                x = checkpoint(
                    hop, x, None, None, None, False, thresh_t, body, state, None, False,
                    use_reentrant=False,
                )
            else:
                x = hop(x, None, None, None, False, thresh_t, body, state, None, False)

        rates = self.final_rates(x)                                     # [B, 65, kinds]
        h = self.read_norm(self.read(rates))                            # [B, 65, read]
        h_sq = h[:, :64]                                                # [B, 64, read]
        h_glob = h[:, 64]                                               # [B, read]

        scale = 1.0 / math.sqrt(self.config.move_dim)
        # Policy logits over all 64x64 (from, to) move squares
        pf = self.pol_from(h_sq)
        pt = self.pol_to(h_sq)
        policy_logits = (pf @ pt.transpose(-1, -2)).reshape(-1, 4096) * scale
        promo_logits = self.promo_head(h_sq)                            # [B, 64, 4]

        # Action-Value Q(s, a) win-probability logits over all 64x64 moves
        qf = self.q_from(h_sq)
        qt = self.q_to(h_sq)
        q_logits = (qf @ qt.transpose(-1, -2)).reshape(-1, 4096) * scale + self.q_bias

        # WDL Value head
        wdl_in = torch.cat([h_glob, h_sq.mean(dim=1)], dim=-1)
        wdl_logits = self.wdl_head(wdl_in)

        # MBON Sacrifice / Daring Rationale head
        m = rates[..., self.mbon]                                       # [B, 65, n_mbon]
        m_sq = m[:, :64]
        df = self.daring_from(m_sq)
        dt = self.daring_to(m_sq)
        m_pool = torch.cat([m.mean(dim=1), m.amax(dim=1), m.amin(dim=1)], dim=-1)
        daring_base = self.daring_global(m_pool)                        # [B, 1]
        daring_logits = (df @ dt.transpose(-1, -2)).reshape(-1, 4096) * (1.0 / math.sqrt(32.0)) + daring_base

        return {
            "policy_logits": policy_logits,
            "q_logits": q_logits,
            "wdl_logits": wdl_logits,
            "promo_logits": promo_logits,
            "daring_logits": daring_logits,
        }

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        synapses = sum(h.within.raw.numel() + h.tuning.raw.numel() for h in self.hops if hasattr(h, "within"))
        pattern = sum(p.numel() for b in self.bodies.values() for p in b.parameters())
        kcs = sum(b.cells for b in self.bodies.values())
        return {"total": total, "plan_synapses": synapses, "pattern": pattern, "total_kenyon_cells": kcs}
