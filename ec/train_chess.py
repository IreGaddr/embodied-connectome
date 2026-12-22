"""End-to-end Grandmaster Chess Connectome pipeline on RTX 5070 + Stockfish 19.

Four subcommands (100% compatible with Ragnavoxel's `rvmind chess-lessons` format!):
  1. Generate diverse Stockfish 19 MultiPV lessons in parallel on CPU:
       python -m ec.train_chess generate --out data/chess/sf19_150k.txt --count 150000 --depth 8 --multipv 6 --workers 14
  2. Train the 65-column Chess Connectome on RTX 5070 (Muon/AdamW8bit + Sparse MB + FP8 + MultiPV KL):
       python -m ec.train_chess train --lessons data/chess/sf19_150k.txt --name chess_gm_16x --density 16.0 --optim muon
  3. Mine blunders with Stockfish 19 coach (DAgger self-play & match coaching):
       python -m ec.train_chess mine --checkpoint runs/chess_gm_16x/best.pt --out data/chess/blunders_r1.txt --games 40 --depth 10
  4. Play & benchmark Batched GPU PUCT MCTS + System-1 2-Ply Guard vs Stockfish 19:
       python -m ec.train_chess play --checkpoint runs/chess_gm_16x/best.pt --games 10 --elo 1600 --sims 128 --batch 32
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

from .chess_connectome import (
    ChessConnectome, ChessMindConfig, PROMO_TYPES, cp_to_wdl, cp_to_winprob,
    encode_board, is_sacrifice_move, move_to_action, orient_sq,
)
from .optim import configure_rtx5070, enable_blackwell_fp8, make_optimizer, set_optimizer_lr
from .pattern import PatternSynapses
from .plan import Plan
from .run import ROOT, RUNS

PLAN = ROOT / "data" / "plan" / "plan.rvmp"
CONNECTOME = ROOT / "data" / "plan" / "fly_connectome.rvcn"
MATE_CP = 10000
MAX_K = 12


def find_stockfish(explicit: str = "") -> str:
    if explicit and Path(explicit).exists():
        return explicit
    env = os.environ.get("RV_CHESS_ENGINE", "")
    if env and Path(env).exists():
        return env
    found = shutil.which("stockfish") or shutil.which("stockfish.exe")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        pkg = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if pkg.exists():
            for p in pkg.glob("Stockfish*/*/stockfish*.exe"):
                return str(p)
    raise FileNotFoundError("Stockfish binary not found. Set RV_CHESS_ENGINE or pass --engine.")


def score_to_cp(score: chess.engine.PovScore, turn: bool) -> int:
    rel = score.pov(turn)
    if rel.is_mate():
        m = rel.mate()
        return (MATE_CP - min(abs(m) * 20, 2000)) if m > 0 else (-MATE_CP + min(abs(m) * 20, 2000))
    return max(-10000, min(10000, int(rel.score() or 0)))


def _random_endgame_board(rng: random.Random) -> chess.Board:
    """Construct a valid random endgame board (4-12 pieces) so the model masters endgames too."""
    for _ in range(30):
        b = chess.Board.empty()
        squares = rng.sample(range(64), 14)
        wk, bk = squares[0], squares[1]
        if max(abs((wk & 7) - (bk & 7)), abs((wk >> 3) - (bk >> 3))) <= 1:
            continue
        b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        n_extra = rng.randint(2, 10)
        pool = [chess.PAWN, chess.PAWN, chess.PAWN, chess.ROOK, chess.KNIGHT, chess.BISHOP, chess.QUEEN]
        for i in range(n_extra):
            sq = squares[2 + i]
            pt = rng.choice(pool)
            if pt == chess.PAWN and (sq < 8 or sq >= 56):
                pt = chess.ROOK
            b.set_piece_at(sq, chess.Piece(pt, rng.choice([chess.WHITE, chess.BLACK])))
        b.turn = rng.choice([chess.WHITE, chess.BLACK])
        if b.is_valid() and not b.is_game_over() and any(b.legal_moves):
            return b
    return chess.Board()


def _fresh_diverse_board(rng: random.Random, endgame_prob: float = 0.12) -> chess.Board:
    """Start from a diverse opening (2-4 random legal plies for ~100k distinct balanced openings)
    or a random endgame, avoiding wild 10-ply opening blunders."""
    if rng.random() < endgame_prob:
        return _random_endgame_board(rng)
    b = chess.Board()
    n_plies = rng.randint(2, 4)
    for _ in range(n_plies):
        if b.is_game_over():
            break
        legal = list(b.legal_moves)
        if not legal:
            break
        b.push(rng.choice(legal))
    if b.is_game_over():
        return chess.Board()
    return b


# --- 1. Parallel Stockfish 19 MultiPV Lesson Generator ---

def _generate_chunk(args):
    engine_path, count, depth, multipv, seed, wild, spread = args
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    engine.configure({"Threads": 1, "Hash": 64})
    lines = []
    seen_fens = set()
    board = _fresh_diverse_board(rng)
    plies = 0
    try:
        while len(lines) < count:
            if board.is_game_over() or plies >= 110:
                board = _fresh_diverse_board(rng)
                plies = 0
            legal = list(board.legal_moves)
            if not legal:
                board = _fresh_diverse_board(rng)
                plies = 0
                continue
            fen_key = board.board_fen() + (" w" if board.turn else " b")
            k = min(multipv, len(legal))
            infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=k)
            if not isinstance(infos, list):
                infos = [infos]
            judged = []
            seen_m = set()
            for info in infos:
                pv = info.get("pv")
                sc = info.get("score")
                if not pv or sc is None:
                    continue
                m = pv[0]
                if m in seen_m or m not in legal:
                    continue
                seen_m.add(m)
                judged.append((m, score_to_cp(sc, board.turn)))
            if not judged:
                board = _fresh_diverse_board(rng)
                plies = 0
                continue
            judged.sort(key=lambda x: x[1], reverse=True)
            best_cp = judged[0][1]
            # Stop wasting plies on completely decided mop-ups (|eval| > 900 cp) after recording once
            if fen_key not in seen_fens:
                seen_fens.add(fen_key)
                parts = [board.fen()] + [f"{m.uci()} {cp}" for m, cp in judged]
                lines.append(";".join(parts))
            if abs(best_cp) > 900 and plies >= 12:
                board = _fresh_diverse_board(rng)
                plies = 0
                continue

            # Opening diversity (wider temp first 10 plies), then sharp competitive play
            cur_spread = max(spread, 110.0) if plies < 10 else spread
            if rng.random() < wild:
                nxt = rng.choice(legal)
            else:
                ws = [math.exp(max(-20.0, (cp - best_cp) / max(cur_spread, 1.0))) for _, cp in judged]
                tot = sum(ws)
                pick = rng.random() * tot
                nxt = judged[0][0]
                for (m, _), w in zip(judged, ws):
                    pick -= w
                    if pick <= 0.0:
                        nxt = m
                        break
            board.push(nxt)
            plies += 1
    finally:
        engine.quit()
    return lines


def cmd_generate(a):
    eng = find_stockfish(a.engine)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = max(1, a.workers)
    chunk_size = min(a.chunk, max(50, a.count // max(1, workers * 4)))
    chunks = []
    rem = a.count
    idx = 0
    while rem > 0:
        n = min(chunk_size, rem)
        chunks.append((eng, n, a.depth, a.multipv, a.seed + 10007 * idx, a.wild, a.spread))
        rem -= n
        idx += 1

    t0 = time.time()
    print(f"Generating {a.count} diverse Stockfish-19 MultiPV-{a.multipv} depth-{a.depth} lessons "
          f"({len(chunks)} chunks across {workers} workers)...", flush=True)
    total = 0
    last_print = t0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_generate_chunk, ch) for ch in chunks]
        with out.open("a", encoding="utf-8") as f:
            for fut in concurrent.futures.as_completed(futs):
                lines = fut.result()
                for line in lines:
                    f.write(line + "\n")
                f.flush()
                total += len(lines)
                now = time.time()
                if now - last_print >= 10.0 or total >= a.count:
                    dt = max(now - t0, 1e-6)
                    rate = total / dt
                    eta = (a.count - total) / max(rate, 1e-6)
                    print(f"  generated {total:7d}/{a.count} ({rate:5.1f} pos/s, elapsed {dt:5.0f}s, ETA {eta:5.0f}s)", flush=True)
                    last_print = now
    dt = max(time.time() - t0, 1e-6)
    print(f"Wrote {total} lessons to {out} in {dt:.1f}s ({total / dt:.1f} pos/s)", flush=True)


# --- 2. Fast Multi-Core Binary Dataset Packing (.npz cache) ---

def _pack_lines_worker(lines: list[str]):
    feats_list = []
    best_act = []
    best_promo = []
    wdl_list = []
    mv_acts = []
    mv_q = []
    mv_prob = []
    mv_cp_diff = []
    mv_mask = []
    mv_sac_mask = []
    mv_sac_good = []

    for raw in lines:
        line = raw.strip()
        if not line or ";" not in line:
            continue
        parts = line.split(";")
        try:
            board = chess.Board(parts[0])
        except ValueError:
            continue
        moves = []
        for p in parts[1:]:
            sp = p.split()
            if len(sp) != 2:
                continue
            try:
                m = chess.Move.from_uci(sp[0])
                cp = int(sp[1])
            except ValueError:
                continue
            if m in board.legal_moves:
                moves.append((m, cp))
        if not moves:
            continue
        moves.sort(key=lambda x: x[1], reverse=True)
        best_m, best_cp = moves[0]
        ba, bp = move_to_action(best_m, board.turn)
        feats_list.append(encode_board(board).astype(np.float16))
        best_act.append(ba)
        best_promo.append(bp)
        wdl_list.append(cp_to_wdl(best_cp))

        a_arr = np.zeros(MAX_K, dtype=np.int16)
        q_arr = np.zeros(MAX_K, dtype=np.float16)
        pr_arr = np.zeros(MAX_K, dtype=np.float16)
        cd_arr = np.zeros(MAX_K, dtype=np.float16)
        m_arr = np.zeros(MAX_K, dtype=np.uint8)
        sm_arr = np.zeros(MAX_K, dtype=np.uint8)
        sg_arr = np.zeros(MAX_K, dtype=np.uint8)

        top_m = moves[:MAX_K]
        # Soft Stockfish MultiPV policy target (temperature = 65 cp)
        exps = [math.exp(max(-15.0, (cp - best_cp) / 65.0)) for _, cp in top_m]
        esum = sum(exps) + 1e-12

        for j, ((m, cp), ex) in enumerate(zip(top_m, exps)):
            act, _ = move_to_action(m, board.turn)
            a_arr[j] = act
            q_arr[j] = cp_to_winprob(cp)
            pr_arr[j] = ex / esum
            cd_arr[j] = min(1000.0, max(0.0, float(best_cp - cp)))
            m_arr[j] = 1
            if is_sacrifice_move(board, m):
                sm_arr[j] = 1
                sg_arr[j] = 1 if (cp >= best_cp - 35 or cp >= 250) else 0

        mv_acts.append(a_arr)
        mv_q.append(q_arr)
        mv_prob.append(pr_arr)
        mv_cp_diff.append(cd_arr)
        mv_mask.append(m_arr)
        mv_sac_mask.append(sm_arr)
        mv_sac_good.append(sg_arr)

    if not feats_list:
        return None
    return {
        "feats": np.asarray(feats_list, dtype=np.float16),
        "best_act": np.asarray(best_act, dtype=np.int16),
        "best_promo": np.asarray(best_promo, dtype=np.uint8),
        "wdl": np.asarray(wdl_list, dtype=np.float16),
        "mv_acts": np.asarray(mv_acts, dtype=np.int16),
        "mv_q": np.asarray(mv_q, dtype=np.float16),
        "mv_prob": np.asarray(mv_prob, dtype=np.float16),
        "mv_cp_diff": np.asarray(mv_cp_diff, dtype=np.float16),
        "mv_mask": np.asarray(mv_mask, dtype=np.uint8),
        "mv_sac_mask": np.asarray(mv_sac_mask, dtype=np.uint8),
        "mv_sac_good": np.asarray(mv_sac_good, dtype=np.uint8),
    }


def load_or_pack_lessons(path: Path, max_items: int = 0, workers: int = 12):
    """Load cached .npz binary shard if up-to-date, otherwise pack text lessons in parallel."""
    cache = path.with_suffix(".packed.npz")
    if max_items == 0 and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        data = np.load(cache)
        return {k: data[k] for k in data.files}

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    if max_items > 0:
        raw_lines = raw_lines[:max_items]
    n_lines = len(raw_lines)
    if n_lines < 2000 or workers <= 1:
        packed = _pack_lines_worker(raw_lines)
    else:
        chunk_sz = max(500, (n_lines + workers * 2 - 1) // (workers * 2))
        slices = [raw_lines[i:i + chunk_sz] for i in range(0, n_lines, chunk_sz)]
        parts = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_pack_lines_worker, slices):
                if res is not None:
                    parts.append(res)
        packed = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    if max_items == 0 and packed is not None:
        np.savez(cache, **packed)
    return packed


def merge_datasets(datasets: list[dict], repeats: list[int]):
    parts = []
    for ds, rep in zip(datasets, repeats):
        for _ in range(max(1, rep)):
            parts.append(ds)
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


# --- 3. MultiPV KL + Action-Value + WDL + MBON Sacrifice Loss ---

def compute_chess_loss(out, batch):
    pol_logits = out["policy_logits"].float()
    q_logits = out["q_logits"].float()
    mv_acts = batch["mv_acts"].long()
    mv_mask = batch["mv_mask"].float()

    # 1a. Global best-move CE (teaches legality + sharp best move)
    pol_ce = F.cross_entropy(pol_logits, batch["best_act"].long())

    # 1b. MultiPV Soft-Policy KL over Stockfish's top-K judged moves (dense tactical signal!)
    sel_pol = pol_logits.gather(1, mv_acts)
    sel_pol_masked = sel_pol.masked_fill(mv_mask < 0.5, -1e9)
    log_p_k = F.log_softmax(sel_pol_masked, dim=-1)
    tgt_p_k = batch["mv_prob"].float()
    pol_kl = -(tgt_p_k * log_p_k * mv_mask).sum(dim=-1).mean()

    # 2. Dense Action-Value Q(s, a) BCE across ALL Stockfish MultiPV moves (Searchless Chess!)
    q_sel = q_logits.gather(1, mv_acts)
    q_bce_all = F.binary_cross_entropy_with_logits(q_sel, batch["mv_q"].float(), reduction="none")
    q_loss = (q_bce_all * mv_mask).sum() / mv_mask.sum().clamp_min(1.0)

    # 3. Calibrated WDL Value loss
    log_wdl = F.log_softmax(out["wdl_logits"].float(), dim=-1)
    wdl_loss = -(batch["wdl"].float() * log_wdl).sum(dim=-1).mean()

    # 4. MBON Sacrifice / Daring Rationale loss
    sac_m = batch["mv_sac_mask"].float()
    if sac_m.sum() > 0:
        d_sel = out["daring_logits"].float().gather(1, mv_acts)
        d_bce = F.binary_cross_entropy_with_logits(d_sel, batch["mv_sac_good"].float(), reduction="none")
        sac_loss = (d_bce * sac_m).sum() / sac_m.sum().clamp_min(1.0)
    else:
        sac_loss = pol_ce.new_zeros(())

    total = 0.7 * pol_ce + 0.8 * pol_kl + 1.5 * q_loss + 1.0 * wdl_loss + 0.4 * sac_loss

    # Metrics: raw global top-1, legal-K top-1, and mean centipawn loss among judged MultiPV moves!
    top1 = (pol_logits.argmax(dim=-1) == batch["best_act"].long()).float().mean()
    combo_k = sel_pol_masked + 2.0 * (torch.sigmoid(q_sel) - 0.5)
    pick_k = combo_k.argmax(dim=-1)
    q_top1 = (pick_k == 0).float().mean()
    cp_loss = batch["mv_cp_diff"].float().gather(1, pick_k[:, None]).squeeze(1).mean()

    return total, {
        "loss": float(total.item()),
        "pol_ce": float(pol_ce.item()),
        "pol_kl": float(pol_kl.item()),
        "q_loss": float(q_loss.item()),
        "wdl": float(wdl_loss.item()),
        "sac": float(sac_loss.item()),
        "top1": float(top1.item()),
        "q_top1": float(q_top1.item()),
        "cp_loss": float(cp_loss.item()),
    }


class ShardPool:
    """Zero-copy multi-shard dataset view: avoids duplicating multi-GB numpy arrays on 32 GB RAM."""

    def __init__(self, shards: list[dict], shard_ids: np.ndarray, local_ids: np.ndarray):
        self.shards = shards
        self.keys = list(shards[0].keys())
        self.shard_ids = shard_ids.astype(np.int16, copy=False)
        self.local_ids = local_ids.astype(np.int32, copy=False)

    def __len__(self) -> int:
        return len(self.shard_ids)

    def gather(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        sids = self.shard_ids[indices]
        lids = self.local_ids[indices]
        uniq = np.unique(sids)
        if len(uniq) == 1:
            sh = self.shards[int(uniq[0])]
            return {k: sh[k][lids] for k in self.keys}
        n = len(indices)
        out = {k: np.empty((n,) + self.shards[0][k].shape[1:], dtype=self.shards[0][k].dtype) for k in self.keys}
        for u in uniq:
            mask = (sids == u)
            loc = lids[mask]
            sh = self.shards[int(u)]
            for k in self.keys:
                out[k][mask] = sh[k][loc]
        return out


def cmd_train(a):
    configure_rtx5070(vram_cap=a.vram_cap)
    out_dir = RUNS / a.name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    lesson_paths = [Path(p.strip()) for p in a.lessons.split(",") if p.strip()]
    base_datasets = [load_or_pack_lessons(p, max_items=a.max_items, workers=a.pack_workers) for p in lesson_paths]
    base_sizes = [len(d["feats"]) for d in base_datasets]
    n_base = sum(base_sizes)
    if n_base < 20:
        raise SystemExit(f"Need at least 20 valid chess lessons, found {n_base}")

    base_sids = np.concatenate([np.full(sz, i, dtype=np.int16) for i, sz in enumerate(base_sizes)])
    base_lids = np.concatenate([np.arange(sz, dtype=np.int32) for sz in base_sizes])

    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(n_base)
    n_val = max(32, min(4000, n_base // 20))
    val_idx, tr_base_idx = perm[:n_val], perm[n_val:]

    # Clean val split from base shards only (only ~4k rows = 13 MB), zero copy for train!
    val_pool = ShardPool(base_datasets, base_sids[val_idx], base_lids[val_idx])
    val_ds = val_pool.gather(np.arange(n_val))

    all_shards = list(base_datasets)
    tr_sids_list = [base_sids[tr_base_idx]]
    tr_lids_list = [base_lids[tr_base_idx]]
    if a.extra_lessons:
        extra_paths = [Path(p.strip()) for p in a.extra_lessons.split(",") if p.strip()]
        for p in extra_paths:
            ed = load_or_pack_lessons(p, workers=a.pack_workers)
            sid = len(all_shards)
            all_shards.append(ed)
            esz = len(ed["feats"])
            for _ in range(max(1, a.extra_weight)):
                tr_sids_list.append(np.full(esz, sid, dtype=np.int16))
                tr_lids_list.append(np.arange(esz, dtype=np.int32))

    tr_pool = ShardPool(all_shards, np.concatenate(tr_sids_list), np.concatenate(tr_lids_list))
    del base_sids, base_lids, perm, val_idx, tr_base_idx, tr_sids_list, tr_lids_list
    n_tr = len(tr_pool)
    print(f"Loaded {n_tr:,} train / {len(val_ds['feats']):,} val positions (zero-copy across {len(all_shards)} shards) in {time.time() - t0:.1f}s", flush=True)

    plan = Plan(PLAN, CONNECTOME)
    init_ck = None
    old_hops = 0
    old_bodies = set()
    if a.from_weights:
        wp = Path(a.from_weights)
        if not wp.exists():
            wp = RUNS / a.from_weights / "best.pt"
        init_ck = torch.load(wp, weights_only=False, map_location="cpu")
        cfg = ChessMindConfig.from_dict(init_ck["config"])
        old_hops = cfg.hops
        old_bodies = {str(h) for h in cfg.pattern_hops}
        cfg.checkpoint = a.checkpoint
        if a.expand_hops and a.hops > cfg.hops:
            p_hops = tuple(int(h) for h in a.pattern_hops.split(",") if h.strip()) if a.density > 0 else cfg.pattern_hops
            print(f"Net2Deeper expansion: {cfg.hops} -> {a.hops} living hops, pattern_hops {cfg.pattern_hops} -> {p_hops}", flush=True)
            cfg.hops = a.hops
            cfg.pattern_hops = p_hops
        print(f"Warm-starting weights from {wp}", flush=True)
    else:
        p_hops = tuple(int(h) for h in a.pattern_hops.split(",") if h.strip()) if a.density > 0 else ()
        cfg = ChessMindConfig(
            hops=a.hops,
            rank=a.rank,
            cortical_rank=a.cortical_rank,
            d_attn=a.d_attn,
            heads=a.heads,
            entry=a.entry,
            read=a.entry,
            pattern_hops=p_hops,
            pattern=PatternSynapses(density=max(a.density, 0.5), claws=a.claws, winners=a.winners, compartments=a.compartments),
            living=not a.static,
            checkpoint=a.checkpoint,
        )

    torch.manual_seed(a.seed)
    model = ChessConnectome(plan, cfg).cuda()
    if init_ck is not None:
        if a.expand_hops and cfg.hops > old_hops:
            incomp = model.load_state_dict(init_ck["model"], strict=False)
            if incomp.unexpected_keys:
                raise RuntimeError(f"Unexpected keys during Net2Deeper load: {incomp.unexpected_keys[:5]}")
            # Gently identity-initialize newly inserted living hops & new Mushroom Bodies so step 0 preserves full Stage-5 Elo!
            with torch.no_grad():
                for h_idx in range(old_hops, cfg.hops):
                    hop = model.hops[h_idx]
                    hop.attn.out.weight.mul_(0.02)
                    hop.down.weight.mul_(0.02)
                    if hop.cortical is not None:
                        for d_lin in hop.cortical.downs:
                            d_lin.weight.mul_(0.02)
                    if hasattr(hop, "membrane"):
                        hop.membrane.step_raw.fill_(-3.5)
                for bk in model.bodies:
                    if bk not in old_bodies:
                        model.bodies[bk].mbon_to_out.weight.mul_(0.02)
            print(f"Loaded {len(init_ck['model'])} pretrained tensors; identity-initialized {len(incomp.missing_keys)} new-hop tensors", flush=True)
        else:
            model.load_state_dict(init_ck["model"], strict=True)
    if a.fp8:
        n_fp8 = enable_blackwell_fp8(model)
        print(f"Blackwell FP8 enabled on {n_fp8} linear layers", flush=True)
    counts = model.parameter_counts()
    print("ChessConnectome params:", json.dumps(counts), flush=True)

    opt = make_optimizer(model, kind=a.optim, lr=a.rate, weight_decay=a.weight_decay)

    def to_batch(store, indices):
        raw = store.gather(indices) if isinstance(store, ShardPool) else {k: v[indices] for k, v in store.items()}
        out_b = {}
        for k, v in raw.items():
            t = torch.from_numpy(v)
            if k == "feats":
                out_b[k] = t.to(device="cuda", dtype=torch.float32, non_blocking=True)
            else:
                out_b[k] = t.to(device="cuda", non_blocking=True)
        return out_b

    eff_batch = a.batch * a.accumulate
    steps_per_epoch = max(1, n_tr // eff_batch)
    total_steps = a.steps if a.steps > 0 else steps_per_epoch * a.epochs
    warmup = min(150, max(10, total_steps // 15))

    def lr_of(step):
        if step < warmup:
            return a.rate * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return a.rate * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    @torch.no_grad()
    def evaluate():
        model.eval()
        agg = {"loss": 0.0, "pol_ce": 0.0, "pol_kl": 0.0, "q_loss": 0.0, "wdl": 0.0, "top1": 0.0, "q_top1": 0.0, "cp_loss": 0.0}
        nv = len(val_ds["feats"])
        for i in range(0, nv, a.batch):
            idx = np.arange(i, min(nv, i + a.batch))
            b = to_batch(val_ds, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b["feats"], noisy=False)
                _, st = compute_chess_loss(out, b)
            for k in agg:
                agg[k] += st[k] * len(idx)
        model.train()
        return {k: v / max(nv, 1) for k, v in agg.items()}

    def save_ck(path, val_stats, step_num):
        # Strip any torchao FP8 wrappers or compile prefixes cleanly if needed
        torch.save({
            "model": model.state_dict(),
            "config": cfg.to_dict(),
            "val": val_stats,
            "counts": counts,
            "step": step_num,
        }, path)

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    pos_seen = 0
    order = rng.permutation(n_tr)
    cursor = 0
    best_cp_loss = float("inf")
    log_path = out_dir / "train_log.jsonl"

    model.train()
    for step in range(1, total_steps + 1):
        set_optimizer_lr(opt, lr_of(step - 1))
        opt.zero_grad(set_to_none=True)

        if rng.random() < a.full:
            lang, held = 1.0, 1.0
        else:
            lang = float(np.clip(0.62 + 0.11 * rng.normal(), 0.35, 1.0))
            held = float(np.clip(0.45 + 0.16 * rng.normal(), 0.10, 1.0))

        for _ in range(a.accumulate):
            if cursor + a.batch > n_tr:
                order = rng.permutation(n_tr)
                cursor = 0
            idx = order[cursor:cursor + a.batch]
            cursor += a.batch
            b = to_batch(tr_pool, idx)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(b["feats"], language=lang, held=held)
                loss, st = compute_chess_loss(out, b)
            (loss / a.accumulate).backward()
            pos_seen += len(idx)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, a.log_every) == 0 or step == total_steps:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_start
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            print(
                f"step {step:5d}/{total_steps} | loss {st['loss']:.3f} pol {st['pol_ce']:.3f} kl {st['pol_kl']:.3f} "
                f"q {st['q_loss']:.3f} wdl {st['wdl']:.3f} | top1 {100*st['top1']:.1f}% q_top1 {100*st['q_top1']:.1f}% "
                f"cpL {st['cp_loss']:.1f} | {pos_seen/elapsed:.0f} pos/s | peak {peak_gb:.2f} GB",
                flush=True,
            )

        if (a.val_every > 0 and step % a.val_every == 0) or step == total_steps:
            val = evaluate()
            print(
                f"  [VAL step {step}] loss {val['loss']:.3f} pol {val['pol_ce']:.3f} kl {val['pol_kl']:.3f} "
                f"wdl {val['wdl']:.3f} | top1 {100*val['top1']:.1f}% q_top1 {100*val['q_top1']:.1f}% "
                f"cp_loss {val['cp_loss']:.1f}",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step, "pos_seen": pos_seen, "val": val}) + "\n")
            if val["cp_loss"] < best_cp_loss:
                best_cp_loss = val["cp_loss"]
                save_ck(out_dir / "best.pt", val, step)
            save_ck(out_dir / "chess_mind.pt", val, step)

    print(f"Finished training -> {out_dir / 'best.pt'} (best val cp_loss={best_cp_loss:.1f})", flush=True)


# --- 4. Batched GPU PUCT MCTS + System-1 2-Ply Tactical Guard ---

class _MCTSNode:
    __slots__ = ("prior", "visits", "value_sum", "virtual_loss", "children", "expanded", "daring")

    def __init__(self, prior: float = 0.0, daring: float = 0.0):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.virtual_loss = 0
        self.children = {}
        self.expanded = False
        self.daring = daring

    def q(self) -> float:
        """Value from this node's mover's POV; virtual_loss increases opponent's perceived value
        so parent's `-ch.q()` drops (true virtual loss encouraging parallel batch diversity!)."""
        n = self.visits + self.virtual_loss
        return (self.value_sum + self.virtual_loss) / n if n > 0 else 0.0


class BatchedConnectomeSearcher:
    """Virtual-Loss Batched GPU PUCT MCTS + System-1 2-Ply Mate Guard + MBON Creativity."""

    def __init__(self, model: ChessConnectome, batch_size: int = 32, c_puct: float = 1.6,
                 language: float = 1.0, held: float = 1.0, creativity: float = 0.5):
        self.model = model.eval()
        self.batch_size = batch_size
        self.c_puct = c_puct
        self.language = language
        self.held = held
        self.creativity = creativity
        self.cache = {}

    @torch.no_grad()
    def _eval_batch(self, boards: list[chess.Board]):
        results = [None] * len(boards)
        miss_idx = []
        miss_feats = []
        for i, b in enumerate(boards):
            key = b.board_fen() + (" w " if b.turn else " b ") + b.castling_xfen()
            hit = self.cache.get(key)
            if hit is not None:
                results[i] = hit
            else:
                miss_idx.append((i, key))
                miss_feats.append(encode_board(b))
        if miss_feats:
            x = torch.from_numpy(np.asarray(miss_feats, dtype=np.float32)).cuda()
            loosen = 0.12 * self.creativity if self.creativity > 0.6 else 0.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model(x, language=self.language, held=self.held, loosen=loosen, noisy=False)
            pol = out["policy_logits"].float().cpu().numpy()
            ql = torch.sigmoid(out["q_logits"].float()).cpu().numpy()
            wdl = F.softmax(out["wdl_logits"].float(), dim=-1).cpu().numpy()
            dar = torch.sigmoid(out["daring_logits"].float()).cpu().numpy()
            for j, (orig_i, key) in enumerate(miss_idx):
                b = boards[orig_i]
                val = float(wdl[j, 0] - wdl[j, 2])
                legal = list(b.legal_moves)
                raw_scores = []
                darings = {}
                for m in legal:
                    act, _ = move_to_action(m, b.turn)
                    d_prob = float(dar[j, act])
                    darings[m] = d_prob
                    sc = float(pol[j, act]) + 2.5 * (float(ql[j, act]) - 0.5)
                    # Slight Queen preference over underpromotion unless Knight mates
                    if m.promotion and m.promotion != chess.QUEEN:
                        sc -= 2.0
                    if self.creativity > 0.2 and d_prob > 0.55:
                        sc += 0.30 * self.creativity * (d_prob - 0.5)
                    raw_scores.append(sc)
                mx = max(raw_scores) if raw_scores else 0.0
                exps = [math.exp(max(-20.0, s - mx)) for s in raw_scores]
                s_exp = sum(exps) + 1e-12
                priors = {m: e / s_exp for m, e in zip(legal, exps)}
                item = (val, priors, darings)
                if len(self.cache) > 120000:
                    self.cache.clear()
                self.cache[key] = item
                results[orig_i] = item
        return results

    def search(self, board: chess.Board, sims: int = 128, temperature: float = 0.0) -> tuple[chess.Move, float, int]:
        legal = list(board.legal_moves)
        if len(legal) == 1:
            return legal[0], 0.0, 1

        # System-1 2-Ply Tactical Guard:
        # 1) Play mate-in-1 instantly.
        # 2) Identify any move that allows opponent mate-in-1 so we never blunder mate!
        safe_moves = []
        for m in legal:
            board.push(m)
            if board.is_checkmate():
                board.pop()
                return m, 1.0, 1
            allows_mate1 = False
            for reply in board.legal_moves:
                if board.gives_check(reply):
                    board.push(reply)
                    if board.is_checkmate():
                        allows_mate1 = True
                    board.pop()
                    if allows_mate1:
                        break
            board.pop()
            if not allows_mate1:
                safe_moves.append(m)

        root = _MCTSNode(1.0)
        val0, priors0, dar0 = self._eval_batch([board])[0]
        allowed = set(safe_moves) if safe_moves else set(legal)
        p_sum = sum(priors0[m] for m in allowed) + 1e-12
        for m in allowed:
            root.children[m] = _MCTSNode(prior=priors0[m] / p_sum, daring=dar0.get(m, 0.0))
        root.expanded = True
        root.visits = 1
        root.value_sum = val0

        if sims <= 1:
            best_m = max(root.children.items(), key=lambda kv: kv[1].prior)[0]
            return best_m, val0, 1

        done = 0
        evals = 1
        while done < sims:
            b_size = min(self.batch_size, sims - done)
            pending_paths = []
            pending_boards = []
            terminal_paths = []

            for _ in range(b_size):
                cur = board.copy(stack=False)
                node = root
                path = [node]
                while node.expanded and node.children and not cur.is_game_over():
                    sqrt_n = math.sqrt(max(1, node.visits + node.virtual_loss))
                    # First-Play Urgency (Lc0 style): unvisited children start slightly below parent value
                    parent_q = (node.value_sum / node.visits) if node.visits > 0 else 0.0
                    fpu = max(-1.0, parent_q - 0.25)
                    best_m, best_u, best_child = None, -1e9, None
                    for m, ch in node.children.items():
                        q_mover = -ch.q() if (ch.visits + ch.virtual_loss) > 0 else fpu
                        u = q_mover + self.c_puct * ch.prior * sqrt_n / (1 + ch.visits + ch.virtual_loss)
                        if u > best_u:
                            best_u, best_m, best_child = u, m, ch
                    cur.push(best_m)
                    best_child.virtual_loss += 1
                    path.append(best_child)
                    node = best_child

                if cur.is_game_over():
                    res = cur.outcome()
                    v = 0.0 if (res is None or res.winner is None) else (-1.0 if res.winner != cur.turn else 1.0)
                    terminal_paths.append((path, v))
                else:
                    pending_paths.append(path)
                    pending_boards.append(cur)

            for path, v in terminal_paths:
                for idx_p, nd in enumerate(reversed(path)):
                    if idx_p < len(path) - 1:
                        nd.virtual_loss = max(0, nd.virtual_loss - 1)
                    nd.visits += 1
                    nd.value_sum += v
                    v = -v

            if pending_boards:
                outs = self._eval_batch(pending_boards)
                evals += len(pending_boards)
                for path, (v, priors, dar) in zip(pending_paths, outs):
                    leaf = path[-1]
                    if not leaf.expanded:
                        for m, p in priors.items():
                            leaf.children[m] = _MCTSNode(prior=p, daring=dar.get(m, 0.0))
                        leaf.expanded = True
                    for idx_p, nd in enumerate(reversed(path)):
                        if idx_p < len(path) - 1:
                            nd.virtual_loss = max(0, nd.virtual_loss - 1)
                        nd.visits += 1
                        nd.value_sum += v
                        v = -v

            done += b_size

        if temperature > 0.0:
            items = list(root.children.items())
            ws = [max(1, ch.visits) ** (1.0 / temperature) for _, ch in items]
            tot = sum(ws)
            pick = random.random() * tot
            best_m = items[0][0]
            for (m, _), w in zip(items, ws):
                pick -= w
                if pick <= 0.0:
                    best_m = m
                    break
        else:
            best_m = max(root.children.items(), key=lambda kv: (kv[1].visits, -kv[1].q()))[0]
        return best_m, -root.children[best_m].q(), evals


# --- 5. Stockfish-Coached Blunder-Mining (DAgger Loop!) ---

def _coach_fens_worker(args):
    engine_path, items, depth, multipv, min_cp_loss = args
    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    engine.configure({"Threads": 1, "Hash": 64})
    mined = []
    try:
        for fen, played_uci in items:
            board = chess.Board(fen)
            legal = list(board.legal_moves)
            if not legal:
                continue
            k = min(multipv, len(legal))
            infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=k)
            if not isinstance(infos, list):
                infos = [infos]
            judged = []
            seen = set()
            played_cp = None
            for info in infos:
                pv = info.get("pv")
                sc = info.get("score")
                if not pv or sc is None:
                    continue
                m = pv[0]
                if m in seen or m not in legal:
                    continue
                seen.add(m)
                cp = score_to_cp(sc, board.turn)
                judged.append((m, cp))
                if m.uci() == played_uci:
                    played_cp = cp
            if not judged:
                continue
            judged.sort(key=lambda x: x[1], reverse=True)
            best_cp = judged[0][1]
            # Keep every position where the model played a suboptimal move (>= min_cp_loss) OR wasn't in top-K
            if played_cp is None or (best_cp - played_cp) >= min_cp_loss:
                parts = [board.fen()] + [f"{m.uci()} {cp}" for m, cp in judged]
                mined.append(";".join(parts))
    finally:
        engine.quit()
    return mined


def cmd_mine(a):
    """Play fast games vs Stockfish 19 + self-play, coach every blunder with Stockfish 19 MultiPV."""
    configure_rtx5070()
    ck = torch.load(a.checkpoint, weights_only=False)
    cfg = ChessMindConfig.from_dict(ck["config"])
    plan = Plan(PLAN, CONNECTOME)
    model = ChessConnectome(plan, cfg).cuda()
    model.load_state_dict(ck["model"], strict=True)
    searcher = BatchedConnectomeSearcher(model, batch_size=a.batch)
    eng_path = find_stockfish(a.engine)
    opp = chess.engine.SimpleEngine.popen_uci(eng_path)
    opp.configure({"UCI_LimitStrength": True, "UCI_Elo": a.elo})

    collected = []  # (fen, played_uci)
    seen = set()
    rng = random.Random(a.seed)
    t0 = time.time()
    print(f"Mining blunders across {a.games} games (sims={a.sims}, opponent Elo={a.elo})...", flush=True)
    try:
        for g in range(a.games):
            board = _fresh_diverse_board(rng, endgame_prob=0.10)
            mind_white = (g % 2 == 0)
            self_play = (g % 3 == 2)  # 1/3 self-play, 2/3 vs Stockfish
            while not board.is_game_over() and board.fullmove_number <= 90:
                if self_play or board.turn == mind_white:
                    temp = 0.35 if board.fullmove_number <= 8 else 0.0
                    m, _, _ = searcher.search(board, sims=a.sims, temperature=temp)
                    fkey = board.board_fen() + (" w" if board.turn else " b")
                    if fkey not in seen:
                        seen.add(fkey)
                        collected.append((board.fen(), m.uci()))
                    board.push(m)
                else:
                    res = opp.play(board, chess.engine.Limit(time=0.015))
                    board.push(res.move)
    finally:
        opp.quit()
    print(f"Collected {len(collected)} unique Connectome positions in {time.time() - t0:.1f}s; coaching with Stockfish 19 depth-{a.depth}...", flush=True)

    workers = max(1, a.workers)
    chunks = [collected[i::workers] for i in range(workers)]
    tasks = [(eng_path, ch, a.depth, a.multipv, a.min_cp_loss) for ch in chunks if ch]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        with out.open("a", encoding="utf-8") as f:
            for res in ex.map(_coach_fens_worker, tasks):
                for line in res:
                    f.write(line + "\n")
                kept += len(res)
    print(f"Mined {kept} high-signal blunder lessons -> {out} ({100*kept/max(1,len(collected)):.1f}% blunder rate)", flush=True)


# --- 6. Live Match Evaluator vs Stockfish 19 ---

def cmd_play(a):
    configure_rtx5070()
    ck = torch.load(a.checkpoint, weights_only=False)
    cfg = ChessMindConfig.from_dict(ck["config"])
    plan = Plan(PLAN, CONNECTOME)
    model = ChessConnectome(plan, cfg).cuda()
    model.load_state_dict(ck["model"], strict=True)
    searcher = BatchedConnectomeSearcher(
        model, batch_size=a.batch, language=a.language, held=a.held, creativity=a.creativity,
    )
    eng_path = find_stockfish(a.engine)
    opp = chess.engine.SimpleEngine.popen_uci(eng_path)
    if a.skill >= 0:
        opp.configure({"Skill Level": a.skill})
    else:
        opp.configure({"UCI_LimitStrength": True, "UCI_Elo": a.elo})

    w = d = l = 0
    total_evals = 0
    total_moves = 0
    t_search = 0.0
    rng = random.Random(a.seed)
    try:
        for g in range(a.games):
            board = chess.Board()
            # Optional 2-ply varied opening so repeated games aren't identical
            if a.open_plies > 0:
                for _ in range(a.open_plies):
                    leg = list(board.legal_moves)
                    if not leg or board.is_game_over():
                        break
                    board.push(rng.choice(leg))
            mind_white = (g % 2 == 0)
            while not board.is_game_over() and board.fullmove_number <= 120:
                if board.turn == mind_white:
                    t0 = time.perf_counter()
                    m, val, ev = searcher.search(board, sims=a.sims)
                    t_search += time.perf_counter() - t0
                    total_evals += ev
                    total_moves += 1
                    board.push(m)
                else:
                    res = opp.play(board, chess.engine.Limit(time=a.opp_ms / 1000.0))
                    board.push(res.move)
            oc = board.outcome()
            if oc is None or oc.winner is None:
                d += 1
                tag = "draw"
            elif oc.winner == mind_white:
                w += 1
                tag = "WIN"
            else:
                l += 1
                tag = "loss"
            print(f"Game {g+1:2d}/{a.games} ({'White' if mind_white else 'Black'}): {tag:4s} in {board.fullmove_number} moves", flush=True)
    finally:
        opp.quit()
    score = (w + 0.5 * d) / max(1, a.games)
    s_clip = max(0.02, min(0.98, score))
    elo_diff = -400.0 * math.log10(1.0 / s_clip - 1.0)
    nps = total_evals / max(t_search, 1e-6)
    opp_desc = f"Skill {a.skill}" if a.skill >= 0 else f"Elo {a.elo} (est ~{a.elo + elo_diff:.0f})"
    print(f"Match vs Stockfish {opp_desc}: W={w} D={d} L={l} ({100*score:.1f}%) | "
          f"{total_moves} moves | {nps:.0f} GPU evals/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--count", type=int, default=2000)
    g.add_argument("--depth", type=int, default=8)
    g.add_argument("--multipv", type=int, default=6)
    g.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    g.add_argument("--chunk", type=int, default=500)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--wild", type=float, default=0.12)
    g.add_argument("--spread", type=float, default=90.0)
    g.add_argument("--engine", default="")

    t = sub.add_parser("train")
    t.add_argument("--lessons", required=True, help="comma-separated lesson files")
    t.add_argument("--extra-lessons", default="", help="optional comma-separated blunder-mined lesson files")
    t.add_argument("--extra-weight", type=int, default=3, help="repeat factor for extra blunder-mined lessons")
    t.add_argument("--from-weights", default="", help="warm-start from an existing checkpoint")
    t.add_argument("--expand-hops", action="store_true", help="Net2Deeper: expand --from-weights to --hops/--pattern-hops with identity-initialized new hops")
    t.add_argument("--name", required=True)
    t.add_argument("--max-items", type=int, default=0)
    t.add_argument("--pack-workers", type=int, default=12)
    t.add_argument("--hops", type=int, default=8)
    t.add_argument("--rank", type=int, default=192)
    t.add_argument("--cortical-rank", type=int, default=512)
    t.add_argument("--d-attn", type=int, default=512)
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--entry", type=int, default=512)
    t.add_argument("--pattern-hops", default="2,5,7")
    t.add_argument("--density", type=float, default=16.0)
    t.add_argument("--claws", type=int, default=8)
    t.add_argument("--winners", type=float, default=0.05)
    t.add_argument("--compartments", type=int, default=128)
    t.add_argument("--static", action="store_true")
    t.add_argument("--checkpoint", action="store_true")
    t.add_argument("--fp8", action="store_true")
    t.add_argument("--optim", default="muon", choices=["adamw", "adamw8bit", "adamw4bit", "muon"])
    t.add_argument("--vram-cap", type=float, default=0.88)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--accumulate", type=int, default=1)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--steps", type=int, default=0)
    t.add_argument("--rate", type=float, default=6e-4)
    t.add_argument("--weight-decay", type=float, default=0.05)
    t.add_argument("--full", type=float, default=0.92)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--log-every", type=int, default=25)
    t.add_argument("--val-every", type=int, default=200)

    m = sub.add_parser("mine")
    m.add_argument("--checkpoint", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--games", type=int, default=40)
    m.add_argument("--elo", type=int, default=1500)
    m.add_argument("--sims", type=int, default=48)
    m.add_argument("--batch", type=int, default=16)
    m.add_argument("--depth", type=int, default=10)
    m.add_argument("--multipv", type=int, default=6)
    m.add_argument("--min-cp-loss", type=int, default=25)
    m.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    m.add_argument("--seed", type=int, default=777)
    m.add_argument("--engine", default="")

    p = sub.add_parser("play")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--elo", type=int, default=1320)
    p.add_argument("--skill", type=int, default=-1)
    p.add_argument("--opp-ms", type=int, default=30)
    p.add_argument("--sims", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--open-plies", type=int, default=2)
    p.add_argument("--language", type=float, default=1.0)
    p.add_argument("--held", type=float, default=1.0)
    p.add_argument("--creativity", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--engine", default="")

    a = ap.parse_args()
    if a.cmd == "generate":
        cmd_generate(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "mine":
        cmd_mine(a)
    elif a.cmd == "play":
        cmd_play(a)


if __name__ == "__main__":
    main()
