"""Export a trained ChessConnectome (.pt) checkpoint to compact Vulkan 1.4 (.vkchess) binary format.

Packs all weights into Ragnavoxel's 3-buffer GPU layout:
  - dense[]  : uint32 packed FP16 pairs [out, ceil(in/2)] for VK_KHR_cooperative_matrix GEMM
  - floats[] : float32 norms, biases, biophysical parameters, CSR synapse strengths
  - ints[]   : uint32 CSR column indices, ec_synapse piece tables, permutations, scatter indices

Also optionally emits a PyTorch golden reference file (--verify-ref) containing 4 real chess
positions, their encoded [65, 24] feature tensors, and PyTorch FP32/BF16 reference outputs
(policy_logits, q_logits, wdl_logits, promo_logits) so rv_chess_vk.exe can verify bit-level
equivalence of both the C++ feature encoder and the Vulkan 1.4 GPU forward pass.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .chess_connectome import ChessConnectome, ChessMindConfig, encode_board
from .plan import Plan
from .run import ROOT

PLAN = ROOT / "data" / "plan" / "plan.rvmp"
CONNECTOME = ROOT / "data" / "plan" / "fly_connectome.rvcn"


def _pack_fp16_matrix(mat: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    """Pack float32 [out, in] matrix into uint32 array of FP16 pairs [out * ceil(in/2)]."""
    assert mat.ndim == 2
    out_dim, in_dim = mat.shape
    words = (in_dim + 1) // 2
    padded = np.zeros((out_dim, words * 2), dtype=np.float16)
    padded[:, :in_dim] = mat.astype(np.float16)
    u32 = np.ascontiguousarray(padded).view(np.uint32).reshape(-1)
    return u32, out_dim, in_dim, words


def _build_pieces(rowptr: np.ndarray, rows: int) -> tuple[np.ndarray, int]:
    """Build Ragnavoxel ec_synapse.comp piece table (exact match to EcMind.cpp::putSynapses)."""
    counts = np.diff(rowptr)
    most = int(counts.max()) if rows > 0 else 0
    piece_len = max(16, (most + 63) // 64)
    k_none = 0xFFFFFFFF
    pieces = []
    in_group = 0
    for r in range(rows):
        frm = int(rowptr[r])
        n = int(rowptr[r + 1] - frm)
        parts = max(1, (n + piece_len - 1) // piece_len)
        if in_group + parts > 64:
            while in_group < 64:
                pieces.extend((k_none, 0, 0))
                in_group += 1
            in_group = 0
        for k in range(parts):
            off = k * piece_len
            here = min(piece_len, n - min(n, off))
            word2 = here | ((parts << 16) if k == 0 else 0)
            pieces.extend((r, frm + off, word2))
        in_group = (in_group + parts) % 64
    if 0 < in_group < 64:
        while in_group < 64:
            pieces.extend((k_none, 0, 0))
            in_group += 1
    arr = np.asarray(pieces, dtype=np.uint32)
    piece_groups = len(arr) // (3 * 64)
    return arr, piece_groups


class StoreBuilder:
    def __init__(self):
        self.dense_parts: list[np.ndarray] = []
        self.dense_len = 0
        self.float_parts: list[np.ndarray] = []
        self.float_len = 0
        self.int_parts: list[np.ndarray] = []
        self.int_len = 0

    def put_dense(self, tensor: torch.Tensor) -> dict:
        mat = tensor.detach().float().cpu().numpy()
        u32, out_dim, in_dim, words = _pack_fp16_matrix(mat)
        at = self.dense_len
        self.dense_parts.append(u32)
        self.dense_len += len(u32)
        return {"at": at, "words": words, "in": in_dim, "out": out_dim}

    def put_floats(self, arr) -> int:
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().float().cpu().numpy()
        arr = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        at = self.float_len
        self.float_parts.append(arr)
        self.float_len += len(arr)
        return at

    def put_ints(self, arr) -> int:
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        arr = np.ascontiguousarray(arr, dtype=np.uint32).reshape(-1)
        at = self.int_len
        self.int_parts.append(arr)
        self.int_len += len(arr)
        return at

    def put_syn_csr(self, rows: int, rowptr: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> dict:
        pieces, piece_groups = _build_pieces(rowptr, rows)
        start_off = self.put_ints(rowptr.astype(np.uint32))
        col_off = self.put_ints(cols.astype(np.uint32))
        val_off = self.put_floats(vals.astype(np.float32))
        pieces_off = self.put_ints(pieces)
        return {
            "rows": int(rows),
            "count": int(len(cols)),
            "start": start_off,
            "col": col_off,
            "val": val_off,
            "pieces": pieces_off,
            "pieceGroups": int(piece_groups),
        }

    def put_syn_module(self, syn) -> dict:
        """Export an ec.connectome.Synapses module with senders mapped to full brain kind indices."""
        rows = syn.shape[0]
        vals = syn.values(256).detach().float().cpu().numpy()
        rowptr = syn.rowptr.detach().cpu().numpy().astype(np.int64)
        cols = syn.cols.detach().cpu().numpy().astype(np.int64)
        if syn.senders is not None:
            sender_idx = syn.sender_index.detach().cpu().numpy().astype(np.int64)
            cols = sender_idx[cols]
        # Rank bits = 0 (threshold 256 keeps all synapses)
        return self.put_syn_csr(rows, rowptr, cols, vals)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dense = np.concatenate(self.dense_parts) if self.dense_parts else np.zeros(1, dtype=np.uint32)
        floats = np.concatenate(self.float_parts) if self.float_parts else np.zeros(1, dtype=np.float32)
        ints = np.concatenate(self.int_parts) if self.int_parts else np.zeros(1, dtype=np.uint32)
        return dense, floats, ints


def export_checkpoint(ckpt_path: Path, out_path: Path, verify_ref: Path | None = None):
    print(f"Loading checkpoint {ckpt_path}...")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ChessMindConfig.from_dict(ck["config"])
    plan = Plan(PLAN, CONNECTOME)
    model = ChessConnectome(plan, cfg)
    model.load_state_dict(ck["model"])
    model.eval()

    sb = StoreBuilder()
    kinds = model.kinds

    # Pre-expand enter.weight [len(inner), entry] -> [kinds, entry] so entry needs zero scatter!
    enter_full = torch.zeros(kinds, cfg.entry, dtype=torch.float32)
    enter_full[model.inner] = model.enter.weight.detach().float()

    meta = {
        "format": "vkchess",
        "version": 1,
        "kinds": int(kinds),
        "hops": int(cfg.hops),
        "rank": int(cfg.rank),
        "cortical_rank": int(cfg.cortical_rank),
        "d_attn": int(cfg.d_attn),
        "heads": int(cfg.heads),
        "head_dim": int(cfg.d_attn // cfg.heads),
        "entry": int(cfg.entry),
        "read": int(cfg.read),
        "move_dim": int(cfg.move_dim),
        "sq_feats": 24,
        "board_cols": 65,
        # Entry & readout
        "sq_proj": sb.put_dense(model.sq_proj.weight),
        "sq_proj_bias": sb.put_floats(model.sq_proj.bias),
        "col_embed": sb.put_floats(model.col_embed.weight),
        "in_norm_w": sb.put_floats(model.in_norm.weight),
        "in_norm_b": sb.put_floats(model.in_norm.bias),
        "enter": sb.put_dense(enter_full),
        "final_gain": sb.put_floats(model.final_gain),
        "final_bias": sb.put_floats(model.final_bias),
        "read_proj": sb.put_dense(model.read.weight),
        "read_norm_w": sb.put_floats(model.read_norm.weight),
        "read_norm_b": sb.put_floats(model.read_norm.bias),
        "pol_from": sb.put_dense(model.pol_from.weight),
        "pol_to": sb.put_dense(model.pol_to.weight),
        "promo_head": sb.put_dense(model.promo_head.weight),
        "promo_bias": sb.put_floats(model.promo_head.bias),
        "q_from": sb.put_dense(model.q_from.weight),
        "q_to": sb.put_dense(model.q_to.weight),
        "q_bias": sb.put_floats(model.q_bias),
        "wdl_w0": sb.put_dense(model.wdl_head[0].weight),
        "wdl_b0": sb.put_floats(model.wdl_head[0].bias),
        "wdl_w1": sb.put_dense(model.wdl_head[2].weight),
        "wdl_b1": sb.put_floats(model.wdl_head[2].bias),
        "hop_list": [],
    }

    max_kc_cells = 0
    max_mb_comps = 0
    max_mb_out = 0
    max_reg_rank = 0

    for h, hop in enumerate(model.hops):
        # Pre-bake positive biophysical parameters exactly as ec/biophysics.py does
        spread = F.softplus(hop.membrane.spread_raw.detach().float()) + 0.05
        leak = F.softplus(hop.membrane.leak_raw.detach().float()) + 1e-3
        step_k = F.softplus(hop.membrane.step_raw.detach().float())
        syn_gain = F.softplus(hop.syn_gain.detach().float())

        h_meta = {
            "theta": sb.put_floats(hop.membrane.theta),
            "spread": sb.put_floats(spread),
            "leak": sb.put_floats(leak),
            "k": sb.put_floats(step_k),
            "syn_gain": sb.put_floats(syn_gain),
            "cur_norm": sb.put_floats(hop.cur_norm),
            "attn_in": sb.put_dense(hop.attn.in_proj.weight),
            "attn_qkv": sb.put_dense(hop.attn.qkv.weight),
            "attn_q_norm": sb.put_floats(hop.attn.q_norm),
            "attn_k_norm": sb.put_floats(hop.attn.k_norm),
            "attn_out": sb.put_dense(hop.attn.out.weight),
            "within": sb.put_syn_module(hop.within),
            "tuning": sb.put_syn_module(hop.tuning),
            "gate": sb.put_dense(hop.gate.weight),
            "up": sb.put_dense(hop.up.weight),
            "down": sb.put_dense(hop.down.weight),
            "has_cortical": False,
            "has_mb": False,
        }

        if hop.cortical is not None:
            cort = hop.cortical
            assert cort._full_partition, "Expected full cortical partition of brain kinds"
            h_meta["has_cortical"] = True
            h_meta["perm"] = sb.put_ints(cort.perm)
            h_meta["inv_perm"] = sb.put_ints(cort.inv_perm)
            regs = []
            offset = 0
            for i in range(len(cort.gates)):
                n_r = int(cort.region_sizes[i])
                rk = int(cort.gates[i].weight.shape[0])
                max_reg_rank = max(max_reg_rank, rk)
                regs.append({
                    "first": offset,
                    "size": n_r,
                    "rank": rk,
                    "gate": sb.put_dense(cort.gates[i].weight),
                    "up": sb.put_dense(cort.ups[i].weight),
                    "down": sb.put_dense(cort.downs[i].weight),
                })
                offset += n_r
            h_meta["regions"] = regs

        if str(h) in model.bodies:
            mb = model.bodies[str(h)]
            cells = int(mb.cells)
            claws = int(mb.claws)
            comps = int(mb.compartments)
            winners = max(1, int(round(mb.winners * cells)))
            max_kc_cells = max(max_kc_cells, cells)
            max_mb_comps = max(max_mb_comps, comps)
            max_mb_out = max(max_mb_out, int(mb.n_outputs))

            # Claw CSR: each KC has `claws` synapses from brain kinds mb.inputs[claw_inp]
            inp_map = mb.inputs.detach().cpu().numpy().astype(np.int64)
            claw_inp = mb.claw_index[0].detach().cpu().numpy().reshape(cells, claws)
            claw_cols = inp_map[claw_inp].reshape(-1)
            claw_vals = mb.claw_weights().detach().float().cpu().numpy().reshape(-1)
            claw_rowptr = np.arange(0, (cells + 1) * claws, claws, dtype=np.int64)

            # DAN gate CSR: [compartments, n_dan] mapped to brain kind indices mb.dan
            dan_idx = mb.dan.detach().cpu().numpy().astype(np.int64)
            n_dan = len(dan_idx)
            dan_w = mb.dan_gate.weight.detach().float().cpu().numpy()  # [comps, n_dan]
            dan_cols = np.tile(dan_idx, comps)
            dan_vals = dan_w.reshape(-1)
            dan_rowptr = np.arange(0, (comps + 1) * n_dan, n_dan, dtype=np.int64)

            h_meta["has_mb"] = True
            h_meta["mb"] = {
                "cells": cells,
                "compartments": comps,
                "winners": winners,
                "n_outputs": int(mb.n_outputs),
                "outputs": sb.put_ints(mb.outputs),
                "claw": sb.put_syn_csr(cells, claw_rowptr, claw_cols, claw_vals),
                "kc_bias": sb.put_floats(mb.kc_bias),
                # Store kc_to_mbon as [cells, compartments] row-major FP16 for sparse winner shader!
                "kc_to_mbon": sb.put_dense(mb.kc_to_mbon),
                "dan": sb.put_syn_csr(comps, dan_rowptr, dan_cols, dan_vals),
                "mbon_to_out": sb.put_dense(mb.mbon_to_out.weight),
            }

        meta["hop_list"].append(h_meta)

    meta["max_kc_cells"] = max_kc_cells
    meta["max_mb_comps"] = max_mb_comps
    meta["max_mb_out"] = max_mb_out
    meta["max_reg_rank"] = max_reg_rank

    dense, floats, ints = sb.finalize()
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(meta_bytes) % 8)) % 8
    meta_padded = meta_bytes + (b" " * pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"VKCH")
        f.write(struct.pack("<II", 1, len(meta_padded)))
        f.write(meta_padded)
        f.write(struct.pack("<Q", len(dense)))
        f.write(dense.tobytes())
        f.write(struct.pack("<Q", len(floats)))
        f.write(floats.tobytes())
        f.write(struct.pack("<Q", len(ints)))
        f.write(ints.tobytes())

    mb_total = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Exported {out_path} ({mb_total:.1f} MiB): "
        f"dense={len(dense)*4/1e6:.1f} MB, floats={len(floats)*4/1e6:.1f} MB, ints={len(ints)*4/1e6:.1f} MB"
    )

    if verify_ref is not None:
        fens = [
            chess.STARTING_FEN,
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPBQPPP/R3K2R b KQkq - 2 8",
            "8/2p2pk1/1p4p1/p2P3p/P1R2P2/6P1/5K1P/2r5 w - - 0 38",
        ]
        feats = np.stack([encode_board(chess.Board(fen)) for fen in fens], axis=0)  # [4, 65, 24]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        with torch.no_grad():
            x = torch.from_numpy(feats).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                out = model(x, noisy=False)
            pol = out["policy_logits"].float().cpu().numpy()
            qv = out["q_logits"].float().cpu().numpy()
            wdl = out["wdl_logits"].float().cpu().numpy()
            promo = out["promo_logits"].float().cpu().numpy()

        ref_meta = json.dumps({"fens": fens}).encode("utf-8")
        verify_ref.parent.mkdir(parents=True, exist_ok=True)
        with open(verify_ref, "wb") as f:
            f.write(b"VREF")
            f.write(struct.pack("<II", len(fens), len(ref_meta)))
            f.write(ref_meta)
            f.write(feats.astype(np.float32).tobytes())
            f.write(pol.astype(np.float32).tobytes())
            f.write(qv.astype(np.float32).tobytes())
            f.write(wdl.astype(np.float32).tobytes())
            f.write(promo.astype(np.float32).tobytes())
        print(f"Wrote PyTorch reference bundle to {verify_ref} ({len(fens)} positions)")


def main():
    p = argparse.ArgumentParser(description="Export ChessConnectome (.pt) -> Vulkan 1.4 (.vkchess)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify-ref", type=Path, default=None)
    args = p.parse_args()
    export_checkpoint(args.checkpoint, args.out, args.verify_ref)


if __name__ == "__main__":
    main()
