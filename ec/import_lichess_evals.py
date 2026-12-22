"""Stream high-depth (Depth 20-50+) MultiPV Stockfish evaluations directly from Lichess's official DB.

Streams https://database.lichess.org/lichess_db_eval.jsonl.zst on the fly (no need to download
the entire 22.5 GB archive!), converts White-POV centipawns/mates to canonical mover-POV,
normalizes Lichess Chess960 castling UCI (e1h1 -> e1g1, etc.), filters for sharp high-depth
MultiPV positions, verifies White/Black POV sign automatically, and writes both `.txt` lessons
and the `.packed.npz` binary cache compatible with `ec.train_chess`.

Example:
    python -m ec.import_lichess_evals --out data/chess/lichess_2m_d22.txt --count 2000000 --min-depth 22 --min-pv 4 --pack
"""
import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import chess
import zstandard

from .train_chess import MATE_CP, load_or_pack_lessons

LICHESS_EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"

# Lichess eval DB writes castling moves in Chess960 king-onto-rook UCI format.
_CASTLE_MAP = {
    ("e1", "h1"): "e1g1",
    ("e1", "a1"): "e1c1",
    ("e8", "h8"): "e8g8",
    ("e8", "a8"): "e8c8",
}

_PIECE_MAT = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "p": -1, "n": -3, "b": -3, "r": -5, "q": -9}


def _normalize_uci(uci: str, is_white_turn: bool, castling_field: str) -> str:
    if len(uci) == 4:
        mapped = _CASTLE_MAP.get((uci[:2], uci[2:4]))
        if mapped is not None:
            if is_white_turn and uci[:2] == "e1":
                if (uci[2:4] == "h1" and "K" in castling_field) or (uci[2:4] == "a1" and "Q" in castling_field):
                    return mapped
            elif not is_white_turn and uci[:2] == "e8":
                if (uci[2:4] == "h8" and "k" in castling_field) or (uci[2:4] == "a8" and "q" in castling_field):
                    return mapped
    return uci


def _pv_to_mover_cp(pv: dict, is_white_turn: bool) -> int | None:
    """Convert Lichess White-POV `cp` or `mate` into mover-POV centipawns matching ec/train_chess.py."""
    if "cp" in pv:
        cp = int(pv["cp"])
        if not is_white_turn:
            cp = -cp
        return max(-10000, min(10000, cp))
    if "mate" in pv:
        m = int(pv["mate"])
        if not is_white_turn:
            m = -m
        if m == 0:
            return None
        return (MATE_CP - min(abs(m) * 20, 2000)) if m > 0 else (-MATE_CP + min(abs(m) * 20, 2000))
    return None


def _piece_count_and_mat(board_fen: str) -> tuple[int, int]:
    pcs = 0
    white_mat = 0
    for c in board_fen:
        if c.isalpha():
            pcs += 1
            white_mat += _PIECE_MAT.get(c, 0)
    return pcs, white_mat


def stream_import(
    out_path: Path,
    count: int,
    min_depth: int = 22,
    min_pv: int = 4,
    max_abs_cp: int = 1200,
    max_endgame_share: float = 0.15,
    mate_share: float = 0.04,
    skip_lines: int = 0,
    url: str = LICHESS_EVAL_URL,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "embodied-connectome/1.0"})
    resp = urllib.request.urlopen(req, timeout=30)
    dctx = zstandard.ZstdDecompressor()
    rdr = io.TextIOWrapper(dctx.stream_reader(resp, read_size=1 << 20), encoding="utf-8", errors="ignore")

    max_endgames = int(count * max_endgame_share)
    max_mates = int(count * mate_share)
    kept = 0
    kept_endgames = 0
    kept_mates = 0
    scanned = 0
    depth_sum = 0
    pv_sum = 0

    # Automatic POV sign sanity check: Lichess orders pvs best-first for side-to-move.
    # After converting White-POV -> mover-POV, pvs[0] MUST be >= pvs[-1] for BOTH White and Black!
    w_ord_ok = w_ord_tot = 0
    b_ord_ok = b_ord_tot = 0
    pov_checked = False

    t0 = time.time()
    last_log = t0

    print(
        f"Streaming {count:,} Lichess Stockfish evals (min_depth={min_depth}, min_pv={min_pv}, "
        f"|cp|<={max_abs_cp}, endgame_cap={int(max_endgame_share*100)}%, skip={skip_lines:,}) -> {out_path}",
        flush=True,
    )

    try:
        with out_path.open("w", encoding="utf-8", buffering=4 << 20) as f:
            for raw in rdr:
                scanned += 1
                if scanned <= skip_lines:
                    if scanned % 2000000 == 0:
                        print(f"  skipped {scanned:,}/{skip_lines:,} lines ({time.time()-t0:.0f}s)...", flush=True)
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                evals = obj.get("evals")
                if not evals:
                    continue

                # Pick the best eval block with >= min_depth and >= min_pv (preferring highest MultiPV, then depth)
                best_ev = None
                best_key = (0, 0)
                for ev in evals:
                    d = ev.get("depth", 0)
                    pvs = ev.get("pvs")
                    if d >= min_depth and pvs and len(pvs) >= min_pv:
                        key = (len(pvs), d)
                        if key > best_key:
                            best_key = key
                            best_ev = ev
                if best_ev is None:
                    continue

                fen4 = obj["fen"]
                fen_parts = fen4.split()
                if len(fen_parts) < 4:
                    continue
                is_white = (fen_parts[1] == "w")
                castling = fen_parts[2]
                pcs, white_mat = _piece_count_and_mat(fen_parts[0])
                is_endgame = (pcs < 10)
                if is_endgame and kept_endgames >= max_endgames:
                    continue

                judged = []
                seen_mv = set()
                has_mate = False
                for pv in best_ev["pvs"]:
                    line = pv.get("line", "")
                    if not line:
                        continue
                    sp = line.find(" ")
                    first_uci = line if sp < 0 else line[:sp]
                    first_uci = _normalize_uci(first_uci, is_white, castling)
                    if first_uci in seen_mv:
                        continue
                    cp = _pv_to_mover_cp(pv, is_white)
                    if cp is None:
                        continue
                    if "mate" in pv:
                        has_mate = True
                    seen_mv.add(first_uci)
                    judged.append((first_uci, cp))

                if len(judged) < min_pv:
                    continue
                if not pov_checked and judged[0][1] != judged[-1][1]:
                    ok = judged[0][1] > judged[-1][1]
                    if is_white:
                        w_ord_tot += 1
                        w_ord_ok += int(ok)
                    else:
                        b_ord_tot += 1
                        b_ord_ok += int(ok)
                    if w_ord_tot >= 100 and b_ord_tot >= 100:
                        print(
                            f"  [POV CHECK PASSED] mover-POV ordering agrees with Lichess best-first: "
                            f"White={w_ord_ok}/{w_ord_tot}, Black={b_ord_ok}/{b_ord_tot}",
                            flush=True,
                        )
                        if w_ord_ok < 95 or b_ord_ok < 95:
                            raise RuntimeError(f"POV sign check failed! White={w_ord_ok}/{w_ord_tot}, Black={b_ord_ok}/{b_ord_tot}")
                        pov_checked = True
                judged.sort(key=lambda x: x[1], reverse=True)
                best_cp = judged[0][1]

                if has_mate or abs(best_cp) > max_abs_cp:
                    if kept_mates >= max_mates:
                        continue
                    kept_mates += 1

                # Reconstruct realistic full 6-field FEN (estimate fullmove number from captured pieces)
                est_move = max(1, min(65, 1 + (32 - pcs) * 2))
                full_fen = f"{fen4} 0 {est_move}" if len(fen_parts) == 4 else fen4

                # Validate first 200 positions strictly with python-chess
                if kept < 200:
                    try:
                        b = chess.Board(full_fen)
                        m0 = chess.Move.from_uci(judged[0][0])
                        if m0 not in b.legal_moves:
                            continue
                    except ValueError:
                        continue

                parts = [full_fen] + [f"{u} {cp}" for u, cp in judged]
                f.write(";".join(parts) + "\n")
                kept += 1
                if is_endgame:
                    kept_endgames += 1
                depth_sum += best_ev["depth"]
                pv_sum += len(judged)

                now = time.time()
                if now - last_log >= 10.0 or kept >= count:
                    dt = max(now - t0, 1e-6)
                    rate = kept / dt
                    eta = (count - kept) / max(rate, 1e-6)
                    print(
                        f"  imported {kept:8,}/{count:,} ({rate:6.0f} pos/s | scanned {scanned:,} | "
                        f"avg_depth {depth_sum/kept:.1f} | avg_pv {pv_sum/kept:.2f} | "
                        f"endgames {100*kept_endgames/kept:.1f}% | ETA {eta:.0f}s)",
                        flush=True,
                    )
                    last_log = now
                if kept >= count:
                    break
    finally:
        resp.close()

    dt = max(time.time() - t0, 1e-6)
    print(
        f"Finished importing {kept:,} positions to {out_path} in {dt:.1f}s "
        f"({kept/dt:.0f} pos/s, avg_depth={depth_sum/max(1,kept):.1f}, avg_pv={pv_sum/max(1,kept):.2f})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Stream Lichess Stockfish Depth 20-50+ MultiPV evaluations")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=2000000)
    ap.add_argument("--min-depth", type=int, default=22)
    ap.add_argument("--min-pv", type=int, default=4)
    ap.add_argument("--max-abs-cp", type=int, default=1200)
    ap.add_argument("--max-endgame-share", type=float, default=0.15)
    ap.add_argument("--mate-share", type=float, default=0.04)
    ap.add_argument("--skip-lines", type=int, default=0, help="skip first N raw JSONL lines to stream a disjoint shard")
    ap.add_argument("--pack", action="store_true", help="Immediately pack into .packed.npz cache")
    ap.add_argument("--pack-workers", type=int, default=14)
    args = ap.parse_args()

    stream_import(
        args.out,
        count=args.count,
        min_depth=args.min_depth,
        min_pv=args.min_pv,
        max_abs_cp=args.max_abs_cp,
        max_endgame_share=args.max_endgame_share,
        mate_share=args.mate_share,
        skip_lines=args.skip_lines,
    )
    if args.pack:
        t0 = time.time()
        print(f"Packing {args.out} into .packed.npz across {args.pack_workers} workers...", flush=True)
        ds = load_or_pack_lessons(args.out, workers=args.pack_workers)
        print(f"Packed {len(ds['feats']):,} valid positions in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
