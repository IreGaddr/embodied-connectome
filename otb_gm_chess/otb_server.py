"""Ragnavoxel Over-The-Board Grandmaster Chess Studio — Local Server & Humanity Model Backend.

Bridges our native C++20 Vulkan 1.4 Embodied Connectome UCI engine (rv_chess_vk.exe) with a
faithful implementation of Ragnavoxel's Humanity Model (Heartbeat, Pupil dilation, gaze fixation,
ChessMind::senseOf / thoughtOf / accountOf prose, and MBON daring personas).
"""
import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
VK_DIR = ROOT / "vk_chess"
RUNS_DIR = ROOT / "runs"
UI_FILE = Path(__file__).resolve().parent / "index.html"

PIECE_WORTH = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100,
}
PIECE_NAME = {
    chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
    chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king",
}

PERSONAS = {
    "sigrid_gm": {
        "id": "sigrid_gm",
        "name": "Grandmaster Sigrid",
        "title": "GM · 2450–2550+ Elo",
        "origin": "Greywick · 8-Hop 195k-KC Connectome",
        "iq": 152,
        "nodes": 1280,
        "daring": 52,
        "base_bpm": 62.0,
        "language": 0.95,
        "greeting": "Shall we begin? Take your time—I like a sharp game over the board.",
        "avatar_hair": "#d7b57c",
        "avatar_cloak": "#2a4158",
        "avatar_eyes": "#5a8db8",
    },
    "astrid_tal": {
        "id": "astrid_tal",
        "name": "GM Astrid (Sacrificer)",
        "title": "GM · High MBON Daring",
        "origin": "Highland Hall · Creative Tactical Mode",
        "iq": 148,
        "nodes": 1024,
        "daring": 88,
        "base_bpm": 68.0,
        "language": 0.92,
        "greeting": "Play boldly. If you leave a square unguarded, I will find a way through.",
        "avatar_hair": "#9b3d2b",
        "avatar_cloak": "#4a2328",
        "avatar_eyes": "#4a8a68",
    },
    "freja_im": {
        "id": "freja_im",
        "name": "IM Freja (Rapid)",
        "title": "IM · ~2250 Elo",
        "origin": "Frostford · Fast Intuitive Pace",
        "iq": 136,
        "nodes": 512,
        "daring": 62,
        "base_bpm": 70.0,
        "language": 0.85,
        "greeting": "Good to see you across the board. Let's keep the pace brisk!",
        "avatar_hair": "#3c2f27",
        "avatar_cloak": "#2f4736",
        "avatar_eyes": "#7a6345",
    },
    "weaver_club": {
        "id": "weaver_club",
        "name": "Sigrid the Weaver",
        "title": "Club · ~1850 Elo",
        "origin": "Greywick Counter · Relaxed OTB",
        "iq": 124,
        "nodes": 96,
        "daring": 45,
        "base_bpm": 72.0,
        "language": 0.72,
        "greeting": "Pull up a stool by the counter. I've set the boxwood pieces out.",
        "avatar_hair": "#c9a368",
        "avatar_cloak": "#4e4334",
        "avatar_eyes": "#5e7d91",
    },
}


def find_best_engine_and_model(explicit_exe: str = "", explicit_model: str = "") -> tuple[Path, Path]:
    exe_cands = [
        Path(explicit_exe) if explicit_exe else None,
        VK_DIR / "rv_chess_vk.exe",
        VK_DIR / "rv_chess_vk_next.exe",
    ]
    exe = next((p for p in exe_cands if p and p.exists()), None)
    if exe is None:
        raise FileNotFoundError("rv_chess_vk.exe not found in vk_chess/")

    model_cands = [
        Path(explicit_model) if explicit_model else None,
        RUNS_DIR / "chess_gm_8h_16x_r7" / "chess_mind.vkchess",
        RUNS_DIR / "chess_gm_8h_16x_r6" / "chess_mind.vkchess",
        RUNS_DIR / "chess_gm_16x_r5" / "chess_mind.vkchess",
        RUNS_DIR / "chess_gm_16x_r4" / "chess_mind.vkchess",
    ]
    model = next((p for p in model_cands if p and p.exists()), None)
    if model is None:
        raise FileNotFoundError("No trained .vkchess checkpoint found in runs/")
    return exe, model


def move_in_words(board: chess.Board, move: chess.Move) -> str:
    """Faithful port of Ragnavoxel Chess.cpp::moveInWords."""
    if board.is_castling(move):
        return "castles kingside" if chess.square_file(move.to_square) > chess.square_file(move.from_square) else "castles queenside"
    pc = board.piece_at(move.from_square)
    if pc is None:
        return move.uci()
    pname = PIECE_NAME[pc.piece_type]
    to_sq = chess.square_name(move.to_square)
    cap = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        s = f"{pname} takes on {to_sq} in passing"
    elif cap is not None:
        s = f"{pname} takes {PIECE_NAME[cap.piece_type]} on {to_sq}"
    else:
        s = f"{pname} to {to_sq}"
    if move.promotion:
        s += f", promoting to {PIECE_NAME[move.promotion]}"
    b2 = board.copy(stack=False)
    b2.push(move)
    if b2.is_checkmate():
        s += ", mate"
    elif b2.is_check():
        s += ", check"
    return s


def is_sacrifice(board: chess.Board, move: chess.Move) -> tuple[bool, str]:
    """Port of Ragnavoxel ChessMind.cpp::givenUp + MoveSense::breaks."""
    pc = board.piece_at(move.from_square)
    if pc is None or pc.piece_type == chess.KING:
        return False, ""
    cap = board.piece_at(move.to_square)
    cap_val = PIECE_WORTH[cap.piece_type] if cap else (1 if board.is_en_passant(move) else 0)
    mv_val = PIECE_WORTH[pc.piece_type]
    if mv_val <= cap_val:
        return False, ""
    b2 = board.copy(stack=False)
    b2.push(move)
    if b2.is_attacked_by(b2.turn, move.to_square):
        return True, f"the {PIECE_NAME[pc.piece_type]}"
    return False, ""


def standing_phrase(val: float) -> str:
    if val >= 0.72:
        return "I am winning"
    if val >= 0.28:
        return "I am better"
    if val > -0.28:
        return "it is about even"
    if val > -0.72:
        return "I am worse"
    return "I am in trouble"


def build_thought_and_account(
    board: chess.Board,
    chosen: chess.Move,
    cp: int,
    wdl: list[int],
    pv_uci: list[str],
    candidates: list[dict],
    language: float,
    nodes: int,
    slots: int,
    nps: int,
) -> tuple[str, str, bool]:
    """Faithful port of Ragnavoxel ChessMind.cpp::thoughtOf & accountOf."""
    val = math.tanh(cp / 350.0)
    sac, sac_what = is_sacrifice(board, chosen)
    creative = sac and val >= -0.08
    forced = len(list(board.legal_moves)) == 1

    # Check if PV ends in mate
    mates = False
    b_check = board.copy(stack=False)
    for u in pv_uci:
        try:
            m = chess.Move.from_uci(u)
            if m in b_check.legal_moves:
                b_check.push(m)
            else:
                break
        except ValueError:
            break
    if b_check.is_checkmate() and b_check.turn != board.turn:
        mates = True

    s = move_in_words(board, chosen)
    s = s[0].upper() + s[1:] + "."
    few = language < 0.5
    many = language >= 0.8

    if forced:
        s += " I must." if few else " It is the only move."
    elif creative:
        s += f" I give up {sac_what}: "
        if mates:
            s += "I see mate."
        elif val >= 0.72:
            s += "it wins."
        else:
            s += "I come out better."
    elif mates:
        s += " Mate." if few else " I see mate."
    elif few:
        s += " Good." if val >= 0.28 else (" Even." if val > -0.28 else " Difficult.")
    else:
        st = standing_phrase(val)
        s += " " + st[0].upper() + st[1:] + "."

    if many and len(pv_uci) >= 2 and not mates:
        b2 = board.copy(stack=False)
        try:
            m0 = chess.Move.from_uci(pv_uci[0])
            if m0 in b2.legal_moves:
                b2.push(m0)
                m1 = chess.Move.from_uci(pv_uci[1])
                if m1 in b2.legal_moves:
                    s += f" I expect {move_in_words(b2, m1)}"
                    b2.push(m1)
                    if len(pv_uci) >= 3:
                        m2 = chess.Move.from_uci(pv_uci[2])
                        if m2 in b2.legal_moves:
                            s += f", and then {move_in_words(b2, m2)}"
                    s += "."
        except ValueError:
            pass

    # Build full Ragnavoxel-style accountOf breakdown
    san_line = []
    b_pv = board.copy(stack=False)
    for u in pv_uci:
        try:
            m = chess.Move.from_uci(u)
            if m not in b_pv.legal_moves:
                break
            prefix = f"{b_pv.fullmove_number}." if b_pv.turn == chess.WHITE else (f"{b_pv.fullmove_number}..." if not san_line else "")
            san_line.append(prefix + b_pv.san(m))
            b_pv.push(m)
        except ValueError:
            break

    acc_lines = [
        s,
        f"  foreseen: {' '.join(san_line)}",
        f"  {nodes} Vulkan 1.4 MCTS nodes ({nps} evals/s) · {slots} heartbeat slots · WDL {wdl[0]/10:.0f}% / {wdl[1]/10:.0f}% / {wdl[2]/10:.0f}%",
    ]
    if creative:
        acc_lines.append("  MBON daring intuition: breaks piece safety on purpose")
    for c in candidates:
        c_san = []
        bc = board.copy(stack=False)
        for u in c.get("pv", [])[:5]:
            try:
                m = chess.Move.from_uci(u)
                if m not in bc.legal_moves:
                    break
                c_san.append(bc.san(m))
                bc.push(m)
            except ValueError:
                break
        acc_lines.append(f"    {c['cp']/100.0:+5.2f}  ({c['nodes']:4d} visits)  {' '.join(c_san)}")

    return s, "\n".join(acc_lines), creative


class VulkanConnectomeBridge:
    """Thread-safe persistent UCI wrapper around native rv_chess_vk.exe on RTX 5070."""

    def __init__(self, exe_path: Path, model_path: Path):
        self.exe_path = exe_path
        self.model_path = model_path
        self.lock = threading.Lock()
        self.proc = None
        self.engine_name = "Ragnavoxel-Connectome-GM-Vulkan14"
        self._start()

    def _start(self):
        spv_dir = VK_DIR / "spv"
        cmd = [str(self.exe_path), "--uci", str(self.model_path), "--spv", str(spv_dir), "--batch", "32"]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(ROOT),
        )
        self._send("uci")
        for line in self._read_until("uciok"):
            if line.startswith("id name "):
                self.engine_name = line[8:].strip()
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str):
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, prefix: str) -> list[str]:
        assert self.proc and self.proc.stdout
        lines = []
        for raw in self.proc.stdout:
            line = raw.strip()
            lines.append(line)
            if line == prefix or line.startswith(prefix + " "):
                break
        return lines

    def new_game(self):
        with self.lock:
            self._send("ucinewgame")
            self._send("isready")
            self._read_until("readyok")

    def search(self, fen: str, nodes: int, daring: int = 50, multipv: int = 4) -> dict:
        with self.lock:
            self._send(f"setoption name MultiPV value {multipv}")
            self._send(f"setoption name Daring value {daring}")
            self._send(f"position fen {fen}")
            self._send(f"go nodes {nodes}")
            lines = self._read_until("bestmove")

        best_uci = ""
        cands = {}
        nps = 0
        time_ms = 0
        for line in lines:
            if line.startswith("bestmove "):
                parts = line.split()
                if len(parts) >= 2:
                    best_uci = parts[1]
            elif line.startswith("info ") and " pv " in line:
                toks = line.split()
                mpv = 1
                cp = 0
                wdl = [333, 334, 333]
                c_nodes = nodes
                pv = []
                i = 0
                while i < len(toks):
                    t = toks[i]
                    if t == "multipv" and i + 1 < len(toks):
                        mpv = int(toks[i + 1]); i += 2
                    elif t == "cp" and i + 1 < len(toks):
                        cp = int(toks[i + 1]); i += 2
                    elif t == "wdl" and i + 3 < len(toks):
                        wdl = [int(toks[i + 1]), int(toks[i + 2]), int(toks[i + 3])]; i += 4
                    elif t == "nodes" and i + 1 < len(toks):
                        c_nodes = int(toks[i + 1]); i += 2
                    elif t == "nps" and i + 1 < len(toks):
                        nps = int(toks[i + 1]); i += 2
                    elif t == "time" and i + 1 < len(toks):
                        time_ms = int(toks[i + 1]); i += 2
                    elif t == "pv":
                        pv = toks[i + 1:]
                        break
                    else:
                        i += 1
                cands[mpv] = {"multipv": mpv, "cp": cp, "wdl": wdl, "nodes": c_nodes, "pv": pv}

        ordered = [cands[k] for k in sorted(cands.keys())]
        top = ordered[0] if ordered else {"cp": 0, "wdl": [333, 334, 333], "nodes": nodes, "pv": [best_uci]}
        return {
            "best_uci": best_uci,
            "cp": top["cp"],
            "wdl": top["wdl"],
            "pv": top["pv"],
            "candidates": ordered,
            "nps": nps,
            "time_ms": time_ms,
        }

    def close(self):
        if self.proc:
            try:
                self._send("quit")
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()


@dataclass
class GameSession:
    board: chess.Board = field(default_factory=chess.Board)
    player_is_white: bool = True
    persona_id: str = "sigrid_gm"
    nodes_override: int = 0
    move_sans: list[str] = field(default_factory=list)
    move_ucis: list[str] = field(default_factory=list)
    last_move: dict | None = None
    # Ragnavoxel Humanity Model physiological & cognitive state
    bpm: float = 62.0
    pupil_mm: float = 3.6
    mood: str = "calm"
    gaze_sq: str = "e4"
    thought: str = PERSONAS["sigrid_gm"]["greeting"]
    account: str = ""
    last_cp_opp: int = 0
    last_wdl_white: list[int] = field(default_factory=lambda: [350, 340, 310])
    creative_count: int = 0
    last_creative: bool = False
    last_nps: int = 0
    last_slots: int = 0
    last_time_ms: int = 0

    def persona(self) -> dict:
        return PERSONAS.get(self.persona_id, PERSONAS["sigrid_gm"])

    def update_physiology(self, cp_opp: int, delta_cp: int, in_check: bool, creative: bool, time_low: bool, gaze_sq: str):
        p = self.persona()
        base = p["base_bpm"]
        tension = max(0.0, 1.0 - abs(cp_opp) / 260.0) * 6.0
        shock = min(18.0, abs(delta_cp) / 28.0)
        check_bump = 7.5 if in_check else 0.0
        sac_bump = 9.0 if creative else 0.0
        clock_bump = 11.0 if time_low else 0.0
        target_bpm = base + tension + shock + check_bump + sac_bump + clock_bump
        self.bpm = round(0.45 * self.bpm + 0.55 * target_bpm, 1)

        # Pupil dilation (2.8 mm relaxed -> 6.2 mm peak cognitive/tactical load)
        arousal = min(1.0, (self.bpm - base) / 28.0)
        self.pupil_mm = round(3.4 + 2.4 * arousal + (0.45 if creative else 0.0), 2)
        self.gaze_sq = gaze_sq

        if creative:
            self.mood = "daring"
        elif in_check or cp_opp < -220:
            self.mood = "tense"
        elif cp_opp > 240:
            self.mood = "confident"
        elif abs(delta_cp) > 130:
            self.mood = "intrigued"
        elif abs(cp_opp) < 90 and self.board.fullmove_number >= 10:
            self.mood = "focused"
        else:
            self.mood = "calm"

    def captured_pieces(self) -> dict:
        start_counts = {chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1}
        taken_by_white, taken_by_black = [], []
        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
            w_miss = max(0, start_counts[pt] - len(self.board.pieces(pt, chess.WHITE)))
            b_miss = max(0, start_counts[pt] - len(self.board.pieces(pt, chess.BLACK)))
            taken_by_white.extend([chess.piece_symbol(pt).lower()] * b_miss)
            taken_by_black.extend([chess.piece_symbol(pt).upper()] * w_miss)
        return {"white": taken_by_white, "black": taken_by_black}

    def outcome_info(self) -> dict:
        if not self.board.is_game_over(claim_draw=True):
            return {"over": False, "result": "", "reason": ""}
        oc = self.board.outcome(claim_draw=True)
        if oc is None:
            return {"over": True, "result": "1/2-1/2", "reason": "Draw"}
        res = oc.result()
        reason = oc.termination.name.replace("_", " ").title()
        return {"over": True, "result": res, "reason": reason}

    def pgn_text(self) -> str:
        game = chess.pgn.Game()
        p = self.persona()
        game.headers["Event"] = "Ragnavoxel Over-The-Board GM Match"
        game.headers["White"] = "Player" if self.player_is_white else p["name"]
        game.headers["Black"] = p["name"] if self.player_is_white else "Player"
        game.headers["Result"] = self.outcome_info()["result"] or "*"
        node = game
        b = chess.Board()
        for u in self.move_ucis:
            m = chess.Move.from_uci(u)
            node = node.add_variation(m)
            b.push(m)
        return str(game)

    def to_dict(self, bridge: VulkanConnectomeBridge) -> dict:
        legal_map = {}
        for m in self.board.legal_moves:
            f = chess.square_name(m.from_square)
            t = chess.square_name(m.to_square)
            legal_map.setdefault(f, []).append({"to": t, "uci": m.uci(), "promo": bool(m.promotion)})

        p = self.persona()
        eff_nodes = self.nodes_override if self.nodes_override > 0 else p["nodes"]
        return {
            "fen": self.board.fen(),
            "turn": "w" if self.board.turn == chess.WHITE else "b",
            "player_color": "w" if self.player_is_white else "b",
            "in_check": self.board.is_check(),
            "check_sq": chess.square_name(self.board.king(self.board.turn)) if self.board.is_check() else None,
            "legal": legal_map,
            "moves_san": self.move_sans,
            "last_move": self.last_move,
            "captured": self.captured_pieces(),
            "outcome": self.outcome_info(),
            "pgn": self.pgn_text(),
            "engine": {
                "name": bridge.engine_name,
                "model": bridge.model_path.parent.name + "/" + bridge.model_path.name,
                "nodes": eff_nodes,
                "nps": self.last_nps,
                "time_ms": self.last_time_ms,
            },
            "humanity": {
                "persona": p,
                "personas": list(PERSONAS.values()),
                "bpm": self.bpm,
                "pupil_mm": self.pupil_mm,
                "mood": self.mood,
                "gaze_sq": self.gaze_sq,
                "thought": self.thought,
                "account": self.account,
                "wdl_white": self.last_wdl_white,
                "cp_opp": self.last_cp_opp,
                "creative": self.last_creative,
                "sacrifices": self.creative_count,
                "slots": self.last_slots,
            },
        }


def make_handler(session: GameSession, bridge: VulkanConnectomeBridge, state_lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, data: dict, code: int = 200):
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                html = UI_FILE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/api/state":
                with state_lock:
                    self._json(session.to_dict(bridge))
                return
            self.send_error(404)

        def do_POST(self):
            try:
                body = self._read_body()
                if self.path == "/api/new":
                    with state_lock:
                        session.board = chess.Board()
                        session.player_is_white = body.get("player_color", "w") == "w"
                        session.persona_id = body.get("persona", session.persona_id)
                        session.nodes_override = int(body.get("nodes", 0) or 0)
                        session.move_sans.clear()
                        session.move_ucis.clear()
                        session.last_move = None
                        p = session.persona()
                        session.bpm = p["base_bpm"]
                        session.pupil_mm = 3.5
                        session.mood = "calm"
                        session.gaze_sq = "e4" if session.player_is_white else "d5"
                        session.thought = p["greeting"]
                        session.account = ""
                        session.last_cp_opp = 0
                        session.last_wdl_white = [350, 340, 310]
                        session.creative_count = 0
                        session.last_creative = False
                        bridge.new_game()
                        self._json(session.to_dict(bridge))
                    return

                if self.path == "/api/persona":
                    with state_lock:
                        if "persona" in body and body["persona"] in PERSONAS:
                            session.persona_id = body["persona"]
                            session.bpm = session.persona()["base_bpm"]
                        if "nodes" in body:
                            session.nodes_override = int(body["nodes"] or 0)
                        self._json(session.to_dict(bridge))
                    return

                if self.path == "/api/move":
                    uci = body.get("uci", "")
                    with state_lock:
                        m = chess.Move.from_uci(uci)
                        if m not in session.board.legal_moves:
                            self._json({"error": f"Illegal move: {uci}"}, 400)
                            return
                        san = session.board.san(m)
                        sac, _ = is_sacrifice(session.board, m)
                        is_cap = session.board.is_capture(m)
                        session.board.push(m)
                        session.move_sans.append(san)
                        session.move_ucis.append(uci)
                        session.last_move = {"from": chess.square_name(m.from_square), "to": chess.square_name(m.to_square), "san": san, "capture": is_cap}
                        # Immediate human visual gaze & physiological twitch when player moves!
                        session.gaze_sq = chess.square_name(m.to_square)
                        if session.board.is_check():
                            session.bpm = round(min(115.0, session.bpm + 6.5), 1)
                            session.pupil_mm = round(min(6.2, session.pupil_mm + 0.5), 2)
                            session.mood = "tense"
                        elif sac:
                            session.bpm = round(min(110.0, session.bpm + 5.0), 1)
                            session.pupil_mm = round(min(6.0, session.pupil_mm + 0.4), 2)
                            session.mood = "intrigued"
                        if session.board.is_game_over(claim_draw=True):
                            oc = session.outcome_info()
                            session.thought = f"Game over ({oc['reason']}). Good game!"
                        self._json(session.to_dict(bridge))
                    return

                if self.path == "/api/think":
                    time_low = bool(body.get("time_low", False))
                    with state_lock:
                        if session.board.is_game_over(claim_draw=True):
                            self._json(session.to_dict(bridge))
                            return
                        fen = session.board.fen()
                        p = session.persona()
                        nodes = session.nodes_override if session.nodes_override > 0 else p["nodes"]
                        if time_low:
                            nodes = max(64, nodes // 3)
                        daring = p["daring"]

                    res = bridge.search(fen, nodes=nodes, daring=daring, multipv=4)

                    with state_lock:
                        if session.board.fen() != fen:
                            self._json(session.to_dict(bridge))
                            return
                        m = chess.Move.from_uci(res["best_uci"])
                        if m not in session.board.legal_moves:
                            m = next(iter(session.board.legal_moves))

                        cp_opp = res["cp"]
                        delta_cp = cp_opp - session.last_cp_opp
                        wdl = res["wdl"]
                        # Convert mover-POV WDL -> White-POV WDL for the eval bar
                        if session.board.turn == chess.WHITE:
                            session.last_wdl_white = wdl
                        else:
                            session.last_wdl_white = [wdl[2], wdl[1], wdl[0]]

                        slots = max(6, min(48, 8 + nodes // 64))
                        thought, account, creative = build_thought_and_account(
                            session.board, m, cp_opp, wdl, res["pv"], res["candidates"],
                            p["language"], nodes, slots, res["nps"],
                        )
                        is_cap = session.board.is_capture(m)
                        san = session.board.san(m)
                        session.board.push(m)
                        session.move_sans.append(san)
                        session.move_ucis.append(m.uci())
                        session.last_move = {"from": chess.square_name(m.from_square), "to": chess.square_name(m.to_square), "san": san, "capture": is_cap}
                        session.last_cp_opp = cp_opp
                        session.last_creative = creative
                        if creative:
                            session.creative_count += 1
                        session.thought = thought
                        session.account = account
                        session.last_nps = res["nps"]
                        session.last_slots = slots
                        session.last_time_ms = res["time_ms"]
                        session.update_physiology(cp_opp, delta_cp, session.board.is_check(), creative, time_low, chess.square_name(m.to_square))
                        if session.board.is_game_over(claim_draw=True):
                            oc = session.outcome_info()
                            session.thought += f" ({oc['reason']}.)"
                        self._json(session.to_dict(bridge))
                    return

                if self.path == "/api/hint":
                    with state_lock:
                        if session.board.is_game_over(claim_draw=True):
                            self._json({"candidates": []})
                            return
                        fen = session.board.fen()
                        b_snap = session.board.copy(stack=False)
                    res = bridge.search(fen, nodes=384, daring=50, multipv=3)
                    hints = []
                    for c in res["candidates"][:3]:
                        if not c["pv"]:
                            continue
                        try:
                            m = chess.Move.from_uci(c["pv"][0])
                            if m in b_snap.legal_moves:
                                hints.append({
                                    "uci": m.uci(),
                                    "san": b_snap.san(m),
                                    "from": chess.square_name(m.from_square),
                                    "to": chess.square_name(m.to_square),
                                    "cp": c["cp"],
                                    "nodes": c["nodes"],
                                })
                        except ValueError:
                            pass
                    self._json({"hints": hints, "nps": res["nps"]})
                    return

                if self.path == "/api/undo":
                    with state_lock:
                        pops = 2 if len(session.board.move_stack) >= 2 else len(session.board.move_stack)
                        for _ in range(pops):
                            session.board.pop()
                            if session.move_sans:
                                session.move_sans.pop()
                            if session.move_ucis:
                                session.move_ucis.pop()
                        session.last_move = None
                        session.thought = "Let us take that back and look again."
                        self._json(session.to_dict(bridge))
                    return

                self.send_error(404)
            except Exception as exc:
                self._json({"error": str(exc)}, 500)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Ragnavoxel Over-The-Board GM Chess Studio")
    ap.add_argument("--engine", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    exe, model = find_best_engine_and_model(args.engine, args.model)
    print(f"[OTB] Starting Vulkan 1.4 GM Connectome: {exe.name} + {model.parent.name}/{model.name}", flush=True)
    bridge = VulkanConnectomeBridge(exe, model)
    print(f"[OTB] Engine ready: {bridge.engine_name}", flush=True)

    session = GameSession()
    lock = threading.Lock()

    port = args.port
    while True:
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session, bridge, lock))
            break
        except OSError:
            port += 1

    url = f"http://127.0.0.1:{port}"
    print(f"[OTB] Ragnavoxel Over-The-Board GM Chess Studio live at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
