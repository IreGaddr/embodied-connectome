#pragma once
// Fast native C++20 encoder: rv::humanity::chess::Board -> canonical [65, 24] float32 (mover's POV).
// Matches ec/chess_connectome.py::encode_board element-for-element.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "ragnavoxel/humanity/Chess.hpp"

namespace vkchess {

using namespace rv::humanity::chess;

inline constexpr int kBoardCols = 65;
inline constexpr int kSqFeats = 24;

inline int orientSq(int sq, Side turn) {
  return turn == Side::White ? sq : (sq ^ 56);
}

inline int moveToAction(Move m, Side turn, int& promoIdx) {
  int f = orientSq(m.from, turn);
  int t = orientSq(m.to, turn);
  promoIdx = 0;
  if (m.promote == Man::Queen) promoIdx = 0;
  else if (m.promote == Man::Rook) promoIdx = 1;
  else if (m.promote == Man::Bishop) promoIdx = 2;
  else if (m.promote == Man::Knight) promoIdx = 3;
  return f * 64 + t;
}

inline float pieceWorth(Man m) {
  switch (m) {
    case Man::Pawn: return 1.0f;
    case Man::Knight: return 3.0f;
    case Man::Bishop: return 3.0f;
    case Man::Rook: return 5.0f;
    case Man::Queen: return 9.0f;
    default: return 0.0f;
  }
}

// Compute pseudo-legal attack squares of the piece on `sq` (exact match to python-chess Board.attacks_mask).
inline uint64_t pieceAttacksMask(const Position& p, int sq, Piece pc) {
  const Man man = manOf(pc);
  const Side side = sideOf(pc);
  const int r = sq >> 3;
  const int f = sq & 7;
  uint64_t mask = 0ULL;

  auto addRay = [&](int dr, int df) {
    int nr = r + dr, nf = f + df;
    while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
      int nsq = (nr << 3) | nf;
      mask |= (1ULL << nsq);
      if (p.squares[nsq] != kEmpty) break;
      nr += dr;
      nf += df;
    }
  };

  if (man == Man::Pawn) {
    int nr = r + (side == Side::White ? 1 : -1);
    if (nr >= 0 && nr < 8) {
      if (f > 0) mask |= (1ULL << ((nr << 3) | (f - 1)));
      if (f < 7) mask |= (1ULL << ((nr << 3) | (f + 1)));
    }
  } else if (man == Man::Knight) {
    static constexpr int kDr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    static constexpr int kDf[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    for (int i = 0; i < 8; ++i) {
      int nr = r + kDr[i], nf = f + kDf[i];
      if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) mask |= (1ULL << ((nr << 3) | nf));
    }
  } else if (man == Man::King) {
    for (int dr = -1; dr <= 1; ++dr) {
      for (int df = -1; df <= 1; ++df) {
        if (dr == 0 && df == 0) continue;
        int nr = r + dr, nf = f + df;
        if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) mask |= (1ULL << ((nr << 3) | nf));
      }
    }
  } else if (man == Man::Bishop) {
    addRay(1, 1); addRay(1, -1); addRay(-1, 1); addRay(-1, -1);
  } else if (man == Man::Rook) {
    addRay(1, 0); addRay(-1, 0); addRay(0, 1); addRay(0, -1);
  } else if (man == Man::Queen) {
    addRay(1, 1); addRay(1, -1); addRay(-1, 1); addRay(-1, -1);
    addRay(1, 0); addRay(-1, 0); addRay(0, 1); addRay(0, -1);
  }
  return mask;
}

// Check if piece at `sq` of `color` is pinned to `color`'s king (matches python-chess Board.is_pinned).
inline bool isPiecePinned(const Position& p, Side color, int sq) {
  int ksq = p.king[static_cast<size_t>(color)];
  if (ksq >= 64 || ksq == sq) return false;
  int kr = ksq >> 3, kf = ksq & 7;
  int sr = sq >> 3, sf = sq & 7;
  int dr = sr - kr, df = sf - kf;
  bool diag = (std::abs(dr) == std::abs(df));
  bool ortho = (dr == 0 || df == 0);
  if (!diag && !ortho) return false;

  int stepR = (dr > 0) ? 1 : (dr < 0 ? -1 : 0);
  int stepF = (df > 0) ? 1 : (df < 0 ? -1 : 0);

  // Must have no pieces strictly between king and sq.
  int nr = kr + stepR, nf = kf + stepF;
  while (nr != sr || nf != sf) {
    if (p.squares[(nr << 3) | nf] != kEmpty) return false;
    nr += stepR;
    nf += stepF;
  }

  // Continue beyond sq until first piece: must be enemy slider along this ray.
  nr = sr + stepR;
  nf = sf + stepF;
  Side enemy = other(color);
  while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
    Piece pc = p.squares[(nr << 3) | nf];
    if (pc != kEmpty) {
      if (sideOf(pc) != enemy) return false;
      Man m = manOf(pc);
      if (m == Man::Queen) return true;
      if (diag && m == Man::Bishop) return true;
      if (ortho && m == Man::Rook) return true;
      return false;
    }
    nr += stepR;
    nf += stepF;
  }
  return false;
}

inline void encodeBoard(const Board& board, float out[kBoardCols * kSqFeats]) {
  std::memset(out, 0, sizeof(float) * kBoardCols * kSqFeats);
  const Position& pos = board.position();
  const Side us = pos.toMove;
  const Side them = other(us);
  const int flip = (us == Side::White) ? 0 : 56;

  const int myKing = pos.king[static_cast<size_t>(us)];
  const int oppKing = pos.king[static_cast<size_t>(them)];
  const int myKingO = (myKing < 64) ? (myKing ^ flip) : -1;
  const int oppKingO = (oppKing < 64) ? (oppKing ^ flip) : -1;
  const int mkR = myKingO >= 0 ? (myKingO >> 3) : 0, mkF = myKingO >= 0 ? (myKingO & 7) : 0;
  const int okR = oppKingO >= 0 ? (oppKingO >> 3) : 0, okF = oppKingO >= 0 ? (oppKingO & 7) : 0;

  for (int osq = 0; osq < 64; ++osq) {
    float* row = out + osq * kSqFeats;
    int r = osq >> 3, f = osq & 7;
    row[16] = (static_cast<float>(f) - 3.5f) / 3.5f;
    row[17] = (static_cast<float>(r) - 3.5f) / 3.5f;
    row[21] = ((r + f) & 1) ? 1.0f : 0.0f;
    if (oppKingO >= 0) row[19] = 1.0f - static_cast<float>(std::max(std::abs(f - okF), std::abs(r - okR))) / 7.0f;
    if (myKingO >= 0) row[20] = 1.0f - static_cast<float>(std::max(std::abs(f - mkF), std::abs(r - mkR))) / 7.0f;
  }

  float myMat = 0.0f, oppMat = 0.0f, nonPawn = 0.0f;
  float attUs[64]{};
  float attThem[64]{};
  bool ownOcc[64]{};

  for (int sq = 0; sq < 64; ++sq) {
    Piece pc = pos.squares[sq];
    if (pc == kEmpty) continue;
    int osq = sq ^ flip;
    bool isMine = (sideOf(pc) == us);
    Man man = manOf(pc);
    int pt = static_cast<int>(man);  // 1..6
    out[osq * kSqFeats + (isMine ? (pt - 1) : (5 + pt))] = 1.0f;
    if (isMine) ownOcc[osq] = true;

    float w = pieceWorth(man);
    if (isMine) myMat += w;
    else oppMat += w;
    if (man != Man::Pawn && man != Man::King) nonPawn += w;
    if (man == Man::Pawn) {
      int rank = osq >> 3;
      out[osq * kSqFeats + 18] = isMine ? (static_cast<float>(rank) / 6.0f) : (static_cast<float>(7 - rank) / 6.0f);
    }

    uint64_t atk = pieceAttacksMask(pos, sq, pc);
    float* target = isMine ? attUs : attThem;
    while (atk) {
      unsigned long tsq = 0;
      _BitScanForward64(&tsq, atk);
      target[static_cast<int>(tsq) ^ flip] += 0.25f;
      atk &= atk - 1;
    }

    if (man != Man::King && isPiecePinned(pos, sideOf(pc), sq)) {
      out[osq * kSqFeats + (isMine ? 22 : 23)] = 1.0f;
    }
  }

  for (int osq = 0; osq < 64; ++osq) {
    float au = std::min(1.0f, attUs[osq]);
    float at = std::min(1.0f, attThem[osq]);
    float* row = out + osq * kSqFeats;
    row[12] = au;
    row[13] = at;
    row[14] = (at > au && ownOcc[osq]) ? 1.0f : 0.0f;
  }

  if (pos.passing < 64) {
    out[(pos.passing ^ flip) * kSqFeats + 15] = 1.0f;
  }

  // Column 64: global context
  float* g = out + 64 * kSqFeats;
  g[0] = std::clamp((myMat - oppMat) / 10.0f, -1.0f, 1.0f);
  g[1] = std::min(1.0f, nonPawn / 62.0f);
  g[2] = board.inCheck() ? 1.0f : 0.0f;
  const uint8_t c = pos.castling;
  if (us == Side::White) {
    g[3] = (c & static_cast<uint8_t>(Castle::WhiteShort)) ? 1.0f : 0.0f;
    g[4] = (c & static_cast<uint8_t>(Castle::WhiteLong)) ? 1.0f : 0.0f;
    g[5] = (c & static_cast<uint8_t>(Castle::BlackShort)) ? 1.0f : 0.0f;
    g[6] = (c & static_cast<uint8_t>(Castle::BlackLong)) ? 1.0f : 0.0f;
  } else {
    g[3] = (c & static_cast<uint8_t>(Castle::BlackShort)) ? 1.0f : 0.0f;
    g[4] = (c & static_cast<uint8_t>(Castle::BlackLong)) ? 1.0f : 0.0f;
    g[5] = (c & static_cast<uint8_t>(Castle::WhiteShort)) ? 1.0f : 0.0f;
    g[6] = (c & static_cast<uint8_t>(Castle::WhiteLong)) ? 1.0f : 0.0f;
  }
  g[7] = std::min(1.0f, static_cast<float>(pos.quiet) / 50.0f);
  g[8] = (us == Side::White) ? 1.0f : -1.0f;
  g[9] = std::min(1.0f, static_cast<float>(board.moveNumber()) / 80.0f);
  g[10] = 1.0f;
}

}  // namespace vkchess
