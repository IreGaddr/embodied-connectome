// Native C++20 Vulkan 1.4 Chess Connectome Engine (rv_chess_vk)
// Supports: --verify, --bench, --play, --mine (Depth-16 Stockfish coaching!), and --uci.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "chess_features.hpp"
#include "mini_json.hpp"
#include "vk_engine.hpp"

using namespace rv::humanity::chess;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kMateCp = 10000;

float sigmoid(float x) {
  x = std::clamp(x, -20.0f, 20.0f);
  return 1.0f / (1.0f + std::exp(-x));
}

// --- Native Win32 Pipe UCI Stockfish Driver ---
class UciEngine {
 public:
  explicit UciEngine(const std::string& exePath) {
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE childOutR = nullptr, childOutW = nullptr;
    HANDLE childInR = nullptr, childInW = nullptr;
    if (!CreatePipe(&childOutR, &childOutW, &sa, 0) || !CreatePipe(&childInR, &childInW, &sa, 0))
      throw std::runtime_error("CreatePipe failed");
    SetHandleInformation(childOutR, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(childInW, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = childInR;
    si.hStdOutput = childOutW;
    si.hStdError = childOutW;

    std::string cmd = "\"" + exePath + "\"";
    std::vector<char> cmdBuf(cmd.begin(), cmd.end());
    cmdBuf.push_back('\0');
    if (!CreateProcessA(nullptr, cmdBuf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi_)) {
      CloseHandle(childOutR); CloseHandle(childOutW); CloseHandle(childInR); CloseHandle(childInW);
      throw std::runtime_error("Failed to launch Stockfish: " + exePath);
    }
    CloseHandle(childOutW);
    CloseHandle(childInR);
    hRead_ = childOutR;
    hWrite_ = childInW;

    send("uci");
    waitFor("uciok");
    send("isready");
    waitFor("readyok");
  }

  ~UciEngine() {
    if (hWrite_) {
      try { send("quit"); } catch (...) {}
      CloseHandle(hWrite_);
    }
    if (hRead_) CloseHandle(hRead_);
    if (pi_.hProcess) {
      WaitForSingleObject(pi_.hProcess, 500);
      CloseHandle(pi_.hProcess);
      CloseHandle(pi_.hThread);
    }
  }

  void setOption(const std::string& name, const std::string& val) {
    send("setoption name " + name + " value " + val);
  }
  void ready() {
    send("isready");
    waitFor("readyok");
  }
  void newGame() {
    send("ucinewgame");
    ready();
  }

  std::string bestMove(const std::string& fen, int movetimeMs) {
    send("position fen " + fen);
    send("go movetime " + std::to_string(movetimeMs));
    std::string line;
    while (readLine(line)) {
      if (line.rfind("bestmove ", 0) == 0) {
        std::istringstream iss(line);
        std::string tok, mv;
        iss >> tok >> mv;
        return mv;
      }
    }
    return "";
  }

  struct PvLine {
    std::string uciMove;
    int cp = 0;
  };

  std::vector<PvLine> analyseMultiPv(const std::string& fen, int depth, int multipv) {
    if (multipv != lastMultiPv_) {
      setOption("MultiPV", std::to_string(multipv));
      ready();
      lastMultiPv_ = multipv;
    }
    send("position fen " + fen);
    send("go depth " + std::to_string(depth) + " movetime 1500");
    std::unordered_map<int, PvLine> bestByIdx;
    std::string line;
    while (readLine(line)) {
      if (line.rfind("info ", 0) == 0 && line.find(" pv ") != std::string::npos && line.find(" score ") != std::string::npos) {
        if (line.find("lowerbound") != std::string::npos || line.find("upperbound") != std::string::npos) continue;
        std::istringstream iss(line);
        std::string tok;
        int mpv = 1;
        int cp = 0;
        bool hasScore = false;
        std::string firstMv;
        while (iss >> tok) {
          if (tok == "multipv") {
            iss >> mpv;
          } else if (tok == "score") {
            std::string kind;
            int val = 0;
            iss >> kind >> val;
            if (kind == "cp") {
              cp = std::clamp(val, -10000, 10000);
              hasScore = true;
            } else if (kind == "mate") {
              cp = (val > 0) ? (kMateCp - std::min(std::abs(val) * 20, 2000))
                             : (-kMateCp + std::min(std::abs(val) * 20, 2000));
              hasScore = true;
            }
          } else if (tok == "pv") {
            iss >> firstMv;
            break;
          }
        }
        if (hasScore && !firstMv.empty()) {
          bestByIdx[mpv] = {firstMv, cp};
        }
      } else if (line.rfind("bestmove ", 0) == 0) {
        break;
      }
    }
    std::vector<PvLine> out;
    out.reserve(bestByIdx.size());
    for (auto& kv : bestByIdx) out.push_back(kv.second);
    std::sort(out.begin(), out.end(), [](const PvLine& a, const PvLine& b) { return a.cp > b.cp; });
    return out;
  }

 private:
  void send(const std::string& cmd) {
    std::string s = cmd + "\n";
    DWORD written = 0;
    WriteFile(hWrite_, s.data(), static_cast<DWORD>(s.size()), &written, nullptr);
  }
  bool readLine(std::string& out) {
    out.clear();
    while (true) {
      size_t nl = buf_.find('\n');
      if (nl != std::string::npos) {
        out = buf_.substr(0, nl);
        if (!out.empty() && out.back() == '\r') out.pop_back();
        buf_.erase(0, nl + 1);
        return true;
      }
      char tmp[4096];
      DWORD got = 0;
      if (!ReadFile(hRead_, tmp, sizeof(tmp), &got, nullptr) || got == 0) return false;
      buf_.append(tmp, got);
    }
  }
  void waitFor(const std::string& token) {
    std::string line;
    while (readLine(line)) {
      if (line == token || line.rfind(token, 0) == 0) return;
    }
  }

  PROCESS_INFORMATION pi_{};
  HANDLE hRead_ = nullptr;
  HANDLE hWrite_ = nullptr;
  std::string buf_;
  int lastMultiPv_ = 1;
};

std::string findStockfish(const std::string& explicitPath) {
  if (!explicitPath.empty()) return explicitPath;
  char envBuf[1024]{};
  if (GetEnvironmentVariableA("RV_CHESS_ENGINE", envBuf, sizeof(envBuf)) > 0) return envBuf;
  return "stockfish.exe";
}

// --- Native C++20 Batched GPU PUCT MCTS + System-1 2-Ply Mate Guard ---
struct EvalResult {
  float value = 0.0f;
  std::vector<std::pair<Move, float>> priors;
};

struct MctsNode {
  float prior = 0.0f;
  int visits = 0;
  double valueSum = 0.0;
  double valueSqSum = 0.0;
  int virtualLoss = 0;
  bool expanded = false;
  uint64_t key = 0;
  std::vector<Move> moves;
  std::vector<std::unique_ptr<MctsNode>> children;

  float q() const {
    int n = visits + virtualLoss;
    return n > 0 ? static_cast<float>((valueSum + virtualLoss) / n) : 0.0f;
  }
};

class VkMctsSearcher {
 public:
  VkMctsSearcher(VkChessEngine& engine, float cPuct = 1.65f) : engine_(engine), cPuct_(cPuct) {
    featBuf_.resize(static_cast<size_t>(engine_.batchSize()) * vkchess::kBoardCols * vkchess::kSqFeats);
  }

  uint64_t totalGpuEvals() const { return totalGpuEvals_; }
  double totalEvalSec() const { return totalEvalSec_; }
  void setCPuct(float c) { cPuct_ = std::clamp(c, 0.8f, 3.2f); }
  void clearCache() {
    cache_.clear();
    root_.reset();
  }

  struct Candidate {
    Move move;
    int visits = 0;
    float q = 0.0f;
    float prior = 0.0f;
    std::vector<Move> pv;
  };

  std::vector<Candidate> topCandidates(int maxK = 5, int maxPvLen = 6) const {
    std::vector<Candidate> out;
    if (!root_ || root_->children.empty()) return out;
    std::vector<size_t> order(root_->children.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      int va = root_->children[a]->visits, vb = root_->children[b]->visits;
      if (va != vb) return va > vb;
      return root_->children[a]->prior > root_->children[b]->prior;
    });
    int take = std::min<int>(maxK, static_cast<int>(order.size()));
    for (int i = 0; i < take; ++i) {
      size_t idx = order[i];
      const MctsNode* ch = root_->children[idx].get();
      Candidate c;
      c.move = root_->moves[idx];
      c.visits = ch->visits;
      c.prior = ch->prior;
      c.q = ch->visits > 0 ? static_cast<float>(-ch->valueSum / ch->visits) : 0.0f;
      c.pv.push_back(c.move);
      const MctsNode* cur = ch;
      for (int d = 1; d < maxPvLen && cur && cur->expanded && !cur->children.empty(); ++d) {
        size_t bestC = 0;
        int bestV = -1;
        for (size_t k = 0; k < cur->children.size(); ++k) {
          if (cur->children[k]->visits > bestV) {
            bestV = cur->children[k]->visits;
            bestC = k;
          }
        }
        if (bestV <= 0) break;
        c.pv.push_back(cur->moves[bestC]);
        cur = cur->children[bestC].get();
      }
      out.push_back(std::move(c));
    }
    return out;
  }

  Move search(const Board& rootBoard, int sims, float* outVal = nullptr) {
    std::vector<Move> legal = rootBoard.moves();
    if (legal.empty()) return Move{};
    if (legal.size() == 1) return legal[0];

    // System-1 fast 2-ply tactical guard: instant checkmate-in-1 + avoid allowing mate-in-1
    Board tmp = rootBoard;
    std::vector<Move> safeMoves;
    for (Move m : legal) {
      tmp.play(m);
      Outcome oc = tmp.outcome();
      if (oc == Outcome::WhiteWins || oc == Outcome::BlackWins) {
        if (outVal) *outVal = 1.0f;
        return m;
      }
      bool oppMate = false;
      std::vector<Move> oppLegal = tmp.moves();
      for (Move om : oppLegal) {
        tmp.play(om);
        Outcome o2 = tmp.outcome();
        tmp.back();
        if (o2 == Outcome::WhiteWins || o2 == Outcome::BlackWins) {
          oppMate = true;
          break;
        }
      }
      tmp.back();
      if (!oppMate) safeMoves.push_back(m);
    }
    if (safeMoves.size() == 1) return safeMoves[0];

    // MCTS Tree Reuse: check if rootBoard matches our previous root's child or grandchild!
    const uint64_t wantKey = rootBoard.key();
    std::unique_ptr<MctsNode> reused;
    if (root_) {
      if (root_->key == wantKey) {
        reused = std::move(root_);
      } else {
        for (auto& c1 : root_->children) {
          if (!c1) continue;
          if (c1->key == wantKey) { reused = std::move(c1); break; }
          for (auto& c2 : c1->children) {
            if (c2 && c2->key == wantKey) { reused = std::move(c2); break; }
          }
          if (reused) break;
        }
      }
    }
    root_ = reused ? std::move(reused) : std::make_unique<MctsNode>();
    root_->key = wantKey;
    root_->virtualLoss = 0;

    if (!root_->expanded) {
      std::vector<Board> one{rootBoard};
      auto res = evalBatch(one);
      expand(*root_, res[0]);
    }
    if (root_->children.empty()) return legal[0];

    const int B = static_cast<int>(engine_.batchSize());
    // Run `sims` fresh simulations (capped so deep tree reuse doesn't stall time budget)
    int targetNewSims = std::max(sims / 2, sims - std::min(root_->visits, sims / 2));
    int done = 0;
    std::vector<std::vector<MctsNode*>> pendingPaths;
    std::vector<Board> pendingBoards;
    pendingPaths.reserve(B);
    pendingBoards.reserve(B);

    while (done < targetNewSims) {
      int batchTarget = std::min(B, targetNewSims - done);
      pendingPaths.clear();
      pendingBoards.clear();

      for (int i = 0; i < batchTarget; ++i) {
        Board b = rootBoard;
        MctsNode* node = root_.get();
        std::vector<MctsNode*> path{node};

        while (node->expanded && !node->children.empty()) {
          int totalN = node->visits + node->virtualLoss;
          float sqrtN = std::sqrt(static_cast<float>(totalN) + 1.0f);
          float cpuct = cPuct_ + std::log((static_cast<float>(totalN) + 19652.0f + 1.0f) / 19652.0f);
          float parentQ = (node->visits > 0) ? static_cast<float>(node->valueSum / node->visits) : 0.0f;

          // Lc0-style visited policy mass scaled FPU reduction
          float visitedPol = 0.0f;
          for (size_t c = 0; c < node->children.size(); ++c) {
            if (node->children[c]->visits + node->children[c]->virtualLoss > 0) visitedPol += node->children[c]->prior;
          }
          float fpuVal = std::max(-1.0f, parentQ - 0.30f * std::sqrt(std::max(0.0f, visitedPol)));

          size_t bestIdx = 0;
          float bestScore = -1e30f;
          for (size_t c = 0; c < node->children.size(); ++c) {
            MctsNode* ch = node->children[c].get();
            int cn = ch->visits + ch->virtualLoss;
            float qVal = (cn > 0) ? -ch->q() : fpuVal;
            float u = cpuct * ch->prior * sqrtN / (1.0f + static_cast<float>(cn));
            float score = qVal + u;
            if (score > bestScore) {
              bestScore = score;
              bestIdx = c;
            }
          }
          Move chosen = node->moves[bestIdx];
          b.play(chosen);
          node = node->children[bestIdx].get();
          node->key = b.key();
          node->virtualLoss += 1;
          path.push_back(node);
          if (b.outcome() != Outcome::Playing) break;
        }

        Outcome oc = b.outcome();
        if (oc != Outcome::Playing) {
          float termVal = 0.0f;
          if (oc == Outcome::WhiteWins || oc == Outcome::BlackWins) {
            termVal = -1.0f;  // side to move is checkmated
          }
          backprop(path, termVal);
          ++done;
        } else {
          pendingPaths.push_back(std::move(path));
          pendingBoards.push_back(std::move(b));
        }
      }

      if (!pendingBoards.empty()) {
        auto evals = evalBatch(pendingBoards);
        for (size_t i = 0; i < pendingBoards.size(); ++i) {
          MctsNode* leaf = pendingPaths[i].back();
          if (!leaf->expanded) expand(*leaf, evals[i]);
          backprop(pendingPaths[i], evals[i].value);
          ++done;
        }
      }
    }

    // Lc0-style LCB (Lower Confidence Bound) move selection among safe visited moves
    int maxVisits = 0;
    for (size_t c = 0; c < root_->moves.size(); ++c) {
      if (!safeMoves.empty() && std::find(safeMoves.begin(), safeMoves.end(), root_->moves[c]) == safeMoves.end()) continue;
      maxVisits = std::max(maxVisits, root_->children[c]->visits);
    }
    const int minLcbVisits = std::max(8, maxVisits / 5);

    size_t bestIdx = 0;
    float bestLcb = -1e30f;
    int bestVisits = -1;
    float bestQ = -1e30f;
    for (size_t c = 0; c < root_->moves.size(); ++c) {
      if (!safeMoves.empty() && std::find(safeMoves.begin(), safeMoves.end(), root_->moves[c]) == safeMoves.end()) continue;
      MctsNode* ch = root_->children[c].get();
      if (ch->visits <= 0) continue;
      double mean = -ch->valueSum / ch->visits;
      double meanSq = ch->valueSqSum / ch->visits;
      double var = std::max(1e-4, meanSq - mean * mean);
      float lcb = static_cast<float>(mean - 1.4 * std::sqrt(var / ch->visits));
      bool eligible = (ch->visits >= minLcbVisits);
      if (eligible) {
        if (lcb > bestLcb || (lcb == bestLcb && ch->visits > bestVisits)) {
          bestLcb = lcb;
          bestVisits = ch->visits;
          bestQ = static_cast<float>(mean);
          bestIdx = c;
        }
      } else if (bestLcb < -1e20f && (ch->visits > bestVisits || (ch->visits == bestVisits && mean > bestQ))) {
        bestVisits = ch->visits;
        bestQ = static_cast<float>(mean);
        bestIdx = c;
      }
    }
    if (outVal) *outVal = bestQ;
    return root_->moves[bestIdx];
  }

 private:
  static void expand(MctsNode& node, const EvalResult& ev) {
    node.expanded = true;
    node.moves.reserve(ev.priors.size());
    node.children.reserve(ev.priors.size());
    for (const auto& [mv, pr] : ev.priors) {
      node.moves.push_back(mv);
      auto ch = std::make_unique<MctsNode>();
      ch->prior = pr;
      node.children.push_back(std::move(ch));
    }
  }

  static void backprop(const std::vector<MctsNode*>& path, float leafVal) {
    float v = leafVal;
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
      MctsNode* n = path[i];
      if (i > 0) n->virtualLoss = std::max(0, n->virtualLoss - 1);
      n->visits += 1;
      n->valueSum += v;
      n->valueSqSum += static_cast<double>(v) * static_cast<double>(v);
      v = -v;
    }
  }

  std::vector<EvalResult> evalBatch(const std::vector<Board>& boards) {
    std::vector<EvalResult> results(boards.size());
    std::vector<size_t> uniqueIdx;
    std::vector<std::vector<size_t>> dupTargets;
    std::unordered_map<uint64_t, size_t> inBatch;
    uniqueIdx.reserve(boards.size());

    for (size_t i = 0; i < boards.size(); ++i) {
      uint64_t k = boards[i].key();
      auto it = cache_.find(k);
      if (it != cache_.end()) {
        results[i] = it->second;
      } else {
        auto bit = inBatch.find(k);
        if (bit != inBatch.end()) {
          dupTargets[bit->second].push_back(i);
        } else {
          size_t slot = uniqueIdx.size();
          inBatch[k] = slot;
          uniqueIdx.push_back(i);
          dupTargets.push_back({i});
        }
      }
    }
    if (uniqueIdx.empty()) return results;

    auto t0 = Clock::now();
    const uint32_t n = static_cast<uint32_t>(uniqueIdx.size());
    for (uint32_t k = 0; k < n; ++k) {
      vkchess::encodeBoard(boards[uniqueIdx[k]], featBuf_.data() + static_cast<size_t>(k) * vkchess::kBoardCols * vkchess::kSqFeats);
    }
    auto out = engine_.evalBatch(featBuf_.data(), n);
    auto t1 = Clock::now();
    totalGpuEvals_ += n;
    totalEvalSec_ += std::chrono::duration<double>(t1 - t0).count();

    for (uint32_t k = 0; k < n; ++k) {
      const Board& b = boards[uniqueIdx[k]];
      const Side turn = b.toMove();
      const float* pol = out.policy + static_cast<size_t>(k) * 4096u;
      const float* qv = out.q + static_cast<size_t>(k) * 4096u;
      const float* wdl = out.wdl + static_cast<size_t>(k) * 3u;
      const float* promo = out.promo + static_cast<size_t>(k) * 256u;

      // Softmax WDL -> scalar value in [-1, 1]
      float wMax = std::max({wdl[0], wdl[1], wdl[2]});
      float ew = std::exp(wdl[0] - wMax), ed = std::exp(wdl[1] - wMax), el = std::exp(wdl[2] - wMax);
      float wdlVal = (ew - el) / (ew + ed + el);

      std::vector<Move> legal = b.moves();
      EvalResult er;
      if (legal.empty()) {
        er.value = wdlVal;
      } else {
        std::vector<float> scores(legal.size());
        float maxScore = -1e30f;
        float maxQ = -1e30f;
        for (size_t i = 0; i < legal.size(); ++i) {
          int pIdx = 0;
          int aIdx = vkchess::moveToAction(legal[i], turn, pIdx);
          float pl = pol[aIdx];
          if (legal[i].promote != Man::None) {
            int fSq = vkchess::orientSq(legal[i].from, turn);
            pl += promo[fSq * 4 + pIdx];
          }
          float qProb = sigmoid(qv[aIdx]);
          float qVal = 2.0f * qProb - 1.0f;
          if (qVal > maxQ) maxQ = qVal;
          float s = pl + 2.2f * qVal;
          scores[i] = s;
          if (s > maxScore) maxScore = s;
        }
        float sumExp = 0.0f;
        for (float& s : scores) {
          s = std::exp(s - maxScore);
          sumExp += s;
        }
        er.priors.reserve(legal.size());
        for (size_t i = 0; i < legal.size(); ++i) {
          er.priors.emplace_back(legal[i], scores[i] / sumExp);
        }
        er.value = 0.65f * wdlVal + 0.35f * maxQ;
      }

      if (cache_.size() > 131072) cache_.clear();
      cache_[b.key()] = er;
      for (size_t targetIdx : dupTargets[k]) results[targetIdx] = er;
    }
    return results;
  }

  VkChessEngine& engine_;
  float cPuct_ = 1.65f;
  std::vector<float> featBuf_;
  std::unordered_map<uint64_t, EvalResult> cache_;
  std::unique_ptr<MctsNode> root_;
  uint64_t totalGpuEvals_ = 0;
  double totalEvalSec_ = 0.0;
};

// --- Mode 1: Bit-accuracy Verification against PyTorch verify_ref.bin ---
int runVerify(const std::string& modelPath, const std::string& spvDir, const std::string& refPath, bool allowCoop) {
  std::ifstream f(refPath, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open reference file: " + refPath);
  char magic[4];
  f.read(magic, 4);
  if (std::memcmp(magic, "VREF", 4) != 0) throw std::runtime_error("Bad VREF magic");
  uint32_t nPos = 0, metaLen = 0;
  f.read(reinterpret_cast<char*>(&nPos), 4);
  f.read(reinterpret_cast<char*>(&metaLen), 4);
  std::string metaStr(metaLen, '\0');
  f.read(metaStr.data(), metaLen);
  JVal jm = JParser::parse(metaStr.data(), metaStr.size());

  std::vector<float> refFeats(nPos * 65u * 24u);
  std::vector<float> refPol(nPos * 4096u);
  std::vector<float> refQ(nPos * 4096u);
  std::vector<float> refWdl(nPos * 3u);
  std::vector<float> refPromo(nPos * 256u);
  f.read(reinterpret_cast<char*>(refFeats.data()), refFeats.size() * 4);
  f.read(reinterpret_cast<char*>(refPol.data()), refPol.size() * 4);
  f.read(reinterpret_cast<char*>(refQ.data()), refQ.size() * 4);
  f.read(reinterpret_cast<char*>(refWdl.data()), refWdl.size() * 4);
  f.read(reinterpret_cast<char*>(refPromo.data()), refPromo.size() * 4);

  // 1. Verify C++ encodeBoard matches Python encode_board element-for-element!
  std::vector<float> cppFeats(nPos * 65u * 24u);
  float maxFeatDiff = 0.0f;
  int maxFeatIdx = -1;
  for (uint32_t i = 0; i < nPos; ++i) {
    Board b;
    std::string err;
    if (!b.set(jm.at("fens").arr[i].str, &err)) throw std::runtime_error("Bad FEN: " + err);
    vkchess::encodeBoard(b, cppFeats.data() + i * 65u * 24u);
    for (size_t k = 0; k < 65u * 24u; ++k) {
      float d = std::abs(cppFeats[i * 65u * 24u + k] - refFeats[i * 65u * 24u + k]);
      if (d > maxFeatDiff) {
        maxFeatDiff = d;
        maxFeatIdx = static_cast<int>(k);
      }
    }
  }
  std::cout << "[VERIFY] C++ encodeBoard vs Python max_abs_diff = " << maxFeatDiff;
  if (maxFeatIdx >= 0) std::cout << " (col=" << (maxFeatIdx / 24) << ", feat=" << (maxFeatIdx % 24) << ")";
  std::cout << "\n";

  // 2. Run Vulkan 1.4 forward pass on exact same positions
  VkChessEngine eng(modelPath, spvDir, std::max(nPos, 16u), allowCoop);
  std::cout << "[VULKAN] Device: " << eng.deviceName()
            << " | VK_KHR_cooperative_matrix: " << (eng.usingCoopMatrix() ? "ENABLED (16x16x16 FP16->FP32)" : "OFF (scalar)") << "\n";

  auto out = eng.evalBatch(cppFeats.data(), nPos);

  auto stats = [](const char* name, const float* a, const float* b, size_t n) {
    double sumAbs = 0.0, maxAbs = 0.0, sumA = 0.0, sumB = 0.0, sumAA = 0.0, sumBB = 0.0, sumAB = 0.0;
    for (size_t i = 0; i < n; ++i) {
      double va = a[i], vb = b[i];
      double d = std::abs(va - vb);
      sumAbs += d;
      if (d > maxAbs) maxAbs = d;
      sumA += va; sumB += vb; sumAA += va * va; sumBB += vb * vb; sumAB += va * vb;
    }
    double meanA = sumA / n, meanB = sumB / n;
    double cov = sumAB / n - meanA * meanB;
    double stdA = std::sqrt(std::max(1e-12, sumAA / n - meanA * meanA));
    double stdB = std::sqrt(std::max(1e-12, sumBB / n - meanB * meanB));
    double corr = cov / (stdA * stdB);
    std::cout << "[VERIFY] " << std::setw(12) << name
              << " | mean_abs=" << std::fixed << std::setprecision(5) << (sumAbs / n)
              << " | max_abs=" << maxAbs
              << " | corr=" << std::setprecision(6) << corr << "\n";
  };
  stats("policy", out.policy, refPol.data(), nPos * 4096u);
  stats("q_logits", out.q, refQ.data(), nPos * 4096u);
  stats("wdl_logits", out.wdl, refWdl.data(), nPos * 3u);
  stats("promo", out.promo, refPromo.data(), nPos * 256u);

  // Check top-1 legal move agreement across all reference positions
  int agree = 0;
  for (uint32_t i = 0; i < nPos; ++i) {
    Board b;
    b.set(jm.at("fens").arr[i].str);
    auto legal = b.moves();
    Move bestVk, bestRef;
    float sVk = -1e30f, sRef = -1e30f;
    for (Move m : legal) {
      int pIdx = 0;
      int aIdx = vkchess::moveToAction(m, b.toMove(), pIdx);
      float v1 = out.policy[i * 4096u + aIdx] + 2.2f * (2.0f * sigmoid(out.q[i * 4096u + aIdx]) - 1.0f);
      float v2 = refPol[i * 4096u + aIdx] + 2.2f * (2.0f * sigmoid(refQ[i * 4096u + aIdx]) - 1.0f);
      if (v1 > sVk) { sVk = v1; bestVk = m; }
      if (v2 > sRef) { sRef = v2; bestRef = m; }
    }
    bool same = (bestVk == bestRef);
    if (same) ++agree;
    std::cout << "  Pos " << i << ": Vulkan=" << moveText(bestVk) << " PyTorch=" << moveText(bestRef)
              << (same ? " [MATCH]" : " [DIFF]")
              << " | WDL_vk=[" << std::setprecision(3) << out.wdl[i * 3] << "," << out.wdl[i * 3 + 1] << "," << out.wdl[i * 3 + 2] << "]"
              << " WDL_pt=[" << refWdl[i * 3] << "," << refWdl[i * 3 + 1] << "," << refWdl[i * 3 + 2] << "]\n";
  }
  std::cout << "[VERIFY] Top-1 legal move agreement: " << agree << "/" << nPos << "\n";
  return (maxFeatDiff < 1e-4f && agree == static_cast<int>(nPos)) ? 0 : 1;
}

// --- Mode 2: Raw Vulkan 1.4 Throughput Benchmark ---
int runBench(const std::string& modelPath, const std::string& spvDir, uint32_t batchSize, int iters, bool allowCoop) {
  VkChessEngine eng(modelPath, spvDir, batchSize, allowCoop);
  std::cout << "[BENCH] Device: " << eng.deviceName()
            << " | CoopMatrix: " << (eng.usingCoopMatrix() ? "ON (Tensor Cores)" : "OFF (Scalar)")
            << " | batch=" << batchSize << " (" << (batchSize * 65) << " columns)\n";

  Board b;
  std::vector<float> feats(static_cast<size_t>(batchSize) * 65u * 24u);
  for (uint32_t i = 0; i < batchSize; ++i) {
    vkchess::encodeBoard(b, feats.data() + static_cast<size_t>(i) * 65u * 24u);
  }
  // Warmup
  for (int i = 0; i < 5; ++i) eng.evalBatch(feats.data(), batchSize);

  auto t0 = Clock::now();
  for (int i = 0; i < iters; ++i) eng.evalBatch(feats.data(), batchSize);
  double sec = std::chrono::duration<double>(Clock::now() - t0).count();
  double msPerBatch = (sec * 1000.0) / iters;
  double evalsPerSec = (static_cast<double>(iters) * batchSize) / sec;
  std::cout << std::fixed << std::setprecision(2)
            << "[BENCH] " << msPerBatch << " ms/batch | " << evalsPerSec << " boards/s ("
            << (evalsPerSec * 65.0) << " brain-columns/s)\n";
  eng.profileBreakdown();
  return 0;
}

// --- Mode 3: Native C++ Match vs Stockfish 19 ---
int runPlay(const std::string& modelPath, const std::string& spvDir, const std::string& sfPath,
            int elo, int games, int sims, uint32_t batchSize, int oppMs, bool allowCoop) {
  VkChessEngine eng(modelPath, spvDir, batchSize, allowCoop);
  std::cout << "[PLAY] Vulkan 1.4 " << eng.deviceName()
            << " | CoopMatrix=" << (eng.usingCoopMatrix() ? "ON" : "OFF")
            << " | sims=" << sims << " batch=" << batchSize << " vs Stockfish Elo " << elo << "\n" << std::flush;

  VkMctsSearcher searcher(eng);
  UciEngine sf(findStockfish(sfPath));
  sf.setOption("Threads", "2");
  sf.setOption("Hash", "64");
  sf.setOption("UCI_LimitStrength", "true");
  sf.setOption("UCI_Elo", std::to_string(elo));
  sf.ready();

  std::mt19937 rng(42);
  int wins = 0, draws = 0, losses = 0, totalMoves = 0;
  auto tMatch0 = Clock::now();

  for (int g = 0; g < games; ++g) {
    sf.newGame();
    searcher.clearCache();
    Board b;
    // 2 random opening plies for diversity (identical to ec/train_chess.py)
    for (int p = 0; p < 2; ++p) {
      auto leg = b.moves();
      if (leg.empty()) break;
      b.play(leg[rng() % leg.size()]);
    }
    Side ourSide = (g % 2 == 0) ? Side::White : Side::Black;
    int ply = 0;
    while (b.outcome() == Outcome::Playing && ply < 220) {
      Move mv;
      if (b.toMove() == ourSide) {
        mv = searcher.search(b, sims);
        ++totalMoves;
      } else {
        std::string uci = sf.bestMove(b.fen(), oppMs);
        mv = b.moveNamed(uci);
      }
      if (!mv.valid()) break;
      b.play(mv);
      ++ply;
    }
    Outcome oc = b.outcome();
    std::string res = "draw";
    if ((oc == Outcome::WhiteWins && ourSide == Side::White) || (oc == Outcome::BlackWins && ourSide == Side::Black)) {
      ++wins; res = "WIN ";
    } else if (oc == Outcome::WhiteWins || oc == Outcome::BlackWins) {
      ++losses; res = "loss";
    } else {
      ++draws;
    }
    std::cout << "Game " << std::setw(2) << (g + 1) << "/" << games
              << " (" << (ourSide == Side::White ? "White" : "Black") << "): " << res
              << " in " << (ply / 2) << " moves\n" << std::flush;
  }

  double score = (wins + 0.5 * draws) / std::max(1, games);
  double clamped = std::clamp(score, 0.02, 0.98);
  double estElo = elo - 400.0 * std::log10((1.0 - clamped) / clamped);
  double gpuEvalsSec = searcher.totalGpuEvals() / std::max(1e-6, searcher.totalEvalSec());
  double wallSec = std::chrono::duration<double>(Clock::now() - tMatch0).count();
  std::cout << std::fixed << std::setprecision(1)
            << "Match vs Stockfish Elo " << elo << " (est ~" << std::setprecision(0) << estElo << "): "
            << "W=" << wins << " D=" << draws << " L=" << losses
            << " (" << std::setprecision(1) << (100.0 * score) << "%) | "
            << totalMoves << " moves | " << std::setprecision(0) << gpuEvalsSec << " GPU evals/s | "
            << std::setprecision(1) << wallSec << "s wall\n" << std::flush;
  return 0;
}

// --- Mode 4: Ultra-Fast Native C++ Depth-16 Stockfish Blunder Miner ---
int runMine(const std::string& modelPath, const std::string& spvDir, const std::string& sfPath,
            const std::string& outPath, int games, int elo, int sims, uint32_t batchSize,
            int oppMs, int coachDepth, int multipv, int dropCp, int coachThreads, bool allowCoop) {
  VkChessEngine eng(modelPath, spvDir, batchSize, allowCoop);
  std::cout << "[MINE] Vulkan 1.4 " << eng.deviceName()
            << " | CoopMatrix=" << (eng.usingCoopMatrix() ? "ON" : "OFF")
            << " | games=" << games << " vs Elo " << elo << " | sims=" << sims
            << " | coach depth=" << coachDepth << " multipv=" << multipv << " threads=" << coachThreads << "\n" << std::flush;

  VkMctsSearcher searcher(eng);
  std::string sfBin = findStockfish(sfPath);

  UciEngine opp(sfBin);
  opp.setOption("Threads", "2");
  opp.setOption("Hash", "64");
  opp.setOption("UCI_LimitStrength", "true");
  opp.setOption("UCI_Elo", std::to_string(elo));
  opp.ready();

  UciEngine coach(sfBin);
  coach.setOption("Threads", std::to_string(coachThreads));
  coach.setOption("Hash", "256");
  coach.ready();

  std::ofstream out(outPath);
  if (!out) throw std::runtime_error("Cannot open blunder output: " + outPath);

  std::mt19937 rng(777);
  int mined = 0, checked = 0;
  auto t0 = Clock::now();

  for (int g = 0; g < games; ++g) {
    opp.newGame();
    coach.newGame();
    searcher.clearCache();
    Board b;
    int openPlies = 2 + static_cast<int>(rng() % 3);  // 2..4 plies
    for (int p = 0; p < openPlies; ++p) {
      auto leg = b.moves();
      if (leg.empty()) break;
      b.play(leg[rng() % leg.size()]);
    }
    Side ourSide = (g % 2 == 0) ? Side::White : Side::Black;
    int ply = 0;

    while (b.outcome() == Outcome::Playing && ply < 180) {
      if (b.toMove() == ourSide) {
        std::string fen = b.fen();
        Move chosen = searcher.search(b, sims);
        if (!chosen.valid()) break;
        std::string chosenUci = moveText(chosen);

        // Coach evaluates position at full depth MultiPV
        auto pvs = coach.analyseMultiPv(fen, coachDepth, multipv);
        ++checked;
        if (!pvs.empty()) {
          int bestCp = pvs[0].cp;
          int chosenCp = -99999;
          for (const auto& pv : pvs) {
            if (pv.uciMove == chosenUci) { chosenCp = pv.cp; break; }
          }
          if (chosenCp == -99999) {
            // Chosen move not in top MultiPV -> evaluate it directly after pushing
            Board after = b;
            after.play(chosen);
            if (after.outcome() != Outcome::Playing) {
              Outcome oc = after.outcome();
              chosenCp = (oc == Outcome::WhiteWins || oc == Outcome::BlackWins) ? kMateCp : 0;
            } else {
              auto afterPv = coach.analyseMultiPv(after.fen(), std::max(8, coachDepth - 2), 1);
              chosenCp = afterPv.empty() ? (bestCp - dropCp - 10) : -afterPv[0].cp;
            }
          }
          if (bestCp - chosenCp >= dropCp && std::abs(bestCp) <= 1500) {
            out << fen;
            for (const auto& pv : pvs) out << ";" << pv.uciMove << " " << pv.cp;
            out << "\n";
            out.flush();
            ++mined;
          }
        }
        b.play(chosen);
      } else {
        std::string uci = opp.bestMove(b.fen(), oppMs);
        Move mv = b.moveNamed(uci);
        if (!mv.valid()) break;
        b.play(mv);
      }
      ++ply;
    }
    out.flush();
    {
      double mins = std::chrono::duration<double>(Clock::now() - t0).count() / 60.0;
      double gpuRate = searcher.totalGpuEvals() / std::max(1e-6, searcher.totalEvalSec());
      std::cout << "Mined game " << std::setw(3) << (g + 1) << "/" << games
                << " | blunders=" << mined << "/" << checked
                << " (" << std::fixed << std::setprecision(1) << (100.0 * mined / std::max(1, checked)) << "%)"
                << " | " << std::setprecision(0) << gpuRate << " GPU evals/s | "
                << std::setprecision(1) << mins << " min\n" << std::flush;
    }
  }
  std::cout << "Done mining: saved " << mined << " depth-" << coachDepth << " blunders to " << outPath << "\n";
  return 0;
}

// --- Mode 5: Full Standard UCI Chess Engine (compatible with Ragnavoxel ChessSeat/ChessEngine & GUIs) ---
std::string exeDirPath() {
  char buf[MAX_PATH]{};
  DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
  if (len == 0) return ".";
  return std::filesystem::path(buf).parent_path().string();
}

std::string resolveDefaultSpvDir(const std::string& explicitSpv) {
  namespace fs = std::filesystem;
  if (!explicitSpv.empty() && fs::exists(explicitSpv + "/mind_dense_coop64.comp.spv")) return explicitSpv;
  std::string ed = exeDirPath();
  for (const auto& cand : {ed + "/spv", ed + "/vk_chess/spv", std::string("vk_chess/spv")}) {
    if (fs::exists(cand + "/mind_dense_coop64.comp.spv")) return cand;
  }
  return explicitSpv.empty() ? "vk_chess/spv" : explicitSpv;
}

std::string resolveDefaultModel(const std::string& explicitModel) {
  namespace fs = std::filesystem;
  if (!explicitModel.empty() && fs::exists(explicitModel)) return explicitModel;
  char envBuf[1024]{};
  if (GetEnvironmentVariableA("RV_CHESS_VK_MODEL", envBuf, sizeof(envBuf)) > 0 && fs::exists(envBuf)) return envBuf;
  std::string ed = exeDirPath();
  for (const auto& cand : {
           ed + "/chess_mind.vkchess",
           ed + "/../runs/chess_gm_8h_16x_r7/chess_mind.vkchess",
           ed + "/../runs/chess_gm_8h_16x_r6/chess_mind.vkchess",
           ed + "/../runs/chess_gm_16x_r5/chess_mind.vkchess",
           std::string("runs/chess_gm_8h_16x_r7/chess_mind.vkchess"),
           std::string("runs/chess_gm_8h_16x_r6/chess_mind.vkchess"),
           std::string("runs/chess_gm_16x_r5/chess_mind.vkchess"),
       }) {
    if (fs::exists(cand)) return cand;
  }
  return explicitModel;
}

int runUci(const std::string& initialModel, const std::string& spvDirIn, int defaultSims, uint32_t batchSize, bool allowCoop) {
  const std::string spvDir = resolveDefaultSpvDir(spvDirIn);
  std::string modelPath = resolveDefaultModel(initialModel);
  std::unique_ptr<VkChessEngine> eng;
  std::unique_ptr<VkMctsSearcher> searcher;
  int uciNodes = defaultSims;
  int uciMultiPv = 1;
  int uciDaring = 50;

  auto ensureLoaded = [&]() {
    if (eng) return;
    if (modelPath.empty()) throw std::runtime_error("No .vkchess model found (set UCI option Model or RV_CHESS_VK_MODEL)");
    eng = std::make_unique<VkChessEngine>(modelPath, spvDir, batchSize, allowCoop);
    searcher = std::make_unique<VkMctsSearcher>(*eng);
    searcher->setCPuct(1.35f + 0.008f * static_cast<float>(uciDaring));
  };

  Board board;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd == "uci") {
      std::cout << "id name Ragnavoxel-Connectome-GM-Vulkan14\n";
      std::cout << "id author Embodied-Connectome\n";
      std::cout << "option name Model type string default " << modelPath << "\n";
      std::cout << "option name Nodes type spin default " << uciNodes << " min 16 max 16384\n";
      std::cout << "option name MultiPV type spin default 1 min 1 max 8\n";
      std::cout << "option name Daring type spin default 50 min 0 max 100\n";
      std::cout << "option name UCI_ShowWDL type check default true\n";
      std::cout << "uciok\n" << std::flush;
    } else if (cmd == "setoption") {
      std::string tok, name, val;
      bool inName = false, inVal = false;
      while (iss >> tok) {
        if (tok == "name") { inName = true; inVal = false; }
        else if (tok == "value") { inName = false; inVal = true; }
        else if (inName) { if (!name.empty()) name += ' '; name += tok; }
        else if (inVal) { if (!val.empty()) val += ' '; val += tok; }
      }
      if (name == "Model" && !val.empty() && val != modelPath) {
        modelPath = val;
        searcher.reset();
        eng.reset();
      } else if (name == "Nodes" && !val.empty()) {
        uciNodes = std::clamp(std::stoi(val), 16, 16384);
      } else if (name == "MultiPV" && !val.empty()) {
        uciMultiPv = std::clamp(std::stoi(val), 1, 8);
      } else if (name == "Daring" && !val.empty()) {
        uciDaring = std::clamp(std::stoi(val), 0, 100);
        if (searcher) searcher->setCPuct(1.35f + 0.008f * static_cast<float>(uciDaring));
      }
    } else if (cmd == "isready") {
      ensureLoaded();
      std::cout << "readyok\n" << std::flush;
    } else if (cmd == "ucinewgame") {
      board = Board();
      if (searcher) searcher->clearCache();
    } else if (cmd == "position") {
      std::string sub;
      iss >> sub;
      if (sub == "startpos") {
        board = Board();
      } else if (sub == "fen") {
        std::string fen, tok;
        int fields = 0;
        while (fields < 6 && (iss >> tok)) {
          if (tok == "moves") { sub = tok; break; }
          if (!fen.empty()) fen += ' ';
          fen += tok;
          ++fields;
        }
        board.set(fen);
      }
      std::string tok;
      while (iss >> tok) {
        if (tok == "moves") continue;
        Move m = board.moveNamed(tok);
        if (m.valid()) board.play(m);
      }
    } else if (cmd == "go") {
      ensureLoaded();
      int sims = uciNodes;
      int movetimeMs = 0;
      std::string tok;
      while (iss >> tok) {
        if (tok == "nodes") { iss >> sims; }
        else if (tok == "movetime") { iss >> movetimeMs; }
        else if (tok == "depth") {
          int d = 8; iss >> d;
          sims = std::clamp(d * 96, 64, 4096);
        }
      }
      if (movetimeMs > 0) {
        // Estimate node count from observed Vulkan 1.4 throughput (~210 evals/s for 8-hop)
        double rate = (searcher->totalEvalSec() > 0.2) ? (searcher->totalGpuEvals() / searcher->totalEvalSec()) : 210.0;
        sims = std::clamp(static_cast<int>(rate * (movetimeMs / 1000.0)), 32, 8192);
      }
      auto t0 = Clock::now();
      uint64_t evalsBefore = searcher->totalGpuEvals();
      float val = 0.0f;
      Move best = searcher->search(board, sims, &val);
      double sec = std::max(1e-4, std::chrono::duration<double>(Clock::now() - t0).count());
      uint64_t evalsDelta = searcher->totalGpuEvals() - evalsBefore;
      int nps = static_cast<int>(evalsDelta / sec);
      int timeMs = static_cast<int>(sec * 1000.0);

      auto cands = searcher->topCandidates(std::max(uciMultiPv, 1), 6);
      auto qToCp = [](float q) {
        float c = std::clamp(q, -0.995f, 0.995f);
        return static_cast<int>(std::round(190.0f * std::log((1.0f + c) / (1.0f - c))));
      };
      auto qToWdl = [](float q, int& w, int& d, int& l) {
        float pWin = std::clamp(0.5f * (1.0f + q), 0.0f, 1.0f);
        float drawP = std::clamp(0.38f * (1.0f - std::abs(q)), 0.02f, 0.50f);
        float winP = std::max(0.0f, pWin - 0.5f * drawP);
        float lossP = std::max(0.0f, 1.0f - winP - drawP);
        float s = winP + drawP + lossP;
        w = static_cast<int>(std::round(1000.0f * winP / s));
        d = static_cast<int>(std::round(1000.0f * drawP / s));
        l = std::max(0, 1000 - w - d);
      };

      if (cands.empty()) {
        int cp = qToCp(val), w = 0, d = 0, l = 0;
        qToWdl(val, w, d, l);
        std::cout << "info depth 8 multipv 1 score cp " << cp << " wdl " << w << " " << d << " " << l
                  << " nodes " << sims << " nps " << nps << " time " << timeMs
                  << " pv " << moveText(best) << "\n";
      } else {
        // Ensure chosen move is multipv 1
        auto it = std::find_if(cands.begin(), cands.end(), [&](const auto& c) { return c.move == best; });
        if (it != cands.end() && it != cands.begin()) std::rotate(cands.begin(), it, it + 1);
        int kShow = std::min<int>(uciMultiPv, static_cast<int>(cands.size()));
        for (int k = 0; k < kShow; ++k) {
          const auto& c = cands[k];
          int cp = qToCp(c.q), w = 0, d = 0, l = 0;
          qToWdl(c.q, w, d, l);
          std::cout << "info depth " << std::max<int>(4, static_cast<int>(c.pv.size()) + 4)
                    << " multipv " << (k + 1)
                    << " score cp " << cp << " wdl " << w << " " << d << " " << l
                    << " nodes " << c.visits << " nps " << nps << " time " << timeMs << " pv";
          for (Move pm : c.pv) std::cout << " " << moveText(pm);
          std::cout << "\n";
        }
      }
      std::cout << "bestmove " << moveText(best) << "\n" << std::flush;
    } else if (cmd == "quit") {
      break;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string mode, modelPath, refPath, spvDir = "vk_chess/spv", sfPath, outPath;
    uint32_t batchSize = 32;
    int iters = 30, elo = 2000, games = 8, sims = 512, oppMs = 40;
    int coachDepth = 16, multipv = 8, dropCp = 70, coachThreads = 8;
    bool allowCoop = true;

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto nextStr = [&]() {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
        return std::string(argv[++i]);
      };
      if (a == "--verify") { mode = "verify"; modelPath = nextStr(); }
      else if (a == "--ref") { refPath = nextStr(); }
      else if (a == "--bench") { mode = "bench"; modelPath = nextStr(); }
      else if (a == "--play") { mode = "play"; modelPath = nextStr(); }
      else if (a == "--mine") { mode = "mine"; modelPath = nextStr(); }
      else if (a == "--uci") { mode = "uci"; modelPath = nextStr(); }
      else if (a == "--spv") { spvDir = nextStr(); }
      else if (a == "--engine") { sfPath = nextStr(); }
      else if (a == "--out") { outPath = nextStr(); }
      else if (a == "--batch") { batchSize = static_cast<uint32_t>(std::stoi(nextStr())); }
      else if (a == "--iters") { iters = std::stoi(nextStr()); }
      else if (a == "--elo") { elo = std::stoi(nextStr()); }
      else if (a == "--games") { games = std::stoi(nextStr()); }
      else if (a == "--sims") { sims = std::stoi(nextStr()); }
      else if (a == "--opp-ms") { oppMs = std::stoi(nextStr()); }
      else if (a == "--coach-depth") { coachDepth = std::stoi(nextStr()); }
      else if (a == "--multipv") { multipv = std::stoi(nextStr()); }
      else if (a == "--drop-cp") { dropCp = std::stoi(nextStr()); }
      else if (a == "--coach-threads") { coachThreads = std::stoi(nextStr()); }
      else if (a == "--no-coop") { allowCoop = false; }
      else { throw std::runtime_error("Unknown arg: " + a); }
    }

    if (argc == 1) return runUci("", spvDir, 1024, batchSize, allowCoop);
    if (mode == "verify") return runVerify(modelPath, spvDir, refPath, allowCoop);
    if (mode == "bench") return runBench(modelPath, spvDir, batchSize, iters, allowCoop);
    if (mode == "play") return runPlay(modelPath, spvDir, sfPath, elo, games, sims, batchSize, oppMs, allowCoop);
    if (mode == "mine") return runMine(modelPath, spvDir, sfPath, outPath, games, elo, sims, batchSize, oppMs, coachDepth, multipv, dropCp, coachThreads, allowCoop);
    if (mode == "uci") return runUci(modelPath, spvDir, sims, batchSize, allowCoop);

    std::cerr << "Usage: rv_chess_vk (--verify|--bench|--play|--mine|--uci) <model.vkchess> [options]\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
