#pragma once
// Native C++20 Vulkan 1.4 ChessConnectome inference engine (VK_KHR_cooperative_matrix Tensor Cores).

#include <cstdint>
#include <string>
#include <vector>

#include "vk_min.hpp"

struct DenseDesc {
  uint32_t at = 0, words = 0, in = 0, out = 0;
};

struct SynDesc {
  uint32_t rows = 0, count = 0, start = 0, col = 0, val = 0, pieces = 0, pieceGroups = 0;
};

struct RegionDesc {
  uint32_t first = 0, size = 0, rank = 0;
  DenseDesc gate, up, down;
};

struct MbDesc {
  uint32_t cells = 0, compartments = 0, winners = 0, n_outputs = 0;
  uint32_t outputs = 0, kc_bias = 0;
  SynDesc claw, dan;
  DenseDesc kc_to_mbon, mbon_to_out;
};

struct HopDesc {
  uint32_t theta = 0, spread = 0, leak = 0, k = 0, syn_gain = 0, cur_norm = 0;
  DenseDesc attn_in, attn_qkv, attn_out;
  uint32_t attn_q_norm = 0, attn_k_norm = 0;
  SynDesc within, tuning;
  DenseDesc gate, up, down;
  bool has_cortical = false;
  uint32_t perm = 0, inv_perm = 0;
  std::vector<RegionDesc> regions;
  bool has_mb = false;
  MbDesc mb;
};

struct ChessModelMeta {
  uint32_t kinds = 0, hops = 0, rank = 0, cortical_rank = 0;
  uint32_t d_attn = 0, heads = 0, head_dim = 0;
  uint32_t entry = 0, read = 0, move_dim = 0, sq_feats = 24, board_cols = 65;
  uint32_t max_kc_cells = 0, max_mb_comps = 0, max_mb_out = 0, max_reg_rank = 0;

  DenseDesc sq_proj, enter, read_proj, pol_from, pol_to, promo_head, q_from, q_to, wdl_w0, wdl_w1;
  uint32_t sq_proj_bias = 0, col_embed = 0, in_norm_w = 0, in_norm_b = 0;
  uint32_t final_gain = 0, final_bias = 0, read_norm_w = 0, read_norm_b = 0;
  uint32_t promo_bias = 0, q_bias = 0, wdl_b0 = 0, wdl_b1 = 0;
  std::vector<HopDesc> hop_list;
};

struct GpuBuf {
  VkBuffer buf = 0;
  VkDeviceMemory mem = 0;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
};

class VkChessEngine {
 public:
  VkChessEngine(const std::string& vkchessPath, const std::string& spvDir, uint32_t batchSize, bool allowCoop = true);
  ~VkChessEngine();

  VkChessEngine(const VkChessEngine&) = delete;
  VkChessEngine& operator=(const VkChessEngine&) = delete;

  uint32_t batchSize() const { return batchSize_; }
  bool usingCoopMatrix() const { return useCoop_; }
  const std::string& deviceName() const { return deviceName_; }
  const ChessModelMeta& meta() const { return meta_; }

  // Evaluate `count` boards (1 <= count <= batchSize_).
  // `boardFeats` has `count * 65 * 24` float32 values.
  // Output pointers point into host-mapped readback memory valid until next evalBatch call:
  //   policy: [batchSize, 4096], q: [batchSize, 4096], wdl: [batchSize, 3], promo: [batchSize, 64, 4].
  struct Outputs {
    const float* policy = nullptr;
    const float* q = nullptr;
    const float* wdl = nullptr;
    const float* promo = nullptr;
  };
  Outputs evalBatch(const float* boardFeats, uint32_t count);
  void profileBreakdown();

 private:
  struct Push {
    uint32_t listAt = 0, count = 0;
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0, i = 0, j = 0, k = 0, l = 0, m = 0, n = 0;
  };

  void initVulkan(bool allowCoop);
  void loadModel(const std::string& vkchessPath);
  void createPipelines(const std::string& spvDir);
  void allocateWorkingMemory();
  void recordGraph();
  void recordGraphFor(VkCommandBuffer cmd, uint32_t activeBatch);

  uint32_t findMemoryType(uint32_t typeBits, VkFlags props) const;
  GpuBuf createBuffer(VkDeviceSize bytes, VkFlags usage, VkFlags memProps, bool map = false);
  void destroyBuffer(GpuBuf& b);
  void uploadDeviceBuffer(GpuBuf& dst, const void* src, VkDeviceSize bytes);

  void barrier(VkCommandBuffer cmd);
  void cmdDense(VkCommandBuffer cmd, const DenseDesc& W, uint32_t count, uint32_t xOff, uint32_t xStride,
                uint32_t yOff, uint32_t yStride, uint32_t flags = 0, uint32_t biasOff = 0);
  void cmdSyn(VkCommandBuffer cmd, const SynDesc& S, uint32_t rowsCount, uint32_t xOff, uint32_t xStride,
              uint32_t gOff, uint32_t hOff, uint32_t mode, uint32_t gainOrBias = 0xFFFFFFFFu, uint32_t yStride = 0);
  void cmdRates(VkCommandBuffer cmd, uint32_t n, uint32_t rowsCount, uint32_t xOff, uint32_t xStride,
                uint32_t rOff, uint32_t rStride, uint32_t hOff, uint32_t hStride,
                uint32_t p1, uint32_t p2, uint32_t mode);
  void cmdTranspose(VkCommandBuffer cmd, uint32_t M, uint32_t K, uint32_t srcOff, uint32_t dstOff);
  void cmdClaw(VkCommandBuffer cmd, const SynDesc& S, uint32_t rowsCount, uint32_t rOff, uint32_t kinds,
               uint32_t kcOff, uint32_t biasOff);
  void cmdPoint(VkCommandBuffer cmd, uint32_t kinds, uint32_t rowsCount, uint32_t vOff, uint32_t geOff, uint32_t giOff,
                uint32_t curOff, uint32_t leakOff, uint32_t curNormOff, uint32_t kOff);
  void cmdKwta(VkCommandBuffer cmd, uint32_t cells, uint32_t rowsCount, uint32_t kcOff, uint32_t winners);
  void cmdAttn(VkCommandBuffer cmd, uint32_t activeBatch, uint32_t heads, uint32_t headDim, uint32_t qNorm, uint32_t kNorm,
               uint32_t qkvOff, uint32_t outOff);
  void cmdMbSparse(VkCommandBuffer cmd, uint32_t cells, uint32_t comps, const DenseDesc& W, uint32_t rowsCount,
                   uint32_t kcOff, uint32_t compOff);
  void cmdOps(VkCommandBuffer cmd, uint32_t mode, uint32_t groups, uint32_t count,
              uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t e = 0, uint32_t f = 0,
              uint32_t g = 0, uint32_t h = 0, uint32_t j = 0, uint32_t k = 0, uint32_t l = 0);

  VkApi vk_;
  VkInstance inst_ = nullptr;
  VkPhysicalDevice phys_ = nullptr;
  VkDevice dev_ = nullptr;
  VkQueue queue_ = nullptr;
  uint32_t queueFamily_ = 0;
  VkPhysicalDeviceMemoryProperties memProps_{};
  std::string deviceName_;
  bool useCoop_ = false;

  uint32_t batchSize_ = 32;
  uint32_t totalRows_ = 0;  // batchSize_ * 65
  ChessModelMeta meta_;

  // GPU buffers
  GpuBuf denseBuf_, floatsBuf_, intsBuf_, stateBuf_, listsBuf_, cacheBuf_;
  GpuBuf uploadBuf_, readbackBuf_;

  // State float offsets
  uint32_t offIn_ = 0, offV_ = 0, offR_ = 0, offRT_ = 0, offH_ = 0, offGe_ = 0, offGi_ = 0, offCur_ = 0;
  uint32_t offScratchA_ = 0, offScratchB_ = 0, offScratchC_ = 0;
  uint32_t offPol_ = 0, offQ_ = 0, offWdl_ = 0, offPromo_ = 0;
  uint32_t readbackTotalFloats_ = 0;
  uint32_t rbPolOff_ = 0, rbQOff_ = 0, rbWdlOff_ = 0, rbPromoOff_ = 0;

  // Pipelines: 0=dense, 1=synapse, 2=rates, 3=point, 4=kwta, 5=attn, 6=mb_sparse, 7=ops
  enum PipeId : uint32_t { P_DENSE = 0, P_SYN, P_RATES, P_POINT, P_KWTA, P_ATTN, P_MB_SPARSE, P_OPS, P_TRANSPOSE, P_CLAW, P_COUNT };
  VkDescriptorSetLayout dsl_ = 0;
  VkPipelineLayout pipeLayout_ = 0;
  VkDescriptorPool descPool_ = 0;
  VkDescriptorSet descSet_ = 0;
  VkPipeline pipes_[P_COUNT]{};

  VkCommandPool cmdPool_ = 0;
  std::vector<uint32_t> bucketSizes_;
  std::vector<VkCommandBuffer> bucketCmds_;
  VkFence fence_ = 0;
};
