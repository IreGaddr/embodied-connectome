#include "vk_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "mini_json.hpp"

namespace {

DenseDesc parseDense(const JVal& j) {
  return {j.u32("at"), j.u32("words"), j.u32("in"), j.u32("out")};
}

SynDesc parseSyn(const JVal& j) {
  return {j.u32("rows"), j.u32("count"), j.u32("start"), j.u32("col"), j.u32("val"), j.u32("pieces"), j.u32("pieceGroups")};
}

std::vector<uint32_t> readSpv(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Cannot open SPIR-V file: " + path);
  size_t sz = static_cast<size_t>(f.tellg());
  if (sz == 0 || (sz % 4) != 0) throw std::runtime_error("Invalid SPIR-V size: " + path);
  std::vector<uint32_t> code(sz / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(code.data()), sz);
  return code;
}

}  // namespace

VkChessEngine::VkChessEngine(const std::string& vkchessPath, const std::string& spvDir, uint32_t batchSize, bool allowCoop)
    : batchSize_(batchSize), totalRows_(batchSize * 65u) {
  initVulkan(allowCoop);
  loadModel(vkchessPath);
  allocateWorkingMemory();
  createPipelines(spvDir);
  recordGraph();
}

VkChessEngine::~VkChessEngine() {
  if (dev_) {
    vk_.deviceWaitIdle(dev_);
    if (fence_) vk_.destroyFence(dev_, fence_, nullptr);
    if (cmdPool_) vk_.destroyCommandPool(dev_, cmdPool_, nullptr);
    for (auto& p : pipes_)
      if (p) vk_.destroyPipeline(dev_, p, nullptr);
    if (descPool_) vk_.destroyDescriptorPool(dev_, descPool_, nullptr);
    if (pipeLayout_) vk_.destroyPipelineLayout(dev_, pipeLayout_, nullptr);
    if (dsl_) vk_.destroyDescriptorSetLayout(dev_, dsl_, nullptr);
    destroyBuffer(readbackBuf_);
    destroyBuffer(uploadBuf_);
    destroyBuffer(cacheBuf_);
    destroyBuffer(listsBuf_);
    destroyBuffer(stateBuf_);
    destroyBuffer(intsBuf_);
    destroyBuffer(floatsBuf_);
    destroyBuffer(denseBuf_);
    vk_.destroyDevice(dev_, nullptr);
  }
  if (inst_) vk_.destroyInstance(inst_, nullptr);
  if (vk_.dll) FreeLibrary(vk_.dll);
}

void VkChessEngine::initVulkan(bool allowCoop) {
  vk_.loadBase();

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "rv_chess_vk";
  app.applicationVersion = 1;
  app.pEngineName = "RagnavoxelConnectome";
  app.engineVersion = 1;
  app.apiVersion = VK_MAKE_API_VERSION(0, 1, 4, 0);

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  vkCheck(vk_.createInstance(&ici, nullptr, &inst_), "vkCreateInstance");
  vk_.loadInstance(inst_);

  uint32_t devCount = 0;
  vkCheck(vk_.enumeratePhysicalDevices(inst_, &devCount, nullptr), "enumeratePhysicalDevices count");
  if (devCount == 0) throw std::runtime_error("No Vulkan physical devices found");
  std::vector<VkPhysicalDevice> devs(devCount);
  vkCheck(vk_.enumeratePhysicalDevices(inst_, &devCount, devs.data()), "enumeratePhysicalDevices");

  // Prefer discrete NVIDIA GPU (e.g., RTX 5070) over integrated GPU.
  int bestScore = -1;
  for (VkPhysicalDevice pd : devs) {
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    vk_.getPhysicalDeviceProperties2(pd, &p2);
    int score = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1000 : 100;
    if (p2.properties.vendorID == 0x10DE) score += 500;  // NVIDIA
    if (score > bestScore) {
      bestScore = score;
      phys_ = pd;
      deviceName_ = p2.properties.deviceName;
    }
  }

  // Probe queue family with compute + transfer
  uint32_t qfCount = 0;
  vk_.getPhysicalDeviceQueueFamilyProperties(phys_, &qfCount, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qfCount);
  vk_.getPhysicalDeviceQueueFamilyProperties(phys_, &qfCount, qfs.data());
  bool foundQ = false;
  for (uint32_t i = 0; i < qfCount; ++i) {
    if ((qfs[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) == (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) {
      queueFamily_ = i;
      foundQ = true;
      break;
    }
  }
  if (!foundQ) throw std::runtime_error("No compute+transfer Vulkan queue family");
  vk_.getPhysicalDeviceMemoryProperties(phys_, &memProps_);

  // Check subgroup size + VK_KHR_cooperative_matrix support
  VkPhysicalDeviceSubgroupProperties sgProps{};
  sgProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  VkPhysicalDeviceProperties2 props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props2.pNext = &sgProps;
  vk_.getPhysicalDeviceProperties2(phys_, &props2);

  uint32_t extCount = 0;
  vk_.enumerateDeviceExtensionProperties(phys_, nullptr, &extCount, nullptr);
  std::vector<VkExtensionProperties> exts(extCount);
  vk_.enumerateDeviceExtensionProperties(phys_, nullptr, &extCount, exts.data());
  bool hasCoopExt = false;
  for (const auto& e : exts) {
    if (std::strcmp(e.extensionName, "VK_KHR_cooperative_matrix") == 0) hasCoopExt = true;
  }

  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopFeat{};
  coopFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  VkPhysicalDeviceSynchronization2Features sync2Feat{};
  sync2Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
  sync2Feat.pNext = hasCoopExt ? &coopFeat : nullptr;
  VkPhysicalDeviceVulkanMemoryModelFeatures vmmFeat{};
  vmmFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
  vmmFeat.pNext = &sync2Feat;
  VkPhysicalDevice16BitStorageFeatures s16Feat{};
  s16Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  s16Feat.pNext = &vmmFeat;
  VkPhysicalDeviceShaderFloat16Int8Features f16Feat{};
  f16Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  f16Feat.pNext = &s16Feat;

  VkPhysicalDeviceFeatures2 f2{};
  f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  f2.pNext = &f16Feat;
  vk_.getPhysicalDeviceFeatures2(phys_, &f2);

  bool coop16x16x16 = false;
  if (allowCoop && hasCoopExt && coopFeat.cooperativeMatrix && f16Feat.shaderFloat16 &&
      vmmFeat.vulkanMemoryModel && sgProps.subgroupSize == 32 && vk_.getPhysicalDeviceCooperativeMatrixPropertiesKHR) {
    uint32_t cmCount = 0;
    vk_.getPhysicalDeviceCooperativeMatrixPropertiesKHR(phys_, &cmCount, nullptr);
    std::vector<VkCooperativeMatrixPropertiesKHR> cmProps(cmCount);
    for (auto& c : cmProps) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    vk_.getPhysicalDeviceCooperativeMatrixPropertiesKHR(phys_, &cmCount, cmProps.data());
    for (const auto& c : cmProps) {
      if (c.MSize == 16 && c.NSize == 16 && c.KSize == 16 &&
          c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
          c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
          c.scope == VK_SCOPE_SUBGROUP_KHR) {
        coop16x16x16 = true;
        break;
      }
    }
  }
  useCoop_ = coop16x16x16;

  // Enable required features
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR enCoop{};
  enCoop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  enCoop.cooperativeMatrix = useCoop_ ? VK_TRUE : VK_FALSE;

  VkPhysicalDeviceSynchronization2Features enSync2{};
  enSync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
  enSync2.synchronization2 = VK_TRUE;
  enSync2.pNext = useCoop_ ? &enCoop : nullptr;

  VkPhysicalDeviceVulkanMemoryModelFeatures enVmm{};
  enVmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
  enVmm.vulkanMemoryModel = VK_TRUE;
  enVmm.vulkanMemoryModelDeviceScope = vmmFeat.vulkanMemoryModelDeviceScope;
  enVmm.pNext = &enSync2;

  VkPhysicalDevice16BitStorageFeatures en16{};
  en16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  en16.storageBuffer16BitAccess = s16Feat.storageBuffer16BitAccess;
  en16.pNext = &enVmm;

  VkPhysicalDeviceShaderFloat16Int8Features enF16{};
  enF16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  enF16.shaderFloat16 = VK_TRUE;
  enF16.pNext = &en16;

  std::vector<const char*> devExts;
  if (useCoop_) devExts.push_back("VK_KHR_cooperative_matrix");

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = queueFamily_;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = &enF16;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
  dci.ppEnabledExtensionNames = devExts.empty() ? nullptr : devExts.data();

  vkCheck(vk_.createDevice(phys_, &dci, nullptr, &dev_), "vkCreateDevice");
  vk_.loadDevice(dev_);
  vk_.getDeviceQueue(dev_, queueFamily_, 0, &queue_);

  VkCommandPoolCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = queueFamily_;
  vkCheck(vk_.createCommandPool(dev_, &cpci, nullptr, &cmdPool_), "vkCreateCommandPool");

  VkFenceCreateInfo fci{};
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  vkCheck(vk_.createFence(dev_, &fci, nullptr, &fence_), "vkCreateFence");
}

uint32_t VkChessEngine::findMemoryType(uint32_t typeBits, VkFlags props) const {
  for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
    if ((typeBits & (1u << i)) && ((memProps_.memoryTypes[i].propertyFlags & props) == props)) return i;
  }
  // Fallback without HOST_CACHED if requested
  VkFlags relaxed = props & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
    if ((typeBits & (1u << i)) && ((memProps_.memoryTypes[i].propertyFlags & relaxed) == relaxed)) return i;
  }
  throw std::runtime_error("No matching Vulkan memory type");
}

GpuBuf VkChessEngine::createBuffer(VkDeviceSize bytes, VkFlags usage, VkFlags memProps, bool map) {
  GpuBuf b;
  b.size = std::max<VkDeviceSize>(bytes, 16);
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = b.size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vkCheck(vk_.createBuffer(dev_, &bci, nullptr, &b.buf), "vkCreateBuffer");

  VkMemoryRequirements req{};
  vk_.getBufferMemoryRequirements(dev_, b.buf, &req);
  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = findMemoryType(req.memoryTypeBits, memProps);
  vkCheck(vk_.allocateMemory(dev_, &mai, nullptr, &b.mem), "vkAllocateMemory");
  vkCheck(vk_.bindBufferMemory(dev_, b.buf, b.mem, 0), "vkBindBufferMemory");
  if (map) {
    vkCheck(vk_.mapMemory(dev_, b.mem, 0, b.size, 0, &b.mapped), "vkMapMemory");
  }
  return b;
}

void VkChessEngine::destroyBuffer(GpuBuf& b) {
  if (b.mapped) {
    vk_.unmapMemory(dev_, b.mem);
    b.mapped = nullptr;
  }
  if (b.buf) {
    vk_.destroyBuffer(dev_, b.buf, nullptr);
    b.buf = 0;
  }
  if (b.mem) {
    vk_.freeMemory(dev_, b.mem, nullptr);
    b.mem = 0;
  }
}

void VkChessEngine::uploadDeviceBuffer(GpuBuf& dst, const void* src, VkDeviceSize bytes) {
  constexpr VkDeviceSize kChunk = 32ULL << 20;
  GpuBuf stage = createBuffer(std::min(bytes, kChunk), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = cmdPool_;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer cmd = nullptr;
  vkCheck(vk_.allocateCommandBuffers(dev_, &cbai, &cmd), "alloc upload cmd");

  for (VkDeviceSize off = 0; off < bytes; off += kChunk) {
    VkDeviceSize n = std::min(kChunk, bytes - off);
    std::memcpy(stage.mapped, static_cast<const uint8_t*>(src) + off, static_cast<size_t>(n));
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkCheck(vk_.beginCommandBuffer(cmd, &bi), "begin upload");
    VkBufferCopy cpy{0, off, n};
    vk_.cmdCopyBuffer(cmd, stage.buf, dst.buf, 1, &cpy);
    vkCheck(vk_.endCommandBuffer(cmd), "end upload");

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkCheck(vk_.queueSubmit(queue_, 1, &si, 0), "submit upload");
    vkCheck(vk_.queueWaitIdle(queue_), "wait upload");
    vkCheck(vk_.resetCommandBuffer(cmd, 0), "reset upload");
  }
  destroyBuffer(stage);
}

void VkChessEngine::loadModel(const std::string& vkchessPath) {
  std::ifstream f(vkchessPath, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open model file: " + vkchessPath);

  char magic[4];
  f.read(magic, 4);
  if (std::memcmp(magic, "VKCH", 4) != 0) throw std::runtime_error("Bad .vkchess magic");
  uint32_t ver = 0, metaLen = 0;
  f.read(reinterpret_cast<char*>(&ver), 4);
  f.read(reinterpret_cast<char*>(&metaLen), 4);
  if (ver != 1) throw std::runtime_error("Unsupported .vkchess version");
  std::string metaStr(metaLen, '\0');
  f.read(metaStr.data(), metaLen);

  JVal j = JParser::parse(metaStr.data(), metaStr.size());
  meta_.kinds = j.u32("kinds");
  meta_.hops = j.u32("hops");
  meta_.rank = j.u32("rank");
  meta_.cortical_rank = j.u32("cortical_rank");
  meta_.d_attn = j.u32("d_attn");
  meta_.heads = j.u32("heads");
  meta_.head_dim = j.u32("head_dim");
  meta_.entry = j.u32("entry");
  meta_.read = j.u32("read");
  meta_.move_dim = j.u32("move_dim");
  meta_.sq_feats = j.u32("sq_feats");
  meta_.board_cols = j.u32("board_cols");
  meta_.max_kc_cells = j.u32("max_kc_cells");
  meta_.max_mb_comps = j.u32("max_mb_comps");
  meta_.max_mb_out = j.u32("max_mb_out");
  meta_.max_reg_rank = j.u32("max_reg_rank");

  meta_.sq_proj = parseDense(j.at("sq_proj"));
  meta_.sq_proj_bias = j.u32("sq_proj_bias");
  meta_.col_embed = j.u32("col_embed");
  meta_.in_norm_w = j.u32("in_norm_w");
  meta_.in_norm_b = j.u32("in_norm_b");
  meta_.enter = parseDense(j.at("enter"));
  meta_.final_gain = j.u32("final_gain");
  meta_.final_bias = j.u32("final_bias");
  meta_.read_proj = parseDense(j.at("read_proj"));
  meta_.read_norm_w = j.u32("read_norm_w");
  meta_.read_norm_b = j.u32("read_norm_b");
  meta_.pol_from = parseDense(j.at("pol_from"));
  meta_.pol_to = parseDense(j.at("pol_to"));
  meta_.promo_head = parseDense(j.at("promo_head"));
  meta_.promo_bias = j.u32("promo_bias");
  meta_.q_from = parseDense(j.at("q_from"));
  meta_.q_to = parseDense(j.at("q_to"));
  meta_.q_bias = j.u32("q_bias");
  meta_.wdl_w0 = parseDense(j.at("wdl_w0"));
  meta_.wdl_b0 = j.u32("wdl_b0");
  meta_.wdl_w1 = parseDense(j.at("wdl_w1"));
  meta_.wdl_b1 = j.u32("wdl_b1");

  for (const auto& jh : j.at("hop_list").arr) {
    HopDesc h;
    h.theta = jh.u32("theta");
    h.spread = jh.u32("spread");
    h.leak = jh.u32("leak");
    h.k = jh.u32("k");
    h.syn_gain = jh.u32("syn_gain");
    h.cur_norm = jh.u32("cur_norm");
    h.attn_in = parseDense(jh.at("attn_in"));
    h.attn_qkv = parseDense(jh.at("attn_qkv"));
    h.attn_q_norm = jh.u32("attn_q_norm");
    h.attn_k_norm = jh.u32("attn_k_norm");
    h.attn_out = parseDense(jh.at("attn_out"));
    h.within = parseSyn(jh.at("within"));
    h.tuning = parseSyn(jh.at("tuning"));
    h.gate = parseDense(jh.at("gate"));
    h.up = parseDense(jh.at("up"));
    h.down = parseDense(jh.at("down"));
    h.has_cortical = jh.flag("has_cortical");
    if (h.has_cortical) {
      h.perm = jh.u32("perm");
      h.inv_perm = jh.u32("inv_perm");
      for (const auto& jr : jh.at("regions").arr) {
        RegionDesc r;
        r.first = jr.u32("first");
        r.size = jr.u32("size");
        r.rank = jr.u32("rank");
        r.gate = parseDense(jr.at("gate"));
        r.up = parseDense(jr.at("up"));
        r.down = parseDense(jr.at("down"));
        h.regions.push_back(r);
      }
    }
    h.has_mb = jh.flag("has_mb");
    if (h.has_mb) {
      const auto& jm = jh.at("mb");
      h.mb.cells = jm.u32("cells");
      h.mb.compartments = jm.u32("compartments");
      h.mb.winners = jm.u32("winners");
      h.mb.n_outputs = jm.u32("n_outputs");
      h.mb.outputs = jm.u32("outputs");
      h.mb.claw = parseSyn(jm.at("claw"));
      h.mb.kc_bias = jm.u32("kc_bias");
      h.mb.kc_to_mbon = parseDense(jm.at("kc_to_mbon"));
      h.mb.dan = parseSyn(jm.at("dan"));
      h.mb.mbon_to_out = parseDense(jm.at("mbon_to_out"));
    }
    meta_.hop_list.push_back(std::move(h));
  }

  uint64_t nDense = 0, nFloats = 0, nInts = 0;
  f.read(reinterpret_cast<char*>(&nDense), 8);
  std::vector<uint32_t> dense(static_cast<size_t>(nDense));
  f.read(reinterpret_cast<char*>(dense.data()), nDense * 4);

  f.read(reinterpret_cast<char*>(&nFloats), 8);
  std::vector<float> floats(static_cast<size_t>(nFloats));
  f.read(reinterpret_cast<char*>(floats.data()), nFloats * 4);

  f.read(reinterpret_cast<char*>(&nInts), 8);
  std::vector<uint32_t> ints(static_cast<size_t>(nInts));
  f.read(reinterpret_cast<char*>(ints.data()), nInts * 4);

  const VkFlags roStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  denseBuf_ = createBuffer(nDense * 4, roStorage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  floatsBuf_ = createBuffer(nFloats * 4, roStorage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  intsBuf_ = createBuffer(nInts * 4, roStorage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  uploadDeviceBuffer(denseBuf_, dense.data(), nDense * 4);
  uploadDeviceBuffer(floatsBuf_, floats.data(), nFloats * 4);
  uploadDeviceBuffer(intsBuf_, ints.data(), nInts * 4);
}

void VkChessEngine::allocateWorkingMemory() {
  const uint32_t M = totalRows_;
  const uint32_t K = meta_.kinds;
  uint32_t cursor = 0;
  auto alloc = [&](uint32_t floats) {
    uint32_t at = cursor;
    cursor += (floats + 15u) & ~15u;
    return at;
  };

  offIn_ = alloc(M * meta_.sq_feats);
  offV_ = alloc(M * K);
  offR_ = alloc(M * K);
  offRT_ = alloc(M * K);
  offH_ = alloc(M * K);
  offGe_ = alloc(M * K);
  offGi_ = alloc(M * K);
  offCur_ = alloc(M * K);

  // Scratch A: reused for emb/u/qkv/h_perm/kc/read_h/pf
  uint32_t scratchASize = std::max({M * meta_.entry, M * 3u * meta_.d_attn, M * K, M * meta_.max_kc_cells});
  offScratchA_ = alloc(scratchASize);

  // Scratch B: reused for attn_o/gate_buf/cur_perm/comp/pt
  uint32_t scratchBSize = std::max({M * meta_.d_attn, M * meta_.rank, M * K, M * meta_.max_mb_comps, M * meta_.move_dim});
  offScratchB_ = alloc(scratchBSize);

  // Scratch C: reused for parallel cortical regions (total cortical_rank) / mb_out / qf+qt+promo+wdl_in
  uint32_t totalCortRank = 0;
  if (!meta_.hop_list.empty() && meta_.hop_list[0].has_cortical) {
    for (const auto& r : meta_.hop_list[0].regions) totalCortRank += r.rank;
  }
  uint32_t scratchCSize = std::max({M * std::max(meta_.max_reg_rank, totalCortRank), M * meta_.max_mb_out, M * (2u * meta_.move_dim + 4u) + batchSize_ * (meta_.read * 2u + meta_.read)});
  offScratchC_ = alloc(scratchCSize);

  // Contiguous readback block inside state[] so one single vkCmdCopyBuffer reads all 4 heads!
  offPol_ = alloc(batchSize_ * 4096u);
  offQ_ = alloc(batchSize_ * 4096u);
  offWdl_ = alloc(batchSize_ * 3u);
  offPromo_ = alloc(batchSize_ * 256u);

  rbPolOff_ = 0;
  rbQOff_ = offQ_ - offPol_;
  rbWdlOff_ = offWdl_ - offPol_;
  rbPromoOff_ = offPromo_ - offPol_;
  readbackTotalFloats_ = (offPromo_ + batchSize_ * 256u) - offPol_;

  // Pad state by 16 floats for odd-width reads
  VkDeviceSize stateBytes = static_cast<VkDeviceSize>(cursor + 16u) * 4ULL;
  stateBuf_ = createBuffer(stateBytes,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

  // Identity list: 0 .. M-1
  std::vector<uint32_t> idList(M);
  for (uint32_t i = 0; i < M; ++i) idList[i] = i;
  listsBuf_ = createBuffer(static_cast<VkDeviceSize>(M) * 4ULL,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  uploadDeviceBuffer(listsBuf_, idList.data(), static_cast<VkDeviceSize>(M) * 4ULL);

  // Minimal dummy cache buffer for ec.glsl binding 5
  cacheBuf_ = createBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

  uploadBuf_ = createBuffer(static_cast<VkDeviceSize>(M * meta_.sq_feats) * 4ULL,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
  readbackBuf_ = createBuffer(static_cast<VkDeviceSize>(readbackTotalFloats_) * 4ULL,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
}

void VkChessEngine::createPipelines(const std::string& spvDir) {
  VkDescriptorSetLayoutBinding bindings[6]{};
  for (uint32_t b = 0; b < 6; ++b) {
    bindings[b].binding = b;
    bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[b].descriptorCount = 1;
    bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dslci{};
  dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dslci.bindingCount = 6;
  dslci.pBindings = bindings;
  vkCheck(vk_.createDescriptorSetLayout(dev_, &dslci, nullptr, &dsl_), "createDescriptorSetLayout");

  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &dsl_;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  vkCheck(vk_.createPipelineLayout(dev_, &plci, nullptr, &pipeLayout_), "createPipelineLayout");

  VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 1;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &dps;
  vkCheck(vk_.createDescriptorPool(dev_, &dpci, nullptr, &descPool_), "createDescriptorPool");

  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = descPool_;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &dsl_;
  vkCheck(vk_.allocateDescriptorSets(dev_, &dsai, &descSet_), "allocateDescriptorSets");

  VkBuffer bufs[6] = {denseBuf_.buf, floatsBuf_.buf, intsBuf_.buf, stateBuf_.buf, listsBuf_.buf, cacheBuf_.buf};
  VkDescriptorBufferInfo dbis[6]{};
  VkWriteDescriptorSet writes[6]{};
  for (uint32_t b = 0; b < 6; ++b) {
    dbis[b] = {bufs[b], 0, VK_WHOLE_SIZE};
    writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[b].dstSet = descSet_;
    writes[b].dstBinding = b;
    writes[b].descriptorCount = 1;
    writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[b].pBufferInfo = &dbis[b];
  }
  vk_.updateDescriptorSets(dev_, 6, writes, 0, nullptr);

  const char* names[P_COUNT] = {
      useCoop_ ? "mind_dense_coop64.comp.spv" : "mind_dense.comp.spv",
      "chess_syn_batched.comp.spv",
      "ec_rates.comp.spv",
      "chess_point_fused.comp.spv",
      "chess_kwta_fast.comp.spv",
      "chess_attn.comp.spv",
      "chess_mb_sparse.comp.spv",
      "chess_ops.comp.spv",
      "chess_transpose.comp.spv",
      "chess_claw_coalesced.comp.spv",
  };

  for (uint32_t i = 0; i < P_COUNT; ++i) {
    auto code = readSpv(spvDir + "/" + names[i]);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();
    VkShaderModule sm = 0;
    vkCheck(vk_.createShaderModule(dev_, &smci, nullptr, &sm), names[i]);

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pipeLayout_;
    vkCheck(vk_.createComputePipelines(dev_, 0, 1, &cpci, nullptr, &pipes_[i]), names[i]);
    vk_.destroyShaderModule(dev_, sm, nullptr);
  }
}

void VkChessEngine::barrier(VkCommandBuffer cmd) {
  VkMemoryBarrier2 mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  VkDependencyInfo di{};
  di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vk_.cmdPipelineBarrier2(cmd, &di);
}

void VkChessEngine::cmdDense(VkCommandBuffer cmd, const DenseDesc& W, uint32_t count, uint32_t xOff, uint32_t xStride,
                             uint32_t yOff, uint32_t yStride, uint32_t flags, uint32_t biasOff) {
  Push p{};
  p.listAt = 0;
  p.count = count;
  p.a = W.in;
  p.b = W.out;
  p.c = W.at;
  p.d = W.words;
  p.e = xOff;
  p.f = xStride;
  p.g = yOff;
  p.h = yStride;
  p.i = flags;
  p.j = 8;
  p.k = biasOff;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_DENSE]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  uint32_t rowGroups = useCoop_ ? ((W.out + 63u) >> 6) : ((W.out + 15u) >> 4);
  uint32_t colGroups = useCoop_ ? ((count + 63u) >> 6) : ((count + 15u) >> 4);
  vk_.cmdDispatch(cmd, rowGroups * colGroups, 1, 1);
}

void VkChessEngine::cmdSyn(VkCommandBuffer cmd, const SynDesc& S, uint32_t rowsCount, uint32_t xOff, uint32_t xStride,
                           uint32_t gOff, uint32_t hOff, uint32_t mode, uint32_t gainOrBias, uint32_t yStride) {
  Push p{};
  p.count = rowsCount;
  p.a = S.rows;
  p.b = S.start;
  p.c = S.col;
  p.d = S.val;
  p.e = xOff;
  p.f = xStride;
  p.g = gOff;
  p.h = hOff;
  p.i = mode;
  p.j = gainOrBias;
  p.k = 256u;
  p.l = S.pieceGroups;
  p.m = yStride ? yStride : S.rows;
  p.n = 0;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_SYN]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, S.rows, (rowsCount + 63u) >> 6, 1);
}

void VkChessEngine::cmdRates(VkCommandBuffer cmd, uint32_t n, uint32_t rowsCount, uint32_t xOff, uint32_t xStride,
                             uint32_t rOff, uint32_t rStride, uint32_t hOff, uint32_t hStride,
                             uint32_t p1, uint32_t p2, uint32_t mode) {
  Push p{};
  p.count = rowsCount;
  p.a = n;
  p.b = xOff;
  p.c = xStride;
  p.d = rOff;
  p.e = rStride;
  p.f = hOff;
  p.g = hStride;
  p.h = p1;
  p.i = p2;
  p.j = mode;
  p.n = 0;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_RATES]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, rowsCount, 1, 1);
}

void VkChessEngine::cmdTranspose(VkCommandBuffer cmd, uint32_t M, uint32_t K, uint32_t srcOff, uint32_t dstOff) {
  Push p{};
  p.a = M;
  p.b = K;
  p.e = srcOff;
  p.g = dstOff;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_TRANSPOSE]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, (K + 31u) >> 5, (M + 31u) >> 5, 1);
}

void VkChessEngine::cmdClaw(VkCommandBuffer cmd, const SynDesc& S, uint32_t rowsCount, uint32_t rOff, uint32_t kinds,
                            uint32_t kcOff, uint32_t biasOff) {
  Push p{};
  p.count = rowsCount;
  p.a = S.rows;
  p.b = S.start;
  p.c = S.col;
  p.d = S.val;
  p.e = rOff;
  p.f = kinds;
  p.g = kcOff;
  p.j = biasOff;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_CLAW]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, (S.rows + 255u) >> 8, rowsCount, 1);
}

void VkChessEngine::cmdPoint(VkCommandBuffer cmd, uint32_t kinds, uint32_t rowsCount, uint32_t vOff, uint32_t geOff,
                             uint32_t giOff, uint32_t curOff, uint32_t leakOff, uint32_t curNormOff, uint32_t kOff) {
  Push p{};
  p.count = rowsCount;
  p.a = kinds;
  p.b = vOff;
  p.c = geOff;
  p.d = giOff;
  p.e = curOff;
  p.g = leakOff;
  p.h = curNormOff;
  p.i = kOff;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_POINT]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, (rowsCount * kinds + 63u) / 64u, 1, 1);
}

void VkChessEngine::cmdKwta(VkCommandBuffer cmd, uint32_t cells, uint32_t rowsCount, uint32_t kcOff, uint32_t winners) {
  Push p{};
  p.count = rowsCount;
  p.a = cells;
  p.b = kcOff;
  p.c = winners;
  p.n = 0;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_KWTA]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, rowsCount, 1, 1);
}

void VkChessEngine::cmdAttn(VkCommandBuffer cmd, uint32_t activeBatch, uint32_t heads, uint32_t headDim, uint32_t qNorm, uint32_t kNorm,
                            uint32_t qkvOff, uint32_t outOff) {
  Push p{};
  p.count = activeBatch;
  p.a = heads;
  p.b = headDim;
  p.c = qNorm;
  p.d = kNorm;
  p.e = qkvOff;
  p.f = 3u * heads * headDim;
  p.g = outOff;
  p.h = heads * headDim;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_ATTN]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, activeBatch * heads, 1, 1);
}

void VkChessEngine::cmdMbSparse(VkCommandBuffer cmd, uint32_t cells, uint32_t comps, const DenseDesc& W,
                                uint32_t rowsCount, uint32_t kcOff, uint32_t compOff) {
  Push p{};
  p.count = rowsCount;
  p.a = cells;
  p.b = comps;
  p.c = W.at;
  p.d = W.words;
  p.e = kcOff;
  p.g = compOff;
  p.n = 0;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_MB_SPARSE]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, rowsCount, 1, 1);
}

void VkChessEngine::cmdOps(VkCommandBuffer cmd, uint32_t mode, uint32_t groups, uint32_t count,
                           uint32_t a, uint32_t b, uint32_t c, uint32_t e, uint32_t f,
                           uint32_t g, uint32_t h, uint32_t j, uint32_t k, uint32_t l) {
  Push p{};
  p.count = count;
  p.a = a; p.b = b; p.c = c; p.e = e; p.f = f; p.g = g; p.h = h; p.i = mode; p.j = j; p.k = k; p.l = l;
  vk_.cmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[P_OPS]);
  vk_.cmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &p);
  vk_.cmdDispatch(cmd, groups, 1, 1);
}

void VkChessEngine::recordGraph() {
  bucketSizes_.clear();
  for (uint32_t s : {1u, 4u, 8u, 16u, 32u, 64u}) {
    if (s < batchSize_) bucketSizes_.push_back(s);
  }
  bucketSizes_.push_back(batchSize_);
  bucketCmds_.resize(bucketSizes_.size(), nullptr);

  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = cmdPool_;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = static_cast<uint32_t>(bucketSizes_.size());
  vkCheck(vk_.allocateCommandBuffers(dev_, &cbai, bucketCmds_.data()), "alloc bucket cmds");

  for (size_t i = 0; i < bucketSizes_.size(); ++i) {
    recordGraphFor(bucketCmds_[i], bucketSizes_[i]);
  }
}

void VkChessEngine::recordGraphFor(VkCommandBuffer cmd, uint32_t activeBatch) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkCheck(vk_.beginCommandBuffer(cmd, &bi), "begin exec cmd");

  const uint32_t B = activeBatch;
  const uint32_t M = B * 65u;
  const uint32_t K = meta_.kinds;

  vk_.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &descSet_, 0, nullptr);

  // 1. Copy input features [B, 65, 24] -> state[offIn_]
  VkBufferCopy upCpy{0, static_cast<VkDeviceSize>(offIn_) * 4ULL, static_cast<VkDeviceSize>(M * meta_.sq_feats) * 4ULL};
  vk_.cmdCopyBuffer(cmd, uploadBuf_.buf, stateBuf_.buf, 1, &upCpy);
  barrier(cmd);

  // 2. Entry: sq_proj + col_embed -> in_norm -> enter (pre-expanded to [kinds, entry]) -> offV_
  cmdDense(cmd, meta_.sq_proj, M, offIn_, meta_.sq_feats, offScratchA_, meta_.entry, 8u, meta_.sq_proj_bias);
  barrier(cmd);
  cmdOps(cmd, 0u, (M * meta_.entry + 63u) / 64u, M, meta_.entry, 0, meta_.col_embed, offScratchA_);
  barrier(cmd);
  cmdRates(cmd, meta_.entry, M, offScratchA_, meta_.entry, offScratchB_, meta_.entry, 0xFFFFFFFFu, 0,
           meta_.in_norm_w, meta_.in_norm_b, 2u);
  barrier(cmd);
  cmdDense(cmd, meta_.enter, M, offScratchB_, meta_.entry, offV_, K, 0u);
  barrier(cmd);

  // 3. Living Biophysical BrainHops
  for (uint32_t hIdx = 0; hIdx < meta_.hops; ++hIdx) {
    const HopDesc& hop = meta_.hop_list[hIdx];

    // 3a. AxonalAttention
    cmdRates(cmd, K, M, offV_, K, offR_, K, offH_, K, hop.theta, hop.spread, 0u);
    barrier(cmd);
    cmdDense(cmd, hop.attn_in, M, offH_, K, offScratchB_, meta_.d_attn, 0u);
    barrier(cmd);
    cmdDense(cmd, hop.attn_qkv, M, offScratchB_, meta_.d_attn, offScratchA_, 3u * meta_.d_attn, 0u);
    barrier(cmd);
    cmdAttn(cmd, B, meta_.heads, meta_.head_dim, hop.attn_q_norm, hop.attn_k_norm, offScratchA_, offScratchB_);
    barrier(cmd);
    cmdDense(cmd, hop.attn_out, M, offScratchB_, meta_.d_attn, offV_, K, 1u);  // v_mid = v + attn_drive
    barrier(cmd);

    // 3b. Post-attention rates + transpose r[M, K] -> rT[K, M] for 100% coalesced FlyEM CSR synapses!
    cmdRates(cmd, K, M, offV_, K, offR_, K, offH_, K, hop.theta, hop.spread, 0u);
    barrier(cmd);
    cmdTranspose(cmd, M, K, offR_, offRT_);
    barrier(cmd);

    // 3c. FlyEM Dale's-law conductances + aminergic gain tuning (coalesced [K, M] layout!)
    cmdSyn(cmd, hop.within, M, offRT_, M, offGe_, offGi_, 0u, 0xFFFFFFFFu, K);
    barrier(cmd);
    cmdSyn(cmd, hop.tuning, M, offRT_, M, offGe_, offGi_, 2u, hop.syn_gain, K);
    // (ge/gi ready; cross-region SwiGLU writes offCur_ independently!)

    // 3d. Cross-region SwiGLU -> offCur_
    cmdDense(cmd, hop.gate, M, offH_, K, offScratchB_, meta_.rank, 0u);
    barrier(cmd);
    cmdDense(cmd, hop.up, M, offH_, K, offScratchB_, meta_.rank, 4u);  // silu(gate) * up
    barrier(cmd);
    cmdDense(cmd, hop.down, M, offScratchB_, meta_.rank, offCur_, K, 0u);
    barrier(cmd);

    // 3e. HumanCorticalExpansion (ALL 10 regions dispatched in parallel: 3 barriers instead of 30!)
    if (hop.has_cortical) {
      cmdOps(cmd, 1u, (M * K + 63u) / 64u, M, K, 0, hop.perm, offH_, 0, offScratchA_);
      barrier(cmd);
      uint32_t cOff = offScratchC_;
      for (const auto& reg : hop.regions) {
        cmdDense(cmd, reg.gate, M, offScratchA_ + reg.first, K, cOff, reg.rank, 0u);
        cOff += M * reg.rank;
      }
      barrier(cmd);
      cOff = offScratchC_;
      for (const auto& reg : hop.regions) {
        cmdDense(cmd, reg.up, M, offScratchA_ + reg.first, K, cOff, reg.rank, 4u);
        cOff += M * reg.rank;
      }
      barrier(cmd);
      cOff = offScratchC_;
      for (const auto& reg : hop.regions) {
        cmdDense(cmd, reg.down, M, cOff, reg.rank, offScratchB_ + reg.first, K, 0u);
        cOff += M * reg.rank;
      }
      barrier(cmd);
      cmdOps(cmd, 2u, (M * K + 63u) / 64u, M, K, 0, hop.inv_perm, offScratchB_, 0, offCur_);
      barrier(cmd);
    }

    // 3f. High-Density Sparse Mushroom Body (batched coalesced-read claw -> 2-pass BF16 radix APL k-WTA -> 5%-winner sparse MBON)
    if (hop.has_mb) {
      const auto& mb = hop.mb;
      cmdSyn(cmd, mb.claw, M, offRT_, M, offScratchA_, 0, 3u, mb.kc_bias, mb.cells);
      barrier(cmd);
      cmdKwta(cmd, mb.cells, M, offScratchA_, mb.winners);
      barrier(cmd);
      cmdMbSparse(cmd, mb.cells, mb.compartments, mb.kc_to_mbon, M, offScratchA_, offScratchB_);
      barrier(cmd);
      cmdSyn(cmd, mb.dan, M, offRT_, M, offScratchB_, 0, 5u, 0xFFFFFFFFu, mb.compartments);
      barrier(cmd);
      cmdDense(cmd, mb.mbon_to_out, M, offScratchB_, mb.compartments, offScratchC_, mb.n_outputs, 0u);
      barrier(cmd);
      cmdOps(cmd, 3u, (M * mb.n_outputs + 63u) / 64u, M, mb.n_outputs, K, mb.outputs, offScratchC_, 0, offCur_);
      barrier(cmd);
    }

    // 3g. Fused Exact Exponential-Euler Membrane Integration (reads geT/giT)
    cmdPoint(cmd, K, M, offV_, offGe_, offGi_, offCur_, hop.leak, hop.cur_norm, hop.k);
    barrier(cmd);
  }

  // 4. Final Readout: final_rates -> read_proj -> read_norm (stored in offScratchA_)
  cmdRates(cmd, K, M, offV_, K, offR_, K, 0xFFFFFFFFu, 0, meta_.final_gain, meta_.final_bias, 1u);
  barrier(cmd);
  cmdDense(cmd, meta_.read_proj, M, offR_, K, offScratchB_, meta_.read, 0u);
  barrier(cmd);
  cmdRates(cmd, meta_.read, M, offScratchB_, meta_.read, offScratchA_, meta_.read, 0xFFFFFFFFu, 0,
           meta_.read_norm_w, meta_.read_norm_b, 2u);
  barrier(cmd);

  // 5. All 4 Output Heads (use non-overlapping regions inside offV_, offR_, offH_, offGe_, offScratchB_, offScratchC_)
  const uint32_t offPf = offV_;
  const uint32_t offPt = offR_;
  const uint32_t offQf = offH_;
  const uint32_t offQt = offGe_;
  const uint32_t offPromoRaw = offGi_;
  const uint32_t offWdlIn = offScratchB_;
  const uint32_t offWdlMid = offScratchC_;

  cmdDense(cmd, meta_.pol_from, M, offScratchA_, meta_.read, offPf, meta_.move_dim, 0u);
  cmdDense(cmd, meta_.pol_to, M, offScratchA_, meta_.read, offPt, meta_.move_dim, 0u);
  cmdDense(cmd, meta_.q_from, M, offScratchA_, meta_.read, offQf, meta_.move_dim, 0u);
  cmdDense(cmd, meta_.q_to, M, offScratchA_, meta_.read, offQt, meta_.move_dim, 0u);
  cmdDense(cmd, meta_.promo_head, M, offScratchA_, meta_.read, offPromoRaw, 4u, 8u, meta_.promo_bias);
  cmdOps(cmd, 4u, (B * meta_.read + 63u) / 64u, B, meta_.read, 0, 0, offScratchA_, 0, offWdlIn);
  barrier(cmd);

  // Bilinear Policy + Q logits [B, 4096], promo [B, 64, 4], WDL MLP [B, 3]
  cmdOps(cmd, 5u, B * 64u, B, meta_.move_dim, 0, 0, offPf, offPt, offQf, offQt, offPol_, meta_.q_bias, offQ_);
  cmdOps(cmd, 6u, (B * 256u + 63u) / 64u, B, 0, 0, 0, offPromoRaw, 0, offPromo_);
  cmdDense(cmd, meta_.wdl_w0, B, offWdlIn, meta_.read * 2u, offWdlMid, meta_.read / 2u, 8u, meta_.wdl_b0);
  barrier(cmd);
  cmdOps(cmd, 7u, (B * (meta_.read / 2u) + 63u) / 64u, B, meta_.read / 2u, 0, 0, offWdlMid);
  barrier(cmd);
  cmdDense(cmd, meta_.wdl_w1, B, offWdlMid, meta_.read / 2u, offWdl_, 3u, 8u, meta_.wdl_b1);
  barrier(cmd);

  // 6. Copy contiguous output block -> host-mapped readbackBuf_
  VkBufferCopy rbCpy{static_cast<VkDeviceSize>(offPol_) * 4ULL, 0, static_cast<VkDeviceSize>(readbackTotalFloats_) * 4ULL};
  vk_.cmdCopyBuffer(cmd, stateBuf_.buf, readbackBuf_.buf, 1, &rbCpy);

  vkCheck(vk_.endCommandBuffer(cmd), "end exec cmd");
}

VkChessEngine::Outputs VkChessEngine::evalBatch(const float* boardFeats, uint32_t count) {
  if (count == 0 || count > batchSize_) throw std::runtime_error("evalBatch count out of range");
  size_t bIdx = bucketSizes_.size() - 1;
  for (size_t i = 0; i < bucketSizes_.size(); ++i) {
    if (bucketSizes_[i] >= count) { bIdx = i; break; }
  }
  const uint32_t activeB = bucketSizes_[bIdx];

  const size_t bytes = static_cast<size_t>(count) * 65u * meta_.sq_feats * sizeof(float);
  std::memcpy(uploadBuf_.mapped, boardFeats, bytes);
  if (count < activeB) {
    const size_t padBytes = static_cast<size_t>(activeB - count) * 65u * meta_.sq_feats * sizeof(float);
    std::memset(static_cast<uint8_t*>(uploadBuf_.mapped) + bytes, 0, padBytes);
  }

  vkCheck(vk_.resetFences(dev_, 1, &fence_), "resetFences");
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &bucketCmds_[bIdx];
  vkCheck(vk_.queueSubmit(queue_, 1, &si, fence_), "queueSubmit");
  vkCheck(vk_.waitForFences(dev_, 1, &fence_, VK_TRUE, ~0ULL), "waitForFences");

  const float* base = static_cast<const float*>(readbackBuf_.mapped);
  return {base + rbPolOff_, base + rbQOff_, base + rbWdlOff_, base + rbPromoOff_};
}

void VkChessEngine::profileBreakdown() {
  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = cmdPool_;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer cmd = nullptr;
  vkCheck(vk_.allocateCommandBuffers(dev_, &cbai, &cmd), "alloc prof cmd");

  const uint32_t M = totalRows_;
  const uint32_t K = meta_.kinds;
  const HopDesc& hop = meta_.hop_list[meta_.hops > 2 ? 2 : 0];  // hop 2 has cortical + MB!

  auto timeStage = [&](const char* name, int reps, auto fn) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkCheck(vk_.resetCommandBuffer(cmd, 0), "reset prof");
    vkCheck(vk_.beginCommandBuffer(cmd, &bi), "begin prof");
    vk_.cmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &descSet_, 0, nullptr);
    for (int r = 0; r < reps; ++r) {
      fn(cmd);
      barrier(cmd);
    }
    vkCheck(vk_.endCommandBuffer(cmd), "end prof");
    // warmup
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkCheck(vk_.queueSubmit(queue_, 1, &si, 0), "submit warmup");
    vkCheck(vk_.queueWaitIdle(queue_), "wait warmup");

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5; ++it) {
      vkCheck(vk_.queueSubmit(queue_, 1, &si, 0), "submit prof");
      vkCheck(vk_.queueWaitIdle(queue_), "wait prof");
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (5.0 * reps);
    std::printf("  %-26s : %7.3f ms/hop\n", name, ms);
  };

  std::printf("[PROFILE] Per-stage GPU time at batch=%u (M=%u cols, Coop=%s):\n", batchSize_, M, useCoop_ ? "ON" : "OFF");
  timeStage("ec_rates (x2/hop)", 2, [&](VkCommandBuffer c) { cmdRates(c, K, M, offV_, K, offR_, K, offH_, K, hop.theta, hop.spread, 0u); });
  timeStage("dense: attn_in+qkv+out", 1, [&](VkCommandBuffer c) {
    cmdDense(c, hop.attn_in, M, offH_, K, offScratchB_, meta_.d_attn, 0u); barrier(c);
    cmdDense(c, hop.attn_qkv, M, offScratchB_, meta_.d_attn, offScratchA_, 3u * meta_.d_attn, 0u); barrier(c);
    cmdDense(c, hop.attn_out, M, offScratchB_, meta_.d_attn, offV_, K, 1u);
  });
  timeStage("chess_attn (65x65)", 1, [&](VkCommandBuffer c) { cmdAttn(c, batchSize_, meta_.heads, meta_.head_dim, hop.attn_q_norm, hop.attn_k_norm, offScratchA_, offScratchB_); });
  timeStage("transpose r->rT", 1, [&](VkCommandBuffer c) { cmdTranspose(c, M, K, offR_, offRT_); });
  timeStage("ec_synapse: within (coal)", 1, [&](VkCommandBuffer c) { cmdSyn(c, hop.within, M, offRT_, M, offGe_, offGi_, 0u, 0xFFFFFFFFu, K); });
  timeStage("ec_synapse: tuning (coal)", 1, [&](VkCommandBuffer c) { cmdSyn(c, hop.tuning, M, offRT_, M, offGe_, offGi_, 2u, hop.syn_gain, K); });
  timeStage("dense: gate+up+down", 1, [&](VkCommandBuffer c) {
    cmdDense(c, hop.gate, M, offH_, K, offScratchB_, meta_.rank, 0u); barrier(c);
    cmdDense(c, hop.up, M, offH_, K, offScratchB_, meta_.rank, 4u); barrier(c);
    cmdDense(c, hop.down, M, offScratchB_, meta_.rank, offCur_, K, 0u);
  });
  if (hop.has_cortical) {
    timeStage("dense: cortical (parallel)", 1, [&](VkCommandBuffer c) {
      cmdOps(c, 1u, (M * K + 63u) / 64u, M, K, 0, hop.perm, offH_, 0, offScratchA_); barrier(c);
      uint32_t cOff = offScratchC_;
      for (const auto& reg : hop.regions) { cmdDense(c, reg.gate, M, offScratchA_ + reg.first, K, cOff, reg.rank, 0u); cOff += M * reg.rank; }
      barrier(c);
      cOff = offScratchC_;
      for (const auto& reg : hop.regions) { cmdDense(c, reg.up, M, offScratchA_ + reg.first, K, cOff, reg.rank, 4u); cOff += M * reg.rank; }
      barrier(c);
      cOff = offScratchC_;
      for (const auto& reg : hop.regions) { cmdDense(c, reg.down, M, cOff, reg.rank, offScratchB_ + reg.first, K, 0u); cOff += M * reg.rank; }
      barrier(c);
      cmdOps(c, 2u, (M * K + 63u) / 64u, M, K, 0, hop.inv_perm, offScratchB_, 0, offCur_);
    });
  }
  if (hop.has_mb) {
    const auto& mb = hop.mb;
    timeStage("MB: claw (batched rT)", 1, [&](VkCommandBuffer c) { cmdSyn(c, mb.claw, M, offRT_, M, offScratchA_, 0, 3u, mb.kc_bias, mb.cells); });
    timeStage("MB: kwta (2-pass BF16)", 1, [&](VkCommandBuffer c) { cmdKwta(c, mb.cells, M, offScratchA_, mb.winners); });
    timeStage("MB: sparse kc->mbon", 1, [&](VkCommandBuffer c) { cmdMbSparse(c, mb.cells, mb.compartments, mb.kc_to_mbon, M, offScratchA_, offScratchB_); });
    timeStage("MB: dan + mbon_to_out", 1, [&](VkCommandBuffer c) {
      cmdSyn(c, mb.dan, M, offRT_, M, offScratchB_, 0, 5u, 0xFFFFFFFFu, mb.compartments); barrier(c);
      cmdDense(c, mb.mbon_to_out, M, offScratchB_, mb.compartments, offScratchC_, mb.n_outputs, 0u); barrier(c);
      cmdOps(c, 3u, (M * mb.n_outputs + 63u) / 64u, M, mb.n_outputs, K, mb.outputs, offScratchC_, 0, offCur_);
    });
  }
  timeStage("chess_point_fused", 1, [&](VkCommandBuffer c) {
    cmdPoint(c, K, M, offV_, offGe_, offGi_, offCur_, hop.leak, hop.cur_norm, hop.k);
  });
}
