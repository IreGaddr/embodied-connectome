#pragma once
// Self-contained Vulkan 1.4 C ABI declarations & dynamic loader for Windows (vulkan-1.dll).
// Supports VK_KHR_cooperative_matrix, shaderFloat16, vulkanMemoryModel, synchronization2.

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#define VK_MAKE_API_VERSION(variant, major, minor, patch) \
  ((((uint32_t)(variant)) << 29U) | (((uint32_t)(major)) << 22U) | (((uint32_t)(minor)) << 12U) | ((uint32_t)(patch)))

using VkFlags = uint32_t;
using VkFlags64 = uint64_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;

using VkDeviceMemory = uint64_t;
using VkBuffer = uint64_t;
using VkFence = uint64_t;
using VkShaderModule = uint64_t;
using VkPipelineCache = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;

static constexpr uint64_t VK_WHOLE_SIZE = ~0ULL;
static constexpr uint32_t VK_TRUE = 1;
static constexpr uint32_t VK_FALSE = 0;

enum VkResult : int32_t {
  VK_SUCCESS = 0,
  VK_NOT_READY = 1,
  VK_TIMEOUT = 2,
  VK_INCOMPLETE = 5,
};

enum VkStructureType : int32_t {
  VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
  VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
  VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
  VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
  VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
  VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
  VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6,
  VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
  VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
  VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
  VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
  VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
  VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
  VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
  VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
  VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES = 1000211000,
  VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 = 1000314000,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES = 1000314002,
  VK_STRUCTURE_TYPE_DEPENDENCY_INFO = 1000314003,
  VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000,
  VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR = 1000506001,
};

enum VkPhysicalDeviceType : int32_t {
  VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
  VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
  VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
  VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
  VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
};

enum VkSharingMode : int32_t { VK_SHARING_MODE_EXCLUSIVE = 0 };
enum VkDescriptorType : int32_t { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7 };
enum VkCommandBufferLevel : int32_t { VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0 };
enum VkPipelineBindPoint : int32_t { VK_PIPELINE_BIND_POINT_COMPUTE = 1 };

static constexpr VkFlags VK_QUEUE_COMPUTE_BIT = 0x00000002;
static constexpr VkFlags VK_QUEUE_TRANSFER_BIT = 0x00000004;
static constexpr VkFlags VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001;
static constexpr VkFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002;
static constexpr VkFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004;
static constexpr VkFlags VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008;
static constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001;
static constexpr VkFlags VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002;
static constexpr VkFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020;
static constexpr VkFlags VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020;
static constexpr VkFlags VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002;
static constexpr VkFlags VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001;
static constexpr VkFlags VK_FENCE_CREATE_SIGNALED_BIT = 0x00000001;

static constexpr VkFlags64 VK_PIPELINE_STAGE_2_COPY_BIT = 0x0000000100000000ULL;
static constexpr VkFlags64 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT = 0x00000800ULL;
static constexpr VkFlags64 VK_PIPELINE_STAGE_2_TRANSFER_BIT = 0x00001000ULL;
static constexpr VkFlags64 VK_ACCESS_2_SHADER_STORAGE_READ_BIT = 0x0000000200000000ULL;
static constexpr VkFlags64 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT = 0x0000000400000000ULL;
static constexpr VkFlags64 VK_ACCESS_2_TRANSFER_READ_BIT = 0x00000800ULL;
static constexpr VkFlags64 VK_ACCESS_2_TRANSFER_WRITE_BIT = 0x00001000ULL;

static constexpr int32_t VK_COMPONENT_TYPE_FLOAT16_KHR = 0;
static constexpr int32_t VK_COMPONENT_TYPE_FLOAT32_KHR = 1;
static constexpr int32_t VK_SCOPE_SUBGROUP_KHR = 3;

struct VkApplicationInfo {
  VkStructureType sType;
  const void* pNext;
  const char* pApplicationName;
  uint32_t applicationVersion;
  const char* pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  const VkApplicationInfo* pApplicationInfo;
  uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
};

struct VkExtensionProperties {
  char extensionName[256];
  uint32_t specVersion;
};

struct VkPhysicalDeviceProperties {
  uint32_t apiVersion;
  uint32_t driverVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  VkPhysicalDeviceType deviceType;
  char deviceName[256];
  uint8_t pipelineCacheUUID[16];
  uint8_t limitsAndSparse[600];  // oversized padding for VkPhysicalDeviceLimits + SparseProperties
};

struct VkPhysicalDeviceProperties2 {
  VkStructureType sType;
  void* pNext;
  VkPhysicalDeviceProperties properties;
};

struct VkPhysicalDeviceSubgroupProperties {
  VkStructureType sType;
  void* pNext;
  uint32_t subgroupSize;
  VkFlags supportedStages;
  VkFlags supportedOperations;
  VkBool32 quadOperationsInAllStages;
};

struct VkPhysicalDeviceFeatures {
  VkBool32 features[55];
};

struct VkPhysicalDeviceFeatures2 {
  VkStructureType sType;
  void* pNext;
  VkPhysicalDeviceFeatures features;
};

struct VkPhysicalDeviceShaderFloat16Int8Features {
  VkStructureType sType;
  void* pNext;
  VkBool32 shaderFloat16;
  VkBool32 shaderInt8;
};

struct VkPhysicalDevice16BitStorageFeatures {
  VkStructureType sType;
  void* pNext;
  VkBool32 storageBuffer16BitAccess;
  VkBool32 uniformAndStorageBuffer16BitAccess;
  VkBool32 storagePushConstant16;
  VkBool32 storageInputOutput16;
};

struct VkPhysicalDeviceVulkanMemoryModelFeatures {
  VkStructureType sType;
  void* pNext;
  VkBool32 vulkanMemoryModel;
  VkBool32 vulkanMemoryModelDeviceScope;
  VkBool32 vulkanMemoryModelAvailabilityVisibilityChains;
};

struct VkPhysicalDeviceSynchronization2Features {
  VkStructureType sType;
  void* pNext;
  VkBool32 synchronization2;
};

struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 cooperativeMatrix;
  VkBool32 cooperativeMatrixRobustBufferAccess;
};

struct VkCooperativeMatrixPropertiesKHR {
  VkStructureType sType;
  void* pNext;
  uint32_t MSize;
  uint32_t NSize;
  uint32_t KSize;
  int32_t AType;
  int32_t BType;
  int32_t CType;
  int32_t ResultType;
  VkBool32 saturatingAccumulation;
  int32_t scope;
};

struct VkQueueFamilyProperties {
  VkFlags queueFlags;
  uint32_t queueCount;
  uint32_t timestampValidBits;
  uint32_t minImageTransferGranularity[3];
};

struct VkMemoryType {
  VkFlags propertyFlags;
  uint32_t heapIndex;
};

struct VkMemoryHeap {
  VkDeviceSize size;
  VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
  uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount;
  VkMemoryHeap memoryHeaps[16];
};

struct VkDeviceQueueCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex;
  uint32_t queueCount;
  const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo* pQueueCreateInfos;
  uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
  const VkPhysicalDeviceFeatures* pEnabledFeatures;
};

struct VkBufferCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkDeviceSize size;
  VkFlags usage;
  VkSharingMode sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirements {
  VkDeviceSize size;
  VkDeviceSize alignment;
  uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkDeviceSize allocationSize;
  uint32_t memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  size_t codeSize;
  const uint32_t* pCode;
};

struct VkDescriptorSetLayoutBinding {
  uint32_t binding;
  VkDescriptorType descriptorType;
  uint32_t descriptorCount;
  VkFlags stageFlags;
  const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
  VkFlags stageFlags;
  uint32_t offset;
  uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  uint32_t setLayoutCount;
  const VkDescriptorSetLayout* pSetLayouts;
  uint32_t pushConstantRangeCount;
  const VkPushConstantRange* pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkFlags stage;
  VkShaderModule module;
  const char* pName;
  const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize {
  VkDescriptorType type;
  uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  uint32_t maxSets;
  uint32_t poolSizeCount;
  const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount;
  const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
  VkBuffer buffer;
  VkDeviceSize offset;
  VkDeviceSize range;
};

struct VkWriteDescriptorSet {
  VkStructureType sType;
  const void* pNext;
  VkDescriptorSet dstSet;
  uint32_t dstBinding;
  uint32_t dstArrayElement;
  uint32_t descriptorCount;
  VkDescriptorType descriptorType;
  const void* pImageInfo;
  const VkDescriptorBufferInfo* pBufferInfo;
  const void* pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkCommandPool commandPool;
  VkCommandBufferLevel level;
  uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  const void* pInheritanceInfo;
};

struct VkFenceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
};

struct VkSubmitInfo {
  VkStructureType sType;
  const void* pNext;
  uint32_t waitSemaphoreCount;
  const uint64_t* pWaitSemaphores;
  const VkFlags* pWaitDstStageMask;
  uint32_t commandBufferCount;
  const VkCommandBuffer* pCommandBuffers;
  uint32_t signalSemaphoreCount;
  const uint64_t* pSignalSemaphores;
};

struct VkBufferCopy {
  VkDeviceSize srcOffset;
  VkDeviceSize dstOffset;
  VkDeviceSize size;
};

struct VkMemoryBarrier2 {
  VkStructureType sType;
  const void* pNext;
  VkFlags64 srcStageMask;
  VkFlags64 srcAccessMask;
  VkFlags64 dstStageMask;
  VkFlags64 dstAccessMask;
};

struct VkDependencyInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags dependencyFlags;
  uint32_t memoryBarrierCount;
  const VkMemoryBarrier2* pMemoryBarriers;
  uint32_t bufferMemoryBarrierCount;
  const void* pBufferMemoryBarriers;
  uint32_t imageMemoryBarrierCount;
  const void* pImageMemoryBarriers;
};

// Dynamic Vulkan function table
struct VkApi {
  HMODULE dll = nullptr;
  using PFN_vkVoidFunction = void (*)();
  using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
  using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction (*)(VkDevice, const char*);

  PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
  PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr;

  VkResult (*createInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
  void (*destroyInstance)(VkInstance, const void*) = nullptr;
  VkResult (*enumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
  void (*getPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*) = nullptr;
  void (*getPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*) = nullptr;
  void (*getPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
  void (*getPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
  VkResult (*enumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*) = nullptr;
  VkResult (*getPhysicalDeviceCooperativeMatrixPropertiesKHR)(VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*) = nullptr;
  VkResult (*createDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
  void (*destroyDevice)(VkDevice, const void*) = nullptr;
  void (*getDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
  VkResult (*deviceWaitIdle)(VkDevice) = nullptr;

  VkResult (*createBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
  void (*destroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
  void (*getBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
  VkResult (*allocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
  void (*freeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
  VkResult (*bindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
  VkResult (*mapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
  void (*unmapMemory)(VkDevice, VkDeviceMemory) = nullptr;

  VkResult (*createShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
  void (*destroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
  VkResult (*createDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
  void (*destroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
  VkResult (*createPipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
  void (*destroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
  VkResult (*createComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
  void (*destroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
  VkResult (*createDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
  void (*destroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
  VkResult (*allocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
  void (*updateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;

  VkResult (*createCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
  void (*destroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
  VkResult (*allocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
  VkResult (*beginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
  VkResult (*endCommandBuffer)(VkCommandBuffer) = nullptr;
  VkResult (*resetCommandBuffer)(VkCommandBuffer, VkFlags) = nullptr;
  void (*cmdBindPipeline)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline) = nullptr;
  void (*cmdBindDescriptorSets)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
  void (*cmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) = nullptr;
  void (*cmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
  void (*cmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) = nullptr;
  void (*cmdPipelineBarrier2)(VkCommandBuffer, const VkDependencyInfo*) = nullptr;

  VkResult (*createFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*) = nullptr;
  void (*destroyFence)(VkDevice, VkFence, const void*) = nullptr;
  VkResult (*waitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) = nullptr;
  VkResult (*resetFences)(VkDevice, uint32_t, const VkFence*) = nullptr;
  VkResult (*queueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
  VkResult (*queueWaitIdle)(VkQueue) = nullptr;

  template <typename Fn>
  void loadInst(VkInstance inst, Fn& fn, const char* name, bool required = true) {
    fn = reinterpret_cast<Fn>(getInstanceProcAddr(inst, name));
    if (required && !fn) throw std::runtime_error(std::string("Vulkan missing instance proc: ") + name);
  }
  template <typename Fn>
  void loadDev(VkDevice dev, Fn& fn, const char* name, bool required = true) {
    fn = reinterpret_cast<Fn>(getDeviceProcAddr(dev, name));
    if (required && !fn) throw std::runtime_error(std::string("Vulkan missing device proc: ") + name);
  }

  void loadBase() {
    dll = LoadLibraryA("vulkan-1.dll");
    if (!dll) throw std::runtime_error("Failed to load vulkan-1.dll");
    getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(dll, "vkGetInstanceProcAddr"));
    if (!getInstanceProcAddr) throw std::runtime_error("Missing vkGetInstanceProcAddr");
    loadInst(nullptr, createInstance, "vkCreateInstance");
  }

  void loadInstance(VkInstance inst) {
    loadInst(inst, destroyInstance, "vkDestroyInstance");
    loadInst(inst, enumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
    loadInst(inst, getPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2");
    loadInst(inst, getPhysicalDeviceFeatures2, "vkGetPhysicalDeviceFeatures2");
    loadInst(inst, getPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties");
    loadInst(inst, getPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties");
    loadInst(inst, enumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties");
    loadInst(inst, getPhysicalDeviceCooperativeMatrixPropertiesKHR, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR", false);
    loadInst(inst, createDevice, "vkCreateDevice");
    loadInst(inst, getDeviceProcAddr, "vkGetDeviceProcAddr");
  }

  void loadDevice(VkDevice dev) {
    loadDev(dev, destroyDevice, "vkDestroyDevice");
    loadDev(dev, getDeviceQueue, "vkGetDeviceQueue");
    loadDev(dev, deviceWaitIdle, "vkDeviceWaitIdle");
    loadDev(dev, createBuffer, "vkCreateBuffer");
    loadDev(dev, destroyBuffer, "vkDestroyBuffer");
    loadDev(dev, getBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    loadDev(dev, allocateMemory, "vkAllocateMemory");
    loadDev(dev, freeMemory, "vkFreeMemory");
    loadDev(dev, bindBufferMemory, "vkBindBufferMemory");
    loadDev(dev, mapMemory, "vkMapMemory");
    loadDev(dev, unmapMemory, "vkUnmapMemory");
    loadDev(dev, createShaderModule, "vkCreateShaderModule");
    loadDev(dev, destroyShaderModule, "vkDestroyShaderModule");
    loadDev(dev, createDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    loadDev(dev, destroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    loadDev(dev, createPipelineLayout, "vkCreatePipelineLayout");
    loadDev(dev, destroyPipelineLayout, "vkDestroyPipelineLayout");
    loadDev(dev, createComputePipelines, "vkCreateComputePipelines");
    loadDev(dev, destroyPipeline, "vkDestroyPipeline");
    loadDev(dev, createDescriptorPool, "vkCreateDescriptorPool");
    loadDev(dev, destroyDescriptorPool, "vkDestroyDescriptorPool");
    loadDev(dev, allocateDescriptorSets, "vkAllocateDescriptorSets");
    loadDev(dev, updateDescriptorSets, "vkUpdateDescriptorSets");
    loadDev(dev, createCommandPool, "vkCreateCommandPool");
    loadDev(dev, destroyCommandPool, "vkDestroyCommandPool");
    loadDev(dev, allocateCommandBuffers, "vkAllocateCommandBuffers");
    loadDev(dev, beginCommandBuffer, "vkBeginCommandBuffer");
    loadDev(dev, endCommandBuffer, "vkEndCommandBuffer");
    loadDev(dev, resetCommandBuffer, "vkResetCommandBuffer");
    loadDev(dev, cmdBindPipeline, "vkCmdBindPipeline");
    loadDev(dev, cmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    loadDev(dev, cmdPushConstants, "vkCmdPushConstants");
    loadDev(dev, cmdDispatch, "vkCmdDispatch");
    loadDev(dev, cmdCopyBuffer, "vkCmdCopyBuffer");
    loadDev(dev, cmdPipelineBarrier2, "vkCmdPipelineBarrier2");
    loadDev(dev, createFence, "vkCreateFence");
    loadDev(dev, destroyFence, "vkDestroyFence");
    loadDev(dev, waitForFences, "vkWaitForFences");
    loadDev(dev, resetFences, "vkResetFences");
    loadDev(dev, queueSubmit, "vkQueueSubmit");
    loadDev(dev, queueWaitIdle, "vkQueueWaitIdle");
  }
};

inline void vkCheck(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string("Vulkan error ") + std::to_string((int)r) + " in " + what);
  }
}
