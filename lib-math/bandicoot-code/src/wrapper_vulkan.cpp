// Copyright 2025 Marcus Edel (https://kurg.org)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ------------------------------------------------------------------------


#include <complex>

#include "bandicoot_bits/config.hpp"

#undef COOT_USE_WRAPPER

#include "bandicoot_bits/compiler_setup.hpp"
#include "bandicoot_bits/include_opencl.hpp"
#include "bandicoot_bits/include_cuda.hpp"
#include "bandicoot_bits/include_vulkan.hpp"
struct fp16_shim { }; // unused in these bindings
#include "bandicoot_bits/typedef_elem.hpp"

#ifdef COOT_USE_VULKAN

#if defined(__GNUG__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wunused-parameter"
  #pragma GCC diagnostic ignored "-Wunused-variable"
  #pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  #pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#define VMA_ASSERT_LEAK(expr)
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
#if defined(__GNUG__)
  #pragma GCC diagnostic pop
#endif

namespace coot
  {
  #include "bandicoot_bits/vulkan/def_vulkan.hpp"

  extern "C"
    {



    //
    // instance and device setup
    //



    VkResult wrapper_vkCreateInstance(const VkInstanceCreateInfo* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator,
                                      VkInstance* pInstance)
      {
      return vkCreateInstance(pCreateInfo, pAllocator, pInstance);
      }



    void wrapper_vkDestroyInstance(VkInstance instance,
                                   const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyInstance(instance, pAllocator);
      }



    VkResult wrapper_vkEnumeratePhysicalDevices(VkInstance instance,
                                                uint32_t* pPhysicalDeviceCount,
                                                VkPhysicalDevice* pPhysicalDevices)
      {
      return vkEnumeratePhysicalDevices(instance, pPhysicalDeviceCount, pPhysicalDevices);
      }



    VkResult wrapper_vkEnumerateInstanceLayerProperties(uint32_t* pPropertyCount,
                                                        VkLayerProperties* pProperties)
      {
      return vkEnumerateInstanceLayerProperties(pPropertyCount, pProperties);
      }



    VkResult wrapper_vkEnumerateInstanceExtensionProperties(const char* pLayerName,
                                                            uint32_t* pPropertyCount,
                                                            VkExtensionProperties* pProperties)
      {
      return vkEnumerateInstanceExtensionProperties(pLayerName, pPropertyCount, pProperties);
      }



    void wrapper_vkGetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice,
                                             VkPhysicalDeviceFeatures* pFeatures)
      {
      vkGetPhysicalDeviceFeatures(physicalDevice, pFeatures);
      }



    void wrapper_vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice physicalDevice,
                                                     VkPhysicalDeviceMemoryProperties* pMemoryProperties)
      {
      vkGetPhysicalDeviceMemoryProperties(physicalDevice, pMemoryProperties);
      }



    void wrapper_vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice physicalDevice,
                                                          uint32_t* pQueueFamilyPropertyCount,
                                                          VkQueueFamilyProperties* pQueueFamilyProperties)
      {
      vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, pQueueFamilyPropertyCount, pQueueFamilyProperties);
      }



    VkResult wrapper_vkCreateDevice(VkPhysicalDevice physicalDevice,
                                    const VkDeviceCreateInfo* pCreateInfo,
                                    const VkAllocationCallbacks* pAllocator,
                                    VkDevice* pDevice)
      {
      return vkCreateDevice(physicalDevice, pCreateInfo, pAllocator, pDevice);
      }



    void wrapper_vkDestroyDevice(VkDevice device,
                                 const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyDevice(device, pAllocator);
      }



    void wrapper_vkGetDeviceQueue(VkDevice device,
                                  uint32_t queueFamilyIndex,
                                  uint32_t queueIndex,
                                  VkQueue* pQueue)
      {
      vkGetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
      }



    PFN_vkVoidFunction wrapper_vkGetInstanceProcAddr(VkInstance instance,
                                                     const char* pName)
      {
      return vkGetInstanceProcAddr(instance, pName);
      }



    PFN_vkVoidFunction wrapper_vkGetDeviceProcAddr(VkDevice device,
                                                   const char* pName)
      {
      return vkGetDeviceProcAddr(device, pName);
      }



    //
    // command pool and command buffer
    //



    VkResult wrapper_vkCreateCommandPool(VkDevice device,
                                         const VkCommandPoolCreateInfo* pCreateInfo,
                                         const VkAllocationCallbacks* pAllocator,
                                         VkCommandPool* pCommandPool)
      {
      return vkCreateCommandPool(device, pCreateInfo, pAllocator, pCommandPool);
      }



    void wrapper_vkDestroyCommandPool(VkDevice device,
                                      VkCommandPool commandPool,
                                      const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyCommandPool(device, commandPool, pAllocator);
      }



    VkResult wrapper_vkAllocateCommandBuffers(VkDevice device,
                                              const VkCommandBufferAllocateInfo* pAllocateInfo,
                                              VkCommandBuffer* pCommandBuffers)
      {
      return vkAllocateCommandBuffers(device, pAllocateInfo, pCommandBuffers);
      }



    void wrapper_vkFreeCommandBuffers(VkDevice device,
                                      VkCommandPool commandPool,
                                      uint32_t commandBufferCount,
                                      const VkCommandBuffer* pCommandBuffers)
      {
      vkFreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
      }



    VkResult wrapper_vkBeginCommandBuffer(VkCommandBuffer commandBuffer,
                                          const VkCommandBufferBeginInfo* pBeginInfo)
      {
      return vkBeginCommandBuffer(commandBuffer, pBeginInfo);
      }



    VkResult wrapper_vkEndCommandBuffer(VkCommandBuffer commandBuffer)
      {
      return vkEndCommandBuffer(commandBuffer);
      }



    //
    // descriptor pool and descriptor sets
    //



    VkResult wrapper_vkCreateDescriptorPool(VkDevice device,
                                            const VkDescriptorPoolCreateInfo* pCreateInfo,
                                            const VkAllocationCallbacks* pAllocator,
                                            VkDescriptorPool* pDescriptorPool)
      {
      return vkCreateDescriptorPool(device, pCreateInfo, pAllocator, pDescriptorPool);
      }



    void wrapper_vkDestroyDescriptorPool(VkDevice device,
                                         VkDescriptorPool descriptorPool,
                                         const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyDescriptorPool(device, descriptorPool, pAllocator);
      }



    VkResult wrapper_vkCreateDescriptorSetLayout(VkDevice device,
                                                 const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
                                                 const VkAllocationCallbacks* pAllocator,
                                                 VkDescriptorSetLayout* pSetLayout)
      {
      return vkCreateDescriptorSetLayout(device, pCreateInfo, pAllocator, pSetLayout);
      }



    void wrapper_vkDestroyDescriptorSetLayout(VkDevice device,
                                              VkDescriptorSetLayout descriptorSetLayout,
                                              const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyDescriptorSetLayout(device, descriptorSetLayout, pAllocator);
      }



    VkResult wrapper_vkAllocateDescriptorSets(VkDevice device,
                                              const VkDescriptorSetAllocateInfo* pAllocateInfo,
                                              VkDescriptorSet* pDescriptorSets)
      {
      return vkAllocateDescriptorSets(device, pAllocateInfo, pDescriptorSets);
      }



    VkResult wrapper_vkResetDescriptorPool(VkDevice device,
                                           VkDescriptorPool descriptorPool,
                                           VkDescriptorPoolResetFlags flags)
      {
      return vkResetDescriptorPool(device, descriptorPool, flags);
      }



    void wrapper_vkUpdateDescriptorSets(VkDevice device,
                                        uint32_t descriptorWriteCount,
                                        const VkWriteDescriptorSet* pDescriptorWrites,
                                        uint32_t descriptorCopyCount,
                                        const VkCopyDescriptorSet* pDescriptorCopies)
      {
      vkUpdateDescriptorSets(device, descriptorWriteCount, pDescriptorWrites, descriptorCopyCount, pDescriptorCopies);
      }



    //
    // pipeline
    //



    VkResult wrapper_vkCreateShaderModule(VkDevice device,
                                          const VkShaderModuleCreateInfo* pCreateInfo,
                                          const VkAllocationCallbacks* pAllocator,
                                          VkShaderModule* pShaderModule)
      {
      return vkCreateShaderModule(device, pCreateInfo, pAllocator, pShaderModule);
      }



    void wrapper_vkDestroyShaderModule(VkDevice device,
                                       VkShaderModule shaderModule,
                                       const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyShaderModule(device, shaderModule, pAllocator);
      }



    VkResult wrapper_vkCreatePipelineLayout(VkDevice device,
                                            const VkPipelineLayoutCreateInfo* pCreateInfo,
                                            const VkAllocationCallbacks* pAllocator,
                                            VkPipelineLayout* pPipelineLayout)
      {
      return vkCreatePipelineLayout(device, pCreateInfo, pAllocator, pPipelineLayout);
      }



    void wrapper_vkDestroyPipelineLayout(VkDevice device,
                                         VkPipelineLayout pipelineLayout,
                                         const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyPipelineLayout(device, pipelineLayout, pAllocator);
      }



    VkResult wrapper_vkCreateComputePipelines(VkDevice device,
                                              VkPipelineCache pipelineCache,
                                              uint32_t createInfoCount,
                                              const VkComputePipelineCreateInfo* pCreateInfos,
                                              const VkAllocationCallbacks* pAllocator,
                                              VkPipeline* pPipelines)
      {
      return vkCreateComputePipelines(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator, pPipelines);
      }



    void wrapper_vkDestroyPipeline(VkDevice device,
                                   VkPipeline pipeline,
                                   const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyPipeline(device, pipeline, pAllocator);
      }



    //
    // memory
    //



    VkResult wrapper_vkCreateBuffer(VkDevice device,
                                    const VkBufferCreateInfo* pCreateInfo,
                                    const VkAllocationCallbacks* pAllocator,
                                    VkBuffer* pBuffer)
      {
      return vkCreateBuffer(device, pCreateInfo, pAllocator, pBuffer);
      }



    void wrapper_vkDestroyBuffer(VkDevice device,
                                 VkBuffer buffer,
                                 const VkAllocationCallbacks* pAllocator)
      {
      vkDestroyBuffer(device, buffer, pAllocator);
      }



    VkResult wrapper_vkAllocateMemory(VkDevice device,
                                      const VkMemoryAllocateInfo* pAllocateInfo,
                                      const VkAllocationCallbacks* pAllocator,
                                      VkDeviceMemory* pMemory)
      {
      return vkAllocateMemory(device, pAllocateInfo, pAllocator, pMemory);
      }



    void wrapper_vkFreeMemory(VkDevice device,
                              VkDeviceMemory memory,
                              const VkAllocationCallbacks* pAllocator)
      {
      vkFreeMemory(device, memory, pAllocator);
      }



    VkResult wrapper_vkBindBufferMemory(VkDevice device,
                                        VkBuffer buffer,
                                        VkDeviceMemory memory,
                                        VkDeviceSize memoryOffset)
      {
      return vkBindBufferMemory(device, buffer, memory, memoryOffset);
      }



    void wrapper_vkGetBufferMemoryRequirements(VkDevice device,
                                               VkBuffer buffer,
                                               VkMemoryRequirements* pMemoryRequirements)
      {
      vkGetBufferMemoryRequirements(device, buffer, pMemoryRequirements);
      }



    VkResult wrapper_vkMapMemory(VkDevice device,
                                 VkDeviceMemory memory,
                                 VkDeviceSize offset,
                                 VkDeviceSize size,
                                 VkMemoryMapFlags flags,
                                 void** ppData)
      {
      return vkMapMemory(device, memory, offset, size, flags, ppData);
      }



    void wrapper_vkUnmapMemory(VkDevice device,
                                VkDeviceMemory memory)
      {
      vkUnmapMemory(device, memory);
      }



    //
    // vulkan memory allocator
    //



    VkResult wrapper_vmaCreateAllocator(const VmaAllocatorCreateInfo* pCreateInfo,
                                        VmaAllocator* pAllocator)
      {
      return vmaCreateAllocator(pCreateInfo, pAllocator);
      }



    void wrapper_vmaDestroyAllocator(VmaAllocator allocator)
      {
      vmaDestroyAllocator(allocator);
      }



    VkResult wrapper_vmaCreateBuffer(VmaAllocator allocator,
                                     const VkBufferCreateInfo* pBufferCreateInfo,
                                     const VmaAllocationCreateInfo* pAllocationCreateInfo,
                                     VkBuffer* pBuffer,
                                     VmaAllocation* pAllocation,
                                     VmaAllocationInfo* pAllocationInfo)
      {
      return vmaCreateBuffer(allocator, pBufferCreateInfo, pAllocationCreateInfo, pBuffer, pAllocation, pAllocationInfo);
      }



    void wrapper_vmaDestroyBuffer(VmaAllocator allocator,
                                  VkBuffer buffer,
                                  VmaAllocation allocation)
      {
      vmaDestroyBuffer(allocator, buffer, allocation);
      }



    void wrapper_vmaGetAllocationMemoryProperties(VmaAllocator allocator,
                                                  VmaAllocation allocation,
                                                  VkMemoryPropertyFlags* pFlags)
      {
      vmaGetAllocationMemoryProperties(allocator, allocation, pFlags);
      }



    VkResult wrapper_vmaFlushAllocation(VmaAllocator allocator,
                                        VmaAllocation allocation,
                                        VkDeviceSize offset,
                                        VkDeviceSize size)
      {
      return vmaFlushAllocation(allocator, allocation, offset, size);
      }



    VkResult wrapper_vmaInvalidateAllocation(VmaAllocator allocator,
                                             VmaAllocation allocation,
                                             VkDeviceSize offset,
                                             VkDeviceSize size)
      {
      return vmaInvalidateAllocation(allocator, allocation, offset, size);
      }



    //
    // command recording
    //



    void wrapper_vkCmdBindPipeline(VkCommandBuffer commandBuffer,
                                   VkPipelineBindPoint pipelineBindPoint,
                                   VkPipeline pipeline)
      {
      vkCmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
      }



    void wrapper_vkCmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                                         VkPipelineBindPoint pipelineBindPoint,
                                         VkPipelineLayout layout,
                                         uint32_t firstSet,
                                         uint32_t descriptorSetCount,
                                         const VkDescriptorSet* pDescriptorSets,
                                         uint32_t dynamicOffsetCount,
                                         const uint32_t* pDynamicOffsets)
      {
      vkCmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount, pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);
      }



    void wrapper_vkCmdPushConstants(VkCommandBuffer commandBuffer,
                                    VkPipelineLayout layout,
                                    VkShaderStageFlags stageFlags,
                                    uint32_t offset,
                                    uint32_t size,
                                    const void* pValues)
      {
      vkCmdPushConstants(commandBuffer, layout, stageFlags, offset, size, pValues);
      }



    void wrapper_vkCmdDispatch(VkCommandBuffer commandBuffer,
                               uint32_t groupCountX,
                               uint32_t groupCountY,
                               uint32_t groupCountZ)
      {
      vkCmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
      }



    void wrapper_vkCmdCopyBuffer(VkCommandBuffer commandBuffer,
                                 VkBuffer srcBuffer,
                                 VkBuffer dstBuffer,
                                 uint32_t regionCount,
                                 const VkBufferCopy* pRegions)
      {
      vkCmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, regionCount, pRegions);
      }



    //
    // synchronisation
    //



    VkResult wrapper_vkQueueSubmit(VkQueue queue,
                                   uint32_t submitCount,
                                   const VkSubmitInfo* pSubmits,
                                   VkFence fence)
      {
      return vkQueueSubmit(queue, submitCount, pSubmits, fence);
      }



    VkResult wrapper_vkQueueWaitIdle(VkQueue queue)
      {
      return vkQueueWaitIdle(queue);
      }



    VkResult wrapper_vkDeviceWaitIdle(VkDevice device)
      {
      return vkDeviceWaitIdle(device);
      }



    } // extern "C"
  } // namespace coot

#endif


#if defined(COOT_USE_SHADERC)

#include <shaderc/shaderc.h>

namespace coot
  {
  extern "C"
    {


    shaderc_compiler_t wrapper_shaderc_compiler_initialize(void)
      {
      return shaderc_compiler_initialize();
      }



    void wrapper_shaderc_compiler_release(shaderc_compiler_t compiler)
      {
      shaderc_compiler_release(compiler);
      }



    shaderc_compile_options_t wrapper_shaderc_compile_options_initialize(void)
      {
      return shaderc_compile_options_initialize();
      }



    void wrapper_shaderc_compile_options_release(shaderc_compile_options_t options)
      {
      shaderc_compile_options_release(options);
      }



    void wrapper_shaderc_compile_options_add_macro_definition(
        shaderc_compile_options_t options,
        const char* name, size_t name_length,
        const char* value, size_t value_length)
      {
      shaderc_compile_options_add_macro_definition(options, name, name_length, value, value_length);
      }



    void wrapper_shaderc_compile_options_set_optimization_level(
        shaderc_compile_options_t options, shaderc_optimization_level level)
      {
      shaderc_compile_options_set_optimization_level(options, level);
      }



    void wrapper_shaderc_compile_options_set_target_env(
        shaderc_compile_options_t options,
        shaderc_target_env target,
        uint32_t version)
      {
      shaderc_compile_options_set_target_env(options, target, version);
      }



    shaderc_compilation_result_t wrapper_shaderc_compile_into_spv(
        const shaderc_compiler_t compiler, const char* source_text,
        size_t source_text_size, shaderc_shader_kind shader_kind,
        const char* input_file_name, const char* entry_point_name,
        const shaderc_compile_options_t additional_options)
      {
      return shaderc_compile_into_spv(compiler, source_text, source_text_size,
                                      shader_kind, input_file_name, entry_point_name,
                                      additional_options);
      }



    void wrapper_shaderc_result_release(shaderc_compilation_result_t result)
      {
      shaderc_result_release(result);
      }



    size_t wrapper_shaderc_result_get_length(const shaderc_compilation_result_t result)
      {
      return shaderc_result_get_length(result);
      }



    shaderc_compilation_status wrapper_shaderc_result_get_compilation_status(
        const shaderc_compilation_result_t result)
      {
      return shaderc_result_get_compilation_status(result);
      }



    const char* wrapper_shaderc_result_get_bytes(const shaderc_compilation_result_t result)
      {
      return shaderc_result_get_bytes(result);
      }



    const char* wrapper_shaderc_result_get_error_message(
        const shaderc_compilation_result_t result)
      {
      return shaderc_result_get_error_message(result);
      }



    } // extern "C"
  } // namespace coot

#endif
