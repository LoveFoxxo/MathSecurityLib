// Copyright 2026 Marcus Edel (http://www.kurg.org)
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



inline
runtime_t::runtime_t()
  {
  }



inline
runtime_t::~runtime_t()
  {
  coot_debug_sigprint_this(this);

  internal_cleanup();

  valid = false;
  }



inline
runtime_t::cleanup_guard::~cleanup_guard()
  {
  get_rt().vk_rt.internal_cleanup();
  }



inline
void
runtime_t::internal_cleanup()
  {
  coot_debug_sigprint();

  if (valid == false)
    {
    return;
    }

  if (device != VK_NULL_HANDLE)
    {
    coot_wrapper(vkDeviceWaitIdle)(device);
    }

  for (auto& entry : pipelines)
    {
    pipeline_t& p = entry.second;
    if (p.pipeline != VK_NULL_HANDLE) { coot_wrapper(vkDestroyPipeline)(device, p.pipeline, nullptr); }
    if (p.layout != VK_NULL_HANDLE) { coot_wrapper(vkDestroyPipelineLayout)(device, p.layout, nullptr); }
    if (p.set_layout != VK_NULL_HANDLE) { coot_wrapper(vkDestroyDescriptorSetLayout)(device, p.set_layout, nullptr); }
    if (p.shader != VK_NULL_HANDLE) { coot_wrapper(vkDestroyShaderModule)(device, p.shader, nullptr); }

    p.pipeline = VK_NULL_HANDLE;
    p.layout = VK_NULL_HANDLE;
    p.set_layout = VK_NULL_HANDLE;
    p.shader = VK_NULL_HANDLE;
    }

  pipelines.clear();

  if (descriptor_pool != VK_NULL_HANDLE) { coot_wrapper(vkDestroyDescriptorPool)(device, descriptor_pool, nullptr); }
  if (command_pool != VK_NULL_HANDLE) { coot_wrapper(vkDestroyCommandPool)(device, command_pool, nullptr); }
  if (staging_buffer != VK_NULL_HANDLE) { coot_wrapper(vmaDestroyBuffer)(allocator, staging_buffer, staging_allocation); }
  if (dummy_buffer != VK_NULL_HANDLE) { coot_wrapper(vmaDestroyBuffer)(allocator, dummy_buffer, dummy_allocation); }
  if (allocator != VK_NULL_HANDLE) { coot_wrapper(vmaDestroyAllocator)(allocator); }
  if (device != VK_NULL_HANDLE) { coot_wrapper(vkDestroyDevice)(device, nullptr); }
  if (debug_messenger != VK_NULL_HANDLE)
    {
    auto destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        coot_wrapper(vkGetInstanceProcAddr)(instance, "vkDestroyDebugUtilsMessengerEXT"));
    if (destroy_messenger)
      {
      destroy_messenger(instance, debug_messenger, nullptr);
      }
    }
  if (instance != VK_NULL_HANDLE) { coot_wrapper(vkDestroyInstance)(instance, nullptr); }

  descriptor_pool = VK_NULL_HANDLE;
  command_pool = VK_NULL_HANDLE;
  staging_buffer = VK_NULL_HANDLE;
  staging_allocation = VK_NULL_HANDLE;
  staging_mapped = nullptr;
  dummy_buffer = VK_NULL_HANDLE;
  dummy_allocation = VK_NULL_HANDLE;
  allocator = VK_NULL_HANDLE;
  device = VK_NULL_HANDLE;
  instance = VK_NULL_HANDLE;
  debug_messenger = VK_NULL_HANDLE;
  physical_device = VK_NULL_HANDLE;
  queue = VK_NULL_HANDLE;

  valid = false;
  }


inline
bool
runtime_t::init(const bool /* manual_selection */, const uword wanted_platform, const uword wanted_device, const bool print_info)
  {
  coot_debug_sigprint();
  coot_ignore(wanted_platform);

  valid = false;

  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = "bandicoot";
  app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
  app_info.pEngineName = "bandicoot";
  app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
  app_info.apiVersion = VK_API_VERSION_1_1;

  const char* validation_env = std::getenv("COOT_VULKAN_VALIDATION");
  validation_enabled = (validation_env != nullptr && validation_env[0] != '\0');

  std::vector<const char*> enabled_layers;
  std::vector<const char*> enabled_extensions;

  if (validation_enabled)
    {
    const char* validation_layer = "VK_LAYER_KHRONOS_validation";

    uint32_t layer_count = 0;
    coot_wrapper(vkEnumerateInstanceLayerProperties)(&layer_count, nullptr);
    std::vector<VkLayerProperties> layers(layer_count);
    coot_wrapper(vkEnumerateInstanceLayerProperties)(&layer_count, layers.data());

    bool has_validation = false;
    for (const auto& layer : layers)
      {
      if (std::strcmp(layer.layerName, validation_layer) == 0)
        {
        has_validation = true;
        break;
        }
      }

    if (has_validation)
      {
      enabled_layers.push_back(validation_layer);

      uint32_t ext_count = 0;
      coot_wrapper(vkEnumerateInstanceExtensionProperties)(nullptr, &ext_count, nullptr);
      std::vector<VkExtensionProperties> exts(ext_count);
      coot_wrapper(vkEnumerateInstanceExtensionProperties)(nullptr, &ext_count, exts.data());

      for (const auto& ext : exts)
        {
        if (std::strcmp(ext.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0)
          {
          enabled_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
          break;
          }
        }
      }
    }

  VkInstanceCreateInfo instance_info{};
  instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instance_info.pApplicationInfo = &app_info;
  instance_info.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
  instance_info.ppEnabledLayerNames = enabled_layers.empty() ? nullptr : enabled_layers.data();
  instance_info.enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size());
  instance_info.ppEnabledExtensionNames = enabled_extensions.empty() ? nullptr : enabled_extensions.data();

  VkResult result = coot_wrapper(vkCreateInstance)(&instance_info, nullptr, &instance);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vkCreateInstance() failed");

  if (!enabled_layers.empty())
    {
    auto create_messenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        coot_wrapper(vkGetInstanceProcAddr)(instance, "vkCreateDebugUtilsMessengerEXT"));
    if (create_messenger)
      {
      VkDebugUtilsMessengerCreateInfoEXT dbg_info{};
      dbg_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
      dbg_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
      dbg_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
      dbg_info.pfnUserCallback = [](VkDebugUtilsMessageSeverityFlagBitsEXT,
                                    VkDebugUtilsMessageTypeFlagsEXT,
                                    const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
                                    void*) -> VkBool32
        {
        std::cerr << "Vulkan validation: " << callback_data->pMessage << std::endl;
        return VK_FALSE;
        };

      create_messenger(instance, &dbg_info, nullptr, &debug_messenger);
      }
    }

  uint32_t device_count = 0;
  result = coot_wrapper(vkEnumeratePhysicalDevices)(instance, &device_count, nullptr);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vkEnumeratePhysicalDevices() failed");
  coot_check_runtime_error((device_count == 0), "coot::vulkan::runtime_t::init(): no Vulkan devices found");

  std::vector<VkPhysicalDevice> devices(device_count);
  result = coot_wrapper(vkEnumeratePhysicalDevices)(instance, &device_count, devices.data());
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vkEnumeratePhysicalDevices() failed");

  coot_check_runtime_error((wanted_device >= device_count), "coot::vulkan::runtime_t::init(): invalid wanted_device");
  physical_device = devices[wanted_device];

  uint32_t queue_family_count = 0;
  coot_wrapper(vkGetPhysicalDeviceQueueFamilyProperties)(physical_device, &queue_family_count, nullptr);
  std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
  coot_wrapper(vkGetPhysicalDeviceQueueFamilyProperties)(physical_device, &queue_family_count, queue_families.data());

  bool found_compute = false;
  for (uint32_t i = 0; i < queue_family_count; ++i)
    {
    if (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
      {
      queue_family_index = i;
      found_compute = true;
      break;
      }
    }
  coot_check_runtime_error((found_compute == false), "coot::vulkan::runtime_t::init(): no compute-capable queue found");

  VkPhysicalDeviceShaderFloat16Int8Features f16i8_query{};
  f16i8_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

  VkPhysicalDevice8BitStorageFeatures storage8_query{};
  storage8_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
  storage8_query.pNext = &f16i8_query;

  VkPhysicalDevice16BitStorageFeatures storage16_query{};
  storage16_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  storage16_query.pNext = &storage8_query;

  VkPhysicalDeviceFeatures2 features2{};
  features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features2.pNext = &storage16_query;

  PFN_vkGetPhysicalDeviceFeatures2 fn_features2 =
      (PFN_vkGetPhysicalDeviceFeatures2) coot_wrapper(vkGetInstanceProcAddr)(instance, "vkGetPhysicalDeviceFeatures2");

  if (fn_features2 != nullptr)
    {
    fn_features2(physical_device, &features2);
    }
  else
    {
    coot_wrapper(vkGetPhysicalDeviceFeatures)(physical_device, &features2.features);
    }

  const VkPhysicalDeviceFeatures& features = features2.features;
  supports_int64 = features.shaderInt64 == VK_TRUE;
  supports_fp64  = features.shaderFloat64 == VK_TRUE;
  supports_int8  = (f16i8_query.shaderInt8 == VK_TRUE) && (storage8_query.storageBuffer8BitAccess == VK_TRUE);
  supports_int16 = (features.shaderInt16 == VK_TRUE) && (storage16_query.storageBuffer16BitAccess == VK_TRUE);

  VkPhysicalDeviceShaderFloat16Int8Features f16i8_en{};
  f16i8_en.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  f16i8_en.shaderInt8 = supports_int8 ? VK_TRUE : VK_FALSE;

  VkPhysicalDevice8BitStorageFeatures storage8_en{};
  storage8_en.sType                   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
  storage8_en.storageBuffer8BitAccess = supports_int8 ? VK_TRUE : VK_FALSE;
  storage8_en.pNext                   = &f16i8_en;

  VkPhysicalDevice16BitStorageFeatures storage16_en{};
  storage16_en.sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  storage16_en.storageBuffer16BitAccess = supports_int16 ? VK_TRUE : VK_FALSE;
  storage16_en.pNext                    = &storage8_en;

  VkPhysicalDeviceFeatures2 enabled_features2{};
  enabled_features2.sType                  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  enabled_features2.pNext                  = &storage16_en;
  enabled_features2.features.shaderInt64   = supports_int64 ? VK_TRUE : VK_FALSE;
  enabled_features2.features.shaderFloat64 = supports_fp64  ? VK_TRUE : VK_FALSE;
  enabled_features2.features.shaderInt16   = supports_int16 ? VK_TRUE : VK_FALSE;

  float queue_priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info{};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = queue_family_index;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &queue_priority;

  VkDeviceCreateInfo device_info{};
  device_info.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  device_info.queueCreateInfoCount = 1;
  device_info.pQueueCreateInfos    = &queue_info;
  device_info.pNext                = &enabled_features2;
  device_info.pEnabledFeatures     = nullptr;

  result = coot_wrapper(vkCreateDevice)(physical_device, &device_info, nullptr, &device);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vkCreateDevice() failed");

  coot_wrapper(vkGetDeviceQueue)(device, queue_family_index, 0, &queue);

  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.queueFamilyIndex = queue_family_index;
  pool_info.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

  result = coot_wrapper(vkCreateCommandPool)(device, &pool_info, nullptr, &command_pool);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vkCreateCommandPool() failed");

  VkDescriptorPoolSize pool_size{};
  pool_size.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = 128;

  VkDescriptorPoolCreateInfo pool_create{};
  pool_create.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_create.poolSizeCount = 1;
  pool_create.pPoolSizes    = &pool_size;
  pool_create.maxSets       = 128;

  result = coot_wrapper(vkCreateDescriptorPool)(device, &pool_create, nullptr, &descriptor_pool);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vkCreateDescriptorPool() failed");

  if (print_info)
    {
    std::cout << "coot::vulkan::runtime_t::init(): using Vulkan device " << wanted_device << std::endl;
    }

  {
  VmaVulkanFunctions vk_functions{};
  vk_functions.vkGetInstanceProcAddr = coot_wrapper(vkGetInstanceProcAddr);
  vk_functions.vkGetDeviceProcAddr   = coot_wrapper(vkGetDeviceProcAddr);

  VmaAllocatorCreateInfo allocator_info{};
  allocator_info.vulkanApiVersion = app_info.apiVersion;
  allocator_info.physicalDevice   = physical_device;
  allocator_info.device           = device;
  allocator_info.instance         = instance;
  allocator_info.pVulkanFunctions = &vk_functions;

  result = coot_wrapper(vmaCreateAllocator)(&allocator_info, &allocator);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vmaCreateAllocator() failed");
  }

  {
  VkBufferCreateInfo staging_info{};
  staging_info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  staging_info.size        = staging_bytes;
  staging_info.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  staging_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo staging_alloc{};
  staging_alloc.usage         = VMA_MEMORY_USAGE_AUTO;
  staging_alloc.flags         = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
  staging_alloc.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

  VmaAllocationInfo staging_alloc_info{};
  result = coot_wrapper(vmaCreateBuffer)(allocator, &staging_info, &staging_alloc, &staging_buffer, &staging_allocation, &staging_alloc_info);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vmaCreateBuffer() for staging buffer failed");

  staging_mapped = staging_alloc_info.pMappedData;
  }

  {
  VkBufferCreateInfo dummy_info{};
  dummy_info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  dummy_info.size        = 64;
  dummy_info.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  dummy_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo dummy_alloc{};
  dummy_alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

  result = coot_wrapper(vmaCreateBuffer)(allocator, &dummy_info, &dummy_alloc, &dummy_buffer, &dummy_allocation, nullptr);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::init(): vmaCreateBuffer() for dummy buffer failed");
  }

  valid = true;

  // The driver registers its own teardown handlers inside vkCreateInstance();
  // this static is constructed after that, so its destructor runs first.
  // See https://github.com/KhronosGroup/Vulkan-Docs/issues/2110 for details.
  static cleanup_guard guard;
  (void) guard;

  return true;
  }


inline
VkCommandBuffer
runtime_t::begin_commands() const
  {
  VkCommandBufferAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc_info.commandPool = command_pool;
  alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc_info.commandBufferCount = 1;

  VkCommandBuffer command_buffer;
  VkResult result = coot_wrapper(vkAllocateCommandBuffers)(device, &alloc_info, &command_buffer);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::begin_commands(): vkAllocateCommandBuffers() failed");

  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

  result = coot_wrapper(vkBeginCommandBuffer)(command_buffer, &begin_info);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::begin_commands(): vkBeginCommandBuffer() failed");

  return command_buffer;
  }


inline
void
runtime_t::end_commands(VkCommandBuffer cmd) const
  {
  VkResult result = coot_wrapper(vkEndCommandBuffer)(cmd);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::end_commands(): vkEndCommandBuffer() failed");

  VkSubmitInfo submit_info{};
  submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit_info.commandBufferCount = 1;
  submit_info.pCommandBuffers = &cmd;

  result = coot_wrapper(vkQueueSubmit)(queue, 1, &submit_info, VK_NULL_HANDLE);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::end_commands(): vkQueueSubmit() failed");
  result = coot_wrapper(vkQueueWaitIdle)(queue);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::end_commands(): vkQueueWaitIdle() failed");

  coot_wrapper(vkFreeCommandBuffers)(device, command_pool, 1, &cmd);
  }



inline
void
runtime_t::set_rng_seed(const u64 seed)
  {
  coot_debug_sigprint();

  rng_seed = seed;
  rng_counter = 0;
  }



inline
u64
runtime_t::next_rng_seed()
  {
  ++rng_counter;
  return rng_seed + (rng_counter * 0x9E3779B97F4A7C15ULL);
  }



inline
void
runtime_t::synchronise()
  {
  coot_wrapper(vkQueueWaitIdle)(queue);
  }



inline
void
runtime_t::copy_to_device(const coot_vk_mem& dest, const VkDeviceSize dest_byte_offset, const void* src, const VkDeviceSize n_bytes)
  {
  coot_debug_sigprint();

  const char* src_ptr = reinterpret_cast<const char*>(src);

  if (dest.mapped != nullptr && (dest.host_cached || n_bytes <= direct_write_max_bytes))
    {
    std::memcpy(reinterpret_cast<char*>(dest.mapped) + dest_byte_offset, src_ptr, size_t(n_bytes));
    coot_wrapper(vmaFlushAllocation)(allocator, dest.allocation, dest_byte_offset, n_bytes);
    return;
    }

  VkDeviceSize done = 0;
  while (done < n_bytes)
    {
    const VkDeviceSize chunk = std::min(n_bytes - done, staging_bytes);

    std::memcpy(staging_mapped, src_ptr + done, size_t(chunk));

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = dest_byte_offset + done;
    region.size      = chunk;

    VkCommandBuffer cmd = begin_commands();
    coot_wrapper(vkCmdCopyBuffer)(cmd, staging_buffer, dest.buffer, 1, &region);
    end_commands(cmd);

    done += chunk;
    }
  }



inline
void
runtime_t::copy_from_device(void* dest, const coot_vk_mem& src, const VkDeviceSize src_byte_offset, const VkDeviceSize n_bytes)
  {
  coot_debug_sigprint();

  char* dest_ptr = reinterpret_cast<char*>(dest);

  if (src.mapped != nullptr && (src.host_cached || n_bytes <= direct_read_max_bytes))
    {
    coot_wrapper(vmaInvalidateAllocation)(allocator, src.allocation, src_byte_offset, n_bytes);
    std::memcpy(dest_ptr, reinterpret_cast<const char*>(src.mapped) + src_byte_offset, size_t(n_bytes));
    return;
    }

  VkDeviceSize done = 0;
  while (done < n_bytes)
    {
    const VkDeviceSize chunk = std::min(n_bytes - done, staging_bytes);

    VkBufferCopy region{};
    region.srcOffset = src_byte_offset + done;
    region.dstOffset = 0;
    region.size      = chunk;

    VkCommandBuffer cmd = begin_commands();
    coot_wrapper(vkCmdCopyBuffer)(cmd, src.buffer, staging_buffer, 1, &region);
    end_commands(cmd);

    std::memcpy(dest_ptr + done, staging_mapped, size_t(chunk));

    done += chunk;
    }
  }



inline
void
runtime_t::copy_to_device_2d(const coot_vk_mem& dest, const VkDeviceSize dest_byte_offset, const VkDeviceSize dest_ld_bytes, const void* src, const VkDeviceSize src_ld_bytes, const VkDeviceSize col_bytes, const uword n_cols)
  {
  coot_debug_sigprint();

  if (col_bytes == 0 || n_cols == 0)
    {
    return;
    }

  if (col_bytes == src_ld_bytes && col_bytes == dest_ld_bytes)
    {
    copy_to_device(dest, dest_byte_offset, src, col_bytes * n_cols);
    return;
    }

  const char* src_ptr = reinterpret_cast<const char*>(src);

  if (dest.mapped != nullptr && (dest.host_cached || col_bytes * n_cols <= direct_write_max_bytes))
    {
    char* dest_ptr = reinterpret_cast<char*>(dest.mapped) + dest_byte_offset;
    for (uword col = 0; col < n_cols; ++col)
      {
      std::memcpy(dest_ptr + col * dest_ld_bytes, src_ptr + col * src_ld_bytes, size_t(col_bytes));
      }
    coot_wrapper(vmaFlushAllocation)(allocator, dest.allocation, dest_byte_offset, (n_cols - 1) * dest_ld_bytes + col_bytes);
    return;
    }

  if (col_bytes > staging_bytes)
    {
    for (uword col = 0; col < n_cols; ++col)
      {
      copy_to_device(dest, dest_byte_offset + col * dest_ld_bytes, src_ptr + col * src_ld_bytes, col_bytes);
      }
    return;
    }

  const uword cols_per_batch = std::min(uword(staging_bytes / col_bytes), max_copy_regions);
  std::vector<VkBufferCopy> regions(cols_per_batch);

  uword col = 0;
  while (col < n_cols)
    {
    const uword batch = std::min(cols_per_batch, n_cols - col);

    for (uword i = 0; i < batch; ++i)
      {
      std::memcpy(reinterpret_cast<char*>(staging_mapped) + i * col_bytes, src_ptr + (col + i) * src_ld_bytes, size_t(col_bytes));

      regions[i].srcOffset = i * col_bytes;
      regions[i].dstOffset = dest_byte_offset + (col + i) * dest_ld_bytes;
      regions[i].size      = col_bytes;
      }

    VkCommandBuffer cmd = begin_commands();
    coot_wrapper(vkCmdCopyBuffer)(cmd, staging_buffer, dest.buffer, (uint32_t) batch, regions.data());
    end_commands(cmd);

    col += batch;
    }
  }



inline
void
runtime_t::copy_from_device_2d(void* dest, const VkDeviceSize dest_ld_bytes, const coot_vk_mem& src, const VkDeviceSize src_byte_offset, const VkDeviceSize src_ld_bytes, const VkDeviceSize col_bytes, const uword n_cols)
  {
  coot_debug_sigprint();

  if (col_bytes == 0 || n_cols == 0)
    {
    return;
    }

  if (col_bytes == src_ld_bytes && col_bytes == dest_ld_bytes)
    {
    copy_from_device(dest, src, src_byte_offset, col_bytes * n_cols);
    return;
    }

  char* dest_ptr = reinterpret_cast<char*>(dest);

  if (src.mapped != nullptr && (src.host_cached || col_bytes * n_cols <= direct_read_max_bytes))
    {
    coot_wrapper(vmaInvalidateAllocation)(allocator, src.allocation, src_byte_offset, (n_cols - 1) * src_ld_bytes + col_bytes);
    const char* src_ptr = reinterpret_cast<const char*>(src.mapped) + src_byte_offset;
    for (uword col = 0; col < n_cols; ++col)
      {
      std::memcpy(dest_ptr + col * dest_ld_bytes, src_ptr + col * src_ld_bytes, size_t(col_bytes));
      }
    return;
    }

  if (col_bytes > staging_bytes)
    {
    for (uword col = 0; col < n_cols; ++col)
      {
      copy_from_device(dest_ptr + col * dest_ld_bytes, src, src_byte_offset + col * src_ld_bytes, col_bytes);
      }
    return;
    }

  const uword cols_per_batch = std::min(uword(staging_bytes / col_bytes), max_copy_regions);
  std::vector<VkBufferCopy> regions(cols_per_batch);

  uword col = 0;
  while (col < n_cols)
    {
    const uword batch = std::min(cols_per_batch, n_cols - col);

    for (uword i = 0; i < batch; ++i)
      {
      regions[i].srcOffset = src_byte_offset + (col + i) * src_ld_bytes;
      regions[i].dstOffset = i * col_bytes;
      regions[i].size      = col_bytes;
      }

    VkCommandBuffer cmd = begin_commands();
    coot_wrapper(vkCmdCopyBuffer)(cmd, src.buffer, staging_buffer, (uint32_t) batch, regions.data());
    end_commands(cmd);

    for (uword i = 0; i < batch; ++i)
      {
      std::memcpy(dest_ptr + (col + i) * dest_ld_bytes, reinterpret_cast<const char*>(staging_mapped) + i * col_bytes, size_t(col_bytes));
      }

    col += batch;
    }
  }



inline
void
runtime_t::copy_device_to_device(VkBuffer src, VkBuffer dest, const VkBufferCopy* regions, const uword n_regions)
  {
  coot_debug_sigprint();

  uword done = 0;
  while (done < n_regions)
    {
    const uword batch = std::min(max_copy_regions, n_regions - done);

    VkCommandBuffer cmd = begin_commands();
    coot_wrapper(vkCmdCopyBuffer)(cmd, src, dest, (uint32_t) batch, regions + done);
    end_commands(cmd);

    done += batch;
    }
  }



template<typename eT>
inline
coot_vk_mem
runtime_t::acquire_memory(const uword n_elem)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (valid == false), "coot::vulkan::runtime_t::acquire_memory(): runtime not valid" );

  coot_vk_mem out;
  out.buffer      = VK_NULL_HANDLE;
  out.allocation  = VK_NULL_HANDLE;
  out.offset      = 0;
  out.mapped      = nullptr;
  out.host_cached = false;

  if (n_elem == 0)  { return out; }

  coot_conform_check
   (
   ( size_t(n_elem) > (Datum<size_t>::max / sizeof(eT)) ),
   "coot::vulkan::runtime_t::acquire_memory(): requested size is too large"
   );

  const VkDeviceSize n_bytes = VkDeviceSize(n_elem) * sizeof(eT);

  VkBufferCreateInfo buffer_info{};
  buffer_info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_info.size        = n_bytes;
  buffer_info.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo alloc_info{};
  alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

  VmaAllocationInfo info{};
  VkResult result = coot_wrapper(vmaCreateBuffer)(allocator, &buffer_info, &alloc_info, &out.buffer, &out.allocation, &info);

  coot_check_bad_alloc( (result != VK_SUCCESS), "coot::vulkan::runtime_t::acquire_memory(): not enough memory on device" );

  VkMemoryPropertyFlags mem_props = 0;
  coot_wrapper(vmaGetAllocationMemoryProperties)(allocator, out.allocation, &mem_props);

  out.mapped      = info.pMappedData;
  out.host_cached = (mem_props & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;

  return out;
  }



inline
void
runtime_t::release_memory(coot_vk_mem mem)
  {
  coot_debug_sigprint();

  if (mem.buffer == VK_NULL_HANDLE || valid == false)  { return; }

  coot_wrapper(vmaDestroyBuffer)(allocator, mem.buffer, mem.allocation);
  }



template<typename eT>
inline
bool
runtime_t::is_supported_type(const typename enable_if<!is_bf16<eT>::value>::result* junk) const
  {
  coot_ignore(junk);

  if (is_float<eT>::value)
    {
    return true;
    }
  if (is_double<eT>::value || is_supported_complex_double<eT>::value)
    {
    return supports_fp64;
    }
  if (is_supported_complex_float<eT>::value)
    {
    return true;
    }
  if (std::is_integral<eT>::value)
    {
    return true;
    }

  return false;
  }



#if defined(COOT_USE_SHADERC)

inline
std::vector<uint32_t>
runtime_t::compile_glsl_to_spirv(const std::string& name, const std::string& source, const std::vector<std::string>& macros)
  {
  coot_debug_sigprint();

  shaderc_compiler_t compiler = coot_wrapper(shaderc_compiler_initialize)();
  shaderc_compile_options_t options = coot_wrapper(shaderc_compile_options_initialize)();

  coot_wrapper(shaderc_compile_options_set_target_env)(options, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_1);
  coot_wrapper(shaderc_compile_options_set_optimization_level)(options, shaderc_optimization_level_performance);

  for (const std::string& macro : macros)
    {
    const size_t eq_pos = macro.find('=');
    if (eq_pos != std::string::npos)
      {
      coot_wrapper(shaderc_compile_options_add_macro_definition)(
          options,
          macro.c_str(), eq_pos,
          macro.c_str() + eq_pos + 1, macro.size() - eq_pos - 1);
      }
    else
      {
      coot_wrapper(shaderc_compile_options_add_macro_definition)(
          options,
          macro.c_str(), macro.size(),
          nullptr, 0);
      }
    }

  #if defined(COOT_DEBUG_PRINT_KERNELS)
  get_cout_stream() << "vulkan::compile_glsl_to_spirv(): compiling kernel " << name << " with the following macros:" << std::endl;
  for (size_t i = 0; i < macros.size(); ++i)
    {
    get_cout_stream() << "  - " << macros[i] << std::endl;
    }
  get_cout_stream() << std::endl << "Kernel source:" << std::endl << source << std::endl;
  #endif

  shaderc_compilation_result_t result = coot_wrapper(shaderc_compile_into_spv)(
      compiler,
      source.c_str(),
      source.size(),
      shaderc_compute_shader,
      name.c_str(),
      "main",
      options);

  if (coot_wrapper(shaderc_result_get_compilation_status)(result) != shaderc_compilation_status_success)
    {
    const char* err = coot_wrapper(shaderc_result_get_error_message)(result);
    std::string error_str = (err != nullptr) ? std::string(err) : std::string("unknown error");

    get_cerr_stream() << "=== FAILED KERNEL: " << name << " ===" << std::endl;
    get_cerr_stream() << "Macros:" << std::endl;
    for (const std::string& macro : macros)
      {
      get_cerr_stream() << "  [" << macro << "]" << std::endl;
      }
    get_cerr_stream() << "Source:" << std::endl << source << std::endl;
    get_cerr_stream() << "=== END ===" << std::endl;

    coot_wrapper(shaderc_result_release)(result);
    coot_wrapper(shaderc_compile_options_release)(options);
    coot_wrapper(shaderc_compiler_release)(compiler);
    coot_stop_runtime_error("coot::vulkan::compile_glsl_to_spirv(): compilation of " + name + " failed: " + error_str);
    }

  const char* bytes = coot_wrapper(shaderc_result_get_bytes)(result);
  const size_t length = coot_wrapper(shaderc_result_get_length)(result);

  std::vector<uint32_t> spirv(length / sizeof(uint32_t));
  std::memcpy(spirv.data(), bytes, length);

  coot_wrapper(shaderc_result_release)(result);
  coot_wrapper(shaderc_compile_options_release)(options);
  coot_wrapper(shaderc_compiler_release)(compiler);

  return spirv;
  }



inline
pipeline_t&
runtime_t::get_pipeline_from_source(const std::string& name, const std::string& glsl_source, const size_t push_constant_size, const uint32_t num_buffers)
  {
  const std::lock_guard<std::mutex> guard(pipeline_mutex);

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  std::vector<uint32_t> spirv = compile_glsl_to_spirv(name, glsl_source);

  pipeline_t p;

  VkShaderModuleCreateInfo shader_info{};
  shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  shader_info.codeSize = spirv.size() * sizeof(uint32_t);
  shader_info.pCode = spirv.data();

  VkResult result = coot_wrapper(vkCreateShaderModule)(device, &shader_info, nullptr, &p.shader);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreateShaderModule() failed for " + name);

  std::vector<VkDescriptorSetLayoutBinding> bindings(num_buffers);
  for (uint32_t i = 0; i < num_buffers; ++i)
    {
    bindings[i] = {};
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

  VkDescriptorSetLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  layout_info.bindingCount = num_buffers;
  layout_info.pBindings = bindings.data();

  result = coot_wrapper(vkCreateDescriptorSetLayout)(device, &layout_info, nullptr, &p.set_layout);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreateDescriptorSetLayout() failed for " + name);

  VkPushConstantRange push_range{};
  push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push_range.offset = 0;
  push_range.size = (uint32_t) push_constant_size;

  VkPipelineLayoutCreateInfo pipeline_layout_info{};
  pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &p.set_layout;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &push_range;

  result = coot_wrapper(vkCreatePipelineLayout)(device, &pipeline_layout_info, nullptr, &p.layout);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreatePipelineLayout() failed for " + name);

  VkPipelineShaderStageCreateInfo stage_info{};
  stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage_info.module = p.shader;
  stage_info.pName = "main";

  VkComputePipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline_info.stage = stage_info;
  pipeline_info.layout = p.layout;

  result = coot_wrapper(vkCreateComputePipelines)(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &p.pipeline);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreateComputePipelines() failed for " + name);

  pipelines[name] = p;
  return pipelines[name];
  }



inline
pipeline_t&
runtime_t::get_pipeline_from_source(const std::string& name, const std::string& glsl_source, const std::vector<std::string>& macros, const size_t push_constant_size, const uint32_t num_buffers)
  {
  const std::lock_guard<std::mutex> guard(pipeline_mutex);

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  std::vector<uint32_t> spirv = compile_glsl_to_spirv(name, glsl_source, macros);

  pipeline_t p;

  VkShaderModuleCreateInfo shader_info{};
  shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  shader_info.codeSize = spirv.size() * sizeof(uint32_t);
  shader_info.pCode = spirv.data();

  VkResult result = coot_wrapper(vkCreateShaderModule)(device, &shader_info, nullptr, &p.shader);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreateShaderModule() failed for " + name);

  std::vector<VkDescriptorSetLayoutBinding> bindings(num_buffers);
  for (uint32_t i = 0; i < num_buffers; ++i)
    {
    bindings[i] = {};
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

  VkDescriptorSetLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  layout_info.bindingCount = num_buffers;
  layout_info.pBindings = bindings.data();

  result = coot_wrapper(vkCreateDescriptorSetLayout)(device, &layout_info, nullptr, &p.set_layout);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreateDescriptorSetLayout() failed for " + name);

  VkPushConstantRange push_range{};
  push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push_range.offset = 0;
  push_range.size = (uint32_t) push_constant_size;

  VkPipelineLayoutCreateInfo pipeline_layout_info{};
  pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout_info.setLayoutCount = 1;
  pipeline_layout_info.pSetLayouts = &p.set_layout;
  pipeline_layout_info.pushConstantRangeCount = 1;
  pipeline_layout_info.pPushConstantRanges = &push_range;

  result = coot_wrapper(vkCreatePipelineLayout)(device, &pipeline_layout_info, nullptr, &p.layout);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreatePipelineLayout() failed for " + name);

  VkPipelineShaderStageCreateInfo stage_info{};
  stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage_info.module = p.shader;
  stage_info.pName = "main";

  VkComputePipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline_info.stage = stage_info;
  pipeline_info.layout = p.layout;

  result = coot_wrapper(vkCreateComputePipelines)(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &p.pipeline);
  coot_check_vk_error(result, "coot::vulkan::runtime_t::get_pipeline_from_source(): vkCreateComputePipelines() failed for " + name);

  pipelines[name] = p;
  return pipelines[name];
  }



template<typename... ProxyTypes>
inline
size_t
runtime_t::compute_gen_push_size()
  {
  if (has_sizet64())
    return push_aligned_proxies_size<u64, typename ProxyTypes::held_type...>();
  else
    return push_aligned_proxies_size<u32, typename ProxyTypes::held_type...>();
  }



template<kernel_id::enum_id num, typename... ProxyTypes>
inline
pipeline_t&
runtime_t::get_kernel(const size_t extra_push_bytes)
  {
  coot_debug_sigprint();

  const std::string name = std::string(&(kernel_gen::full_name<num, typename ProxyTypes::held_type...>::str()[0]));

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    {
    return it->second;
    }

  std::vector<std::string> raw_macros = kernel_gen::generator<VULKAN_BACKEND, num, typename ProxyTypes::held_type...>::kernel_macros();

  std::vector<std::string> macros;
  std::string source_defines;
  macros.reserve(raw_macros.size());
  for (const std::string& m : raw_macros)
    {
    std::string stripped = m;
    if (stripped.size() > 3 && stripped[0] == '-' && stripped[1] == 'D' && stripped[2] == ' ')
      {
      stripped = stripped.substr(3);
      }

    const size_t paren_pos = stripped.find('(');
    const size_t eq_pos = stripped.find('=');
    if (paren_pos != std::string::npos && (eq_pos == std::string::npos || paren_pos < eq_pos))
      {
      if (eq_pos != std::string::npos)
        {
        source_defines += "#define " + stripped.substr(0, eq_pos) + " " + stripped.substr(eq_pos + 1) + "\n";
        }
      else
        {
        source_defines += "#define " + stripped + "\n";
        }
      }
    else
      {
      macros.push_back(stripped);
      }
    }


  macros.push_back("UWORD=" + uword_str());
  if (has_sizet64())
    {
    macros.push_back("COOT_USE_INT64=1");
    }
  if (has_int8())
    {
    macros.push_back("COOT_USE_INT8=1");
    }
  if (has_int16())
    {
    macros.push_back("COOT_USE_INT16=1");
    }

  std::string kernel_source = kernel_gen::generator<VULKAN_BACKEND, num, typename ProxyTypes::held_type...>::kernel_source();

  // Strip trailing null bytes, which shaderc treats as unexpected tokens.
  while (!kernel_source.empty() && kernel_source.back() == '\0')
    {
    kernel_source.pop_back();
    }

  if (!source_defines.empty())
    {
    const size_t concat_pos = kernel_source.find("#define COOT_CONCAT");
    if (concat_pos != std::string::npos)
      {
      const size_t insert_pos = kernel_source.find('\n', concat_pos);
      if (insert_pos != std::string::npos)
        {
        kernel_source.insert(insert_pos + 1, source_defines);
        }
      }
    }

  const size_t push_size = compute_gen_push_size<ProxyTypes...>() + extra_push_bytes;

  const uint32_t num_buffers = (uint32_t) (kernel_gen::kernel_operations<typename ProxyTypes::held_type, kernel_gen::empty_str, VULKAN_BACKEND>::num_ptr_params + ... + 0);

  return get_pipeline_from_source(name, kernel_source, macros, push_size, num_buffers);
  }



template<typename eT>
inline
std::string
runtime_t::vk_kernel_preamble(bool need_double_accum) const
  {
  const std::string et = type_to_dev_string::map<eT>();
  const std::string uw = uword_str();
  const bool need_fp64 = is_double<eT>::value || is_supported_complex_double<eT>::value || need_double_accum;
  const std::string fp64 = need_fp64 ? "#extension GL_EXT_shader_explicit_arithmetic_types_float64 : require\n" : "";

  return
      std::string("#version 450\n")
      + uword_ext()
      + small_int_ext<eT>()
      + fp64
      + "#define cx_float vec2\n"
      + "#define cx_double dvec2\n"
      + "#define ET "    + et + "\n"
      + "#define UWORD " + uw + "\n"
      + "#define REDUCE_WG " + std::to_string(reduce_wg) + "\n"
      + "#define ACC_T ET\n";
  }



template<typename eT_out, typename eT_in>
inline
std::string
runtime_t::vk_twoway_preamble() const
  {
  typedef typename promote_type<eT_in, eT_out>::result twoway_promoted_eT;

  const std::string et_out      = type_to_dev_string::map<eT_out>();
  const std::string et_in       = type_to_dev_string::map<eT_in>();
  const std::string et_promoted = type_to_dev_string::map<twoway_promoted_eT>();
  const std::string uw          = uword_str();
  const bool need_fp64          = is_double<eT_out>::value || is_double<eT_in>::value || is_double<twoway_promoted_eT>::value ||
                                  is_supported_complex_double<eT_out>::value || is_supported_complex_double<eT_in>::value;
  const std::string fp64        = need_fp64 ? "#extension GL_EXT_shader_explicit_arithmetic_types_float64 : require\n" : "";

  return
      std::string("#version 450\n")
      + uword_ext()
      + small_int_ext<eT_out>()
      + small_int_ext<eT_in>()
      + fp64
      + "#define cx_float vec2\n"
      + "#define cx_double dvec2\n"
      + "#define ET_OUT "  + et_out + "\n"
      + "#define ET_IN "  + et_in  + "\n"
      + "#define TWOWAY_PROMOTED_ET " + et_promoted + "\n"
      + "#define UWORD "   + uw     + "\n";
  }



inline constexpr const char* vk_kernel_body_eye =
  #include "../kernels/vulkan/oneway/eye.glsl"
  ;




inline constexpr const char* vk_kernel_body_accu =
  #include "../kernels/vulkan/oneway/accu.glsl"
  ;

inline constexpr const char* vk_kernel_body_accu_subview =
  #include "../kernels/vulkan/oneway/accu_subview.glsl"
  ;







inline constexpr const char* vk_kernel_body_all_neq_vec =
  #include "../kernels/vulkan/oneway/all_neq_vec.glsl"
  ;

inline constexpr const char* vk_kernel_body_min_vec =
  #include "../kernels/vulkan/oneway/min_vec.glsl"
  ;

inline constexpr const char* vk_kernel_body_max_vec =
  #include "../kernels/vulkan/oneway/max_vec.glsl"
  ;

inline constexpr const char* vk_kernel_body_max_abs =
  #include "../kernels/vulkan/oneway_real/max_abs.glsl"
  ;

inline constexpr const char* vk_kernel_body_mean_colwise_conv_pre =
  #include "../kernels/vulkan/twoway/mean_colwise_conv_pre.glsl"
  ;

inline constexpr const char* vk_kernel_body_mean_colwise_conv_post =
  #include "../kernels/vulkan/twoway/mean_colwise_conv_post.glsl"
  ;

inline constexpr const char* vk_kernel_body_mean_rowwise_conv_pre =
  #include "../kernels/vulkan/twoway/mean_rowwise_conv_pre.glsl"
  ;

inline constexpr const char* vk_kernel_body_mean_rowwise_conv_post =
  #include "../kernels/vulkan/twoway/mean_rowwise_conv_post.glsl"
  ;

inline constexpr const char* vk_kernel_body_rel_isfinite =
  #include "../kernels/vulkan/oneway_real/rel_isfinite.glsl"
  ;


inline constexpr const char* vk_kernel_body_rel_isnonfinite =
  #include "../kernels/vulkan/oneway_real/rel_isnonfinite.glsl"
  ;

inline constexpr const char* vk_kernel_body_rel_isnan =
  #include "../kernels/vulkan/oneway_real/rel_isnan.glsl"
  ;


inline constexpr const char* vk_kernel_body_reorder_cols =
  #include "../kernels/vulkan/oneway/reorder_cols.glsl"
  ;

inline constexpr const char* vk_kernel_body_index_min_vec =
  #include "../kernels/vulkan/oneway/index_min_vec.glsl"
  ;
inline constexpr const char* vk_kernel_body_index_min_cube_col =
  #include "../kernels/vulkan/oneway/index_min_cube_col.glsl"
  ;

inline constexpr const char* vk_kernel_body_index_min_colwise =
  #include "../kernels/vulkan/oneway/index_min_colwise.glsl"
  ;

inline constexpr const char* vk_kernel_body_index_min_rowwise =
  #include "../kernels/vulkan/oneway/index_min_rowwise.glsl"
  ;

inline constexpr const char* vk_kernel_body_index_max_vec =
  #include "../kernels/vulkan/oneway/index_max_vec.glsl"
  ;
inline constexpr const char* vk_kernel_body_index_max_cube_col =
  #include "../kernels/vulkan/oneway/index_max_cube_col.glsl"
  ;

inline constexpr const char* vk_kernel_body_index_max_colwise =
  #include "../kernels/vulkan/oneway/index_max_colwise.glsl"
  ;

inline constexpr const char* vk_kernel_body_index_max_rowwise =
  #include "../kernels/vulkan/oneway/index_max_rowwise.glsl"
  ;

inline constexpr const char* vk_kernel_body_max_cube_col_conv_pre =
  #include "../kernels/vulkan/twoway/max_cube_col_conv_pre.glsl"
  ;

inline constexpr const char* vk_kernel_body_max_cube_col_conv_post =
  #include "../kernels/vulkan/twoway/max_cube_col_conv_post.glsl"
  ;

inline constexpr const char* vk_kernel_body_min_cube_col_conv_pre =
  #include "../kernels/vulkan/twoway/min_cube_col_conv_pre.glsl"
  ;

inline constexpr const char* vk_kernel_body_min_cube_col_conv_post =
  #include "../kernels/vulkan/twoway/min_cube_col_conv_post.glsl"
  ;

inline constexpr const char* vk_kernel_body_sum_cube_col_conv_pre =
  #include "../kernels/vulkan/twoway/sum_cube_col_conv_pre.glsl"
  ;

inline constexpr const char* vk_kernel_body_sum_cube_col_conv_post =
  #include "../kernels/vulkan/twoway/sum_cube_col_conv_post.glsl"
  ;

inline constexpr const char* vk_kernel_body_mean_cube_col_conv_pre =
  #include "../kernels/vulkan/twoway/mean_cube_col_conv_pre.glsl"
  ;

inline constexpr const char* vk_kernel_body_mean_cube_col_conv_post =
  #include "../kernels/vulkan/twoway/mean_cube_col_conv_post.glsl"
  ;








inline constexpr const char* vk_kernel_body_gemm =
  #include "../kernels/vulkan/oneway/gemm.glsl"
  ;

inline constexpr const char* vk_kernel_body_gemv =
  #include "../kernels/vulkan/oneway/gemv.glsl"
  ;

inline constexpr const char* vk_kernel_body_prod =
  #include "../kernels/vulkan/oneway/prod.glsl"
  ;

inline constexpr const char* vk_kernel_body_ltri_set_zero =
  #include "../kernels/vulkan/oneway/ltri_set_zero.glsl"
  ;



template<typename eT>
inline
std::string
runtime_t::generate_eye_kernel()
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + vk_kernel_body_eye;
  }



template<typename eT>
inline
std::string
runtime_t::generate_kernel(const oneway_kernel_id::enum_id num)
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + kernel_src::get_oneway_defines<eT>() + kernel_src::get_oneway_source(num);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_kernel(const oneway_kernel_id::enum_id num)
  {
  coot_debug_sigprint();

  const std::string name = rt_common::get_kernel_name<eT>(num);

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  uword push_fields;
  uint32_t num_buffers;
  kernel_src::get_oneway_meta(num, push_fields, num_buffers);

  const size_t psize = (size_t) push_fields * (has_sizet64() ? sizeof(u64) : sizeof(u32));

  return get_pipeline_from_source(name, generate_kernel<eT>(num), psize, num_buffers);
  }



template<typename eT_out, typename eT_in>
inline
std::string
runtime_t::generate_kernel(const twoway_kernel_id::enum_id num)
  {
  coot_debug_sigprint();
  return vk_twoway_preamble<eT_out, eT_in>() + kernel_src::get_twoway_source(num);
  }



template<typename eT_out, typename eT_in>
inline
pipeline_t&
runtime_t::get_kernel(const twoway_kernel_id::enum_id num)
  {
  coot_debug_sigprint();

  const std::string name = rt_common::get_kernel_name<eT_out, eT_in>(num);

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  uword push_fields;
  uint32_t num_buffers;
  kernel_src::get_twoway_meta(num, push_fields, num_buffers);

  const size_t psize = (size_t) push_fields * (has_sizet64() ? sizeof(u64) : sizeof(u32));

  return get_pipeline_from_source(name, generate_kernel<eT_out, eT_in>(num), psize, num_buffers);
  }



inline
std::string
runtime_t::generate_kernel(const zeroway_kernel_id::enum_id num)
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<uword>() + kernel_src::get_zeroway_source(num);
  }



inline
pipeline_t&
runtime_t::get_kernel(const zeroway_kernel_id::enum_id num)
  {
  coot_debug_sigprint();

  const std::string name = rt_common::get_kernel_name(num);

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  uword push_fields;
  uint32_t num_buffers;
  kernel_src::get_zeroway_meta(num, push_fields, num_buffers);

  const size_t psize = (size_t) push_fields * (has_sizet64() ? sizeof(u64) : sizeof(u32));

  return get_pipeline_from_source(name, generate_kernel(num), psize, num_buffers);
  }



template<typename eT>
inline
std::string
runtime_t::generate_kernel(const oneway_real_kernel_id::enum_id num)
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + kernel_src::get_oneway_defines<eT>() + kernel_src::get_oneway_real_source(num);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_kernel(const oneway_real_kernel_id::enum_id num)
  {
  coot_debug_sigprint();

  const std::string name = rt_common::get_kernel_name<eT>(num);

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  uword push_fields;
  uint32_t num_buffers;
  kernel_src::get_oneway_real_meta(num, push_fields, num_buffers);

  const size_t psize = (size_t) push_fields * (has_sizet64() ? sizeof(u64) : sizeof(u32));

  return get_pipeline_from_source(name, generate_kernel<eT>(num), psize, num_buffers);
  }



template<typename eT>
inline
std::string
runtime_t::generate_kernel(const oneway_integral_kernel_id::enum_id num)
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + kernel_src::get_oneway_defines<eT>() + kernel_src::get_oneway_integral_source(num);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_kernel(const oneway_integral_kernel_id::enum_id num)
  {
  coot_debug_sigprint();

  const std::string name = rt_common::get_kernel_name<eT>(num);

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  uword push_fields;
  uint32_t num_buffers;
  kernel_src::get_oneway_integral_meta(num, push_fields, num_buffers);

  const size_t psize = (size_t) push_fields * (has_sizet64() ? sizeof(u64) : sizeof(u32));

  return get_pipeline_from_source(name, generate_kernel<eT>(num), psize, num_buffers);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_eye_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = "gen_eye_" + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_eye_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<eye_push_t>(), 1);
  }



template<typename eT>
inline
std::string
runtime_t::generate_accu_kernel()
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + vk_kernel_body_accu;
  }



template<typename eT>
inline
std::string
runtime_t::generate_prod_kernel()
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + vk_kernel_body_prod;
  }



template<typename eT>
inline
std::string
runtime_t::generate_ltri_set_zero_kernel()
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + vk_kernel_body_ltri_set_zero;
  }



template<typename eT>
inline
std::string
runtime_t::generate_accu_subview_kernel()
  {
  coot_debug_sigprint();
  return vk_kernel_preamble<eT>() + vk_kernel_body_accu_subview;
  }




template<typename eT> inline std::string runtime_t::generate_all_neq_vec_kernel()     { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_all_neq_vec;     }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_accu_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = "gen_accu_" + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_accu_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<accu_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_prod_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = std::string("gen_prod_") + type_to_dev_string::map<eT>();

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_prod_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<accu_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_ltri_set_zero_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = std::string("gen_ltri_set_zero_") + type_to_dev_string::map<eT>();

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_ltri_set_zero_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<eye_push_t>(), 1);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_accu_subview_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = "gen_accu_subview_" + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_accu_subview_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<accu_subview_push_t>(), 2);
  }




template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_all_neq_vec_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = "gen_all_neq_vec_" + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_all_neq_vec_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<all_vec_push_t>());
  }




template<typename eT> inline std::string runtime_t::generate_min_vec_kernel()     { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_min_vec; }
template<typename eT> inline std::string runtime_t::generate_max_vec_kernel()     { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_max_vec; }
template<typename eT> inline std::string runtime_t::generate_max_abs_kernel()     { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_max_abs; }

template<typename eT_out, typename eT_in> inline std::string runtime_t::generate_mean_colwise_conv_pre_kernel()  { coot_debug_sigprint(); return vk_twoway_preamble<eT_out, eT_in>() + vk_kernel_body_mean_colwise_conv_pre;  }
template<typename eT_out, typename eT_in> inline std::string runtime_t::generate_mean_colwise_conv_post_kernel() { coot_debug_sigprint(); return vk_twoway_preamble<eT_out, eT_in>() + vk_kernel_body_mean_colwise_conv_post; }
template<typename eT_out, typename eT_in> inline std::string runtime_t::generate_mean_rowwise_conv_pre_kernel()  { coot_debug_sigprint(); return vk_twoway_preamble<eT_out, eT_in>() + vk_kernel_body_mean_rowwise_conv_pre;  }
template<typename eT_out, typename eT_in> inline std::string runtime_t::generate_mean_rowwise_conv_post_kernel() { coot_debug_sigprint(); return vk_twoway_preamble<eT_out, eT_in>() + vk_kernel_body_mean_rowwise_conv_post; }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_min_vec_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = "gen_min_vec_" + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_min_vec_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<accu_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_max_vec_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = "gen_max_vec_" + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_max_vec_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<accu_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_max_abs_pipeline()
  {
  coot_debug_sigprint();

  const std::string name = "gen_max_abs_" + type_to_dev_string::map<eT>();

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_max_abs_kernel<eT>();
  return get_pipeline_from_source(name, source, push_size<accu_push_t>(), 2);
  }





template<typename eT_out, typename eT_in>
inline
pipeline_t&
runtime_t::get_gen_mean_colwise_conv_pre_pipeline()
  {
  coot_debug_sigprint();

  const std::string out_prefix = type_to_dev_string::map<eT_out>();
  const std::string in_prefix  = type_to_dev_string::map<eT_in>();
  const std::string name = "gen_mean_colwise_conv_pre_" + out_prefix + "_" + in_prefix;

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_mean_colwise_conv_pre_kernel<eT_out, eT_in>();
  return get_pipeline_from_source(name, source, push_size<reduce_dim_push_t>(), 2);
  }



template<typename eT_out, typename eT_in>
inline
pipeline_t&
runtime_t::get_gen_mean_colwise_conv_post_pipeline()
  {
  coot_debug_sigprint();

  const std::string out_prefix = type_to_dev_string::map<eT_out>();
  const std::string in_prefix  = type_to_dev_string::map<eT_in>();
  const std::string name = "gen_mean_colwise_conv_post_" + out_prefix + "_" + in_prefix;

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_mean_colwise_conv_post_kernel<eT_out, eT_in>();
  return get_pipeline_from_source(name, source, push_size<reduce_dim_push_t>(), 2);
  }



template<typename eT_out, typename eT_in>
inline
pipeline_t&
runtime_t::get_gen_mean_rowwise_conv_pre_pipeline()
  {
  coot_debug_sigprint();

  const std::string out_prefix = type_to_dev_string::map<eT_out>();
  const std::string in_prefix  = type_to_dev_string::map<eT_in>();
  const std::string name = "gen_mean_rowwise_conv_pre_" + out_prefix + "_" + in_prefix;

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_mean_rowwise_conv_pre_kernel<eT_out, eT_in>();
  return get_pipeline_from_source(name, source, push_size<reduce_dim_push_t>(), 2);
  }



template<typename eT_out, typename eT_in>
inline
pipeline_t&
runtime_t::get_gen_mean_rowwise_conv_post_pipeline()
  {
  coot_debug_sigprint();

  const std::string out_prefix = type_to_dev_string::map<eT_out>();
  const std::string in_prefix  = type_to_dev_string::map<eT_in>();
  const std::string name = "gen_mean_rowwise_conv_post_" + out_prefix + "_" + in_prefix;

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    {
    return it->second;
    }

  const std::string source = generate_mean_rowwise_conv_post_kernel<eT_out, eT_in>();
  return get_pipeline_from_source(name, source, push_size<reduce_dim_push_t>(), 2);
  }



template<typename eT> inline std::string runtime_t::generate_rel_isfinite_kernel()    { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_rel_isfinite; }
template<typename eT> inline std::string runtime_t::generate_rel_isnonfinite_kernel() { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_rel_isnonfinite; }
template<typename eT> inline std::string runtime_t::generate_rel_isnan_kernel()       { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_rel_isnan;    }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_rel_isfinite_pipeline()
  {
  const std::string name = std::string("gen_rel_isfinite_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_rel_isfinite_kernel<eT>(), push_size<rel_scalar_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_rel_isnonfinite_pipeline()
  {
  const std::string name = std::string("gen_rel_isnonfinite_") + type_to_dev_string::map<eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_rel_isnonfinite_kernel<eT>(), push_size<rel_scalar_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_rel_isnan_pipeline()
  {
  const std::string name = std::string("gen_rel_isnan_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_rel_isnan_kernel<eT>(), push_size<rel_scalar_push_t>(), 2);
  }






template<typename eT> inline std::string runtime_t::generate_reorder_cols_kernel() { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_reorder_cols; }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_reorder_cols_pipeline()
  {
  const std::string name = std::string("gen_reorder_cols_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_reorder_cols_kernel<eT>(), push_size<reorder_cols_push_t>(), 3);
  }



template<typename eT> inline std::string runtime_t::generate_index_min_colwise_kernel()  { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_min_colwise; }
template<typename eT> inline std::string runtime_t::generate_index_min_rowwise_kernel()  { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_min_rowwise; }
template<typename eT> inline std::string runtime_t::generate_index_min_vec_kernel()      { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_min_vec;     }
template<typename eT> inline std::string runtime_t::generate_index_min_cube_col_kernel() { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_min_cube_col; }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_min_colwise_pipeline()
  {
  const std::string name = std::string("gen_index_min_colwise_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_min_colwise_kernel<eT>(), push_size<index_reduce_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_min_rowwise_pipeline()
  {
  const std::string name = std::string("gen_index_min_rowwise_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_min_rowwise_kernel<eT>(), push_size<index_reduce_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_min_vec_pipeline()
  {
  const std::string name = std::string("gen_index_min_vec_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_min_vec_kernel<eT>(), push_size<index_vec_push_t>(), 3);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_min_cube_col_pipeline()
  {
  const std::string name = std::string("gen_index_min_cube_col_") + type_to_dev_string::map<eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_min_cube_col_kernel<eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename eT> inline std::string runtime_t::generate_index_max_colwise_kernel()  { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_max_colwise; }
template<typename eT> inline std::string runtime_t::generate_index_max_rowwise_kernel()  { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_max_rowwise; }
template<typename eT> inline std::string runtime_t::generate_index_max_vec_kernel()      { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_max_vec;     }
template<typename eT> inline std::string runtime_t::generate_index_max_cube_col_kernel() { coot_debug_sigprint(); return vk_kernel_preamble<eT>() + vk_kernel_body_index_max_cube_col; }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_max_colwise_pipeline()
  {
  const std::string name = std::string("gen_index_max_colwise_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_max_colwise_kernel<eT>(), push_size<index_reduce_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_max_rowwise_pipeline()
  {
  const std::string name = std::string("gen_index_max_rowwise_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_max_rowwise_kernel<eT>(), push_size<index_reduce_push_t>(), 2);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_max_vec_pipeline()
  {
  const std::string name = std::string("gen_index_max_vec_") + type_to_dev_string::map<eT>();

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_max_vec_kernel<eT>(), push_size<index_vec_push_t>(), 3);
  }



template<typename eT>
inline
pipeline_t&
runtime_t::get_gen_index_max_cube_col_pipeline()
  {
  const std::string name = std::string("gen_index_max_cube_col_") + type_to_dev_string::map<eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_index_max_cube_col_kernel<eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_max_cube_col_conv_pre_kernel()   { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_max_cube_col_conv_pre;   }
template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_min_cube_col_conv_pre_kernel()   { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_min_cube_col_conv_pre;   }
template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_sum_cube_col_conv_pre_kernel()   { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_sum_cube_col_conv_pre;   }
template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_mean_cube_col_conv_pre_kernel()  { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_mean_cube_col_conv_pre;  }
template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_max_cube_col_conv_post_kernel()  { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_max_cube_col_conv_post;  }
template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_min_cube_col_conv_post_kernel()  { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_min_cube_col_conv_post;  }
template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_sum_cube_col_conv_post_kernel()  { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_sum_cube_col_conv_post;  }
template<typename out_eT, typename in_eT> inline std::string runtime_t::generate_mean_cube_col_conv_post_kernel() { coot_debug_sigprint(); return vk_twoway_preamble<out_eT, in_eT>() + vk_kernel_body_mean_cube_col_conv_post; }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_max_cube_col_conv_pre_pipeline()
  {
  const std::string name = std::string("gen_max_cube_col_conv_pre_") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_max_cube_col_conv_pre_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_min_cube_col_conv_pre_pipeline()
  {
  const std::string name = std::string("gen_min_cube_col_conv_pre") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_min_cube_col_conv_pre_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_sum_cube_col_conv_pre_pipeline()
  {
  const std::string name = std::string("gen_sum_cube_col_conv_pre_") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_sum_cube_col_conv_pre_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_mean_cube_col_conv_pre_pipeline()
  {
  const std::string name = std::string("gen_mean_cube_col_conv_pre_") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_mean_cube_col_conv_pre_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_max_cube_col_conv_post_pipeline()
  {
  const std::string name = std::string("gen_max_cube_col_conv_post_") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_max_cube_col_conv_post_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_min_cube_col_conv_post_pipeline()
  {
  const std::string name = std::string("gen_min_cube_col_conv_post") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_min_cube_col_conv_post_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_sum_cube_col_conv_post_pipeline()
  {
  const std::string name = std::string("gen_sum_cube_col_conv_post_") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_sum_cube_col_conv_post_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }



template<typename out_eT, typename in_eT>
inline
pipeline_t&
runtime_t::get_gen_mean_cube_col_conv_post_pipeline()
  {
  const std::string name = std::string("gen_mean_cube_col_conv_post_") + type_to_dev_string::map<out_eT>() + "_" + type_to_dev_string::map<in_eT>();
  auto it = pipelines.find(name);
  if (it != pipelines.end()) return it->second;
  return get_pipeline_from_source(name, generate_mean_cube_col_conv_post_kernel<out_eT, in_eT>(), push_size<cube_col_push_t>(), 2);
  }





inline
runtime_t::adapt_uword::adapt_uword(const uword val)
  {
  if (get_rt().vk_rt.has_sizet64())
    {
    size = sizeof(u64);
    addr = (void*)(&val64);
    val64 = u64(val);
    }
  else
    {
    size = sizeof(u32);
    addr = (void*)(&val32);
    coot_check_runtime_error( ((sizeof(uword) >= 8) && (val > 0xffffffffU)), "given value doesn't fit into unsigned 32 bit integer" );
    val32 = u32(val);
    }
  }



inline
runtime_t::adapt_uword::adapt_uword(const adapt_uword& x)
  : size(x.size), val64(x.val64), val32(x.val32)
  {
  addr = (size == sizeof(u64)) ? (void*) &val64 : (void*) &val32;
  }



inline
runtime_t::adapt_uword::adapt_uword(adapt_uword&& x)
  : size(x.size), val64(x.val64), val32(x.val32)
  {
  addr = (size == sizeof(u64)) ? (void*) &val64 : (void*) &val32;
  }



inline
runtime_t::adapt_uword&
runtime_t::adapt_uword::operator=(const adapt_uword& x)
  {
  if (this != &x)
    {
    size = x.size;
    val64 = x.val64;
    val32 = x.val32;
    addr = (size == sizeof(u64)) ? (void*) &val64 : (void*) &val32;
    }
  return *this;
  }



inline
runtime_t::adapt_uword&
runtime_t::adapt_uword::operator=(adapt_uword&& x)
  {
  if (this != &x)
    {
    size = x.size;
    val64 = x.val64;
    val32 = x.val32;
    addr = (size == sizeof(u64)) ? (void*) &val64 : (void*) &val32;
    }
  return *this;
  }

template<typename eT, bool do_trans_A, bool do_trans_B>
inline
std::string
runtime_t::generate_gemm_kernel()
  {
  coot_debug_sigprint();
  std::string macros;
  if (do_trans_A) macros += "#define TRANS_A\n";
  if (do_trans_B) macros += "#define TRANS_B\n";
  return vk_kernel_preamble<eT>() + macros + vk_kernel_body_gemm;
  }



template<typename eT, bool do_trans_A, bool do_trans_B>
inline
pipeline_t&
runtime_t::get_gen_gemm_pipeline()
  {
  coot_debug_sigprint();

  const std::string type_str = type_to_dev_string::map<eT>();
  const std::string ta_str = do_trans_A ? "t" : "f";
  const std::string tb_str = do_trans_B ? "t" : "f";
  const std::string name = "gen_gemm_" + type_str + "_" + ta_str + tb_str;

  pipeline_mutex.lock();
  auto it = pipelines.find(name);
  pipeline_mutex.unlock();

  if (it != pipelines.end())
    return it->second;

  const std::string source = generate_gemm_kernel<eT, do_trans_A, do_trans_B>();
  return get_pipeline_from_source(name, source, push_size<gemm_push_t>(), 4);
  }



template<typename eT, bool do_trans_A>
inline
std::string
runtime_t::generate_gemv_kernel()
  {
  coot_debug_sigprint();
  std::string macros;
  if (do_trans_A) macros += "#define TRANS_A\n";
  return vk_kernel_preamble<eT>() + macros + vk_kernel_body_gemv;
  }



template<typename eT, bool do_trans_A>
inline
pipeline_t&
runtime_t::get_gen_gemv_pipeline()
  {
  coot_debug_sigprint();

  const std::string type_str = type_to_dev_string::map<eT>();
  const std::string ta_str = do_trans_A ? "t" : "f";
  const std::string name = "gen_gemv_" + type_str + "_" + ta_str;

  auto it = pipelines.find(name);
  if (it != pipelines.end())
    return it->second;

  const std::string source = generate_gemv_kernel<eT, do_trans_A>();
  return get_pipeline_from_source(name, source, push_size<gemv_push_t>(), 4);
  }



#endif // COOT_USE_SHADERC
