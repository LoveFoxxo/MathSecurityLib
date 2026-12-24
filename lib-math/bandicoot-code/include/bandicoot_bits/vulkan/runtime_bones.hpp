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



// Number of threads in a workgroup used by the reduction kernels.
static constexpr uword reduce_wg = 256;



struct pipeline_t
  {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkShaderModule shader = VK_NULL_HANDLE;
  };



class runtime_t
  {
  public:

  inline runtime_t();
  inline ~runtime_t();

  inline void internal_cleanup();

  inline bool init(const bool manual_selection, const uword wanted_platform, const uword wanted_device, const bool print_info);

  inline bool is_valid() const { return valid; }

  inline bool has_fp64()  const { return supports_fp64; }
  inline bool has_int64() const { return supports_int64; }
  inline bool has_int8()  const { return supports_int8; }
  inline bool has_int16() const { return supports_int16; }

  template<typename eT>
  inline std::string small_int_ext() const
    {
    if (sizeof(eT) == 1)
      return "#extension GL_EXT_shader_8bit_storage : require\n"
             "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n";
    if (sizeof(eT) == 2)
      return "#extension GL_EXT_shader_16bit_storage : require\n"
             "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n";
    return std::string();
    }

  inline bool has_sizet64() const { return (sizeof(uword) >= 8) && supports_int64; }

  inline std::string uword_str() const { return has_sizet64() ? "uint64_t" : "uint"; }

  inline std::string uword_ext() const { return has_sizet64() ? "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n" : ""; }

  template<template<typename> class push_t>
  inline size_t push_size() const { return has_sizet64() ? sizeof(push_t<u64>) : sizeof(push_t<u32>); }

  template<typename eT>
  inline bool is_supported_type(const typename enable_if<!is_bf16<eT>::value>::result* junk = 0) const;

  // TODO: support *might* be possible
  template<typename eT>
  inline bool is_supported_type(const typename enable_if<is_bf16<eT>::value>::result* junk = 0) const { coot_ignore(junk); return false; }

  template<typename eT>
  inline coot_vk_mem acquire_memory(const uword n_elem);

  inline void release_memory(coot_vk_mem mem);

  inline void synchronise();

  inline void copy_to_device(const coot_vk_mem& dest, const VkDeviceSize dest_byte_offset, const void* src, const VkDeviceSize n_bytes);
  inline void copy_from_device(void* dest, const coot_vk_mem& src, const VkDeviceSize src_byte_offset, const VkDeviceSize n_bytes);

  inline void copy_to_device_2d(const coot_vk_mem& dest, const VkDeviceSize dest_byte_offset, const VkDeviceSize dest_ld_bytes, const void* src, const VkDeviceSize src_ld_bytes, const VkDeviceSize col_bytes, const uword n_cols);
  inline void copy_from_device_2d(void* dest, const VkDeviceSize dest_ld_bytes, const coot_vk_mem& src, const VkDeviceSize src_byte_offset, const VkDeviceSize src_ld_bytes, const VkDeviceSize col_bytes, const uword n_cols);


  inline void copy_device_to_device(VkBuffer src, VkBuffer dest, const VkBufferCopy* regions, const uword n_regions);

  inline pipeline_t& get_pipeline_from_source(const std::string& name, const std::string& glsl_source, const size_t push_constant_size, const uint32_t num_buffers = 3);
  inline pipeline_t& get_pipeline_from_source(const std::string& name, const std::string& glsl_source, const std::vector<std::string>& macros, const size_t push_constant_size, const uint32_t num_buffers = 3);

  inline std::vector<uint32_t> compile_glsl_to_spirv(const std::string& name, const std::string& source, const std::vector<std::string>& macros = {});

  template<typename eT>
  inline std::string vk_kernel_preamble(bool need_double_accum = false) const;

  template<typename eT_out, typename eT_in>
  inline std::string vk_twoway_preamble() const;

  template<typename eT>
  inline std::string generate_eye_kernel();

  template<typename eT>
  inline std::string generate_accu_kernel();

  template<typename eT>
  inline std::string generate_prod_kernel();

  template<typename eT>
  inline std::string generate_kernel(const oneway_kernel_id::enum_id num);

  template<typename eT>
  inline pipeline_t& get_kernel(const oneway_kernel_id::enum_id num);

  template<typename eT_out, typename eT_in>
  inline std::string generate_kernel(const twoway_kernel_id::enum_id num);

  template<typename eT_out, typename eT_in>
  inline pipeline_t& get_kernel(const twoway_kernel_id::enum_id num);

  inline std::string generate_kernel(const zeroway_kernel_id::enum_id num);

  inline pipeline_t& get_kernel(const zeroway_kernel_id::enum_id num);

  template<typename eT>
  inline std::string generate_kernel(const oneway_real_kernel_id::enum_id num);

  template<typename eT>
  inline pipeline_t& get_kernel(const oneway_real_kernel_id::enum_id num);

  template<typename eT>
  inline std::string generate_kernel(const oneway_integral_kernel_id::enum_id num);

  template<typename eT>
  inline pipeline_t& get_kernel(const oneway_integral_kernel_id::enum_id num);

  template<typename eT>
  inline std::string generate_ltri_set_zero_kernel();

  template<typename eT>
  inline std::string generate_accu_subview_kernel();

  template<typename eT>
  inline std::string generate_all_neq_vec_kernel();

  template<kernel_id::enum_id num, typename... ProxyTypes>
  inline pipeline_t& get_kernel(const size_t extra_push_bytes = 0);

  template<typename... ProxyTypes>
  inline size_t compute_gen_push_size();

  template<typename eT>
  inline pipeline_t& get_gen_eye_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_accu_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_prod_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_ltri_set_zero_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_accu_subview_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_all_neq_vec_pipeline();

  template<typename eT>
  inline std::string generate_min_vec_kernel();

  template<typename eT>
  inline std::string generate_max_vec_kernel();

  template<typename eT>
  inline std::string generate_max_abs_kernel();

  template<typename eT_out, typename eT_in>
  inline std::string generate_mean_colwise_conv_pre_kernel();

  template<typename eT_out, typename eT_in>
  inline std::string generate_mean_colwise_conv_post_kernel();

  template<typename eT_out, typename eT_in>
  inline std::string generate_mean_rowwise_conv_pre_kernel();

  template<typename eT_out, typename eT_in>
  inline std::string generate_mean_rowwise_conv_post_kernel();

  template<typename eT>
  inline pipeline_t& get_gen_min_vec_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_max_vec_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_max_abs_pipeline();

  template<typename eT_out, typename eT_in>
  inline pipeline_t& get_gen_mean_colwise_conv_pre_pipeline();

  template<typename eT_out, typename eT_in>
  inline pipeline_t& get_gen_mean_colwise_conv_post_pipeline();

  template<typename eT_out, typename eT_in>
  inline pipeline_t& get_gen_mean_rowwise_conv_pre_pipeline();

  template<typename eT_out, typename eT_in>
  inline pipeline_t& get_gen_mean_rowwise_conv_post_pipeline();

  template<typename eT>
  inline std::string generate_rel_isfinite_kernel();

  template<typename eT>
  inline std::string generate_rel_isnonfinite_kernel();

  template<typename eT>
  inline std::string generate_rel_isnan_kernel();

  template<typename eT>
  inline pipeline_t& get_gen_rel_isfinite_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_rel_isnonfinite_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_rel_isnan_pipeline();

  template<typename eT>
  inline std::string generate_reorder_cols_kernel();

  template<typename eT>
  inline pipeline_t& get_gen_reorder_cols_pipeline();

  template<typename eT>
  inline std::string generate_index_min_colwise_kernel();

  template<typename eT>
  inline std::string generate_index_min_rowwise_kernel();

  template<typename eT>
  inline std::string generate_index_min_vec_kernel();

  template<typename eT>
  inline std::string generate_index_min_cube_col_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_max_cube_col_conv_pre_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_min_cube_col_conv_pre_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_sum_cube_col_conv_pre_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_mean_cube_col_conv_pre_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_max_cube_col_conv_post_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_min_cube_col_conv_post_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_sum_cube_col_conv_post_kernel();

  template<typename out_eT, typename in_eT>
  inline std::string generate_mean_cube_col_conv_post_kernel();

  template<typename eT>
  inline pipeline_t& get_gen_index_min_colwise_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_index_min_rowwise_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_index_min_vec_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_index_min_cube_col_pipeline();

  template<typename eT>
  inline std::string generate_index_max_colwise_kernel();

  template<typename eT>
  inline std::string generate_index_max_rowwise_kernel();

  template<typename eT>
  inline std::string generate_index_max_vec_kernel();

  template<typename eT>
  inline std::string generate_index_max_cube_col_kernel();

  template<typename eT>
  inline pipeline_t& get_gen_index_max_colwise_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_index_max_rowwise_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_index_max_vec_pipeline();

  template<typename eT>
  inline pipeline_t& get_gen_index_max_cube_col_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_max_cube_col_conv_pre_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_min_cube_col_conv_pre_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_sum_cube_col_conv_pre_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_mean_cube_col_conv_pre_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_max_cube_col_conv_post_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_min_cube_col_conv_post_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_sum_cube_col_conv_post_pipeline();

  template<typename out_eT, typename in_eT>
  inline pipeline_t& get_gen_mean_cube_col_conv_post_pipeline();

  template<typename eT, bool do_trans_A, bool do_trans_B>
  inline std::string generate_gemm_kernel();

  template<typename eT, bool do_trans_A, bool do_trans_B>
  inline pipeline_t& get_gen_gemm_pipeline();

  template<typename eT, bool do_trans_A>
  inline std::string generate_gemv_kernel();

  template<typename eT, bool do_trans_A>
  inline pipeline_t& get_gen_gemv_pipeline();

  inline VkDevice get_device() const { return device; }
  inline VkQueue get_queue() const { return queue; }
  inline VkCommandPool get_command_pool() const { return command_pool; }
  inline VkDescriptorPool get_descriptor_pool() const { return descriptor_pool; }
  inline VkBuffer get_dummy_buffer() const { return dummy_buffer; }

  inline VkCommandBuffer begin_commands() const;
  inline void end_commands(VkCommandBuffer cmd) const;

  inline void set_rng_seed(const u64 seed);
  inline u64 next_rng_seed();

  class adapt_uword;

  struct cleanup_guard
    {
    inline ~cleanup_guard();

    cleanup_guard(const cleanup_guard&) = delete;
    cleanup_guard& operator=(const cleanup_guard&) = delete;

    cleanup_guard() = default;
    };

  private:

  coot_aligned bool valid = false;
  coot_aligned bool supports_fp64 = false;
  coot_aligned bool supports_int64 = false;
  coot_aligned bool supports_int8 = false;
  coot_aligned bool supports_int16 = false;
  coot_aligned bool validation_enabled = false;
  coot_aligned u64 rng_seed = 1;
  coot_aligned u64 rng_counter = 0;

  VkInstance instance = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family_index = 0;

  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;

  VmaAllocator allocator = VK_NULL_HANDLE;

  static constexpr VkDeviceSize staging_bytes = VkDeviceSize(64) * 1024 * 1024;
  static constexpr uword max_copy_regions = 4096;
  static constexpr VkDeviceSize direct_read_max_bytes = 1024;
  static constexpr VkDeviceSize direct_write_max_bytes = VkDeviceSize(64) * 1024;

  VkBuffer staging_buffer = VK_NULL_HANDLE;
  VmaAllocation staging_allocation = VK_NULL_HANDLE;
  void* staging_mapped = nullptr;

  VkBuffer dummy_buffer = VK_NULL_HANDLE;
  VmaAllocation dummy_allocation = VK_NULL_HANDLE;

  std::mutex pipeline_mutex;

  std::unordered_map<std::string, pipeline_t> pipelines;
  };



class runtime_t::adapt_uword
  {
  public:

  inline adapt_uword(const uword val);
  inline adapt_uword(const adapt_uword& x);
  inline adapt_uword(adapt_uword&& x);
  inline adapt_uword& operator=(const adapt_uword& x);
  inline adapt_uword& operator=(adapt_uword&& x);

  coot_aligned size_t size;
  coot_aligned void*  addr;

  coot_aligned u64 val64;
  coot_aligned u32 val32;
  };
