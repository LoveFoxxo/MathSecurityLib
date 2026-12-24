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



inline constexpr const char* vk_kernel_body_radix_sort_asc =
  #include "../kernels/vulkan/oneway/radix_sort_asc.glsl"
  ;
inline constexpr const char* vk_kernel_body_radix_sort_desc =
  #include "../kernels/vulkan/oneway/radix_sort_desc.glsl"
  ;

inline constexpr const char* vk_kernel_body_radix_sort_colwise_asc =
  #include "../kernels/vulkan/oneway/radix_sort_colwise_asc.glsl"
  ;
inline constexpr const char* vk_kernel_body_radix_sort_colwise_desc =
  #include "../kernels/vulkan/oneway/radix_sort_colwise_desc.glsl"
  ;

inline constexpr const char* vk_kernel_body_radix_sort_rowwise_asc =
  #include "../kernels/vulkan/oneway/radix_sort_rowwise_asc.glsl"
  ;
inline constexpr const char* vk_kernel_body_radix_sort_rowwise_desc =
  #include "../kernels/vulkan/oneway/radix_sort_rowwise_desc.glsl"
  ;

inline constexpr const char* vk_kernel_body_radix_sort_index_asc =
  #include "../kernels/vulkan/oneway/radix_sort_index_asc.glsl"
  ;
inline constexpr const char* vk_kernel_body_radix_sort_index_desc =
  #include "../kernels/vulkan/oneway/radix_sort_index_desc.glsl"
  ;

inline constexpr const char* vk_kernel_body_linspace =
  #include "../kernels/vulkan/oneway/linspace.glsl"
  ;
inline constexpr const char* vk_kernel_body_logspace =
  #include "../kernels/vulkan/oneway/logspace.glsl"
  ;
inline constexpr const char* vk_kernel_body_regspace_desc =
  #include "../kernels/vulkan/oneway/regspace_desc.glsl"
  ;

inline constexpr const char* vk_kernel_body_var_colwise =
  #include "../kernels/vulkan/oneway/var_colwise.glsl"
  ;
inline constexpr const char* vk_kernel_body_var_rowwise =
  #include "../kernels/vulkan/oneway/var_rowwise.glsl"
  ;
inline constexpr const char* vk_kernel_body_var =
  #include "../kernels/vulkan/oneway/var.glsl"
  ;
inline constexpr const char* vk_kernel_body_submat_var =
  #include "../kernels/vulkan/oneway/submat_var.glsl"
  ;

inline constexpr const char* vk_kernel_body_rotate_180 =
  #include "../kernels/vulkan/oneway/rotate_180.glsl"
  ;

inline constexpr const char* vk_kernel_body_count_nonzeros =
  #include "../kernels/vulkan/oneway/count_nonzeros.glsl"
  ;
inline constexpr const char* vk_kernel_body_fliplr =
  #include "../kernels/vulkan/oneway/fliplr.glsl"
  ;
inline constexpr const char* vk_kernel_body_flipud =
  #include "../kernels/vulkan/oneway/flipud.glsl"
  ;
inline constexpr const char* vk_kernel_body_find =
  #include "../kernels/vulkan/oneway/find.glsl"
  ;
inline constexpr const char* vk_kernel_body_find_first =
  #include "../kernels/vulkan/oneway/find_first.glsl"
  ;
inline constexpr const char* vk_kernel_body_find_last =
  #include "../kernels/vulkan/oneway/find_last.glsl"
  ;

inline constexpr const char* vk_kernel_body_shuffle =
  #include "../kernels/vulkan/oneway/shuffle.glsl"
  ;

inline constexpr const char* vk_kernel_body_shuffle_large =
  #include "../kernels/vulkan/oneway/shuffle_large.glsl"
  ;

inline constexpr const char* vk_kernel_body_shuffle_large_compute_locs =
  #include "../kernels/vulkan/zeroway/shuffle_large_compute_locs.glsl"
  ;

inline constexpr const char* vk_kernel_body_cross =
  #include "../kernels/vulkan/twoway/cross.glsl"
  ;

inline constexpr const char* vk_kernel_body_rel_any_neq_colwise =
  #include "../kernels/vulkan/twoway/rel_any_neq_colwise.glsl"
  ;
inline constexpr const char* vk_kernel_body_rel_any_neq_rowwise =
  #include "../kernels/vulkan/twoway/rel_any_neq_rowwise.glsl"
  ;
inline constexpr const char* vk_kernel_body_rel_all_neq_colwise =
  #include "../kernels/vulkan/twoway/rel_all_neq_colwise.glsl"
  ;
inline constexpr const char* vk_kernel_body_rel_all_neq_rowwise =
  #include "../kernels/vulkan/twoway/rel_all_neq_rowwise.glsl"
  ;


inline constexpr const char* vk_kernel_body_max_colwise_conv_pre =
  #include "../kernels/vulkan/twoway/max_colwise_conv_pre.glsl"
  ;
inline constexpr const char* vk_kernel_body_max_colwise_conv_post =
  #include "../kernels/vulkan/twoway/max_colwise_conv_post.glsl"
  ;
inline constexpr const char* vk_kernel_body_max_rowwise_conv_pre =
  #include "../kernels/vulkan/twoway/max_rowwise_conv_pre.glsl"
  ;
inline constexpr const char* vk_kernel_body_max_rowwise_conv_post =
  #include "../kernels/vulkan/twoway/max_rowwise_conv_post.glsl"
  ;
inline constexpr const char* vk_kernel_body_min_colwise_conv_pre =
  #include "../kernels/vulkan/twoway/min_colwise_conv_pre.glsl"
  ;
inline constexpr const char* vk_kernel_body_min_colwise_conv_post =
  #include "../kernels/vulkan/twoway/min_colwise_conv_post.glsl"
  ;
inline constexpr const char* vk_kernel_body_min_rowwise_conv_pre =
  #include "../kernels/vulkan/twoway/min_rowwise_conv_pre.glsl"
  ;
inline constexpr const char* vk_kernel_body_min_rowwise_conv_post =
  #include "../kernels/vulkan/twoway/min_rowwise_conv_post.glsl"
  ;
inline constexpr const char* vk_kernel_body_sum_colwise_conv_pre =
  #include "../kernels/vulkan/twoway/sum_colwise_conv_pre.glsl"
  ;
inline constexpr const char* vk_kernel_body_sum_colwise_conv_post =
  #include "../kernels/vulkan/twoway/sum_colwise_conv_post.glsl"
  ;
inline constexpr const char* vk_kernel_body_sum_rowwise_conv_pre =
  #include "../kernels/vulkan/twoway/sum_rowwise_conv_pre.glsl"
  ;
inline constexpr const char* vk_kernel_body_sum_rowwise_conv_post =
  #include "../kernels/vulkan/twoway/sum_rowwise_conv_post.glsl"
  ;
inline constexpr const char* vk_kernel_body_twoway_dot =
  #include "../kernels/vulkan/twoway/dot.glsl"
  ;

inline constexpr const char* vk_kernel_body_vec_norm_1 =
  #include "../kernels/vulkan/oneway_real/vec_norm_1.glsl"
  ;
inline constexpr const char* vk_kernel_body_vec_norm_k =
  #include "../kernels/vulkan/oneway_real/vec_norm_k.glsl"
  ;
inline constexpr const char* vk_kernel_body_vec_norm_2_robust =
  #include "../kernels/vulkan/oneway_real/vec_norm_2_robust.glsl"
  ;
inline constexpr const char* vk_kernel_body_vec_norm_min =
  #include "../kernels/vulkan/oneway_real/vec_norm_min.glsl"
  ;
inline constexpr const char* vk_kernel_body_extract_cx =
  #include "../kernels/vulkan/oneway_real/extract_cx.glsl"
  ;
inline constexpr const char* vk_kernel_body_lu_extract_l =
  #include "../kernels/vulkan/oneway_real/lu_extract_l.glsl"
  ;
inline constexpr const char* vk_kernel_body_lu_extract_pivoted_l =
  #include "../kernels/vulkan/oneway_real/lu_extract_pivoted_l.glsl"
  ;
inline constexpr const char* vk_kernel_body_lu_extract_p =
  #include "../kernels/vulkan/oneway_real/lu_extract_p.glsl"
  ;

inline constexpr const char* vk_kernel_body_and_reduce =
  #include "../kernels/vulkan/oneway_integral/and_reduce.glsl"
  ;



struct kernel_src
  {
  template<typename eT>
  static inline std::string get_oneway_defines();

  static inline std::string get_oneway_source(const oneway_kernel_id::enum_id num);

  static inline void get_oneway_meta(const oneway_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers);

  static inline std::string get_twoway_source(const twoway_kernel_id::enum_id num);

  static inline void get_twoway_meta(const twoway_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers);

  static inline std::string get_zeroway_source(const zeroway_kernel_id::enum_id num);

  static inline void get_zeroway_meta(const zeroway_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers);

  static inline std::string get_oneway_real_source(const oneway_real_kernel_id::enum_id num);

  static inline void get_oneway_real_meta(const oneway_real_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers);

  static inline std::string get_oneway_integral_source(const oneway_integral_kernel_id::enum_id num);

  static inline void get_oneway_integral_meta(const oneway_integral_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers);
  };



template<typename eT>
inline
std::string
kernel_src::get_oneway_defines()
  {
  const size_t bytes     = sizeof(eT);
  const bool is_fp       = is_real<eT>::value;
  const bool is_signed_t = is_signed<eT>::value || is_fp;

  std::string s;
  s += "#define eT1 " + type_to_dev_string::map<eT>() + "\n";
  s += "#define fp_eT1 " + std::string(is_double<eT>::value ? "double" : "float") + "\n";
  s += "#define TO_ET1(x) eT1(x)\n";
  s += "#define TO_FP_ET1(x) fp_eT1(x)\n";
  s += "#define IS_SIGNED " + std::string(is_signed_t ? "1" : "0") + "\n";
  s += "#define IS_FP " + std::string(is_fp ? "1" : "0") + "\n";
  s += "#define IS_DOUBLE " + std::string(is_double<eT>::value ? "1" : "0") + "\n";
  s += "#define eT1_BITS "  + std::to_string(8 * bytes) + "u\n";

  if (bytes == 8)
    {
    s += "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n";
    s += "#define uint_eT1 uint64_t\n";
    if (is_fp) s += "uint_eT1 reinterpret_bits(eT1 v) { return doubleBitsToUint64(v); }\n";
    else       s += "uint_eT1 reinterpret_bits(eT1 v) { return uint64_t(v); }\n";
    }
  else
    {
    s += "#define uint_eT1 uint\n";
    if (is_fp) s += "uint_eT1 reinterpret_bits(eT1 v) { return floatBitsToUint(v); }\n";
    else       s += "uint_eT1 reinterpret_bits(eT1 v) { return uint(v); }\n";
    }

  if (is_fp)
    s += "uint_eT1 encode(eT1 v) { uint_eT1 b = reinterpret_bits(v); return ((b >> (eT1_BITS - 1u)) != uint_eT1(0)) ? (~b) : (b | (uint_eT1(1) << (eT1_BITS - 1u))); }\n";
  else if (is_signed<eT>::value)
    s += "uint_eT1 encode(eT1 v) { return reinterpret_bits(v) ^ (uint_eT1(1) << (eT1_BITS - 1u)); }\n";
  else
    s += "uint_eT1 encode(eT1 v) { return reinterpret_bits(v); }\n";

  return s;
  }



inline
std::string
kernel_src::get_oneway_source(const oneway_kernel_id::enum_id num)
  {
  switch (num)
    {
    case oneway_kernel_id::fliplr:
      return vk_kernel_body_fliplr;
    case oneway_kernel_id::flipud:
      return vk_kernel_body_flipud;

    case oneway_kernel_id::radix_sort_asc:
      return vk_kernel_body_radix_sort_asc;
    case oneway_kernel_id::radix_sort_desc:
      return vk_kernel_body_radix_sort_desc;

    case oneway_kernel_id::radix_sort_colwise_asc:
      return vk_kernel_body_radix_sort_colwise_asc;
    case oneway_kernel_id::radix_sort_colwise_desc:
      return vk_kernel_body_radix_sort_colwise_desc;
    case oneway_kernel_id::radix_sort_rowwise_asc:
      return vk_kernel_body_radix_sort_rowwise_asc;
    case oneway_kernel_id::radix_sort_rowwise_desc:
      return vk_kernel_body_radix_sort_rowwise_desc;

    case oneway_kernel_id::radix_sort_index_asc:
    case oneway_kernel_id::stable_radix_sort_index_asc:
      return vk_kernel_body_radix_sort_index_asc;
    case oneway_kernel_id::radix_sort_index_desc:
    case oneway_kernel_id::stable_radix_sort_index_desc:
      return vk_kernel_body_radix_sort_index_desc;

    case oneway_kernel_id::linspace:
      return vk_kernel_body_linspace;
    case oneway_kernel_id::logspace:
      return vk_kernel_body_logspace;
    case oneway_kernel_id::regspace_desc:
      return vk_kernel_body_regspace_desc;

    case oneway_kernel_id::shuffle:
      return vk_kernel_body_shuffle;
    case oneway_kernel_id::shuffle_large:
      return vk_kernel_body_shuffle_large;

    case oneway_kernel_id::rotate_180:
      return vk_kernel_body_rotate_180;

    case oneway_kernel_id::count_nonzeros:
      return vk_kernel_body_count_nonzeros;
    case oneway_kernel_id::find:
      return vk_kernel_body_find;
    case oneway_kernel_id::find_first:
      return vk_kernel_body_find_first;
    case oneway_kernel_id::find_last:
      return vk_kernel_body_find_last;

    case oneway_kernel_id::var_colwise:
      return vk_kernel_body_var_colwise;
    case oneway_kernel_id::var_rowwise:
      return vk_kernel_body_var_rowwise;
    case oneway_kernel_id::var:
      return vk_kernel_body_var;
    case oneway_kernel_id::submat_var:
      return vk_kernel_body_submat_var;

    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_oneway_source(): kernel not implemented for the Vulkan backend");
      return "";
    }
  }



inline
void
kernel_src::get_oneway_meta(const oneway_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers)
  {
  switch (num)
    {
    case oneway_kernel_id::fliplr:
    case oneway_kernel_id::flipud:
      push_fields = 5;
      num_buffers = 2;
      break;
    case oneway_kernel_id::radix_sort_asc:
    case oneway_kernel_id::radix_sort_desc:
      push_fields = 3;
      num_buffers = 2;
      break;
    case oneway_kernel_id::radix_sort_colwise_asc:
    case oneway_kernel_id::radix_sort_colwise_desc:
      push_fields = 6;
      num_buffers = 2;
      break;
    case oneway_kernel_id::radix_sort_rowwise_asc:
    case oneway_kernel_id::radix_sort_rowwise_desc:
      push_fields = 7;
      num_buffers = 2;
      break;
    case oneway_kernel_id::radix_sort_index_asc:
    case oneway_kernel_id::radix_sort_index_desc:
    case oneway_kernel_id::stable_radix_sort_index_asc:
    case oneway_kernel_id::stable_radix_sort_index_desc:
      push_fields = 5;
      num_buffers = 4;
      break;
    case oneway_kernel_id::linspace:
    case oneway_kernel_id::logspace:
    case oneway_kernel_id::regspace_desc:
      push_fields = 4;
      num_buffers = 2;
      break;
    case oneway_kernel_id::shuffle:
      push_fields = 11;
      num_buffers = 3;
      break;
    case oneway_kernel_id::shuffle_large:
      push_fields = 11;
      num_buffers = 4;
      break;
    case oneway_kernel_id::rotate_180:
      push_fields = 4;
      num_buffers = 2;
      break;
    case oneway_kernel_id::count_nonzeros:
      push_fields = 3;
      num_buffers = 2;
      break;
    case oneway_kernel_id::find:
      push_fields = 4;
      num_buffers = 3;
      break;
    case oneway_kernel_id::find_first:
    case oneway_kernel_id::find_last:
      push_fields = 5;
      num_buffers = 3;
      break;
    case oneway_kernel_id::var_colwise:
    case oneway_kernel_id::var_rowwise:
      push_fields = 9;
      num_buffers = 3;
      break;
    case oneway_kernel_id::var:
      push_fields = 4;
      num_buffers = 3;
      break;
    case oneway_kernel_id::submat_var:
      push_fields = 8;
      num_buffers = 3;
      break;
    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_oneway_meta(): kernel not implemented for the Vulkan backend");
      push_fields = 0; num_buffers = 0; break;
    }
  }



inline
std::string
kernel_src::get_twoway_source(const twoway_kernel_id::enum_id num)
  {
  switch (num)
    {
    case twoway_kernel_id::cross:
      return vk_kernel_body_cross;
    case twoway_kernel_id::rel_any_neq_colwise:
      return vk_kernel_body_rel_any_neq_colwise;
    case twoway_kernel_id::rel_any_neq_rowwise:
      return vk_kernel_body_rel_any_neq_rowwise;
    case twoway_kernel_id::rel_all_neq_colwise:
      return vk_kernel_body_rel_all_neq_colwise;
    case twoway_kernel_id::rel_all_neq_rowwise:
      return vk_kernel_body_rel_all_neq_rowwise;


    case twoway_kernel_id::max_colwise_conv_pre:
      return vk_kernel_body_max_colwise_conv_pre;
    case twoway_kernel_id::max_colwise_conv_post:
      return vk_kernel_body_max_colwise_conv_post;
    case twoway_kernel_id::max_rowwise_conv_pre:
      return vk_kernel_body_max_rowwise_conv_pre;
    case twoway_kernel_id::max_rowwise_conv_post:
      return vk_kernel_body_max_rowwise_conv_post;
    case twoway_kernel_id::min_colwise_conv_pre:
      return vk_kernel_body_min_colwise_conv_pre;
    case twoway_kernel_id::min_colwise_conv_post:
      return vk_kernel_body_min_colwise_conv_post;
    case twoway_kernel_id::min_rowwise_conv_pre:
      return vk_kernel_body_min_rowwise_conv_pre;
    case twoway_kernel_id::min_rowwise_conv_post:
      return vk_kernel_body_min_rowwise_conv_post;

    case twoway_kernel_id::sum_colwise_conv_pre:
      return vk_kernel_body_sum_colwise_conv_pre;
    case twoway_kernel_id::sum_colwise_conv_post:
      return vk_kernel_body_sum_colwise_conv_post;
    case twoway_kernel_id::sum_rowwise_conv_pre:
      return vk_kernel_body_sum_rowwise_conv_pre;
    case twoway_kernel_id::sum_rowwise_conv_post:
      return vk_kernel_body_sum_rowwise_conv_post;

    case twoway_kernel_id::dot:
      return vk_kernel_body_twoway_dot;
    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_twoway_source(): kernel not implemented for the Vulkan backend");
      return "";
    }
  }



inline
void
kernel_src::get_twoway_meta(const twoway_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers)
  {
  switch (num)
    {
    case twoway_kernel_id::cross:
      push_fields = 3;
      num_buffers = 3;
      break;
    case twoway_kernel_id::rel_any_neq_colwise:
    case twoway_kernel_id::rel_any_neq_rowwise:
    case twoway_kernel_id::rel_all_neq_colwise:
    case twoway_kernel_id::rel_all_neq_rowwise:
      push_fields = 5;
      num_buffers = 3;
      break;
      push_fields = 13;
      num_buffers = 3;
      break;
    case twoway_kernel_id::max_colwise_conv_pre:
    case twoway_kernel_id::max_colwise_conv_post:
    case twoway_kernel_id::max_rowwise_conv_pre:
    case twoway_kernel_id::max_rowwise_conv_post:
    case twoway_kernel_id::min_colwise_conv_pre:
    case twoway_kernel_id::min_colwise_conv_post:
    case twoway_kernel_id::min_rowwise_conv_pre:
    case twoway_kernel_id::min_rowwise_conv_post:
    case twoway_kernel_id::sum_colwise_conv_pre:
    case twoway_kernel_id::sum_colwise_conv_post:
    case twoway_kernel_id::sum_rowwise_conv_pre:
    case twoway_kernel_id::sum_rowwise_conv_post:
      push_fields = 6;
      num_buffers = 2;
      break;
    case twoway_kernel_id::dot:
      push_fields = 4;
      num_buffers = 3;
      break;
    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_twoway_meta(): kernel not implemented for the Vulkan backend");
      push_fields = 0;
      num_buffers = 0;
      break;
    }
  }



inline
std::string
kernel_src::get_zeroway_source(const zeroway_kernel_id::enum_id num)
  {
  switch (num)
    {
    case zeroway_kernel_id::shuffle_large_compute_locs: return vk_kernel_body_shuffle_large_compute_locs;

    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_zeroway_source(): kernel not implemented for the Vulkan backend");
      return "";
    }
  }



inline
void
kernel_src::get_zeroway_meta(const zeroway_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers)
  {
  switch (num)
    {
    case zeroway_kernel_id::shuffle_large_compute_locs:
      push_fields = 4;
      num_buffers = 2;
      break;

    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_zeroway_meta(): kernel not implemented for the Vulkan backend");
      push_fields = 0;
      num_buffers = 0;
      break;
    }
  }



inline
std::string
kernel_src::get_oneway_real_source(const oneway_real_kernel_id::enum_id num)
  {
  switch (num)
    {
    case oneway_real_kernel_id::vec_norm_1:        return vk_kernel_body_vec_norm_1;
    case oneway_real_kernel_id::vec_norm_k:        return vk_kernel_body_vec_norm_k;
    case oneway_real_kernel_id::vec_norm_2_robust: return vk_kernel_body_vec_norm_2_robust;
    case oneway_real_kernel_id::vec_norm_min:      return vk_kernel_body_vec_norm_min;
    case oneway_real_kernel_id::extract_cx:        return vk_kernel_body_extract_cx;

    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_oneway_real_source(): kernel not implemented for the Vulkan backend");
      return "";
    }
  }



inline
void
kernel_src::get_oneway_real_meta(const oneway_real_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers)
  {
  switch (num)
    {
    case oneway_real_kernel_id::vec_norm_1:
    case oneway_real_kernel_id::vec_norm_min:
      push_fields = 3;
      num_buffers = 2;
      break;
    case oneway_real_kernel_id::vec_norm_k:
      push_fields = 4;
      num_buffers = 2;
      break;
    case oneway_real_kernel_id::vec_norm_2_robust:
      push_fields = 4;
      num_buffers = 3;
      break;
    case oneway_real_kernel_id::extract_cx:
      push_fields = 7;
      num_buffers = 2;
      break;

    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_oneway_real_meta(): kernel not implemented for the Vulkan backend");
      push_fields = 0;
      num_buffers = 0;
      break;
    }
  }



inline
std::string
kernel_src::get_oneway_integral_source(const oneway_integral_kernel_id::enum_id num)
  {
  switch (num)
    {
    case oneway_integral_kernel_id::and_reduce: return vk_kernel_body_and_reduce;

    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_oneway_integral_source(): kernel not implemented for the Vulkan backend");
      return "";
    }
  }



inline
void
kernel_src::get_oneway_integral_meta(const oneway_integral_kernel_id::enum_id num, uword& push_fields, uint32_t& num_buffers)
  {
  switch (num)
    {
    case oneway_integral_kernel_id::and_reduce:
      push_fields = 3;
      num_buffers = 2;
      break;

    default:
      coot_stop_runtime_error("coot::vulkan::kernel_src::get_oneway_integral_meta(): kernel not implemented for the Vulkan backend");
      push_fields = 0;
      num_buffers = 0;
      break;
    }
  }
