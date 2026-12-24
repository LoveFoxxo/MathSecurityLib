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

// This file contains source code adapted from
// clMAGMA 1.3 (2014-11-14) and/or MAGMA 2.7 (2022-11-09).
// clMAGMA 1.3 and MAGMA 2.7 are distributed under a
// 3-clause BSD license as follows:
//
//  -- Innovative Computing Laboratory
//  -- Electrical Engineering and Computer Science Department
//  -- University of Tennessee
//  -- (C) Copyright 2009-2015
//
//  Redistribution and use in source and binary forms, with or without
//  modification, are permitted provided that the following conditions
//  are met:
//
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of the University of Tennessee, Knoxville nor the
//    names of its contributors may be used to endorse or promote products
//    derived from this software without specific prior written permission.
//
//  This software is provided by the copyright holders and contributors
//  ``as is'' and any express or implied warranties, including, but not
//  limited to, the implied warranties of merchantability and fitness for
//  a particular purpose are disclaimed. In no event shall the copyright
//  holders or contributors be liable for any direct, indirect, incidental,
//  special, exemplary, or consequential damages (including, but not
//  limited to, procurement of substitute goods or services; loss of use,
//  data, or profits; or business interruption) however caused and on any
//  theory of liability, whether in contract, strict liability, or tort
//  (including negligence or otherwise) arising in any way out of the use
//  of this software, even if advised of the possibility of such damage.



// Adaptations of magmablas_* functions to use existing bandicoot backend functionality.

template<typename eT>
inline
std::string
magma_kernel_preamble()
  {
  vulkan::runtime_t& rt  = get_rt().vk_rt;
  const std::string et   = vulkan::type_to_dev_string::map<eT>();
  const std::string uw   = rt.uword_str();
  const std::string fp64 = is_double<eT>::value ? "#extension GL_EXT_shader_explicit_arithmetic_types_float64 : require\n" : "";

  return
      std::string("#version 450\n")
      + rt.uword_ext()
      + fp64
      + "#define ET " + et + "\n"
      + "#define UWORD " + uw + "\n";
  }



inline constexpr const char* magma_syrk_body =
  #include "../../kernels/vulkan/magma_real/syrk.glsl"
  ;

inline constexpr const char* magma_trsm_body =
  #include "../../kernels/vulkan/magma_real/trsm.glsl"
  ;

inline constexpr const char* magma_laset_full_body =
  #include "../../kernels/vulkan/magma_real/laset_full.glsl"
  ;

inline constexpr const char* magma_laset_lower_body =
  #include "../../kernels/vulkan/magma_real/laset_lower.glsl"
  ;

inline constexpr const char* magma_laset_upper_body =
  #include "../../kernels/vulkan/magma_real/laset_upper.glsl"
  ;

inline constexpr const char* magma_laswpx_body =
  #include "../../kernels/vulkan/magma_real/laswpx.glsl"
  ;

inline constexpr const char* magma_transpose_magma_body =
  #include "../../kernels/vulkan/magma_real/transpose_magma.glsl"
  ;

inline constexpr const char* magma_transpose_inplace_odd_magma_body =
  #include "../../kernels/vulkan/magma_real/transpose_inplace_odd_magma.glsl"
  ;

inline constexpr const char* magma_transpose_inplace_even_magma_body =
  #include "../../kernels/vulkan/magma_real/transpose_inplace_even_magma.glsl"
  ;

inline constexpr const char* magma_trmm_body =
  #include "../../kernels/vulkan/magma_real/trmm.glsl"
  ;

inline constexpr const char* magma_gemv_body =
  #include "../../kernels/vulkan/magma_real/gemv.glsl"
  ;

inline constexpr const char* magma_laset_band_lower_body =
  #include "../../kernels/vulkan/magma_real/laset_band_lower.glsl"
  ;

inline constexpr const char* magma_laset_band_upper_body =
  #include "../../kernels/vulkan/magma_real/laset_band_upper.glsl"
  ;

inline constexpr const char* magma_lascl_full_body =
  #include "../../kernels/vulkan/magma_real/lascl_full.glsl"
  ;

inline constexpr const char* magma_lascl_lower_body =
  #include "../../kernels/vulkan/magma_real/lascl_lower.glsl"
  ;

inline constexpr const char* magma_lascl_upper_body =
  #include "../../kernels/vulkan/magma_real/lascl_upper.glsl"
  ;

inline constexpr const char* magma_lansy_max_lower_body =
  #include "../../kernels/vulkan/magma_real/lansy_max_lower.glsl"
  ;

inline constexpr const char* magma_lansy_max_upper_body =
  #include "../../kernels/vulkan/magma_real/lansy_max_upper.glsl"
  ;

inline constexpr const char* magma_symv_work_body =
  #include "../../kernels/vulkan/magma_real/symv_work.glsl"
  ;

inline constexpr const char* magma_syr2k_body =
  #include "../../kernels/vulkan/magma_real/syr2k.glsl"
  ;



template<typename uword_type, typename eT>
struct magma_syrk_push_t
  {
  uword_type n;
  uword_type K;
  uword_type c_offset;
  uword_type c_M_n_rows;
  uword_type a_offset;
  uword_type a_M_n_rows;
  uword_type uplo;
  uword_type trans_a;
  eT         alpha;
  eT         beta;
  };



template<typename eT>
inline
std::string
generate_magma_syrk_source()
  {
  return magma_kernel_preamble<eT>() + magma_syrk_body;
  }



template<typename eT>
inline
void
magma_syrk(magma_uplo_t uplo,
                magma_trans_t trans,
                magma_int_t n,
                magma_int_t k,
                eT alpha,
                dev_mem_t<eT> dA,
                magma_int_t ldda,
                eT beta,
                dev_mem_t<eT> dC,
                magma_int_t lddc,
                magma_queue_t /* q */)
  {
  if (n <= 0 || k < 0)
    {
    return;
    }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dC_offset = dC.vk_mem_ptr.offset;

  const bool tA = (trans != MagmaNoTrans);
  const uword uplo_val = (uplo == MagmaUpper) ? 1 : (uplo == MagmaLower) ? 2 : 0;

  const std::string name   = std::string("magma_syrk_") + (is_double<eT>::value ? "d" : "s");
  const std::string source = generate_magma_syrk_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_syrk_push_t<u64, eT>) : sizeof(magma_syrk_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, /*num_buffers*/ 2);

  VkDescriptorBufferInfo c_info = vulkan::make_buffer_info(dC);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  std::array<VkDescriptorBufferInfo, 2> infos = { c_info, a_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t gx = (uint32_t) (((uword) n + 15) / 16);
  const uint32_t gy = gx;

  if (rt.has_sizet64())
    {
    magma_syrk_push_t<u64, eT> push{};
    push.n          = (u64) n;
    push.K          = (u64) k;
    push.c_offset   = (u64) dC_offset;
    push.c_M_n_rows = (u64) lddc;
    push.a_offset   = (u64) dA_offset;
    push.a_M_n_rows = (u64) ldda;
    push.uplo       = (u64) uplo_val;
    push.trans_a    = (u64) (tA ? 1 : 0);
    push.alpha      = alpha;
    push.beta       = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_syrk_push_t<u32, eT> push{};
    push.n          = (u32) n;
    push.K          = (u32) k;
    push.c_offset   = (u32) dC_offset;
    push.c_M_n_rows = (u32) lddc;
    push.a_offset   = (u32) dA_offset;
    push.a_M_n_rows = (u32) ldda;
    push.uplo       = (u32) uplo_val;
    push.trans_a    = (u32) (tA ? 1 : 0);
    push.alpha      = alpha;
    push.beta       = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  }



template<typename uword_type, typename eT>
struct magma_trsm_push_t
  {
  uword_type m;
  uword_type n;
  uword_type ldda;
  uword_type lddb;
  uword_type dA_offset;
  uword_type dB_offset;
  eT         alpha;
  };



template<typename eT>
inline
std::string
generate_magma_trsm_source()
  {
  return magma_kernel_preamble<eT>() + magma_trsm_body;
  }



template<typename eT>
inline
void
magma_trsm(magma_side_t side,
                magma_uplo_t uplo,
                magma_trans_t trans,
                magma_diag_t diag,
                magma_int_t m,
                magma_int_t n,
                eT alpha,
                dev_mem_t<eT> dA,
                magma_int_t ldda,
                dev_mem_t<eT> dB,
                magma_int_t lddb,
                magma_queue_t /* q */)
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  if (!(uplo == MagmaUpper || uplo == MagmaLower))
    {
    coot_stop_runtime_error("magma_trsm: uplo must be MagmaUpper or MagmaLower");
    }
  if (!(side == MagmaLeft || side == MagmaRight))
    {
    coot_stop_runtime_error("magma_trsm: side must be MagmaLeft or MagmaRight");
    }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dB_offset = dB.vk_mem_ptr.offset;

  const bool is_right = (side == MagmaRight);
  const bool is_lower = (uplo == MagmaLower);
  const bool is_trans = (trans != MagmaNoTrans);
  const bool is_unit  = (diag == MagmaUnit);

  std::vector<std::string> macros;
  if (is_right)
    {
    macros.push_back("SIDE_RIGHT");
  }
  if (is_lower)
    {
      macros.push_back("UPLO_LOWER");
    }
  if (is_trans)
    {
    macros.push_back("TRANS_TRANS");
    }
  if (is_unit)
    {
    macros.push_back("DIAG_UNIT");
  }

  std::string name = std::string("magma_trsm_") + (is_double<eT>::value ? "d_" : "s_");
  name += (is_right ? "r" : "l");
  name += (is_lower ? "l" : "u");
  name += (is_trans ? "t" : "n");
  name += (is_unit  ? "u" : "n");

  const std::string source = generate_magma_trsm_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_trsm_push_t<u64, eT>)
                                            : sizeof(magma_trsm_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, macros, push_size, /*num_buffers*/ 2);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  VkDescriptorBufferInfo b_info = vulkan::make_buffer_info(dB);

  std::array<VkDescriptorBufferInfo, 2> infos = { a_info, b_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t threads = is_right ? (uint32_t) m : (uint32_t) n;
  const uint32_t gx = (threads + 63) / 64;

  if (rt.has_sizet64())
    {
    magma_trsm_push_t<u64, eT> push{};
    push.m         = (u64) m;
    push.n         = (u64) n;
    push.ldda      = (u64) ldda;
    push.lddb      = (u64) lddb;
    push.dA_offset = (u64) dA_offset;
    push.dB_offset = (u64) dB_offset;
    push.alpha     = alpha;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }
  else
    {
    magma_trsm_push_t<u32, eT> push{};
    push.m         = (u32) m;
    push.n         = (u32) n;
    push.ldda      = (u32) ldda;
    push.lddb      = (u32) lddb;
    push.dA_offset = (u32) dA_offset;
    push.dB_offset = (u32) dB_offset;
    push.alpha     = alpha;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }
  }



template<typename uword_type, typename eT>
struct magma_laset_push_t
  {
  uword_type m;
  uword_type n;
  uword_type ldda;
  uword_type dA_offset;
  eT         offdiag;
  eT         diag;
  };


template<typename eT>
inline
std::string
generate_magma_laset_source(magma_uplo_t uplo)
  {
  const char* body = (uplo == MagmaLower) ? magma_laset_lower_body
                   : (uplo == MagmaUpper) ? magma_laset_upper_body
                   : magma_laset_full_body;
  return magma_kernel_preamble<eT>()
      + "#define MAGMABLAS_BLK_X " + std::to_string(MAGMABLAS_BLK_X) + "\n"
      + "#define MAGMABLAS_BLK_Y " + std::to_string(MAGMABLAS_BLK_Y) + "\n"
      + body;
  }



template<typename eT>
inline
void
magmablas_laset(magma_uplo_t uplo,
                 magma_int_t m,
                 magma_int_t n,
                 eT offdiag,
                 eT diag,
                 dev_mem_t<eT> dA,
                 magma_int_t ldda,
                 magma_queue_t /* queue */)
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;

  const char* uplo_tag = (uplo == MagmaLower) ? "lower" : (uplo == MagmaUpper) ? "upper" : "full";

  const std::string name   = std::string("magma_laset_") + (is_double<eT>::value ? "d_" : "s_") + uplo_tag;
  const std::string source = generate_magma_laset_source<eT>(uplo);

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_laset_push_t<u64, eT>) : sizeof(magma_laset_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, /*num_buffers*/ 1);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, &a_info, 1);

  const uint32_t gx = (uint32_t) (((uword) m + MAGMABLAS_BLK_X - 1) / MAGMABLAS_BLK_X);
  const uint32_t gy = (uint32_t) (((uword) n + MAGMABLAS_BLK_Y - 1) / MAGMABLAS_BLK_Y);

  if (rt.has_sizet64())
    {
    magma_laset_push_t<u64, eT> push{};
    push.m         = (u64) m;
    push.n         = (u64) n;
    push.ldda      = (u64) ldda;
    push.dA_offset = (u64) dA_offset;
    push.offdiag   = offdiag;
    push.diag      = diag;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_laset_push_t<u32, eT> push{};
    push.m         = (u32) m;
    push.n         = (u32) n;
    push.ldda      = (u32) ldda;
    push.dA_offset = (u32) dA_offset;
    push.offdiag   = offdiag;
    push.diag      = diag;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  }



template<typename uword_type>
struct magma_laswp_push_t
  {
  uword_type n;
  uword_type ldx;
  uword_type ldy;
  uword_type dA_offset;
  uword_type piv_offset;
  uword_type npivots;
  };



template<typename eT>
inline
std::string
generate_magma_laswpx_source()
  {
  return magma_kernel_preamble<eT>() + magma_laswpx_body;
  }



template<typename eT>
inline
void
magmablas_laswpx(magma_int_t n,
                  dev_mem_t<eT> dA,
                  magma_int_t ldx,
                  magma_int_t ldy,
                  magma_int_t k1,
                  magma_int_t k2,
                  const magma_int_t* ipiv,
                  magma_int_t inci,
                  magma_queue_t /*q*/)
  {
  if (n <= 0)
    {
    return;
    }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;

  const std::string name   = std::string("magma_laswpx_") + (is_double<eT>::value ? "d" : "s");
  const std::string source = generate_magma_laswpx_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_laswp_push_t<u64>) : sizeof(magma_laswp_push_t<u32>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, 2);

  for (magma_int_t k = k1 - 1; k < k2; k += MAGMABLAS_LASWP_MAX_PIVOTS)
    {
    const magma_int_t npivots = std::min<magma_int_t>(MAGMABLAS_LASWP_MAX_PIVOTS, k2 - k);

    coot_vk_mem piv_mem = rt.acquire_memory<int32_t>((uword) npivots);
    dev_mem_t<int32_t> piv_mem_dev;
    piv_mem_dev.vk_mem_ptr = piv_mem;
    std::vector<int32_t> piv((size_t) npivots);
    for (magma_int_t j = 0; j < npivots; ++j)
      {
      piv[j] = (int32_t) (ipiv[(k + j) * inci] - k - 1);
      }
    vulkan::copy_into_dev_mem(piv_mem_dev, piv.data(), (uword) npivots);

    VkDescriptorBufferInfo at_info  = vulkan::make_buffer_info(dA);
    VkDescriptorBufferInfo piv_info = vulkan::make_buffer_info(piv_mem);

    std::array<VkDescriptorBufferInfo, 2> infos = { at_info, piv_info };
    VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 2);

    const uint32_t gx = (uint32_t) (((uword) n + 63) / 64);

    const size_t batch_offset     = dA_offset + (size_t) k * (size_t) ldx;
    const size_t piv_offset_elems = piv_mem.offset;

    if (rt.has_sizet64())
      {
      magma_laswp_push_t<u64> push{};
      push.n          = (u64) n;
      push.ldx        = (u64) ldx;
      push.ldy        = (u64) ldy;
      push.dA_offset  = (u64) batch_offset;
      push.piv_offset = (u64) piv_offset_elems;
      push.npivots    = (u64) npivots;
      vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
      }
    else
      {
      magma_laswp_push_t<u32> push{};
      push.n          = (u32) n;
      push.ldx        = (u32) ldx;
      push.ldy        = (u32) ldy;
      push.dA_offset  = (u32) batch_offset;
      push.piv_offset = (u32) piv_offset_elems;
      push.npivots    = (u32) npivots;
      vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
      }

    rt.release_memory(piv_mem);
    }
  }


template<typename eT>
inline
void
magmablas_laswp(magma_int_t n,
                 dev_mem_t<eT> dAT,
                 magma_int_t ldda,
                 magma_int_t k1,
                 magma_int_t k2,
                 const magma_int_t* ipiv,
                 magma_int_t inci,
                 magma_queue_t q)
  {
  magmablas_laswpx<eT>(n, dAT, ldda, 1, k1, k2, ipiv, inci, q);
  }



template<typename uword_type>
struct magma_transpose_push_t
  {
  uword_type m;
  uword_type n;
  uword_type ldda;
  uword_type lddat;
  uword_type dA_offset;
  uword_type dAT_offset;
  };



template<typename eT>
inline
std::string
generate_magma_transpose_source()
  {
  return magma_kernel_preamble<eT>()
      + "#define MAGMABLAS_TRANS_NB " + std::to_string(MAGMABLAS_TRANS_NB) + "\n"
      + "#define MAGMABLAS_TRANS_NX " + std::to_string(MAGMABLAS_TRANS_NX) + "\n"
      + "#define MAGMABLAS_TRANS_NY " + std::to_string(MAGMABLAS_TRANS_NY) + "\n"
      + magma_transpose_magma_body;
  }



template<typename eT>
inline
void
magmablas_transpose(magma_int_t m,
                     magma_int_t n,
                     dev_mem_t<eT> dA,
                     magma_int_t ldda,
                     dev_mem_t<eT> dAT,
                     magma_int_t lddat,
                     magma_queue_t /*q*/)
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }
  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dAT_offset = dAT.vk_mem_ptr.offset;

  const std::string name = std::string("magma_transpose_") + (is_double<eT>::value ? "d" : "s");
  const std::string source = generate_magma_transpose_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_transpose_push_t<u64>) : sizeof(magma_transpose_push_t<u32>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, /*num_buffers*/ 2);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  VkDescriptorBufferInfo at_info = vulkan::make_buffer_info(dAT);

  std::array<VkDescriptorBufferInfo, 2> infos = { a_info, at_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t gx = (uint32_t) (((uword) m + MAGMABLAS_TRANS_NB - 1) / MAGMABLAS_TRANS_NB);
  const uint32_t gy = (uint32_t) (((uword) n + MAGMABLAS_TRANS_NB - 1) / MAGMABLAS_TRANS_NB);

  if (rt.has_sizet64())
    {
    magma_transpose_push_t<u64> push{};
    push.m          = (u64) m;
    push.n          = (u64) n;
    push.ldda       = (u64) ldda;
    push.lddat      = (u64) lddat;
    push.dA_offset  = (u64) dA_offset;
    push.dAT_offset = (u64) dAT_offset;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_transpose_push_t<u32> push{};
    push.m          = (u32) m;
    push.n          = (u32) n;
    push.ldda       = (u32) ldda;
    push.lddat      = (u32) lddat;
    push.dA_offset  = (u32) dA_offset;
    push.dAT_offset = (u32) dAT_offset;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  }



template<typename uword_type>
struct magma_transpose_inplace_push_t
  {
  uword_type n;
  uword_type ldda;
  uword_type dA_offset;
  };



template<typename eT>
inline
std::string
generate_magma_transpose_inplace_source(const bool odd)
  {
  return magma_kernel_preamble<eT>()
      + "#define MAGMABLAS_TRANS_INPLACE_NB " + std::to_string(MAGMABLAS_TRANS_INPLACE_NB) + "\n"
      + (odd ? magma_transpose_inplace_odd_magma_body : magma_transpose_inplace_even_magma_body);
  }



template<typename eT>
inline
void
magmablas_transpose_inplace(magma_int_t n,
                             dev_mem_t<eT> dA,
                             magma_int_t ldda,
                             magma_queue_t /*q*/)
  {
  if (n <= 0)
    {
    return;
    }
  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;

  const magma_int_t nblock = (n + MAGMABLAS_TRANS_INPLACE_NB - 1) / MAGMABLAS_TRANS_INPLACE_NB;
  const bool odd = (nblock % 2 == 1);

  const std::string name   = std::string("magma_transpose_inplace_") + (odd ? "odd_" : "even_") + (is_double<eT>::value ? "d" : "s");
  const std::string source = generate_magma_transpose_inplace_source<eT>(odd);

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_transpose_inplace_push_t<u64>) : sizeof(magma_transpose_inplace_push_t<u32>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, 1);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, &a_info, 1);

  const uint32_t gx = (uint32_t) (odd ? nblock : (nblock + 1));
  const uint32_t gy = (uint32_t) (odd ? (nblock + 1) / 2 : nblock / 2);

  if (rt.has_sizet64())
    {
    magma_transpose_inplace_push_t<u64> push{};
    push.n         = (u64) n;
    push.ldda      = (u64) ldda;
    push.dA_offset = (u64) dA_offset;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_transpose_inplace_push_t<u32> push{};
    push.n         = (u32) n;
    push.ldda      = (u32) ldda;
    push.dA_offset = (u32) dA_offset;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  }



inline void magmablas_slaset(magma_uplo_t uplo, magma_int_t m, magma_int_t n, float  offdiag, float  diag, dev_mem_t<float>  dA, magma_int_t ldda, magma_queue_t q)
  { magmablas_laset<float >(uplo, m, n, offdiag, diag, dA, ldda, q); }



inline void magmablas_dlaset(magma_uplo_t uplo, magma_int_t m, magma_int_t n, double offdiag, double diag, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t q)
{ magmablas_laset<double>(uplo, m, n, offdiag, diag, dA, ldda, q); }



inline void magmablas_slaswp(magma_int_t n, dev_mem_t<float>  dAT, magma_int_t ldda, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t q)
  { magmablas_laswp<float >(n, dAT, ldda, k1, k2, ipiv, inci, q); }



inline void magmablas_dlaswp(magma_int_t n, dev_mem_t<double> dAT, magma_int_t ldda, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t q)
{ magmablas_laswp<double>(n, dAT, ldda, k1, k2, ipiv, inci, q); }



inline void magmablas_slaswpx(magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldx, magma_int_t ldy, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t q)
  { magmablas_laswpx<float >(n, dA, ldx, ldy, k1, k2, ipiv, inci, q); }



inline void magmablas_dlaswpx(magma_int_t n, dev_mem_t<double> dA, magma_int_t ldx, magma_int_t ldy, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t q)
  { magmablas_laswpx<double>(n, dA, ldx, ldy, k1, k2, ipiv, inci, q); }



inline void magmablas_slaset_band(magma_uplo_t uplo, magma_int_t m, magma_int_t n, magma_int_t k, float  offdiag, float  diag, dev_mem_t<float>  dA, magma_int_t ldda, magma_queue_t q)
  { magmablas_laset_band<float >(uplo, m, n, k, offdiag, diag, dA, ldda, q); }
inline void magmablas_dlaset_band(magma_uplo_t uplo, magma_int_t m, magma_int_t n, magma_int_t k, double offdiag, double diag, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t q)
  { magmablas_laset_band<double>(uplo, m, n, k, offdiag, diag, dA, ldda, q); }



inline void magmablas_stranspose(magma_int_t m, magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dAT, magma_int_t lddat, magma_queue_t q)
  { magmablas_transpose<float >(m, n, dA, ldda, dAT, lddat, q); }



inline void magmablas_dtranspose(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dAT, magma_int_t lddat, magma_queue_t q)
{ magmablas_transpose<double>(m, n, dA, ldda, dAT, lddat, q); }



inline void magmablas_stranspose_inplace(magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, magma_queue_t q)
  { magmablas_transpose_inplace<float >(n, dA, ldda, q); }



inline void magmablas_dtranspose_inplace(magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t q)
{ magmablas_transpose_inplace<double>(n, dA, ldda, q); }



template<typename uword_type, typename eT>
struct magma_lascl_push_t
  {
  uword_type m;
  uword_type n;
  uword_type ldda;
  uword_type dA_offset;
  eT         scale;
  };



template<typename eT>
inline
std::string
generate_magma_lascl_source(magma_type_t type)
  {
  const char* body = (type == MagmaLower) ? magma_lascl_lower_body
                   : (type == MagmaUpper) ? magma_lascl_upper_body
                   : magma_lascl_full_body;
  return magma_kernel_preamble<eT>()
      + "#define MAGMABLAS_LASCL_NB " + std::to_string(MAGMABLAS_LASCL_NB) + "\n"
      + body;
  }



template<typename eT>
inline
void
magmablas_lascl(magma_type_t type, eT cfrom, eT cto, magma_int_t m, magma_int_t n,
                dev_mem_t<eT> dA, magma_int_t ldda,
                magma_int_t* info)
  {
  *info = 0;
  if (m <= 0 || n <= 0)  { return; }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;

  const char* uplo_tag = (type == MagmaUpper) ? "u" : (type == MagmaLower) ? "l" : "f";

  const std::string name   = std::string("magma_lascl_") + (is_double<eT>::value ? "d_" : "s_") + uplo_tag;
  const std::string source = generate_magma_lascl_source<eT>(type);

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_lascl_push_t<u64, eT>)
                                            : sizeof(magma_lascl_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, /*num_buffers*/ 1);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, &a_info, 1);

  // one NB x 1 workgroup per NB rows; each thread loops across its row (see the kernel sources)
  const uint32_t gx = (uint32_t) (((uword) m + MAGMABLAS_LASCL_NB - 1) / MAGMABLAS_LASCL_NB);
  const uint32_t gy = 1;

  if (rt.has_sizet64())
    {
    magma_lascl_push_t<u64, eT> push{};
    push.m         = (u64) m;
    push.n         = (u64) n;
    push.ldda      = (u64) ldda;
    push.dA_offset = (u64) dA_offset;
    push.scale     = cto / cfrom;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_lascl_push_t<u32, eT> push{};
    push.m         = (u32) m;
    push.n         = (u32) n;
    push.ldda      = (u32) ldda;
    push.dA_offset = (u32) dA_offset;
    push.scale     = cto / cfrom;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  }



inline void magmablas_slascl(magma_type_t type, magma_int_t, magma_int_t, float  cfrom, float  cto, magma_int_t m, magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, magma_queue_t /*q*/, magma_int_t* info)
  { magmablas_lascl<float >(type, cfrom, cto, m, n, dA, ldda, info); }



inline void magmablas_dlascl(magma_type_t type, magma_int_t, magma_int_t, double cfrom, double cto, magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t /*q*/, magma_int_t* info)
  { magmablas_lascl<double>(type, cfrom, cto, m, n, dA, ldda, info); }



template<typename uword_type>
struct magma_lansy_push_t
  {
  uword_type n;
  uword_type ldda;
  uword_type dA_offset;
  uword_type dwork_offset;
  };



template<typename eT>
inline
std::string
generate_magma_lansy_source(magma_uplo_t uplo)
  {
  const char* body = (uplo == MagmaUpper) ? magma_lansy_max_upper_body : magma_lansy_max_lower_body;
  return magma_kernel_preamble<eT>()
      + "#define MAGMABLAS_LANSY_MAX_BS " + std::to_string(MAGMABLAS_LANSY_MAX_BS) + "\n"
      + body;
  }



template<typename eT>
inline
eT
magmablas_lansy(magma_norm_t, magma_uplo_t uplo, magma_int_t n,
                dev_mem_t<eT> dA, magma_int_t ldda,
                dev_mem_t<eT> dwork, magma_queue_t q)
  {
  if (n == 0)  { return eT(0); }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  const size_t dwork_dev_offset = dwork.vk_mem_ptr.offset;

  const std::string name   = std::string("magma_lansy_max_") + (is_double<eT>::value ? "d_" : "s_") + ((uplo == MagmaUpper) ? "u" : "l");
  const std::string source = generate_magma_lansy_source<eT>(uplo);

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_lansy_push_t<u64>) : sizeof(magma_lansy_push_t<u32>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, /*num_buffers*/ 2);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);
  VkDescriptorBufferInfo w_info = vulkan::make_buffer_info(dwork);

  std::array<VkDescriptorBufferInfo, 2> infos = { a_info, w_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t gx = (uint32_t) (((uword) n + MAGMABLAS_LANSY_MAX_BS - 1) / MAGMABLAS_LANSY_MAX_BS);

  if (rt.has_sizet64())
    {
    magma_lansy_push_t<u64> push{};
    push.n            = (u64) n;
    push.ldda         = (u64) ldda;
    push.dA_offset    = (u64) dA_offset;
    push.dwork_offset = (u64) dwork_dev_offset;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }
  else
    {
    magma_lansy_push_t<u32> push{};
    push.n            = (u32) n;
    push.ldda         = (u32) ldda;
    push.dA_offset    = (u32) dA_offset;
    push.dwork_offset = (u32) dwork_dev_offset;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }

  cpu_memory::mem_array<eT> w_host(n);
  magma_getmatrix<eT>(1, n, dwork, 1, w_host.memptr(), 1, q);

  eT result = eT(0);
  for (magma_int_t i = 0; i < n; ++i)
    {
    result = std::max(result, w_host.memptr()[i]);
    }
  return result;
  }



inline float magmablas_slansy(magma_norm_t norm, magma_uplo_t uplo, magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dwork, magma_int_t, magma_queue_t q)
  { return magmablas_lansy<float >(norm, uplo, n, dA, ldda, dwork, q); }



inline double magmablas_dlansy(magma_norm_t norm, magma_uplo_t uplo, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dwork, magma_int_t, magma_queue_t q)
  { return magmablas_lansy<double>(norm, uplo, n, dA, ldda, dwork, q); }



template<typename uword_type, typename eT>
struct magma_symv_work_push_t
  {
  uword_type n;
  uword_type ldda;
  uword_type dA_offset;
  uword_type dx_offset;
  uword_type incx;
  uword_type dy_offset;
  uword_type incy;
  eT         alpha;
  eT         beta;
  };



template<typename eT>
inline
std::string
generate_magma_symv_work_source()
  {
  return magma_kernel_preamble<eT>() + magma_symv_work_body;
  }



template<typename eT>
inline
void
magmablas_symv_work(magma_uplo_t uplo, magma_int_t n,
                    eT alpha,
                    dev_mem_t<eT> dA, magma_int_t ldda,
                    dev_mem_t<eT> dx, magma_int_t incx,
                    eT beta,
                    dev_mem_t<eT> dy, magma_int_t incy)
  {
  if (n <= 0)  { return; }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dx_offset = dx.vk_mem_ptr.offset;
  size_t dy_offset = dy.vk_mem_ptr.offset;

  std::vector<std::string> macros;
  macros.push_back((uplo == MagmaUpper) ? "UPLO_UPPER" : "UPLO_LOWER");

  const std::string name   = std::string("magma_symv_work_") + (is_double<eT>::value ? "d_" : "s_") + ((uplo == MagmaUpper) ? "u" : "l");
  const std::string source = generate_magma_symv_work_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_symv_work_push_t<u64, eT>)
                                            : sizeof(magma_symv_work_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, macros, push_size, /*num_buffers*/ 3);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);
  VkDescriptorBufferInfo x_info = vulkan::make_buffer_info(dx);
  VkDescriptorBufferInfo y_info = vulkan::make_buffer_info(dy);

  std::array<VkDescriptorBufferInfo, 3> infos = { a_info, x_info, y_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 3);

  const uint32_t gx = (uint32_t) (((uword) n + 63) / 64);

  if (rt.has_sizet64())
    {
    magma_symv_work_push_t<u64, eT> push{};
    push.n         = (u64) n;
    push.ldda      = (u64) ldda;
    push.dA_offset = (u64) dA_offset;
    push.dx_offset = (u64) dx_offset;
    push.incx      = (u64) incx;
    push.dy_offset = (u64) dy_offset;
    push.incy      = (u64) incy;
    push.alpha     = alpha;
    push.beta      = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }
  else
    {
    magma_symv_work_push_t<u32, eT> push{};
    push.n         = (u32) n;
    push.ldda      = (u32) ldda;
    push.dA_offset = (u32) dA_offset;
    push.dx_offset = (u32) dx_offset;
    push.incx      = (u32) incx;
    push.dy_offset = (u32) dy_offset;
    push.incy      = (u32) incy;
    push.alpha     = alpha;
    push.beta      = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }
  }



inline void magmablas_ssymv_work(magma_uplo_t uplo, magma_int_t n, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dx, magma_int_t incx, float  beta, dev_mem_t<float>  dy, magma_int_t incy, dev_mem_t<float>, magma_int_t, magma_queue_t)
  { magmablas_symv_work<float >(uplo, n, alpha, dA, ldda, dx, incx, beta, dy, incy); }



inline void magmablas_dsymv_work(magma_uplo_t uplo, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, double beta, dev_mem_t<double> dy, magma_int_t incy, dev_mem_t<double>, magma_int_t, magma_queue_t)
  { magmablas_symv_work<double>(uplo, n, alpha, dA, ldda, dx, incx, beta, dy, incy); }



template<typename uword_type, typename eT>
struct magma_syr2k_push_t
  {
  uword_type n;
  uword_type K;
  uword_type ldda;
  uword_type lddb;
  uword_type lddc;
  uword_type lddc_out;
  uword_type dA_offset;
  uword_type dB_offset;
  uword_type dC_offset;
  uword_type dC_out_offset;
  uword_type uplo;
  uword_type trans;
  eT         alpha;
  eT         beta;
  };



template<typename eT>
inline
std::string
generate_magma_syr2k_source()
  {
  return magma_kernel_preamble<eT>() + magma_syr2k_body;
  }



template<typename eT>
inline
void
magmablas_syr2k(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k,
                eT alpha,
                dev_mem_t<eT> dA, magma_int_t ldda,
                dev_mem_t<eT> dB, magma_int_t lddb,
                eT beta,
                dev_mem_t<eT> dC, magma_int_t lddc)
  {
  if (n <= 0 || k <= 0)  { return; }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dB_offset = dB.vk_mem_ptr.offset;
  size_t dC_offset = dC.vk_mem_ptr.offset;

  const uword uplo_val  = (uplo == MagmaUpper) ? 1 : 2;
  const uword trans_val = (trans != MagmaNoTrans) ? 1 : 0;

  const std::string name = std::string("magma_syr2k_") + (is_double<eT>::value ? "d" : "s");
  const std::string source = generate_magma_syr2k_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_syr2k_push_t<u64, eT>)
                                            : sizeof(magma_syr2k_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, /*num_buffers*/ 4);

  const size_t c_elems = (size_t) n * (size_t) n;
  coot_vk_mem c_mem = rt.acquire_memory<eT>(c_elems);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  VkDescriptorBufferInfo b_info = vulkan::make_buffer_info(dB);

  VkDescriptorBufferInfo c_in_info = vulkan::make_buffer_info(dC);

  VkDescriptorBufferInfo c_out_info = vulkan::make_buffer_info(c_mem);

  std::array<VkDescriptorBufferInfo, 4> infos = { a_info, b_info, c_in_info, c_out_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 4);

  const uint32_t gx = (uint32_t) (((uword) n + 15) / 16);
  const uint32_t gy = (uint32_t) (((uword) n + 15) / 16);

  if (rt.has_sizet64())
    {
    magma_syr2k_push_t<u64, eT> push{};
    push.n             = (u64) n;
    push.K             = (u64) k;
    push.ldda          = (u64) ldda;
    push.lddb          = (u64) lddb;
    push.lddc          = (u64) lddc;
    push.lddc_out      = (u64) n;
    push.dA_offset     = (u64) dA_offset;
    push.dB_offset     = (u64) dB_offset;
    push.dC_offset     = (u64) dC_offset;
    push.dC_out_offset = (u64) c_mem.offset;
    push.uplo          = (u64) uplo_val;
    push.trans         = (u64) trans_val;
    push.alpha         = alpha;
    push.beta          = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_syr2k_push_t<u32, eT> push{};
    push.n             = (u32) n;
    push.K             = (u32) k;
    push.ldda          = (u32) ldda;
    push.lddb          = (u32) lddb;
    push.lddc          = (u32) lddc;
    push.lddc_out      = (u32) n;
    push.dA_offset     = (u32) dA_offset;
    push.dB_offset     = (u32) dB_offset;
    push.dC_offset     = (u32) dC_offset;
    push.dC_out_offset = (u32) c_mem.offset;
    push.uplo          = (u32) uplo_val;
    push.trans         = (u32) trans_val;
    push.alpha         = alpha;
    push.beta          = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }

  std::vector<VkBufferCopy> regions((size_t) n);
  for (magma_int_t j = 0; j < n; ++j)
    {
    const magma_int_t i_start = (uplo == MagmaUpper) ? 0 : j;
    const magma_int_t i_end   = (uplo == MagmaUpper) ? (j + 1) : n;

    regions[j].srcOffset = (VkDeviceSize) (c_mem.offset + (size_t) i_start + (size_t) j * (size_t) n) * sizeof(eT);
    regions[j].dstOffset = (VkDeviceSize) (dC_offset + (size_t) i_start + (size_t) j * (size_t) lddc) * sizeof(eT);
    regions[j].size      = (VkDeviceSize) (i_end - i_start) * sizeof(eT);
    }

  rt.copy_device_to_device(c_mem.buffer, dC.vk_mem_ptr.buffer, regions.data(), (uword) n);
  rt.release_memory(c_mem);
  }



inline void magmablas_ssyr2k(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, float  alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, float  beta, dev_mem_t<float>  dC, magma_int_t lddc, magma_queue_t)
  {
  magmablas_syr2k<float >(uplo, trans, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc);
  }



inline void magmablas_dsyr2k(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, double beta, dev_mem_t<double> dC, magma_int_t lddc, magma_queue_t)
  {
  magmablas_syr2k<double>(uplo, trans, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc);
  }



template<typename uword_type, typename eT>
struct magma_trmm_push_t
  {
  uword_type m;
  uword_type n;
  uword_type ldda;
  uword_type lddb;
  uword_type lddt;
  uword_type dA_offset;
  uword_type dB_offset;
  uword_type dT_offset;
  eT         alpha;
  };


template<typename eT>
inline
std::string
generate_magma_trmm_source()
  {
  return magma_kernel_preamble<eT>() + magma_trmm_body;
  }


template<typename eT>
inline
void
magma_trmm(magma_side_t side, magma_uplo_t uplo,
           magma_trans_t trans, magma_diag_t diag,
           magma_int_t m, magma_int_t n,
           eT alpha,
           dev_mem_t<eT> dA, magma_int_t ldda,
           dev_mem_t<eT> dB, magma_int_t lddb,
           magma_queue_t)
  {
  if (m <= 0 || n <= 0)  { return; }

  if (!(uplo == MagmaUpper || uplo == MagmaLower))
    {
    coot_stop_runtime_error("magma_trmm: uplo must be MagmaUpper or MagmaLower");
    }
  if (!(side == MagmaLeft || side == MagmaRight))
    {
    coot_stop_runtime_error("magma_trmm: side must be MagmaLeft or MagmaRight");
    }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dB_offset = dB.vk_mem_ptr.offset;

  const bool is_right = (side == MagmaRight);
  const bool is_lower = (uplo == MagmaLower);
  const bool is_trans = (trans != MagmaNoTrans);
  const bool is_unit  = (diag == MagmaUnit);

  std::vector<std::string> macros;
  if (is_right)
    {
    macros.push_back("SIDE_RIGHT");
  }
  if (is_lower)
    {
    macros.push_back("UPLO_LOWER");
    }
  else
    {
    macros.push_back("UPLO_UPPER");
    }

  if (is_trans)
    {
    macros.push_back("TRANS_TRANS");
    }

    if (is_unit)
      {
      macros.push_back("DIAG_UNIT");
      }

  std::string name = std::string("magma_trmm_") + (is_double<eT>::value ? "d_" : "s_");
  name += (is_right ? "r" : "l");
  name += (is_lower ? "l" : "u");
  name += (is_trans ? "t" : "n");
  name += (is_unit  ? "u" : "n");

  const std::string source = generate_magma_trmm_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_trmm_push_t<u64, eT>) : sizeof(magma_trmm_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, macros, push_size, /*num_buffers*/ 3);

  const size_t t_elems = (size_t) m * (size_t) n;
  coot_vk_mem t_mem = rt.acquire_memory<eT>(t_elems);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  VkDescriptorBufferInfo b_info = vulkan::make_buffer_info(dB);

  VkDescriptorBufferInfo t_info = vulkan::make_buffer_info(t_mem);

  std::array<VkDescriptorBufferInfo, 3> infos = { a_info, b_info, t_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 3);

  const uint32_t gx = (uint32_t) (((uword) m + 15) / 16);
  const uint32_t gy = (uint32_t) (((uword) n + 15) / 16);

  if (rt.has_sizet64())
    {
    magma_trmm_push_t<u64, eT> push{};
    push.m         = (u64) m;
    push.n         = (u64) n;
    push.ldda      = (u64) ldda;
    push.lddb      = (u64) lddb;
    push.lddt      = (u64) m;
    push.dA_offset = (u64) dA_offset;
    push.dB_offset = (u64) dB_offset;
    push.dT_offset = (u64) t_mem.offset;
    push.alpha     = alpha;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_trmm_push_t<u32, eT> push{};
    push.m         = (u32) m;
    push.n         = (u32) n;
    push.ldda      = (u32) ldda;
    push.lddb      = (u32) lddb;
    push.lddt      = (u32) m;
    push.dA_offset = (u32) dA_offset;
    push.dB_offset = (u32) dB_offset;
    push.dT_offset = (u32) t_mem.offset;
    push.alpha     = alpha;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }

  std::vector<VkBufferCopy> regions((size_t) n);
  for (magma_int_t j = 0; j < n; ++j)
    {
    regions[j].srcOffset = (VkDeviceSize) (t_mem.offset + (size_t) j * (size_t) m) * sizeof(eT);
    regions[j].dstOffset = (VkDeviceSize) (dB_offset + (size_t) j * (size_t) lddb) * sizeof(eT);
    regions[j].size      = (VkDeviceSize) m * sizeof(eT);
    }

  rt.copy_device_to_device(t_mem.buffer, dB.vk_mem_ptr.buffer, regions.data(), (uword) n);
  rt.release_memory(t_mem);
  }



template<typename uword_type, typename eT>
struct magma_gemv_push_t
  {
  uword_type m;
  uword_type n;
  uword_type ldda;
  uword_type dA_offset;
  uword_type dx_offset;
  uword_type incx;
  uword_type dy_offset;
  uword_type incy;
  eT         alpha;
  eT         beta;
  };


template<typename eT>
inline
std::string
generate_magma_gemv_source()
  {
  return magma_kernel_preamble<eT>() + magma_gemv_body;
  }


template<typename eT>
inline
void
magma_gemv(magma_trans_t trans,
           magma_int_t m, magma_int_t n,
           eT alpha,
           dev_mem_t<eT> dA, magma_int_t ldda,
           dev_mem_t<eT> dx, magma_int_t incx,
           eT beta,
           dev_mem_t<eT> dy, magma_int_t incy,
           magma_queue_t)
  {
  if (m <= 0 || n <= 0)  { return; }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dx_offset = dx.vk_mem_ptr.offset;
  size_t dy_offset = dy.vk_mem_ptr.offset;

  const bool is_trans = (trans != MagmaNoTrans);

  std::vector<std::string> macros;
  if (is_trans)
    {
    macros.push_back("TRANS_TRANS");
    }

  const std::string name = std::string("magma_gemv_") + (is_double<eT>::value ? "d_" : "s_") + (is_trans ? "t" : "n");
  const std::string source = generate_magma_gemv_source<eT>();

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_gemv_push_t<u64, eT>) : sizeof(magma_gemv_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, macros, push_size, /*num_buffers*/ 3);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);

  VkDescriptorBufferInfo x_info = vulkan::make_buffer_info(dx);

  VkDescriptorBufferInfo y_info = vulkan::make_buffer_info(dy);

  std::array<VkDescriptorBufferInfo, 3> infos = { a_info, x_info, y_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 3);

  const uint32_t threads = is_trans ? (uint32_t) n : (uint32_t) m;
  const uint32_t gx = (threads + 63) / 64;

  if (rt.has_sizet64())
    {
    magma_gemv_push_t<u64, eT> push{};
    push.m         = (u64) m;
    push.n         = (u64) n;
    push.ldda      = (u64) ldda;
    push.dA_offset = (u64) dA_offset;
    push.dx_offset = (u64) dx_offset;
    push.incx      = (u64) incx;
    push.dy_offset = (u64) dy_offset;
    push.incy      = (u64) incy;
    push.alpha     = alpha;
    push.beta      = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }
  else
    {
    magma_gemv_push_t<u32, eT> push{};
    push.m         = (u32) m;
    push.n         = (u32) n;
    push.ldda      = (u32) ldda;
    push.dA_offset = (u32) dA_offset;
    push.dx_offset = (u32) dx_offset;
    push.incx      = (u32) incx;
    push.dy_offset = (u32) dy_offset;
    push.incy      = (u32) incy;
    push.alpha     = alpha;
    push.beta      = beta;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, 1, 1);
    }
  }



template<typename uword_type, typename eT>
struct magma_laset_band_push_t
  {
  uword_type m;
  uword_type n;
  uword_type k;
  uword_type ldda;
  uword_type dA_offset;
  eT         offdiag;
  eT         diag;
  };


template<typename eT>
inline
std::string
generate_magma_laset_band_source(magma_uplo_t uplo)
  {
  const char* body = (uplo == MagmaUpper) ? magma_laset_band_upper_body : magma_laset_band_lower_body;
  return magma_kernel_preamble<eT>() + body;
  }


template<typename eT>
inline
void
magmablas_laset_band(magma_uplo_t uplo,
                     magma_int_t m, magma_int_t n, magma_int_t k,
                     eT offdiag, eT diag,
                     dev_mem_t<eT> dA, magma_int_t ldda,
                     magma_queue_t)
  {
  if (m <= 0 || n <= 0 || k <= 0)  { return; }
  if (!(uplo == MagmaUpper || uplo == MagmaLower))
    {
    coot_stop_runtime_error("magma_laset_band: uplo must be MagmaUpper or MagmaLower");
    }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;

  const std::string name = std::string("magma_laset_band_") + (is_double<eT>::value ? "d_" : "s_") + ((uplo == MagmaUpper) ? "u" : "l");
  const std::string source = generate_magma_laset_band_source<eT>(uplo);

  const size_t push_size = rt.has_sizet64() ? sizeof(magma_laset_band_push_t<u64, eT>)
                                            : sizeof(magma_laset_band_push_t<u32, eT>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, /*num_buffers*/ 1);

  VkDescriptorBufferInfo a_info = vulkan::make_buffer_info(dA);
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, &a_info, 1);

  const uint32_t gx = (uint32_t) (((uword) m + 15) / 16);
  const uint32_t gy = (uint32_t) (((uword) n + 15) / 16);

  if (rt.has_sizet64())
    {
    magma_laset_band_push_t<u64, eT> push{};
    push.m         = (u64) m;
    push.n         = (u64) n;
    push.k         = (u64) k;
    push.ldda      = (u64) ldda;
    push.dA_offset = (u64) dA_offset;
    push.offdiag   = offdiag;
    push.diag      = diag;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  else
    {
    magma_laset_band_push_t<u32, eT> push{};
    push.m         = (u32) m;
    push.n         = (u32) n;
    push.k         = (u32) k;
    push.ldda      = (u32) ldda;
    push.dA_offset = (u32) dA_offset;
    push.offdiag   = offdiag;
    push.diag      = diag;
    vulkan::dispatch(rt, pipe, set, &push, sizeof(push), gx, gy, 1);
    }
  }



template<typename eT>
inline
void
magmablas_copymatrix(magma_int_t m, magma_int_t n,
                     dev_mem_t<eT> dA, magma_int_t ldda,
                     dev_mem_t<eT> dB, magma_int_t lddb)
  {
  if (m <= 0 || n <= 0)  { return; }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  size_t dA_offset = dA.vk_mem_ptr.offset;
  size_t dB_offset = dB.vk_mem_ptr.offset;

  std::vector<VkBufferCopy> regions;
  if ((magma_int_t) ldda == m && (magma_int_t) lddb == m)
    {
    VkBufferCopy region{};
    region.srcOffset = (VkDeviceSize) dA_offset * sizeof(eT);
    region.dstOffset = (VkDeviceSize) dB_offset * sizeof(eT);
    region.size      = (VkDeviceSize) m * (VkDeviceSize) n * sizeof(eT);
    regions.push_back(region);
    }
  else
    {
    regions.resize((size_t) n);
    for (magma_int_t j = 0; j < n; ++j)
      {
      regions[j].srcOffset = (VkDeviceSize) (dA_offset + (size_t) j * (size_t) ldda) * sizeof(eT);
      regions[j].dstOffset = (VkDeviceSize) (dB_offset + (size_t) j * (size_t) lddb) * sizeof(eT);
      regions[j].size      = (VkDeviceSize) m * sizeof(eT);
      }
    }

  VkCommandBuffer cmd = rt.begin_commands();
  coot_wrapper(vkCmdCopyBuffer)(cmd, dA.vk_mem_ptr.buffer, dB.vk_mem_ptr.buffer, (uint32_t) regions.size(), regions.data());
  rt.end_commands(cmd);
  }
