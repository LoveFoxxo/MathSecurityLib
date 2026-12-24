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



template<typename eT>
inline
std::string
lu_extract_preamble()
  {
  vulkan::runtime_t& rt  = get_rt().vk_rt;
  const std::string et   = vulkan::type_to_dev_string::map<eT>();
  const std::string uw   = rt.uword_str();
  const std::string fp64 = is_double<eT>::value ? "#extension GL_EXT_shader_explicit_arithmetic_types_float64 : require\n" : "";

  return
      std::string("#version 450\n")
      + rt.uword_ext()
      + fp64
      + "#define ET "    + et + "\n"
      + "#define UWORD " + uw + "\n";
  }



template<typename eT>
inline
void
run_lu_extract_l(dev_mem_t<eT> L,
                 dev_mem_t<eT> U,
                 dev_mem_t<eT> in,
                 VkBuffer      piv_buffer,
                 size_t        piv_offset,
                 const bool    apply_perm,
                 const uword   n_rows,
                 const uword   n_cols)
  {
  vulkan::runtime_t& rt = get_rt().vk_rt;

  const std::string name   = std::string("lu_extract_l_") + (is_double<eT>::value ? "d" : "s") + (apply_perm ? "_perm" : "");
  const std::string source = lu_extract_preamble<eT>() + (apply_perm ? vk_kernel_body_lu_extract_pivoted_l : vk_kernel_body_lu_extract_l);

  const uint32_t num_buffers = apply_perm ? 4u : 3u;
  const size_t push_size = rt.has_sizet64() ? sizeof(vk_lu_extract_l_push_t<u64>) : sizeof(vk_lu_extract_l_push_t<u32>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, num_buffers);

  VkDescriptorBufferInfo l_info = make_buffer_info(L);

  VkDescriptorBufferInfo u_info = make_buffer_info(U);

  VkDescriptorBufferInfo in_info = make_buffer_info(in);

  VkDescriptorBufferInfo piv_info = make_buffer_info(piv_buffer);

  std::array<VkDescriptorBufferInfo, 4> infos = { l_info, u_info, in_info, piv_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), num_buffers);

  const uint32_t gx = (uint32_t) ((n_rows + 15) / 16);
  const uint32_t gy = (uint32_t) ((std::max(n_rows, n_cols) + 15) / 16);

  vulkan::dispatch_push<vk_lu_extract_l_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.L_offset   = L.vk_mem_ptr.offset;
    push.U_offset   = U.vk_mem_ptr.offset;
    push.in_offset  = in.vk_mem_ptr.offset;
    push.piv_offset = piv_offset;
    push.n_rows     = n_rows;
    push.n_cols     = n_cols;
    }, gx, gy, 1);
  }



template<typename eT>
inline
void
run_lu_extract_p(dev_mem_t<eT> P,
                 VkBuffer      piv_buffer,
                 size_t        piv_offset,
                 const uword   n_rows)
  {
  vulkan::runtime_t& rt = get_rt().vk_rt;

  const std::string name   = std::string("lu_extract_p_") + (is_double<eT>::value ? "d" : "s");
  const std::string source = lu_extract_preamble<eT>() + vk_kernel_body_lu_extract_p;

  const size_t push_size = rt.has_sizet64() ? sizeof(vk_lu_extract_p_push_t<u64>) : sizeof(vk_lu_extract_p_push_t<u32>);

  vulkan::pipeline_t& pipe = rt.get_pipeline_from_source(name, source, push_size, 2);

  VkDescriptorBufferInfo p_info = make_buffer_info(P);

  VkDescriptorBufferInfo piv_info = make_buffer_info(piv_buffer);

  std::array<VkDescriptorBufferInfo, 2> infos = { p_info, piv_info };
  VkDescriptorSet set = vulkan::create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t gx = (uint32_t) ((n_rows + 63) / 64);

  vulkan::dispatch_push<vk_lu_extract_p_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.P_offset   = P.vk_mem_ptr.offset;
    push.piv_offset = piv_offset;
    push.n_rows     = n_rows;
    }, gx, 1, 1);
  }



/**
 * Compute the LU factorisation using Vulkan.
 */
template<typename eT>
inline
std::tuple<bool, std::string>
lu(dev_mem_t<eT> L, dev_mem_t<eT> U, dev_mem_t<eT> in, const bool pivoting, dev_mem_t<eT> P, const uword n_rows, const uword n_cols)
  {
  coot_debug_sigprint();

  if (get_rt().vk_rt.is_valid() == false)
    {
    return std::make_tuple(false, "Vulkan runtime not valid");
    }

  vulkan::runtime_t& rt = get_rt().vk_rt;

  const uword min_rc   = std::min(n_rows, n_cols);
  const uword ipiv_len = min_rc;

  cpu_memory::mem_array<int> ipiv_array(ipiv_len);
  int* ipiv = ipiv_array.memptr();

  magma_int_t info_magma = 0;
  if constexpr (is_float<eT>::value)
    {
    magma_sgetrf_gpu((magma_int_t) n_rows, (magma_int_t) n_cols, in, (magma_int_t) n_rows, ipiv, &info_magma);
    }
  else if constexpr (is_double<eT>::value)
    {
    magma_dgetrf_gpu((magma_int_t) n_rows, (magma_int_t) n_cols, in, (magma_int_t) n_rows, ipiv, &info_magma);
    }
  else
    {
    return std::make_tuple(false, "unknown data type, must be float or double");
    }
  const blas_int info = (blas_int) info_magma;

  if (info < 0)
    {
    std::ostringstream oss;
    oss << "parameter " << -info << " was incorrect in call to magma_getrf_gpu()";
    return std::make_tuple(false, oss.str());
    }
  else if (info > 0)
    {
    std::ostringstream oss;
    oss << "decomposition failed, U(" << (info - 1) << ", " << (info - 1) << ") was found to be 0";
    return std::make_tuple(false, oss.str());
    }

  cpu_memory::mem_array<uword> ipiv2_array(n_rows);
  uword* ipiv2 = ipiv2_array.memptr();
  for (uword i = 0; i < n_rows; ++i)  { ipiv2[i] = i; }
  for (uword i = 0; i < ipiv_len; ++i)
    {
    const uword k = (uword) ipiv[i] - 1;
    if (ipiv2[i] != ipiv2[k])  { std::swap(ipiv2[i], ipiv2[k]); }
    }

  coot_vk_mem piv_mem = rt.acquire_memory<uword>(n_rows);
  dev_mem_t<uword> piv_mem_dev;
  piv_mem_dev.vk_mem_ptr = piv_mem;
  copy_into_dev_mem(piv_mem_dev, ipiv2, n_rows);

  run_lu_extract_l<eT>(L, U, in, piv_mem.buffer, piv_mem.offset, !pivoting, n_rows, n_cols);

  if (pivoting)
    {
    if constexpr (is_float<eT>::value)
      coot::magmablas_slaset(MagmaFull, (magma_int_t) n_rows, (magma_int_t) n_rows, 0.0f, 0.0f, P, (magma_int_t) n_rows, magma_queue_t{});
    else
      coot::magmablas_dlaset(MagmaFull, (magma_int_t) n_rows, (magma_int_t) n_rows, 0.0,  0.0,  P, (magma_int_t) n_rows, magma_queue_t{});

    run_lu_extract_p<eT>(P, piv_mem.buffer, piv_mem.offset, n_rows);
    }

  rt.release_memory(piv_mem);

  return std::make_tuple(true, "");
  }
