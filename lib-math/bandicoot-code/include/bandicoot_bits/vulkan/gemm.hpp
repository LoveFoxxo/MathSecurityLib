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



template<bool do_trans_A, bool do_trans_B, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  (is_float<eT1>::value || is_double<eT1>::value) && (is_float<eT2>::value || is_double<eT2>::value) && is_same_type<eT1, eT2>::yes,
  void
  >::result
gemm(dev_mem_t<eT2> C_mem,
     const uword C_n_rows,
     const uword C_n_cols,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> B_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword C_row_offset,
     const uword C_col_offset,
     const uword C_M_n_rows,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword B_row_offset,
     const uword B_col_offset,
     const uword B_M_n_rows)
  {
  coot_debug_sigprint();

  runtime_t& rt = get_rt().vk_rt;

  const uword K = do_trans_A ? A_n_rows : A_n_cols;

  coot_vk_mem scalars_mem = rt.acquire_memory<eT1>(2);
  const eT1 scalars[2] = { alpha, beta };
  dev_mem_t<eT1> scalars_mem_dev;
  scalars_mem_dev.vk_mem_ptr = scalars_mem;
  copy_into_dev_mem(scalars_mem_dev, scalars, 2);

  pipeline_t& pipe = rt.get_gen_gemm_pipeline<eT1, do_trans_A, do_trans_B>();

  VkDescriptorBufferInfo c_info = make_buffer_info(C_mem);

  VkDescriptorBufferInfo a_info = make_buffer_info(A_mem);

  VkDescriptorBufferInfo b_info = make_buffer_info(B_mem);

  VkDescriptorBufferInfo sc_info = make_buffer_info(scalars_mem);

  std::array<VkDescriptorBufferInfo, 4> infos = { c_info, a_info, b_info, sc_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  const uint32_t gx = (uint32_t) ((C_n_rows + 15) / 16);
  const uint32_t gy = (uint32_t) ((C_n_cols + 15) / 16);

  dispatch_push<gemm_push_t>(rt, pipe, set, [&](auto& push)
  {
    push.c_offset = C_mem.vk_mem_ptr.offset;
    push.c_row_offset = C_row_offset;
    push.c_col_offset = C_col_offset;
    push.c_M_n_rows = C_M_n_rows;
    push.a_offset = A_mem.vk_mem_ptr.offset;
    push.a_row_offset = A_row_offset;
    push.a_col_offset = A_col_offset;
    push.a_M_n_rows = A_M_n_rows;
    push.b_offset = B_mem.vk_mem_ptr.offset;
    push.b_row_offset = B_row_offset;
    push.b_col_offset = B_col_offset;
    push.b_M_n_rows = B_M_n_rows;
    push.c_n_rows = C_n_rows;
    push.c_n_cols = C_n_cols;
    push.K = K;
    push.scalars_offset = scalars_mem.offset;
  }, gx, gy, 1);

  rt.release_memory(scalars_mem);
  }



template<bool do_trans_A, bool do_trans_B, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  !(is_float<eT1>::value || is_double<eT1>::value) || !(is_float<eT2>::value || is_double<eT2>::value),
  void
  >::result
gemm(dev_mem_t<eT2> C_mem,
     const uword C_n_rows,
     const uword C_n_cols,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> B_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword C_row_offset,
     const uword C_col_offset,
     const uword C_M_n_rows,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword B_row_offset,
     const uword B_col_offset,
     const uword B_M_n_rows)
  {
  coot_debug_sigprint();
  coot_ignore(C_mem);
  coot_ignore(C_n_rows);
  coot_ignore(C_n_cols);
  coot_ignore(A_mem);
  coot_ignore(A_n_rows);
  coot_ignore(A_n_cols);
  coot_ignore(B_mem);
  coot_ignore(alpha);
  coot_ignore(beta);
  coot_ignore(C_row_offset);
  coot_ignore(C_col_offset);
  coot_ignore(C_M_n_rows);
  coot_ignore(A_row_offset);
  coot_ignore(A_col_offset);
  coot_ignore(A_M_n_rows);
  coot_ignore(B_row_offset);
  coot_ignore(B_col_offset);
  coot_ignore(B_M_n_rows);

  coot_stop_runtime_error("coot::vulkan::gemm(): unsupported type");
  }



template<bool do_trans_A, bool do_trans_B, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  (is_float<eT1>::value || is_double<eT1>::value) && (is_float<eT2>::value || is_double<eT2>::value) && is_same_type<eT1, eT2>::no,
  void
  >::result
gemm(dev_mem_t<eT2> C_mem,
     const uword C_n_rows,
     const uword C_n_cols,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> B_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword C_row_offset,
     const uword C_col_offset,
     const uword C_M_n_rows,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword B_row_offset,
     const uword B_col_offset,
     const uword B_M_n_rows)
  {
  coot_debug_sigprint();

  // Our kernels do not support multi-type operation, so, we have to do the multiplication in the eT1 space and then convert to eT2.
  dev_mem_t<eT1> tmp_mem;
  tmp_mem.vk_mem_ptr = get_rt().vk_rt.acquire_memory<eT1>(C_n_rows * C_n_cols);
  gemm<do_trans_A, do_trans_B>(tmp_mem, C_n_rows, C_n_cols,
                               A_mem, A_n_rows, A_n_cols,
                               B_mem,
                               alpha, beta,
                               (uword) 0, (uword) 0, C_n_rows,
                               A_row_offset, A_col_offset, A_M_n_rows,
                               B_row_offset, B_col_offset, B_M_n_rows);

  // Copy the elements over by manually making a proxy.
  Proxy<subview<eT2>> out_proxy(C_mem, C_row_offset, C_col_offset, C_n_rows, C_n_cols, C_M_n_rows);
  Proxy<subview<eT1>> tmp_proxy(tmp_mem, 0, 0, C_n_rows, C_n_cols, C_n_rows);
  copy(out_proxy, tmp_proxy);

  get_rt().vk_rt.release_memory(tmp_mem.vk_mem_ptr);
  }
