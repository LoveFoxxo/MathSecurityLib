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



template<bool do_trans_A, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  (is_float<eT1>::value || is_double<eT1>::value) && (is_float<eT2>::value || is_double<eT2>::value) && is_same_type<eT1, eT2>::yes,
  void
  >::result
gemv(dev_mem_t<eT2> y_mem,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> x_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();

  const uword M_out = do_trans_A ? A_n_cols : A_n_rows;
  const uword K     = do_trans_A ? A_n_rows : A_n_cols;

  if (M_out == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem scalars_mem = rt.acquire_memory<eT1>(2);
  const eT1 scalars[2] = { alpha, beta };
  dev_mem_t<eT1> scalars_mem_dev;
  scalars_mem_dev.vk_mem_ptr = scalars_mem;
  copy_into_dev_mem(scalars_mem_dev, scalars, 2);

  pipeline_t& pipe = rt.get_gen_gemv_pipeline<eT1, do_trans_A>();

  VkDescriptorBufferInfo y_info = make_buffer_info(y_mem);

  VkDescriptorBufferInfo a_info = make_buffer_info(A_mem);

  VkDescriptorBufferInfo x_info = make_buffer_info(x_mem);

  VkDescriptorBufferInfo sc_info = make_buffer_info(scalars_mem);

  std::array<VkDescriptorBufferInfo, 4> infos = { y_info, a_info, x_info, sc_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 4);

  const uint32_t gx = (uint32_t) ((M_out + 63) / 64);

  dispatch_push<gemv_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.y_offset       = y_mem.vk_mem_ptr.offset + y_offset;
    push.y_mem_incr     = y_mem_incr;
    push.a_offset       = A_mem.vk_mem_ptr.offset;
    push.a_row_offset   = A_row_offset;
    push.a_col_offset   = A_col_offset;
    push.a_M_n_rows     = A_M_n_rows;
    push.x_offset       = x_mem.vk_mem_ptr.offset + x_offset;
    push.x_mem_incr     = x_mem_incr;
    push.M_out          = M_out;
    push.K              = K;
    push.scalars_offset = scalars_mem.offset;
    }, gx, 1, 1);

  rt.release_memory(scalars_mem);
  }



template<bool do_trans_A, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  !(is_float<eT1>::value || is_double<eT1>::value) || !(is_float<eT2>::value || is_double<eT2>::value),
  void
  >::result
gemv(dev_mem_t<eT2> y_mem,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> x_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();
  coot_ignore(y_mem);
  coot_ignore(A_mem);
  coot_ignore(A_n_rows);
  coot_ignore(A_n_cols);
  coot_ignore(x_mem);
  coot_ignore(alpha);
  coot_ignore(beta);
  coot_ignore(y_offset);
  coot_ignore(y_mem_incr);
  coot_ignore(A_row_offset);
  coot_ignore(A_col_offset);
  coot_ignore(A_M_n_rows);
  coot_ignore(x_offset);
  coot_ignore(x_mem_incr);

  coot_stop_runtime_error("coot::vulkan::gemv(): unsupported type");
  }



template<bool do_trans_A, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  (is_float<eT1>::value || is_double<eT1>::value) && (is_float<eT2>::value || is_double<eT2>::value) && is_same_type<eT1, eT2>::no,
  void
  >::result
gemv(dev_mem_t<eT2> y_mem,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> x_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();

  // In this case, we have a different output type than the input type.
  // But neither clBLAS nor CLBlast support mixed-type multiplication,
  // so we have to always create a temporary matrix and then perform a conversion.

  const size_t y_n_elem = do_trans_A ? A_n_cols : A_n_rows;

  dev_mem_t<eT1> tmp_mem;
  tmp_mem.vk_mem_ptr = get_rt().vk_rt.acquire_memory<eT1>(y_n_elem);
  gemv<do_trans_A>(tmp_mem,
                   A_mem, A_n_rows, A_n_cols,
                   x_mem,
                   alpha, beta,
                   (uword) 0, (uword) 1,
                   A_row_offset, A_col_offset, A_M_n_rows,
                   x_offset, x_mem_incr);

  // Copy the elements over by manually making a proxy.
  Proxy<subview<eT2>> out_proxy(y_mem, y_offset, 0, 1, y_n_elem, y_mem_incr);
  Proxy<subview<eT1>> tmp_proxy(tmp_mem, 0, 0, 1, y_n_elem, 1);
  copy(out_proxy, tmp_proxy);

  get_rt().vk_rt.release_memory(tmp_mem.vk_mem_ptr);
  }
