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



/**
 * Given a complex matrix `in_mem`, extract either the real or imaginary
 * elements into `out_mem`.
 */
template<typename eT1, typename eT2>
inline
void
extract_cx(dev_mem_t<eT1> out_mem,
           const uword out_row_offset,
           const uword out_col_offset,
           const uword out_M_n_rows,
           const dev_mem_t<eT2> in_mem,
           const uword in_row_offset,
           const uword in_col_offset,
           const uword in_M_n_rows,
           const uword n_rows,
           const uword n_cols,
           const bool imag)
  {
  coot_debug_sigprint();

  // sanity check
  static_assert( is_cx<eT2>::yes, "eT2 must be complex" );

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::extract_cx(): Vulkan runtime not valid" );

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_kernel<eT1>(oneway_real_kernel_id::extract_cx);

  VkDescriptorBufferInfo i_info = make_buffer_info(in_mem);

  VkDescriptorBufferInfo o_info = make_buffer_info(out_mem);

  std::array<VkDescriptorBufferInfo, 2> infos = { i_info, o_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 2);

  const uword in_offset  = 2 * (in_mem.vk_mem_ptr.offset + in_row_offset + in_col_offset * in_M_n_rows);
  const uword out_offset = out_mem.vk_mem_ptr.offset + out_row_offset + out_col_offset * out_M_n_rows;

  const uint32_t gx = (uint32_t) ((n_rows + 15) / 16);
  const uint32_t gy = (uint32_t) ((n_cols + 15) / 16);

  dispatch_push<extract_cx_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.in_offset     = in_offset;
    push.out_offset    = out_offset;
    push.real_or_imag  = (imag) ? 1 : 0;
    push.n_rows        = n_rows;
    push.n_cols        = n_cols;
    push.in_M_n_rows   = in_M_n_rows;
    push.out_M_n_rows  = out_M_n_rows;
    }, gx, gy, 1);
  }
