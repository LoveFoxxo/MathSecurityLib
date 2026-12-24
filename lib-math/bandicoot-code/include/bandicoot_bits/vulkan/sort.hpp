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
 * Sort the data in each row or column.
 */
template<typename eT>
inline
void
sort(dev_mem_t<eT> mem,
     const uword n_rows,
     const uword n_cols,
     const uword sort_type,
     const uword dim,
     // subview arguments
     const uword row_offset,
     const uword col_offset,
     const uword M_n_rows)
  {
  coot_debug_sigprint();

  // If the matrix is empty, don't do anything.
  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  uword num_lines, line_len, base0, line_step, stride;
  if (dim == 0)
    {
    num_lines = n_cols;
    line_len  = n_rows;
    base0     = col_offset * M_n_rows + row_offset;
    line_step = M_n_rows; stride = 1;
    }
  else
    {
    num_lines = n_rows;
    line_len  = n_cols;
    base0     = row_offset + col_offset * M_n_rows;
    line_step = 1;
    stride    = M_n_rows;
    }

  if (line_len < 2)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const uword span  = base0 + (num_lines - 1) * line_step + (line_len - 1) * stride + 1;
  coot_vk_mem tmp_m = rt.acquire_memory<eT>(span);

  dev_mem_t<eT> tmp;
  tmp.vk_mem_ptr = tmp_m;

  const oneway_kernel_id::enum_id kid = (dim == 0)
      ? (sort_type == 0 ? oneway_kernel_id::radix_sort_colwise_asc : oneway_kernel_id::radix_sort_colwise_desc)
      : (sort_type == 0 ? oneway_kernel_id::radix_sort_rowwise_asc : oneway_kernel_id::radix_sort_rowwise_desc);

  pipeline_t& pipe = rt.get_kernel<eT>(kid);

  VkDescriptorBufferInfo a_info = make_buffer_info(mem);

  VkDescriptorBufferInfo t_info = make_buffer_info(tmp);

  std::array<VkDescriptorBufferInfo, 2> infos = { a_info, t_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t groups = (uint32_t) ((num_lines + 63) / 64);

  if (dim == 0)
    {
    dispatch_push<radix_colwise_push_t>(rt, pipe, set, [&](auto& push)
      {
      push.a_offset   = mem.vk_mem_ptr.offset;
      push.tmp_offset = tmp.vk_mem_ptr.offset;
      push.base0      = base0;
      push.line_step  = line_step;
      push.line_len   = line_len;
      push.num_lines  = num_lines;
      }, groups, 1, 1);
    }
  else
    {
    dispatch_push<radix_rowwise_push_t>(rt, pipe, set, [&](auto& push)
      {
      push.a_offset   = mem.vk_mem_ptr.offset;
      push.tmp_offset = tmp.vk_mem_ptr.offset;
      push.base0      = base0;
      push.line_step  = line_step;
      push.stride     = stride;
      push.line_len   = line_len;
      push.num_lines  = num_lines;
      }, groups, 1, 1);
    }

  rt.release_memory(tmp_m);
  }



/**
 * Sort the data in the block of memory.
 */
template<typename eT>
inline
void
sort_vec(dev_mem_t<eT> A, const uword n_elem, const uword sort_type)
  {
  coot_debug_sigprint();

  // If the vector is empty, don't do anything.
  if (n_elem == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  // Temporary memory used for the radix ping-pong.
  coot_vk_mem tmp_m = rt.acquire_memory<eT>(n_elem);
  dev_mem_t<eT> tmp; tmp.vk_mem_ptr = tmp_m;

  const oneway_kernel_id::enum_id kid =
      (sort_type == 0) ? oneway_kernel_id::radix_sort_asc : oneway_kernel_id::radix_sort_desc;

  // The kernel sorts the whole vector in a single workgroup.
  pipeline_t& pipe = rt.get_kernel<eT>(kid);

  VkDescriptorBufferInfo a_info = make_buffer_info(A);
  VkDescriptorBufferInfo t_info = make_buffer_info(tmp);
  std::array<VkDescriptorBufferInfo, 2> infos = { a_info, t_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 2);

  dispatch_push<radix_sort_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.a_offset   = A.vk_mem_ptr.offset;
    push.tmp_offset = tmp.vk_mem_ptr.offset;
    push.n_elem     = n_elem;
    }, 1, 1, 1);

  rt.release_memory(tmp_m);
  }
