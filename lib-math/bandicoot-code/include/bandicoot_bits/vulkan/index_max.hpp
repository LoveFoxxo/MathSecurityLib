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
void
index_max(dev_mem_t<uword> dest,
          const dev_mem_t<eT> src,
          const uword n_rows,
          const uword n_cols,
          const uword dim,
          // subview arguments
          const uword dest_offset,
          const uword dest_mem_incr,
          const uword src_row_offset,
          const uword src_col_offset,
          const uword src_M_n_rows)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::index_max(): Vulkan runtime not valid" );


  runtime_t& rt = get_rt().vk_rt;

  const uword src_offset = src.vk_mem_ptr.offset + src_row_offset + src_col_offset * src_M_n_rows;

  pipeline_t& pipe = (dim == 0)
      ? rt.get_gen_index_max_colwise_pipeline<eT>()
      : rt.get_gen_index_max_rowwise_pipeline<eT>();

  VkDescriptorBufferInfo out_info = make_buffer_info(dest);

  VkDescriptorBufferInfo in_info = make_buffer_info(src);

  std::array<VkDescriptorBufferInfo, 2> infos = { out_info, in_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  const uint32_t gx = (dim == 0)
      ? (uint32_t) ((n_cols + 63) / 64)
      : (uint32_t) ((n_rows + 63) / 64);

  dispatch_push<index_reduce_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.dest_offset   = dest.vk_mem_ptr.offset + dest_offset;
    push.src_offset    = src_offset;
    push.n_rows        = n_rows;
    push.n_cols        = n_cols;
    push.dest_mem_incr = dest_mem_incr;
    push.src_M_n_rows  = src_M_n_rows;
    }, gx, 1, 1);
  }



/**
 * Compute the maximum index of each column in a cube.
 */
template<typename eT>
inline
void
index_max_cube_col(dev_mem_t<uword> dest,
                   const dev_mem_t<eT> src,
                   const uword n_rows,
                   const uword n_cols,
                   const uword n_slices)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::index_max_cube_col(): Vulkan runtime not valid" );

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_gen_index_max_cube_col_pipeline<eT>();

  VkDescriptorBufferInfo out_info = make_buffer_info(dest);

  VkDescriptorBufferInfo in_info = make_buffer_info(src);

  std::array<VkDescriptorBufferInfo, 2> infos = { out_info, in_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  const uint32_t gx = (uint32_t) ((n_rows + 15) / 16);
  const uint32_t gy = (uint32_t) ((n_slices + 15) / 16);

  dispatch_push<cube_col_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.dest_offset = dest.vk_mem_ptr.offset;
    push.src_offset  = src.vk_mem_ptr.offset;
    push.n_rows      = n_rows;
    push.n_cols      = n_cols;
    push.n_slices    = n_slices;
    }, gx, gy, 1);
  }



/**
 * Compute the maximum index of all elements in `mem`.
 */
template<typename eT>
inline
uword
index_max_vec(const dev_mem_t<eT> mem, const uword n_elem, eT* max_val)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::index_max_vec(): Vulkan runtime not valid" );

  if (n_elem == 0)
    {
    if (max_val)
      {
      *max_val = eT(0);
      }
    return 0;
    }


  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem out_mem = rt.acquire_memory<uword>(1);
  coot_vk_mem aux_mem = rt.acquire_memory<eT>(1);

  pipeline_t& pipe = rt.get_gen_index_max_vec_pipeline<eT>();

  VkDescriptorBufferInfo out_info = make_buffer_info(out_mem);

  VkDescriptorBufferInfo in_info = make_buffer_info(mem);

  VkDescriptorBufferInfo aux_info = make_buffer_info(aux_mem);

  std::array<VkDescriptorBufferInfo, 3> infos = { out_info, in_info, aux_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  dispatch_push<index_vec_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset = out_mem.offset;
    push.in_offset  = mem.vk_mem_ptr.offset;
    push.n_elem     = n_elem;
    push.aux_offset = aux_mem.offset;
    }, 1, 1, 1);

  uword host_idx = 0;
  eT    host_val = eT(0);

  dev_mem_t<uword> out_mem_dev;

  out_mem_dev.vk_mem_ptr = out_mem;

  copy_from_dev_mem(&host_idx, out_mem_dev, 1, 1, 0, 0, 1);

  if (max_val)
    {
    dev_mem_t<eT> aux_mem_dev;
    aux_mem_dev.vk_mem_ptr = aux_mem;
    copy_from_dev_mem(&host_val, aux_mem_dev, 1, 1, 0, 0, 1);
    *max_val = host_val;
    }

  rt.release_memory(out_mem);
  rt.release_memory(aux_mem);

  return host_idx;
  }



