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

// TODO: parts of this file perform their computation on the CPU, via the mapped
// memory pool, we should change that.



template<typename eT1, typename eT2>
inline
void
min(dev_mem_t<eT2> dest,
    const dev_mem_t<eT1> src,
    const uword n_rows,
    const uword n_cols,
    const uword dim,
    const bool post_conv_apply,
    // subview arguments
    const uword dest_offset,
    const uword dest_mem_incr,
    const uword src_row_offset,
    const uword src_col_offset,
    const uword src_M_n_rows)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::min(): Vulkan runtime not valid" );

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t* pipe = nullptr;
  if (dim == 0)
    {
    pipe = &rt.get_kernel<eT2, eT1>(post_conv_apply ? twoway_kernel_id::min_colwise_conv_post : twoway_kernel_id::min_colwise_conv_pre);
    }
  else
    {
    pipe = &rt.get_kernel<eT2, eT1>(post_conv_apply ? twoway_kernel_id::min_rowwise_conv_post : twoway_kernel_id::min_rowwise_conv_pre);
    }

  const uword src_offset = src.vk_mem_ptr.offset + src_row_offset + src_col_offset * src_M_n_rows;
  const uword full_dest_offset = dest.vk_mem_ptr.offset + dest_offset;

  VkDescriptorBufferInfo out_info = make_buffer_info(dest);

  VkDescriptorBufferInfo in_info = make_buffer_info(src);

  std::array<VkDescriptorBufferInfo, 2> infos = { out_info, in_info };
  VkDescriptorSet set = create_descriptor_set(rt, *pipe, infos.data(), (uint32_t) infos.size());

  const uint32_t gx = (uint32_t) (((dim == 0 ? n_cols : n_rows) + 63) / 64);

  dispatch_push<reduce_dim_push_t>(rt, *pipe, set, [&](auto& push)
    {
    push.dest_offset = full_dest_offset;
    push.src_offset = src_offset;
    push.n_rows = n_rows;
    push.n_cols = n_cols;
    push.dest_mem_incr = dest_mem_incr;
    push.src_M_n_rows = src_M_n_rows;
    }, gx, 1, 1);
  }



/**
 * Compute the minimum of all elements in `mem`.
 * This is basically identical to `accu()`.
 */
template<typename eT>
inline
eT
min_vec(dev_mem_t<eT> mem, const uword n_elem)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::min_vec(): Vulkan runtime not valid" );

  if (n_elem == 0)
    {
    return eT(0);
    }

  pipeline_t& k = get_rt().vk_rt.get_gen_min_vec_pipeline<eT>();

  return generic_reduce<eT, eT>(mem, n_elem, k, std::make_tuple(/* no extra args */));
  }



/**
 * Compute the minimum of elements in a Cube in each column.
 * This particular operation cannot be done with any of the matrix min kernels.
 */
template<typename eT1, typename eT2>
inline
void
min_cube_col(dev_mem_t<eT2> dest,
             const dev_mem_t<eT1> src,
             const uword n_rows,
             const uword n_cols,
             const uword n_slices,
             const bool post_conv_apply)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::min_cube_col(): Vulkan runtime not valid" );

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = post_conv_apply ? rt.get_gen_min_cube_col_conv_post_pipeline<eT2, eT1>() : rt.get_gen_min_cube_col_conv_pre_pipeline<eT2, eT1>();

  std::array<VkDescriptorBufferInfo, 2> infos = { make_buffer_info(dest), make_buffer_info(src) };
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
