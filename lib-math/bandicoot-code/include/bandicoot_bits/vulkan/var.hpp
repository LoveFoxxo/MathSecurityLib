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
 * Compute the row-wise or column-wise variance of the input matrix, storing the result in the output matrix.
 */
template<typename eT>
inline
void
var(dev_mem_t<eT> dest,
    const dev_mem_t<eT> src,
    const dev_mem_t<eT> src_means,
    const uword n_rows,
    const uword n_cols,
    const uword dim,
    const uword norm_type,
    // subview arguments
    const uword dest_offset,
    const uword dest_mem_incr,
    const uword src_row_offset,
    const uword src_col_offset,
    const uword src_M_n_rows,
    const uword src_means_offset,
    const uword src_means_mem_incr)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const uword norm_correction = (norm_type == 0) ? 1 : 0;
  const uword src_offset = src_row_offset + src_col_offset * src_M_n_rows;

  pipeline_t& pipe = rt.get_kernel<eT>((dim == 0) ? oneway_kernel_id::var_colwise : oneway_kernel_id::var_rowwise);

  VkDescriptorBufferInfo d_info = make_buffer_info(dest);

  VkDescriptorBufferInfo s_info = make_buffer_info(src);

  VkDescriptorBufferInfo m_info = make_buffer_info(src_means);

  std::array<VkDescriptorBufferInfo, 3> infos = { d_info, s_info, m_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 3);

  const uword n_lines = (dim == 0) ? n_cols : n_rows;
  const uint32_t groups = (uint32_t) ((n_lines + 63) / 64);

  dispatch_push<var_dim_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.dest_offset        = dest.vk_mem_ptr.offset + dest_offset;
    push.src_offset         = src.vk_mem_ptr.offset + src_offset;
    push.means_offset       = src_means.vk_mem_ptr.offset + src_means_offset;
    push.n_rows             = n_rows;
    push.n_cols             = n_cols;
    push.norm_correction    = norm_correction;
    push.dest_mem_incr      = dest_mem_incr;
    push.src_M_n_rows       = src_M_n_rows;
    push.src_means_mem_incr = src_means_mem_incr;
    }, groups, 1, 1);
  }



template<typename eT>
inline
eT
var_vec(const dev_mem_t<eT> mem, const eT mean, const uword n_elem, const uword norm_type)
  {
  coot_debug_sigprint();

  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem mean_mem = rt.acquire_memory<eT>(1);
  dev_mem_t<eT> mean_mem_dev;
  mean_mem_dev.vk_mem_ptr = mean_mem;
  copy_into_dev_mem(mean_mem_dev, &mean, 1);

  pipeline_t& k = rt.get_kernel<eT>(oneway_kernel_id::var);

  pipeline_t& accu_k = rt.get_gen_accu_pipeline<eT>();

  const eT result = generic_reduce<eT, eT>(mem,
                                           n_elem,
                                           k,
                                           std::make_tuple(mean_mem_dev),
                                           accu_k,
                                           std::make_tuple(/* no extra args for second and later passes */));

  rt.release_memory(mean_mem);

  const uword norm_correction = (norm_type == 0) ? 1 : 0;
  return result / ((eT) (n_elem - norm_correction));
  }



template<typename eT>
inline
eT
var_vec_subview(const dev_mem_t<eT> mem, const eT mean, const uword M_n_rows, const uword M_n_cols, const uword aux_row1, const uword aux_col1, const uword n_rows, const uword n_cols, const uword norm_type)
  {
  coot_debug_sigprint();
  coot_ignore(M_n_cols);

  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem mean_mem = rt.acquire_memory<eT>(1);
  dev_mem_t<eT> mean_mem_dev;
  mean_mem_dev.vk_mem_ptr = mean_mem;
  copy_into_dev_mem(mean_mem_dev, &mean, 1);

  pipeline_t& k = rt.get_kernel<eT>(oneway_kernel_id::submat_var);

  pipeline_t& accu_k = rt.get_gen_accu_pipeline<eT>();

  const uword submat_n_elem = n_rows * n_cols;

  const eT result = generic_reduce<eT, eT>(mem,
                                           submat_n_elem,
                                           k,
                                           std::make_tuple(mean_mem_dev, M_n_rows, aux_row1, aux_col1, n_rows),
                                           accu_k,
                                           std::make_tuple(/* no extra args for second and later passes */));

  rt.release_memory(mean_mem);

  const uword norm_correction = (norm_type == 0) ? 1 : 0;
  return result / ((eT) (submat_n_elem - norm_correction));
  }
