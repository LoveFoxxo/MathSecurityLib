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
 * Sort the data in the block of memory.
 */
template<typename eT>
inline
void
sort_index_vec(dev_mem_t<uword> out, dev_mem_t<eT> A, const uword n_elem, const uword sort_type, const uword stable_sort)
  {
  coot_debug_sigprint();

  // If the vector is empty, don't do anything.
  if (n_elem == 0)
    {
    return;
    }

  coot_ignore(stable_sort);

  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem tmp_m  = rt.acquire_memory<eT>(n_elem);
  coot_vk_mem tidx_m = rt.acquire_memory<uword>(n_elem);

  dev_mem_t<eT> tmp;
  tmp.vk_mem_ptr = tmp_m;

  dev_mem_t<uword> tidx;
  tidx.vk_mem_ptr = tidx_m;

  const oneway_kernel_id::enum_id kid =
      (sort_type == 0) ? oneway_kernel_id::radix_sort_index_asc : oneway_kernel_id::radix_sort_index_desc;

  pipeline_t& pipe = rt.get_kernel<eT>(kid);

  VkDescriptorBufferInfo a_info = make_buffer_info(A);

  VkDescriptorBufferInfo i_info = make_buffer_info(out);

  VkDescriptorBufferInfo t_info = make_buffer_info(tmp);

  VkDescriptorBufferInfo x_info = make_buffer_info(tidx);

  std::array<VkDescriptorBufferInfo, 4> infos = { a_info, i_info, t_info, x_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 4);

  dispatch_push<radix_index_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.a_offset    = A.vk_mem_ptr.offset;
    push.idx_offset  = out.vk_mem_ptr.offset;
    push.tmp_offset  = tmp.vk_mem_ptr.offset;
    push.tidx_offset = tidx.vk_mem_ptr.offset;
    push.n_elem      = n_elem;
    }, 1, 1, 1);

  rt.release_memory(tmp_m);
  rt.release_memory(tidx_m);
  }
