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
 * Find indices of nonzero values in the given vector.
 */
template<typename eT>
inline
void
find(dev_mem_t<uword>& out, uword& out_len, const dev_mem_t<eT> A, const uword n_elem, const uword k, const uword find_type)
  {
  coot_debug_sigprint();

  // If the vector is empty, don't do anything.
  if (n_elem == 0)
    {
    out.vk_mem_ptr = coot_vk_mem();
    out_len = 0;
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const uword num_threads = 1024;

  coot_vk_mem counts_mem = rt.acquire_memory<uword>(num_threads + 1);
  dev_mem_t<uword> counts;
  counts.vk_mem_ptr = counts_mem;

  VkDescriptorBufferInfo a_info = make_buffer_info(A);

  VkDescriptorBufferInfo c_info = make_buffer_info(counts_mem);

  {
  pipeline_t& nnz_k = rt.get_kernel<eT>(oneway_kernel_id::count_nonzeros);
  std::array<VkDescriptorBufferInfo, 2> infos = { a_info, c_info };
  VkDescriptorSet set = create_descriptor_set(rt, nnz_k, infos.data(), 2);

  dispatch_push<count_nonzeros_push_t>(rt, nnz_k, set, [&](auto& push)
    {
    push.a_offset      = A.vk_mem_ptr.offset;
    push.counts_offset = counts_mem.offset;
    push.n_elem        = n_elem;
    }, 1, 1, 1);
  }

  const uword total_nonzeros = get_val(counts, num_threads);

  out_len = (k == 0) ? total_nonzeros : (std::min)(k, total_nonzeros);
  out.vk_mem_ptr = rt.acquire_memory<uword>(out_len);

  if (out_len == 0)
    {
    rt.release_memory(counts_mem);
    return;
    }

  VkDescriptorBufferInfo o_info = make_buffer_info(out);

  if (k == 0 || total_nonzeros < k)
    {
    // Get all nonzero elements.
    pipeline_t& find_k = rt.get_kernel<eT>(oneway_kernel_id::find);
    std::array<VkDescriptorBufferInfo, 3> infos = { a_info, c_info, o_info };
    VkDescriptorSet set = create_descriptor_set(rt, find_k, infos.data(), 3);

    dispatch_push<find_push_t>(rt, find_k, set, [&](auto& push)
      {
      push.a_offset      = A.vk_mem_ptr.offset;
      push.counts_offset = counts_mem.offset;
      push.out_offset    = out.vk_mem_ptr.offset;
      push.n_elem        = n_elem;
      }, 1, 1, 1);
    }
  else if (find_type == 0)
    {
    // Get first `k` nonzero elements.
    pipeline_t& find_k = rt.get_kernel<eT>(oneway_kernel_id::find_first);
    std::array<VkDescriptorBufferInfo, 3> infos = { a_info, c_info, o_info };
    VkDescriptorSet set = create_descriptor_set(rt, find_k, infos.data(), 3);

    dispatch_push<find_k_push_t>(rt, find_k, set, [&](auto& push)
      {
      push.a_offset      = A.vk_mem_ptr.offset;
      push.counts_offset = counts_mem.offset;
      push.out_offset    = out.vk_mem_ptr.offset;
      push.k             = k;
      push.n_elem        = n_elem;
      }, 1, 1, 1);
    }
  else
    {
    // Get last `k` nonzero elements.
    pipeline_t& find_k = rt.get_kernel<eT>(oneway_kernel_id::find_last);
    const uword m = total_nonzeros - k;

    std::array<VkDescriptorBufferInfo, 3> infos = { a_info, c_info, o_info };
    VkDescriptorSet set = create_descriptor_set(rt, find_k, infos.data(), 3);

    dispatch_push<find_k_push_t>(rt, find_k, set, [&](auto& push)
      {
      push.a_offset      = A.vk_mem_ptr.offset;
      push.counts_offset = counts_mem.offset;
      push.out_offset    = out.vk_mem_ptr.offset;
      push.k             = m;
      push.n_elem        = n_elem;
      }, 1, 1, 1);
    }

  rt.release_memory(counts_mem);
  }
