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

// TODO: parts of this file perform their computation on the CPU, we should change that.



static const uword vk_shuffle_max = 1024;



template<typename eT>
inline
void
shuffle(dev_mem_t<eT> out, const uword out_row_offset, const uword out_col_offset, const uword out_M_n_rows,
        const dev_mem_t<eT> in, const uword in_row_offset, const uword in_col_offset, const uword in_M_n_rows,
        const uword n_rows, const uword n_cols, const uword dim)
  {
  coot_debug_sigprint();

  const uword n_sort_elem = (dim == 0) ? n_rows : n_cols;

  if (n_sort_elem == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const uword in_offset  = in.vk_mem_ptr.offset + in_row_offset + in_col_offset * in_M_n_rows;
  const uword out_offset = out.vk_mem_ptr.offset + out_row_offset + out_col_offset * out_M_n_rows;

  const uword elems_per_elem  = (dim == 0) ? n_cols : n_rows;
  const uword in_elem_stride  = (dim == 0) ? in_M_n_rows : 1;
  const uword out_elem_stride = (dim == 0) ? out_M_n_rows : 1;
  const uword in_incr         = (dim == 0) ? 1 : in_M_n_rows;
  const uword out_incr        = (dim == 0) ? 1 : out_M_n_rows;

  if (n_sort_elem == 1)
    {
    // Shortcut: there is nothing to sort, since there is only one element.
    const Proxy<subview<eT>> P_out(out, out_row_offset, out_col_offset, n_rows, n_cols, out_M_n_rows);
    const Proxy<subview<eT>> P_in(in, in_row_offset, in_col_offset, n_rows, n_cols, in_M_n_rows);
    copy(P_out, P_in);
    return;
    }

  const uword n_sort_elem_pow2 = next_pow2(n_sort_elem);

  uword num_bits = 0;
  for (uword v = n_sort_elem_pow2; v > 1; v >>= 1) { ++num_bits; }

  coot_vk_mem keys_mem = rt.acquire_memory<uword>(24);
  dev_mem_t<uword> keys_mem_dev;
  keys_mem_dev.vk_mem_ptr = keys_mem;
  uword keys[24];
  std::mt19937_64 rng(rt.next_rng_seed());
  for (uword i = 0; i < 24; ++i) { keys[i] = uword(rng()); }
  copy_into_dev_mem(keys_mem_dev, keys, 24);

  VkDescriptorBufferInfo o_info = make_buffer_info(out);

  VkDescriptorBufferInfo i_info = make_buffer_info(in);

  VkDescriptorBufferInfo k_info = make_buffer_info(keys_mem);

  if (n_sort_elem_pow2 <= vk_shuffle_max)
    {
    pipeline_t& pipe = rt.get_kernel<eT>(oneway_kernel_id::shuffle);

    std::array<VkDescriptorBufferInfo, 3> infos = { o_info, i_info, k_info };
    VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 3);

    dispatch_push<shuffle_push_t>(rt, pipe, set, [&](auto& push)
      {
      push.out_offset      = out_offset;
      push.out_incr        = out_incr;
      push.out_elem_stride = out_elem_stride;
      push.in_offset       = in_offset;
      push.in_incr         = in_incr;
      push.in_elem_stride  = in_elem_stride;
      push.n_elem          = n_sort_elem;
      push.elems_per_elem  = elems_per_elem;
      push.n_elem_pow2     = n_sort_elem_pow2;
      push.num_bits        = num_bits;
      push.keys_offset     = keys_mem.offset;
      }, 1, 1, 1);
    }
  else
    {
    const uword n_blocks = n_sort_elem_pow2 / vk_shuffle_max;

    coot_vk_mem block_mem = rt.acquire_memory<uword>(n_blocks);
    VkDescriptorBufferInfo b_info = make_buffer_info(block_mem);

    pipeline_t& k1 = rt.get_kernel(zeroway_kernel_id::shuffle_large_compute_locs);
    std::array<VkDescriptorBufferInfo, 2> infos1 = { b_info, k_info };
    VkDescriptorSet set1 = create_descriptor_set(rt, k1, infos1.data(), 2);
    dispatch_push<shuffle_large_compute_locs_push_t>(rt, k1, set1, [&](auto& push)
      {
      push.block_offset = block_mem.offset;
      push.n_elem       = n_sort_elem;
      push.num_bits     = num_bits;
      push.keys_offset  = keys_mem.offset;
      }, (uint32_t) n_blocks, 1, 1);

    dev_mem_t<uword> block_mem_dev;
    block_mem_dev.vk_mem_ptr = block_mem;
    std::vector<uword> bm(n_blocks);
    copy_from_dev_mem(bm.data(), block_mem_dev, n_blocks, 1, 0, 0, n_blocks);
    uword acc = 0;
    for (uword b = 0; b < n_blocks; ++b)
      {
      const uword t = bm[b];
      bm[b]         = acc;
      acc           += t;
      }
    copy_into_dev_mem(block_mem_dev, bm.data(), n_blocks);

    pipeline_t& k2 = rt.get_kernel<eT>(oneway_kernel_id::shuffle_large);
    std::array<VkDescriptorBufferInfo, 4> infos2 = { o_info, i_info, b_info, k_info };
    VkDescriptorSet set2 = create_descriptor_set(rt, k2, infos2.data(), 4);
    dispatch_push<shuffle_large_push_t>(rt, k2, set2, [&](auto& push)
      {
      push.out_offset      = out_offset;
      push.out_incr        = out_incr;
      push.out_elem_stride = out_elem_stride;
      push.in_offset       = in_offset;
      push.in_incr         = in_incr;
      push.in_elem_stride  = in_elem_stride;
      push.block_offset    = block_mem.offset;
      push.n_elem          = n_sort_elem;
      push.elems_per_elem  = elems_per_elem;
      push.num_bits        = num_bits;
      push.keys_offset     = keys_mem.offset;
      }, (uint32_t) n_blocks, 1, 1);

    rt.release_memory(block_mem);
    }

  rt.release_memory(keys_mem);
  }
