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
eT
vec_norm_1(dev_mem_t<eT> mem, const uword n_elem, const typename coot_real_only<eT>::result* junk = 0)
  {
  coot_debug_sigprint();
  coot_ignore(junk);

  if (n_elem == 0)
    {
    return eT(0);
    }

  pipeline_t& kernel = get_rt().vk_rt.get_kernel<eT>(oneway_real_kernel_id::vec_norm_1);

  pipeline_t& accu_kernel = get_rt().vk_rt.get_gen_accu_pipeline<eT>();

  const eT result = generic_reduce<eT, eT>(mem,
                                           n_elem,
                                           kernel,
                                           std::make_tuple(/* no extra args */),
                                           accu_kernel,
                                           std::make_tuple(/* no extra args */));

  return result;
  }



template<typename eT>
inline
eT
vec_norm_2(dev_mem_t<eT> mem, const uword n_elem, const typename coot_real_only<eT>::result* junk = 0)
  {
  coot_debug_sigprint();
  coot_ignore(junk);

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::vec_norm_2(): Vulkan runtime not valid" );

  if (n_elem == 0)
    {
    return eT(0);
    }

  const eT result = coot_sqrt(dot(mem, mem, n_elem));

  if (result == eT(0) || !coot_isfinite(result))
    {
    // We detected overflow or underflow---try again.
    const eT max_elem = max_abs(mem, n_elem);
    if (max_elem == eT(0))
      {
      // False alarm, the norm is actually zero.
      return eT(0);
      }

    runtime_t& rt = get_rt().vk_rt;

    coot_vk_mem out_mem = rt.acquire_memory<eT>(1);
    coot_vk_mem val_mem = rt.acquire_memory<eT>(1);
    dev_mem_t<eT> val_mem_dev;
    val_mem_dev.vk_mem_ptr = val_mem;
    copy_into_dev_mem(val_mem_dev, &max_elem, 1);

    pipeline_t& pipe = rt.get_kernel<eT>(oneway_real_kernel_id::vec_norm_2_robust);

    VkDescriptorBufferInfo o_info = make_buffer_info(out_mem);

    VkDescriptorBufferInfo i_info = make_buffer_info(mem);

    VkDescriptorBufferInfo v_info = make_buffer_info(val_mem);

    std::array<VkDescriptorBufferInfo, 3> infos = { o_info, i_info, v_info };
    VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 3);

    dispatch_push<all_vec_push_t>(rt, pipe, set, [&](auto& push)
      {
      push.out_offset = out_mem.offset;
      push.in_offset  = mem.vk_mem_ptr.offset;
      push.n_elem     = n_elem;
      push.val_offset = val_mem.offset;
      }, 1, 1, 1);

    rt.synchronise();
    eT robust_result = eT(0);
    dev_mem_t<eT> out_mem_dev;
    out_mem_dev.vk_mem_ptr = out_mem;
    copy_from_dev_mem(&robust_result, out_mem_dev, 1, 1, 0, 0, 1);

    rt.release_memory(out_mem);
    rt.release_memory(val_mem);

    return coot_sqrt(robust_result) * max_elem;
    }

  return result;
  }



template<typename eT>
inline
eT
vec_norm_k(dev_mem_t<eT> mem, const uword n_elem, const uword k, const typename coot_real_only<eT>::result* junk = 0)
  {
  coot_debug_sigprint();
  coot_ignore(junk);

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::vec_norm_k(): Vulkan runtime not valid" );

  if (n_elem == 0)
    {
    return eT(0);
    }

  pipeline_t& kernel = get_rt().vk_rt.get_kernel<eT>(oneway_real_kernel_id::vec_norm_k);

  pipeline_t& accu_kernel = get_rt().vk_rt.get_gen_accu_pipeline<eT>();

  const eT result = generic_reduce<eT, eT>(mem,
                                           n_elem,
                                           kernel,
                                           std::make_tuple(k),
                                           accu_kernel,
                                           std::make_tuple(/* no extra args */));

  return coot_pow(result, eT(1 / eT(k)));
  }



template<typename eT>
inline
eT
vec_norm_min(dev_mem_t<eT> mem, const uword n_elem, const typename coot_real_only<eT>::result* junk = 0)
  {
  coot_debug_sigprint();
  coot_ignore(junk);

  if (n_elem == 0)
    {
    return eT(0);
    }

  pipeline_t& kernel = get_rt().vk_rt.get_kernel<eT>(oneway_real_kernel_id::vec_norm_min);

  pipeline_t& min_kernel = get_rt().vk_rt.get_gen_min_vec_pipeline<eT>();

  const eT result = generic_reduce<eT, eT>(mem,
                                           n_elem,
                                           kernel,
                                           std::make_tuple(/* no extra args */),
                                           min_kernel,
                                           std::make_tuple(/* no extra args */));

  return result;
  }
