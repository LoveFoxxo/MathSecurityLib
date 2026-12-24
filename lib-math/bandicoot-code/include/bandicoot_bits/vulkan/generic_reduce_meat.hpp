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



template<typename eT, typename aux_eT, typename... A1, typename... A2>
inline
aux_eT
generic_reduce(const dev_mem_t<eT> mem,
               const uword n_elem,
               pipeline_t& first_kernel,
               const std::tuple<A1...>& first_kernel_extra_args,
               pipeline_t& second_kernel,
               const std::tuple<A2...>& second_kernel_extra_args)
  {
  // The first pass will use the first kernel; subsequent passes use the second kernel.
  const size_t n_elem_per_thread = std::ceil(n_elem / std::max(1.0, (2 * std::ceil(std::log2(std::max((double) n_elem, 2.0))))));

  // Compute size of auxiliary memory.
  const size_t first_aux_mem_size = (n_elem_per_thread + reduce_wg - 1) / reduce_wg;
  const size_t second_aux_mem_size = (first_aux_mem_size == 1) ? 0 : (first_aux_mem_size + reduce_wg - 1) / reduce_wg;
  const size_t aux_mem_size = first_aux_mem_size + second_aux_mem_size;
  Col<aux_eT> aux_mem(aux_mem_size);

  dev_mem_t<aux_eT> aux_mem_ptr = aux_mem.get_dev_mem(false);
  // Create offset for secondary buffer.
  dev_mem_t<aux_eT> second_aux_mem_ptr = aux_mem_ptr;
  second_aux_mem_ptr.vk_mem_ptr.offset += first_aux_mem_size;
  const bool first_buffer = generic_reduce_inner(mem,
                                                 n_elem,
                                                 aux_mem_ptr,
                                                 first_kernel,
                                                 first_kernel_extra_args,
                                                 second_kernel,
                                                 second_kernel_extra_args,
                                                 second_aux_mem_ptr);
  return first_buffer ? aux_eT(aux_mem[0]) : aux_eT(aux_mem[first_aux_mem_size]);
  }



// This version uses the same kernel for all reduce passes.
template<typename eT, typename aux_eT, typename... Args>
inline
aux_eT
generic_reduce(const dev_mem_t<eT> mem,
               const uword n_elem,
               pipeline_t& kernel,
               const std::tuple<Args...>& kernel_extra_args)
  {
  return generic_reduce<eT, aux_eT>(mem,
                                    n_elem,
                                    kernel,
                                    kernel_extra_args,
                                    kernel,
                                    kernel_extra_args);
  }



template<typename eT, typename aux_eT, typename... A1, typename... A2>
inline
bool
generic_reduce_inner(const dev_mem_t<eT> mem,
                     const uword n_elem,
                     dev_mem_t<aux_eT> aux_mem,
                     pipeline_t& first_kernel,
                     const std::tuple<A1...>& first_kernel_extra_args,
                     pipeline_t& second_kernel,
                     const std::tuple<A2...>& second_kernel_extra_args,
                     dev_mem_t<aux_eT> second_aux_mem)
  {
  const size_t max_num_threads = std::ceil(n_elem / std::max(1.0, (2 * std::ceil(std::log2(std::max((double) n_elem, 2.0))))));
  const size_t block_size = (max_num_threads + reduce_wg - 1) / reduce_wg;

  runtime_t& rt = get_rt().vk_rt;

  std::vector<VkDescriptorBufferInfo> infos;
  infos.reserve(2 + sizeof...(A1));
  infos.push_back(make_buffer_info(aux_mem));
  infos.push_back(make_buffer_info(mem));
  collect_dev_mem_tuple<0>(infos, first_kernel_extra_args);

  VkDescriptorSet set = create_descriptor_set(rt, first_kernel, infos.data(), (uint32_t) infos.size());

  uint8_t push_buf[256];
  size_t push_off = 0;
  if (rt.has_sizet64())
    {
    fill_push_val<u64>(push_buf, push_off, aux_mem);
    fill_push_val<u64>(push_buf, push_off, mem);
    fill_push_val<u64>(push_buf, push_off, n_elem);
    fill_push_tuple<u64, 0>(push_buf, push_off, first_kernel_extra_args);
    }
  else
    {
    fill_push_val<u32>(push_buf, push_off, aux_mem);
    fill_push_val<u32>(push_buf, push_off, mem);
    fill_push_val<u32>(push_buf, push_off, n_elem);
    fill_push_tuple<u32, 0>(push_buf, push_off, first_kernel_extra_args);
    }

  dispatch(rt, first_kernel, set, push_buf, push_off, (uint32_t) block_size, 1, 1);

  if (block_size == 1)
    {
    // If the data is small enough, we can do the work in a single pass.
    return true;
    }
  else
    {
    // Now, take subsequent passes.
    // We use the second kernel for all subsequent passes.
    // The '!' on the return value flips whether or not the final result is in the first/second aux mem buffer.
    return !generic_reduce_inner(aux_mem,
                                 block_size,
                                 second_aux_mem,
                                 second_kernel,
                                 second_kernel_extra_args,
                                 second_kernel,
                                 second_kernel_extra_args,
                                 aux_mem);
    }
  }
