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
gen_vec(dev_mem_t<eT> mem, const uword mem_incr, const eT s0, const eT s1, const uword num, const oneway_kernel_id::enum_id kid)
  {
  coot_debug_sigprint();

  if (num == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem sc_m = rt.acquire_memory<eT>(2);
  dev_mem_t<eT> sc_m_dev;
  sc_m_dev.vk_mem_ptr = sc_m;
  const eT scalars[2] = { s0, s1 };
  copy_into_dev_mem(sc_m_dev, scalars, 2);

  pipeline_t& pipe = rt.get_kernel<eT>(kid);

  VkDescriptorBufferInfo o_info = make_buffer_info(mem);

  VkDescriptorBufferInfo s_info = make_buffer_info(sc_m);

  std::array<VkDescriptorBufferInfo, 2> infos = { o_info, s_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t groups = (uint32_t) ((num + 63) / 64);

  dispatch_push<gen_vec_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset    = mem.vk_mem_ptr.offset;
    push.scalar_offset = sc_m.offset;
    push.mem_incr      = mem_incr;
    push.num           = num;
    }, groups, 1, 1);

  rt.release_memory(sc_m);
  }



/**
 * Generate a vector with num elements; the values of the elements are linearly spaced from start to (and including) end via Vulkan.
 */
template<typename eT>
inline
void
linspace(dev_mem_t<eT> mem, const uword mem_incr, const eT start, const eT end, const uword num)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::linspace(): Vulkan runtime not valid" );

  const eT step = (num > 1) ? eT((double(end) - double(start)) / (double(num) - 1.0)) : eT(0);

  gen_vec(mem, mem_incr, start, step, num, oneway_kernel_id::linspace);
  }
