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
 * Compute the 3-dimensional cross-product of A and B into out.
 */
template<typename eT1, typename eT2>
inline
void
cross(dev_mem_t<eT2> out, const dev_mem_t<eT1> A, const dev_mem_t<eT1> B)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::cross(): Vulkan runtime not valid" );
  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_kernel<eT2, eT1>(twoway_kernel_id::cross);

  VkDescriptorBufferInfo o_info = make_buffer_info(out);
  VkDescriptorBufferInfo a_info = make_buffer_info(A);
  VkDescriptorBufferInfo b_info = make_buffer_info(B);
  std::array<VkDescriptorBufferInfo, 3> infos = { o_info, a_info, b_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 3);

  dispatch_push<cross_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset = out.vk_mem_ptr.offset;
    push.a_offset   = A.vk_mem_ptr.offset;
    push.b_offset   = B.vk_mem_ptr.offset;
    }, 1, 1, 1);
  }
