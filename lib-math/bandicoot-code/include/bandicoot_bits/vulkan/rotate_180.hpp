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
 * Rotate the given matrix 180 degrees (i.e. flip horizontally and vertically).
 */
template<typename eT>
inline
void
rotate_180(dev_mem_t<eT> out, const dev_mem_t<eT> in, const uword n_rows, const uword n_cols)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::rotate_180(): Vulkan runtime not valid" );
  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_kernel<eT>(oneway_kernel_id::rotate_180);

  VkDescriptorBufferInfo o_info = make_buffer_info(out);

  VkDescriptorBufferInfo i_info = make_buffer_info(in);

  std::array<VkDescriptorBufferInfo, 2> infos = { o_info, i_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 2);

  const uint32_t gx = (uint32_t) ((n_rows + 15) / 16);
  const uint32_t gy = (uint32_t) ((n_cols + 15) / 16);

  dispatch_push<rotate_180_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset = out.vk_mem_ptr.offset;
    push.in_offset  = in.vk_mem_ptr.offset;
    push.n_rows     = n_rows;
    push.n_cols     = n_cols;
    }, gx, gy, 1);
  }
