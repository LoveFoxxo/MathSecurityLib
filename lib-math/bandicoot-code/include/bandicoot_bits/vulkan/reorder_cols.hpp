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
reorder_cols(dev_mem_t<eT> out, const dev_mem_t<eT> mem, const uword n_rows, const dev_mem_t<uword> order, const uword out_n_cols)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::reorder_cols(): Vulkan runtime not valid" );

  if (n_rows == 0 || out_n_cols == 0) { return; }


  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_gen_reorder_cols_pipeline<eT>();

  VkDescriptorBufferInfo out_info = make_buffer_info(out);

  VkDescriptorBufferInfo in_info = make_buffer_info(mem);

  VkDescriptorBufferInfo order_info = make_buffer_info(order);

  std::array<VkDescriptorBufferInfo, 3> infos = { out_info, in_info, order_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  const uint32_t gx = (uint32_t) ((out_n_cols + 63) / 64);

  dispatch_push<reorder_cols_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset = out.vk_mem_ptr.offset;
    push.in_offset = mem.vk_mem_ptr.offset;
    push.order_offset = order.vk_mem_ptr.offset;
    push.n_rows = n_rows;
    push.out_n_cols = out_n_cols;
    }, gx, 1, 1);
  }
