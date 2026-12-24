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

// TODO: the all_neq_vec kernel




template<typename eT1, typename eT2>
inline
bool
all_vec(const dev_mem_t<eT1> mem, const uword n_elem, const eT2 val, const twoway_kernel_id::enum_id /* num */, const twoway_kernel_id::enum_id /* num_small */)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::all_vec(): Vulkan runtime not valid" );

  if (n_elem == 0)
    {
    return true;
    }

  runtime_t& rt = get_rt().vk_rt;

  const eT1 val_as_eT1 = static_cast<eT1>(val);
  coot_vk_mem val_mem = rt.acquire_memory<eT1>(1);
  dev_mem_t<eT1> val_mem_dev;
  val_mem_dev.vk_mem_ptr = val_mem;
  copy_into_dev_mem(val_mem_dev, &val_as_eT1, 1);

  pipeline_t& k = rt.get_gen_all_neq_vec_pipeline<eT1>();
  // Second (and later) passes use the "and" reduction.
  pipeline_t& second_k = rt.get_kernel<u32>(oneway_integral_kernel_id::and_reduce);

  u32 result = generic_reduce<eT1, u32>(mem,
                                        n_elem,
                                        k,
                                        std::make_tuple(val_mem_dev),
                                        second_k,
                                        std::make_tuple(/* no extra args for second pass */));

  rt.release_memory(val_mem);

  return (result == 0) ? false : true;
  }



template<typename eT1, typename eT2>
inline
void
all(dev_mem_t<uword> out_mem, const dev_mem_t<eT1> in_mem, const uword n_rows, const uword n_cols, const eT2 val, const twoway_kernel_id::enum_id num, const bool colwise)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::all(): Vulkan runtime not valid" );

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  if (num != twoway_kernel_id::rel_all_neq_colwise && num != twoway_kernel_id::rel_all_neq_rowwise)
    {
    coot_stop_runtime_error("coot::vulkan::all(): unsupported kernel");
    }

  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem val_mem = rt.acquire_memory<eT2>(1);
  dev_mem_t<eT2> val_mem_dev;
  val_mem_dev.vk_mem_ptr = val_mem;
  copy_into_dev_mem(val_mem_dev, &val, 1);

  pipeline_t& pipe = rt.get_kernel<eT2, eT1>(num);

  VkDescriptorBufferInfo out_info = make_buffer_info(out_mem);

  VkDescriptorBufferInfo in_info = make_buffer_info(in_mem);

  VkDescriptorBufferInfo val_info = make_buffer_info(val_mem);

  std::array<VkDescriptorBufferInfo, 3> infos = { out_info, in_info, val_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  const uword work_items = colwise ? n_cols : n_rows;
  const uint32_t gx = (uint32_t) ((work_items + 63) / 64);

  dispatch_push<all_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset = out_mem.vk_mem_ptr.offset;
    push.in_offset = in_mem.vk_mem_ptr.offset;
    push.n_rows = n_rows;
    push.n_cols = n_cols;
    push.val_offset = val_mem.offset;
    }, gx, 1, 1);

  rt.release_memory(val_mem);
  }
