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



template<typename eT1, typename eT2>
inline
bool
any_vec(const dev_mem_t<eT1> mem, const uword n_elem, const eT2 val, const twoway_kernel_id::enum_id num, const twoway_kernel_id::enum_id num_small)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::any_vec(): Vulkan runtime not valid" );
  coot_ignore(num_small);

  if (n_elem == 0) { return false; }

  std::vector<eT1> buf(n_elem);
  copy_from_dev_mem(buf.data(), mem, n_elem, 1, 0, 0, n_elem);
  const eT1* ptr = buf.data();

  bool found = false;

  if (num == twoway_kernel_id::rel_any_neq || num == twoway_kernel_id::rel_any_neq_small)
    {
    const eT1 casted_val = eT1(val);
    for (uword i = 0; i < n_elem; ++i)
      {
      if (ptr[i] != casted_val) { found = true; break; }
      }
    }

  return found;
  }



template<typename eT>
inline
bool
any_vec(const dev_mem_t<eT> mem, const uword n_elem, const eT val, const oneway_real_kernel_id::enum_id num, const oneway_real_kernel_id::enum_id num_small)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::any_vec(): Vulkan runtime not valid" );
  coot_ignore(val);
  coot_ignore(num_small);

  if (n_elem == 0) { return false; }

  std::vector<eT> buf(n_elem);
  copy_from_dev_mem(buf.data(), mem, n_elem, 1, 0, 0, n_elem);
  const eT* ptr = buf.data();

  bool found = false;

  if (num == oneway_real_kernel_id::rel_any_nan || num == oneway_real_kernel_id::rel_any_nan_small)
    {
    for (uword i = 0; i < n_elem; ++i)
      {
      if (coot_isnan(ptr[i])) { found = true; break; }
      }
    }
  else if (num == oneway_real_kernel_id::rel_any_inf || num == oneway_real_kernel_id::rel_any_inf_small)
    {
    for (uword i = 0; i < n_elem; ++i)
      {
      if (coot_isinf(ptr[i])) { found = true; break; }
      }
    }
  else if (num == oneway_real_kernel_id::rel_any_nonfinite || num == oneway_real_kernel_id::rel_any_nonfinite_small)
    {
    for (uword i = 0; i < n_elem; ++i)
      {
      if (coot_isnan(ptr[i]) || coot_isinf(ptr[i])) { found = true; break; }
      }
    }

  return found;
  }



template<typename eT1, typename eT2>
inline
void
any(dev_mem_t<uword> out_mem, const dev_mem_t<eT1> in_mem, const uword n_rows, const uword n_cols, const eT2 val, const twoway_kernel_id::enum_id num, const bool colwise)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::any(): Vulkan runtime not valid" );

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  coot_vk_mem val_mem = rt.acquire_memory<eT2>(1);
  dev_mem_t<eT2> val_mem_dev;
  val_mem_dev.vk_mem_ptr = val_mem;
  copy_into_dev_mem(val_mem_dev, &val, 1);

  pipeline_t& pipe = rt.get_kernel<eT2, eT1>(num);

  VkDescriptorBufferInfo o_info = make_buffer_info(out_mem);

  VkDescriptorBufferInfo a_info = make_buffer_info(in_mem);

  VkDescriptorBufferInfo v_info = make_buffer_info(val_mem);

  std::array<VkDescriptorBufferInfo, 3> infos = { o_info, a_info, v_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), 3);

  const uword n_lines = colwise ? n_cols : n_rows;
  const uint32_t groups = (uint32_t) ((n_lines + 63) / 64);

  dispatch_push<rel_any_dim_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset = out_mem.vk_mem_ptr.offset;
    push.a_offset   = in_mem.vk_mem_ptr.offset;
    push.val_offset = val_mem.offset;
    push.n_rows     = n_rows;
    push.n_cols     = n_cols;
    }, groups, 1, 1);

  rt.release_memory(val_mem);
  }
