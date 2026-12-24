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



template<typename T1>
inline
void
fill(const Proxy<T1>& dest, const typename T1::elem_type val)
  {
  coot_debug_sigprint();

  if (dest.is_empty())
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_kernel<kernel_id::fill, Proxy<T1>>(16);

  std::vector<VkDescriptorBufferInfo> infos;
  infos.reserve(1);
  collect_dev_mem_infos(infos, dest);

  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  uint8_t push_buf[256];
  size_t push_off = 0;
  if (rt.has_sizet64())
    {
    fill_push_proxies<u64>(push_buf, push_off, dest);
    fill_push_val<u64>(push_buf, push_off, val);
    }
  else
    {
    fill_push_proxies<u32>(push_buf, push_off, dest);
    fill_push_val<u32>(push_buf, push_off, val);
    }

  const uword n_rows = dest.get_n_rows();
  const uword n_cols = dest.get_n_cols();
  const uword n_slices = dest.get_n_slices();

  uint32_t gx, gy, gz;
  if constexpr (Proxy<T1>::num_dims == 1)
    {
    gx = (uint32_t) ((dest.get_n_elem() + 15) / 16);
    gy = 1;
    gz = 1;
    }
  else
    {
    gx = (uint32_t) ((n_rows + 15) / 16);
    gy = (uint32_t) ((n_cols + 15) / 16);
    gz = (uint32_t) n_slices;
    }

  dispatch(rt, pipe, set, push_buf, push_off, gx, gy, gz);
  }
