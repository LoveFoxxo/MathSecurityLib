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
copy_from_dev_mem(eT* dest,
                  const dev_mem_t<eT> src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword src_row_offset,
                  const uword src_col_offset,
                  const uword src_M_n_rows)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const VkDeviceSize src_byte_offset = VkDeviceSize(src.vk_mem_ptr.offset + src_row_offset + src_col_offset * src_M_n_rows) * sizeof(eT);

  rt.copy_from_device_2d(dest, VkDeviceSize(n_rows) * sizeof(eT),
                         src.vk_mem_ptr, src_byte_offset, VkDeviceSize(src_M_n_rows) * sizeof(eT),
                         VkDeviceSize(n_rows) * sizeof(eT), n_cols);
  }



template<typename eT>
inline
void
copy_into_dev_mem(dev_mem_t<eT> dest, const eT* src, const uword N)
  {
  coot_debug_sigprint();

  if (N == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  rt.copy_to_device(dest.vk_mem_ptr, VkDeviceSize(dest.vk_mem_ptr.offset) * sizeof(eT), src, VkDeviceSize(N) * sizeof(eT));
  }



template<typename eT>
inline
void
copy_from_dev_mem(eT* dest,
                  const dev_mem_t<eT> src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword src_row_offset,
                  const uword src_col_offset,
                  const uword src_M_n_rows,
                  const uword dest_M_n_rows)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const VkDeviceSize src_byte_offset = VkDeviceSize(src.vk_mem_ptr.offset + src_row_offset + src_col_offset * src_M_n_rows) * sizeof(eT);

  rt.copy_from_device_2d(dest, VkDeviceSize(dest_M_n_rows) * sizeof(eT),
                         src.vk_mem_ptr, src_byte_offset, VkDeviceSize(src_M_n_rows) * sizeof(eT),
                         VkDeviceSize(n_rows) * sizeof(eT), n_cols);
  }



template<typename eT>
inline
void
copy_into_dev_mem(dev_mem_t<eT> dest,
                  const eT* src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword dest_row_offset,
                  const uword dest_col_offset,
                  const uword dest_M_n_rows,
                  const uword src_M_n_rows)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const VkDeviceSize dest_byte_offset = VkDeviceSize(dest.vk_mem_ptr.offset + dest_row_offset + dest_col_offset * dest_M_n_rows) * sizeof(eT);

  rt.copy_to_device_2d(dest.vk_mem_ptr, dest_byte_offset, VkDeviceSize(dest_M_n_rows) * sizeof(eT),
                       src, VkDeviceSize(src_M_n_rows) * sizeof(eT),
                       VkDeviceSize(n_rows) * sizeof(eT), n_cols);
  }



template<typename T1, typename T2>
inline
void
copy(const Proxy<T1>& out, const Proxy<T2>& in)
  {
  coot_debug_sigprint();

  if (in.is_empty())
    {
    return;
    }

  coot_static_check( Proxy<T1>::num_dims != Proxy<T2>::num_dims, "coot::vulkan::copy(): objects must have the same number of dimensions" );

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_kernel<kernel_id::copy, Proxy<T1>, Proxy<T2>>();

  std::vector<VkDescriptorBufferInfo> infos;
  infos.reserve(2);
  collect_dev_mem_infos(infos, out, in);

  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  uint8_t push_buf[256];
  size_t push_off = 0;
  if (rt.has_sizet64())
    {
    fill_push_proxies<u64>(push_buf, push_off, out, in);
    }
  else
    {
    fill_push_proxies<u32>(push_buf, push_off, out, in);
    }

  const uword out_n_rows = out.get_n_rows();
  const uword out_n_cols = out.get_n_cols();
  const uword out_n_slices = out.get_n_slices();

  uint32_t gx, gy, gz;
  if constexpr (Proxy<T1>::num_dims == 1)
    {
    gx = (uint32_t) ((out.get_n_elem() + 15) / 16);
    gy = 1;
    gz = 1;
    }
  else
    {
    gx = (uint32_t) ((out_n_rows + 15) / 16);
    gy = (uint32_t) ((out_n_cols + 15) / 16);
    gz = (uint32_t) out_n_slices;
    }

  dispatch(rt, pipe, set, push_buf, push_off, gx, gy, gz);
  }
