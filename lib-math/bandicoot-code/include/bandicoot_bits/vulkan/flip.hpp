// Copyright 2026 Marcus Edel (http://www.kurg.org/)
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
flip_worker(const oneway_kernel_id::enum_id num,
            dev_mem_t<eT> out,
            const dev_mem_t<eT> in,
            const uword n_rows,
            const uword n_cols,
            const uword src_M_n_rows,
            const uword aux_row1,
            const uword aux_col1)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  pipeline_t& pipe = rt.get_kernel<eT>(num);

  VkDescriptorBufferInfo out_info = make_buffer_info(out);

  VkDescriptorBufferInfo in_info = make_buffer_info(in);

  std::array<VkDescriptorBufferInfo, 2> infos = { out_info, in_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  const uint32_t gx = (uint32_t) ((n_rows + 15) / 16);
  const uint32_t gy = (uint32_t) ((n_cols + 15) / 16);

  dispatch_push<flip_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset   = out.vk_mem_ptr.offset;
    push.in_offset    = in.vk_mem_ptr.offset + (aux_col1 * src_M_n_rows + aux_row1);
    push.n_rows       = n_rows;
    push.n_cols       = n_cols;
    push.src_M_n_rows = src_M_n_rows;
    }, gx, gy, 1);
  }



template<typename eT>
inline
void
fliplr(dev_mem_t<eT> out, const dev_mem_t<eT> in, const uword n_rows, const uword n_cols, const uword src_M_n_rows, const uword aux_row1, const uword aux_col1)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::fliplr(): Vulkan runtime not valid" );

  flip_worker(oneway_kernel_id::fliplr, out, in, n_rows, n_cols, src_M_n_rows, aux_row1, aux_col1);
  }



template<typename eT>
inline
void
flipud(dev_mem_t<eT> out, const dev_mem_t<eT> in, const uword n_rows, const uword n_cols, const uword src_M_n_rows, const uword aux_row1, const uword aux_col1)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::flipud(): Vulkan runtime not valid" );

  flip_worker(oneway_kernel_id::flipud, out, in, n_rows, n_cols, src_M_n_rows, aux_row1, aux_col1);
  }
