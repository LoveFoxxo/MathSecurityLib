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



/**
 * Compute the trace of the matrix via Vulkan.
 */
template<typename eT>
inline
eT
trace(const dev_mem_t<eT> mem, const uword n_rows, const uword n_cols)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::trace(): Vulkan runtime not valid" );

  const uword n_diag = std::min(n_rows, n_cols);
  if (n_diag == 0)
    {
    return eT(0);
    }

  runtime_t& rt = get_rt().vk_rt;

  std::vector<eT> diag(n_diag);
  rt.copy_from_device_2d(diag.data(), sizeof(eT),
                         mem.vk_mem_ptr, VkDeviceSize(mem.vk_mem_ptr.offset) * sizeof(eT), VkDeviceSize(n_rows + 1) * sizeof(eT),
                         sizeof(eT), n_diag);

  eT acc = eT(0);
  for (uword i = 0; i < n_diag; ++i)
    {
    acc += diag[i];
    }
  return acc;
  }
