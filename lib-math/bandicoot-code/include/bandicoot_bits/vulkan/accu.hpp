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
 * Accumulate all elements in `mem`.
 */
template<typename eT>
inline
eT
accu(dev_mem_t<eT> mem, const uword n_elem)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::accu(): Vulkan runtime not valid" );

  if (n_elem == 0)
    {
    return eT(0);
    }

  pipeline_t& k = get_rt().vk_rt.get_gen_accu_pipeline<eT>();

  return generic_reduce<eT, eT>(mem, n_elem, k, std::make_tuple(/* no extra args */));
  }


/**
 * Accumulate all elements in a subview.
 */
template<typename eT>
inline
eT
accu_subview(dev_mem_t<eT> mem, const uword M_n_rows, const uword aux_row1, const uword aux_col1, const uword n_rows, const uword n_cols)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::accu_subview(): Vulkan runtime not valid" );

  if (n_rows == 0 || n_cols == 0)
    {
    return eT(0);
    }

  pipeline_t& k = get_rt().vk_rt.get_gen_accu_subview_pipeline<eT>();
  pipeline_t& accu_k = get_rt().vk_rt.get_gen_accu_pipeline<eT>();

  return generic_reduce<eT, eT>(mem + (aux_row1 + aux_col1 * M_n_rows),
                                n_rows * n_cols,
                                k,
                                std::make_tuple(n_rows, M_n_rows),
                                accu_k,
                                std::make_tuple(/* no extra args for second and later passes */));
  }
