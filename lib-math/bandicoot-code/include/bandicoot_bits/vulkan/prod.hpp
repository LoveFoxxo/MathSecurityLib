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
 * Multiply all elements in `mem`.
 */
template<typename eT>
inline
eT
prod(dev_mem_t<eT> mem, const uword n_elem)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::prod(): Vulkan runtime not valid" );

  if (n_elem == 0)
    {
    return eT(1);
    }

  if (!(is_float<eT>::value || is_double<eT>::value))
    {
    std::vector<eT> buf(n_elem);
    copy_from_dev_mem(buf.data(), mem, n_elem, 1, 0, 0, n_elem);
    eT p = eT(1);
    for (uword i = 0; i < n_elem; ++i)  { p *= buf[i]; }
    return p;
    }

  pipeline_t& k = get_rt().vk_rt.get_gen_prod_pipeline<eT>();

  return generic_reduce<eT, eT>(mem, n_elem, k, std::make_tuple(/* no extra args */));
  }
