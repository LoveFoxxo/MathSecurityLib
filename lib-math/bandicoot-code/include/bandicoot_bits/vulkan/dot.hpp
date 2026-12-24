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
 * Compute a dot product between two vectors.
 */
template<typename eT1, typename eT2>
inline
typename promote_type<eT1, eT2>::result
dot(dev_mem_t<eT1> mem1, dev_mem_t<eT2> mem2, const uword n_elem)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::dot(): Vulkan runtime not valid" );

  typedef typename promote_type<eT1, eT2>::result promoted_eT;

  if (n_elem == 0)
    {
    return promoted_eT(0);
    }

  pipeline_t& k = get_rt().vk_rt.get_kernel<eT2, eT1>(twoway_kernel_id::dot);
  pipeline_t& accu_k = get_rt().vk_rt.get_gen_accu_pipeline<promoted_eT>();

  return generic_reduce<eT1, promoted_eT>(mem1,
                                          n_elem,
                                          k,
                                          std::make_tuple(mem2),
                                          accu_k,
                                          std::make_tuple(/* no extra args for second and later passes */));
  }
