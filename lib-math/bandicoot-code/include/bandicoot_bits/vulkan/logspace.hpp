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
 * Generate a vector with num elements; the values of the elements are logarithmically spaced from 10^start to (and including) 10^end via Vulkan.
 */
template<typename eT>
inline
void
logspace(dev_mem_t<eT> mem, const uword mem_incr, const eT start, const eT end, const uword num)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::logspace(): Vulkan runtime not valid" );

  const eT step = (num > 1) ? eT((double(end) - double(start)) / (double(num) - 1.0)) : eT(0);

  gen_vec(mem, mem_incr, start, step, num, oneway_kernel_id::logspace);
  }
