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
 * Generate a vector with elements between start and end, spaced by `delta`.
 */
template<typename eT>
inline
void
regspace(dev_mem_t<eT> mem, const uword mem_incr, const eT start, const eT delta, const eT end, const uword num, const bool desc)
  {
  coot_debug_sigprint();

  coot_check_runtime_error( (get_rt().vk_rt.is_valid() == false), "coot::vulkan::regspace(): Vulkan runtime not valid" );
  coot_ignore(end);

  const oneway_kernel_id::enum_id kid = desc ? oneway_kernel_id::regspace_desc
                                             : oneway_kernel_id::linspace;

  gen_vec(mem, mem_incr, start, delta, num, kid);
  }
