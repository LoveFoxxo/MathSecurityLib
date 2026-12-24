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



//
// For Vulkan only, the `macro_kernel_push_params` emits the Vulkan macro `COOT_OBJECT_i_PARAMS(name)`.
// Each expansion produces one `layout(set=0, binding=N, std430) buffer BufN { eT data[]; } name_buf`
// declaration per `dev_mem_t` leaf found in the Proxy's expression tree.
//

template<typename T, size_t i, size_t start_binding>
struct macro_kernel_push_params : public nested_concat_str
  <
  concat_str
    <
    typename macro_defn<VULKAN_BACKEND>::prefix,   // -D
    coot_object_prefix,                            // COOT_OBJECT_
    index_to_str<i>,                               // <i>
    params_suffix                                  // _PARAMS(name)=
    >,
  typename kernel_operations<T, empty_str, VULKAN_BACKEND>::template ptr_params<start_binding>,
  concat_str
    <
    typename macro_defn<VULKAN_BACKEND>::suffix
    >
  > { };
