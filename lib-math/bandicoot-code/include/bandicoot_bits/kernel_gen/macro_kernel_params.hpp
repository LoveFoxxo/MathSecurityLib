// Copyright 2025-2026 Ryan Curtin (http://www.ratml.org)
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
// macro_kernel_params provides a compile-time string definition of a macro function COOT_OBJECT_i(name)
// that is used inside of kernels to provide the kernel parameters necessary for a given type T
// (where e.g. T is a Mat<eT>, subview<eT>, etc.)
//
// `macro_kernel_params` expands `COOT_OBJECT_i(name)` to a separator-joined argument list for a given
// type T.  For CUDA/OpenCL this is the kernel function-argument list (separator ", ").  For Vulkan it
// is the list of push-constant-struct fields (separator "; "); buffer declarations are emitted separately
// via `macro_kernel_push_params`.
//

template<typename T, size_t i, coot_backend_t backend>
struct macro_kernel_params : public nested_concat_str
  <
  concat_str
    <
    typename macro_defn<backend>::prefix,                         // -D
    coot_object_prefix,                                           // COOT_OBJECT_
    index_to_str<i>,                                              // <i>
    coot_name_arg                                                 // (name)=
    >,
  typename kernel_operations<T, empty_str, backend>::template params<space_sep>, // <list of arguments>
  concat_str
    <
    typename macro_defn<backend>::suffix
    >
  > { };



template<typename T, size_t i>
struct macro_kernel_params<T, i, VULKAN_BACKEND> : public nested_concat_str
  <
  concat_str
    <
    typename macro_defn<VULKAN_BACKEND>::prefix,                                  // -D
    coot_object_prefix,                                                           // COOT_OBJECT_
    index_to_str<i>,                                                              // <i>
    coot_name_arg                                                                 // (name)=
    >,
  typename kernel_operations<T, empty_str, VULKAN_BACKEND>::template params<space_semicolon>, // <list of push-constant fields>
  concat_str
    <
    typename macro_defn<VULKAN_BACKEND>::suffix
    >
  > { };
