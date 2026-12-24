// Copyright 2025 Ryan Curtin (http://www.ratml.org)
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
// macro_elem_access provides a compile-time string definition of a macro function
// COOT_OBJECT_i_AT(name, params...) that is used inside of kernels to provide the
// kernel parameters necessary for a given type T (where e.g. T is a Mat<eT>,
// subview<eT>, etc.)
//

template<typename T, size_t i, coot_backend_t backend>
using macro_elem_access = nested_concat_str
  <
  concat_str
    <
    typename macro_defn<backend>::prefix,
    coot_object_prefix,
    index_to_str<i>,
    at_arg_macro
    >,
  typename kernel_operations<T, empty_str, backend>::template elem_access<row_name, col_name, slice_name>,
  concat_str
    <
    typename macro_defn<backend>::suffix
    >
  >;
