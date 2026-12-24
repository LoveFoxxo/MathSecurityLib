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



// These auxiliary structures are to handle when one of the dimensions is always 1
// (in which case we don't need to do any checking).

template<typename n_cols, bool is_one /* false */>
struct bounds_check_col_comparison : public nested_concat_str
  <
  spaced_and,        // &&
  open_paren,        // (
  col_name,          // col
  spaced_lt,         //  <
  coot_concat_name,  // COOT_CONCAT(name,
  n_cols,            // _n_cols
  double_close_paren // ))
  > { };

template<typename n_cols>
struct bounds_check_col_comparison< n_cols, true > : public empty_str { };



template<typename n_slices, bool is_one /* false */>
struct bounds_check_slice_comparison : public nested_concat_str
  <
  spaced_and,        // &&
  open_paren,        // (
  slice_name,        // slice
  spaced_lt,         //  <
  coot_concat_name,  // COOT_CONCAT(name,
  n_slices,          // _n_slices
  double_close_paren // ))
  > { };

template<typename n_slices>
struct bounds_check_slice_comparison< n_slices, true > : public empty_str { };



//
// macro_bounds_check provides a compile-time string definition of a macro
// function COOT_OBJECT_i_BOUNDS_CHECK(name, params...) that is used inside of
// kernels to provide a bounds check and ensure that the given parameters are
// inside the bounds of the given T (where e.g. T is a Mat<eT>, subview<eT>, etc.).
//

template<typename T, size_t i, coot_backend_t backend>
using macro_bounds_check = nested_concat_str
  <
  concat_str
    <
    typename macro_defn<backend>::prefix,
    coot_object_prefix,
    index_to_str<i>,
    bounds_check_arg_macro,
    open_paren,                     // (
    row_name,                       // row
    spaced_lt,                      //  <
    coot_concat_name                // COOT_CONCAT(name,
    >,
  typename kernel_operations<T, empty_str, backend>::n_rows, // _n_rows
  concat_str< double_close_paren >, // ))
  bounds_check_col_comparison
    <
    typename kernel_operations<T, empty_str, backend>::n_cols, // _n_cols
    is_same_type
      <
      typename kernel_operations<T, empty_str, backend>::n_cols,
      one_str
      >::value
    >,
  bounds_check_slice_comparison
    <
    typename kernel_operations<T, empty_str, backend>::n_slices, // _n_slices
    is_same_type
      <
      typename kernel_operations<T, empty_str, backend>::n_slices,
      one_str
      >::value
    >,
  concat_str
    <
    typename macro_defn<backend>::suffix
    >
  >;
