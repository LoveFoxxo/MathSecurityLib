// Copyright 2026 Ryan Curtin (http://www.ratml.org)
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



template<typename name, typename prefix = empty_str>
using uword_arg = concat_str
  <
  uword_arg_prefix,
  prefix,
  name,
  close_paren
  >;



template<typename name, typename eT, coot_backend_t backend, typename prefix = empty_str>
using et_arg = concat_str
  <
  elem_type_str<eT, backend>,
  et_arg_name,
  prefix,
  name,
  close_paren
  >;




//
// The kernel_operations struct is meant to provide a series of compile-time
// strings that can be used to assemble macro definitions for generated kernels.
//
// The `kernel_operations` struct takes three template parameters:
//
//  * `T1`: the operation type (Mat/Col/Op/...)
//  * `prefix`: a compile-time string representing the prefix to be applied to all variable/parameter names of the `T1`
//  * `backend`: which backend is in use (CUDA/OpenCL/etc.)
//
// For a specialization for the type `T`, the following `using` members must be available:
//
//   ```
//   using kernel_prefix = ...
//   ```
//
// The `kernel_prefix` member should be a compile-time string that represents a unique (and concise) identifier for the type `T1`.
// The prefix is used to generate unique kernel names.
//
//   ```
//   using elem_types = std::tuple< ... >
//   ```
//
// The `elem_types` member is a `std::tuple<>` containing all of the numeric types that will be used by the generated kernel.
// For simple `T1` like `Mat<eT>`, it should just be `std::tuple<eT>`.  For more complex `T1`s that have children, the `concat_tuple`
// auxiliary struct can be useful.
//
//   ```
//   template<typename sep>
//   using params = ...;
//   ```
//
// This represents the parameters to be added to the kernel definition for the `T`.  For instance, for a `Mat`, this consists of
// the `n_rows` and `n_cols` members.  The `coot_pointer_arg<(type), backend, prefix>`, `uword_arg<(name), prefix>`, and
// `et_arg<(name), prefix>` may be useful.  `sep` represents the separator to be used between arguments; for CUDA/OpenCL this is ", "
// and for Vulkan this is "; ".
//
// The overall `params` result should be a compile-time string that is a collection of arguments for the kernel.  As an example,
// for `Mat<float>` with the CUDA backend this would be:
//
//        "float* COOT_CONCAT(name,_ptr), UWORD COOT_CONCAT(name,_n_rows), UWORD COOT_CONCAT(name,_n_cols)"
//
// where the COOT_CONCAT() bits are necessary because this whole thing will be a part of the `COOT_OBJECT_x_PARAMS(name)` macro
// (with `name` as an argument to the macro).
//
//
//
//   ```
//   using ptr_params = ...;
//   ```
//
// This is specifically used by the Vulkan backend to provide the list of memory buffers/pointers required for the kernel.  This
// will be the memory blocks used by the `T` (and its children).  If there is more than one pointer parameter for the `T`, then
// multiple parameters should be separated by a `space_semicolon` (e.g. "; ").  Individual parameters should be specified with
// the utility `coot_ptr_param_arg<eT, backend, prefix>` struct, which resolves to nothing for non-Vulkan backends and to something
// like (for `Mat<float>`):
//
//      "layout(set=0, binding=X, std4530) buffer BufX { float data[]; } COOT_CONCAT(name,<prefix>_buf)"
//
//
//
//   ```
//   constexpr const static size_t num_ptr_params = ...;
//   ```
//
// This is the number of total elements in the `ptr_params` macro.
//
//
//
//
//   ```
//   using n_rows = ...;
//   using n_cols = ...;
//   using n_slices = ...;
//   ```
//
// These define the variable/parameters used in the kernel to access the size of the `T`.  (These are generally used in bounds
// checks, but could also be used elsewhere.)  Note that these should *not* have the `COOT_CONCAT(name,` prepended like it is
// for `params`.  Only the suffix is needed.  If the object does not have a variable number of columns or slices (e.g. a vector
// or matrix), then the corresponding members should be set to `one_str` (the string "1").
//
// As an example, for `Mat<float>` these members would be defined as:
//
//  * `n_rows`: "<prefix>_n_rows"
//  * `n_cols`: "<prefix>_n_cols"
//  * `n_slices`: "1"
//
//
//
//   ```
//   template<typename row, typename col, typename slice>
//   using elem_access = ...;
//   ```
//
// This is a compile-time string representing the code necessary to access the `T` at locations `row`, `col`, and `slice` (each
// of which are compile-time strings representing variables or expressions that are the desired locations in the `T`).
//
// As an example, for `Mat<float>` this member is defined as:
//
//      "COOT_CONCAT(name,_ptr)[<row> + <col> * COOT_CONCAT(name,_n_rows)]"
//
// where <row> and <col> are the substituted-in strings that are the `row` and `col` template parameters.
//

template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations
  {
  // nothing implemented by default
  };



//
// Mat<eT>
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< Mat<eT>, prefix, backend >
  {
  // m<eT>
  using kernel_prefix = concat_chars2< 'm', type_prefix<eT>::prefix_char() >;

  // Only eT is necessary.
  using elem_types = std::tuple<eT>;

  //
  // Parameters are the pointer and then the size (rows/cols).
  //
  template<typename sep>
  using params = concat_str
    <
    coot_pointer_arg<eT, backend, prefix>, // eT* name_ptr
    sep, uword_arg<n_rows_name, prefix>,   // UWORD name_n_rows
    sep, uword_arg<n_cols_name, prefix>    // UWORD name_n_cols
    >;

  //
  // The only pointer parameter is the memory of the matrix itself.
  //
  template<size_t first_index>
  using ptr_params = coot_ptr_param_arg<eT, prefix, first_index, backend>;

  constexpr const static size_t num_ptr_params = 1;

  //
  // The shape of a Mat<eT> is (X_n_rows, X_n_cols, 1).
  //
  using n_rows = concat_str< prefix, n_rows_name >;
  using n_cols = concat_str< prefix, n_cols_name >;
  using n_slices = one_str;

  //
  // Element access is a direct lookup in memory.
  //
  template<typename row, typename col, typename slice>
  using elem_access = concat_str
    <
    typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
    row,                                                   // row
    spaced_plus,                                           //  +
    col,                                                   // col
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,
    prefix,                                                //
    n_rows_name,                                           // _n_rows
    close_paren,                                           // )
    typename coot_pointer_access<backend, prefix>::suffix  // ]
    >;
  };



//
// Col<eT>
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< Col<eT>, prefix, backend >
  {
  // c<eT>
  using kernel_prefix = concat_chars2< 'c', type_prefix<eT>::prefix_char() >;

  // Only eT is necessary.
  using elem_types = std::tuple<eT>;

  //
  // Parameters are the pointer and then the size (n_elem).
  //
  template<typename sep>
  using params = concat_str
    <
    coot_pointer_arg<eT, backend, prefix>, // eT* name_ptr
    sep, uword_arg<n_elem_name, prefix>    // UWORD name_n_elem
    >;

  //
  // The only pointer parameter is the memory of the matrix itself.
  //
  template<size_t first_index>
  using ptr_params = coot_ptr_param_arg<eT, prefix, first_index, backend>;

  constexpr const static size_t num_ptr_params = 1;

  //
  // The shape of a Col<eT> is (X_n_elem, 1, 1).
  //
  using n_rows = concat_str< prefix, n_elem_name >;
  using n_cols = one_str;
  using n_slices = one_str;

  //
  // Element access is a direct lookup in memory.
  //
  template<typename row, typename col, typename slice>
  using elem_access = concat_str
    <
    typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
    row,                                                   // row
    typename coot_pointer_access<backend, prefix>::suffix  // ]
    >;
  };



//
// Row<eT>:
//   a Row<eT> is treated identically to a Col<eT> (e.g. it is a 1-dimensional vector).
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< Row<eT>, prefix, backend >
  {
  // r<eT>
  using kernel_prefix = concat_chars2< 'r', type_prefix<eT>::prefix_char() >;

  // All other members are just what is used for Col<eT>.
  using operations = kernel_operations< Col<eT>, prefix, backend >;

  using elem_types = typename operations::elem_types;

  template<typename sep>
  using params = typename operations::template params<sep>;

  template<size_t first_index>
  using ptr_params = typename operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = operations::num_ptr_params;

  using n_rows = typename operations::n_rows;
  using n_cols = typename operations::n_cols;
  using n_slices = typename operations::n_slices;

  template<typename row, typename col, typename slice>
  using elem_access = typename operations::template elem_access<row, col, slice>;
  };



//
// subview<eT>
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< subview<eT>, prefix, backend >
  {
  // s<eT>
  using kernel_prefix = concat_chars2< 's', type_prefix<eT>::prefix_char() >;

  // Only eT is needed.
  using elem_types = std::tuple<eT>;

  //
  // 4 parameters: pointer, n_rows, n_cols, M_n_rows
  //
  template<typename sep>
  using params = concat_str
    <
    coot_pointer_arg<eT, backend, prefix>, // eT* name_ptr
    sep, uword_arg<n_rows_name, prefix>,   // UWORD name_n_rows
    sep, uword_arg<n_cols_name, prefix>,   // UWORD name_n_cols
    sep, uword_arg<M_n_rows_name, prefix>  // UWORD name_M_n_rows
    >;

  //
  // The only pointer parameter is the memory of the matrix itself.
  //
  template<size_t first_index>
  using ptr_params = coot_ptr_param_arg<eT, prefix, first_index, backend>;

  constexpr const static size_t num_ptr_params = 1;

  // The shape is the same as a matrix.
  using n_rows = concat_str< prefix, n_rows_name >;
  using n_cols = concat_str< prefix, n_cols_name >;
  using n_slices = one_str;

  //
  // Element access is a direct lookup in memory.
  //
  template<typename row, typename col, typename slice>
  using elem_access = concat_str
    <
    typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
    row,                                                   // row
    spaced_plus,                                           //  +
    col,                                                   // col
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,
    prefix,                                                //
    M_n_rows_name,                                         // _M_n_rows
    close_paren,                                           // )
    typename coot_pointer_access<backend, prefix>::suffix  // ]
    >;
  };



//
// subview_col<eT>:
//   From the perspective of the backend, a subview_col<eT> is identical to a Col<eT>:
//   the memory offset is handled by the pointer offset, and it is otherwise a contiguous 1D vector.
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_col<eT>, prefix, backend> : public kernel_operations< Col<eT>, prefix, backend >
  {
  // sc<eT>
  using kernel_prefix = concat_chars3< 's', 'c', type_prefix<eT>::prefix_char() >;

  // All other members are just what is used for Col<eT>.
  using operations = kernel_operations< Col<eT>, prefix, backend >;

  using elem_types = typename operations::elem_types;

  template<typename sep>
  using params = typename operations::template params<sep>;

  template<size_t first_index>
  using ptr_params = typename operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = operations::num_ptr_params;

  using n_rows = typename operations::n_rows;
  using n_cols = typename operations::n_cols;
  using n_slices = typename operations::n_slices;

  template<typename row, typename col, typename slice>
  using elem_access = typename operations::template elem_access<row, col, slice>;
  };



//
// subview_row<eT>
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_row<eT>, prefix, backend >
  {
  // sr<eT>
  using kernel_prefix = concat_chars3< 's', 'r', type_prefix<eT>::prefix_char() >;

  // Only eT is needed.
  using elem_types = std::tuple<eT>;

  //
  // 3 parameters: pointer, n_elem, M_n_rows
  //
  template<typename sep>
  using params = concat_str
    <
    coot_pointer_arg<eT, backend, prefix>, // eT* name_ptr
    sep, uword_arg<n_elem_name, prefix>,   // UWORD name_n_elem
    sep, uword_arg<M_n_rows_name, prefix>  // UWORD name_M_n_rows
    >;

  //
  // The only pointer parameter is the memory of the matrix itself.
  //
  template<size_t first_index>
  using ptr_params = coot_ptr_param_arg<eT, prefix, first_index, backend>;

  constexpr const static size_t num_ptr_params = 1;

  // The shape is a one-dimensional vector.
  using n_rows = concat_str< prefix, n_elem_name >;
  using n_cols = one_str;
  using n_slices = one_str;

  template<typename row, typename col, typename slice>
  using elem_access = concat_str
    <
    typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
    row,                                                   // row
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,
    prefix,                                                //
    M_n_rows_name,                                         // _M_n_rows
    close_paren,                                           // )
    typename coot_pointer_access<backend, prefix>::suffix  // ]
    >;
  };



//
// diagview<eT>
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< diagview<eT>, prefix, backend >
  {
  // d<eT>
  using kernel_prefix = concat_chars2< 'd', type_prefix<eT>::prefix_char() >;

  // Only eT is needed.
  using elem_types = std::tuple<eT>;

  //
  // 3 parameters: pointer, n_elem, incr
  //
  template<typename sep>
  using params = concat_str
    <
    coot_pointer_arg<eT, backend, prefix>, // eT* name_ptr
    sep, uword_arg<n_elem_name, prefix>,   // UWORD name_n_elem
    sep, uword_arg<incr_name, prefix>      // UWORD name_incr
    >;

  //
  // The only pointer parameter is the memory of the matrix itself.
  //
  template<size_t first_index>
  using ptr_params = coot_ptr_param_arg<eT, prefix, first_index, backend>;

  constexpr const static size_t num_ptr_params = 1;

  // The shape is a one-dimensional vector.
  using n_rows = concat_str< prefix, n_elem_name >;
  using n_cols = one_str;
  using n_slices = one_str;

  template<typename row, typename col, typename slice>
  using elem_access = concat_str
    <
    typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
    row,                                                   // row
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,
    prefix,                                                //
    incr_name,                                             // _incr
    close_paren,                                           // )
    typename coot_pointer_access<backend, prefix>::suffix  // ]
    >;
  };



//
// subview_elem1<eT, T1>
//
template<typename eT, typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_elem1<eT, T1>, prefix, backend >
  {
  using child_prefix = concat_str<prefix, elem1_index_prefix>;
  using child_operations = kernel_operations<T1, child_prefix, backend>;

  // e<eT><T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'e', type_prefix<eT>::prefix_char() >,
    typename child_operations::kernel_prefix
    >;

  // We need eT and any types needed by the T1.
  using elem_types = typename concat_types
    <
    std::tuple<eT>,
    typename child_operations::elem_types
    >::result;

  //
  // 2 (or more) parameters: pointer, then parameters for T1 (including bounds)
  //
  template<typename sep>
  using params = nested_concat_str
    <
    concat_str
      <
      coot_pointer_arg<eT, backend, prefix>, // eT* name_ptr
      sep
      >,
    typename child_operations::template params<sep>
    >;

  //
  // The pointer parameters will be the parameters of the parent matrix, and the child T1.
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    coot_ptr_param_arg<eT, prefix, first_index, backend>,
    concat_str< space_semicolon >,
    typename child_operations::template ptr_params<first_index + 1>
    >;

  constexpr const static size_t num_ptr_params = 1 + child_operations::num_ptr_params;

  // The size is one-dimensional; just the size of the child (which is expected
  // to be one-dimensional).
  using n_rows = typename child_operations::n_rows;
  using n_cols = one_str;
  using n_slices = one_str;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str<typename coot_pointer_access<backend, prefix>::prefix>, // name_ptr[
    typename child_operations::template elem_access<row, empty_str, empty_str>,
    concat_str<typename coot_pointer_access<backend, prefix>::suffix>  // ]
    >;
  };



//
// subview_elem2<eT, subview_elem2_both<eT, T1, T2>>
//    (Mat.elem(row_indices, col_indices))
//
template<typename eT, typename T1, typename T2, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_elem2<eT, subview_elem2_both<eT, T1, T2>>, prefix, backend >
  {

  // The T1 has "_row_index" prefixed to its arguments, and the T2 has "_col_index"
  // prefixed to its arguments.
  using T1_prefix = concat_str<prefix, elem2_row_index_prefix>;
  using T2_prefix = concat_str<prefix, elem2_col_index_prefix>;

  using T1_operations = kernel_operations<T1, T1_prefix, backend>;
  using T2_operations = kernel_operations<T2, T2_prefix, backend>;

  // E<eT><T1><T2>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'E', type_prefix<eT>::prefix_char() >,
    typename T1_operations::kernel_prefix,
    typename T2_operations::kernel_prefix
    >;

  // We need eT and any types needed by the T1 or T2.
  using elem_types = typename concat_types
    <
    std::tuple<eT>,
    typename T1_operations::elem_types,
    typename T2_operations::elem_types
    >::result;

  //
  // We need: parent matrix pointer, n_rows from the parent matrix for element access,
  // and then child T1/T2 arguments.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    concat_str
      <
      coot_pointer_arg<eT, backend, prefix>,                             // eT* name_ptr
      sep, uword_arg<n_rows_name, concat_str<prefix, elem2_src_prefix>>, // UWORD name_src_n_rows
      sep
      >,
    typename T1_operations::template params<sep>,
    concat_str<sep>,
    typename T2_operations::template params<sep>
    >;

  //
  // The pointer parameters will be the parameters of the parent matrix, and the child T1 and T2.
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    coot_ptr_param_arg<eT, prefix, first_index, backend>,
    concat_str< space_semicolon >,
    typename T1_operations::template ptr_params<first_index + 1>,
    concat_str< space_semicolon >,
    typename T2_operations::template ptr_params<first_index + 1 + T1_operations::num_ptr_params>
    >;

  constexpr const static size_t num_ptr_params = 1 + T1_operations::num_ptr_params + T2_operations::num_ptr_params;

  // The size of the result is the number of elements in the (1D) children.
  using n_rows = typename T1_operations::n_rows;
  using n_cols = typename T2_operations::n_rows;
  using n_slices = one_str;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename coot_pointer_access<backend, prefix>::prefix // name_ptr[
      >,
    // something like: 'name_row_index_ptr[row]'
    typename T1_operations::template elem_access<row, empty_str, empty_str>,
    concat_str<spaced_plus, open_paren>,                    //  + (
    // something like: 'name_col_index_ptr[col]'
    typename T2_operations::template elem_access<col, empty_str, empty_str>,
    concat_str
      <
      spaced_mul,                                           //  *
      coot_concat_name,                                     // COOT_CONCAT(name,
      prefix,                                               //
      elem2_src_prefix,                                     // _src
      n_rows_name,                                          // _n_rows
      double_close_paren,                                   // ))
      typename coot_pointer_access<backend, prefix>::suffix // ]
      >
    >;
  };



//
// subview_elem2<eT, subview_elem2_all_cols<eT, T1>>
//   (Mat.rows(indices))
//
template<typename eT, typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_elem2<eT, subview_elem2_all_cols<eT, T1>>, prefix, backend >
  {

  // The T1 has "_row_index" prefixed to its arguments.
  using T1_prefix = concat_str<prefix, elem2_row_index_prefix>;
  using T1_operations = kernel_operations<T1, T1_prefix, backend>;

  // E1<eT><T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'E', '1', type_prefix<eT>::prefix_char() >,
    typename T1_operations::kernel_prefix
    >;

  // We need eT and any types needed by the T1.
  using elem_types = typename concat_types
    <
    std::tuple<eT>,
    typename T1_operations::elem_types
    >::result;

  //
  // We need: parent matrix pointer, n_rows from the parent matrix for element access,
  // n_cols from the parent matrix for its size, and then the child T1 arguments.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    concat_str
      <
      coot_pointer_arg<eT, backend, prefix>,                             // eT* name_ptr
      sep, uword_arg<n_rows_name, concat_str<prefix, elem2_src_prefix>>, // UWORD name_src_n_rows
      sep, uword_arg<n_cols_name, concat_str<prefix, elem2_src_prefix>>, // UWORD name_src_n_cols
      sep
      >,
    typename T1_operations::template params<sep>
    >;

  //
  // The pointer parameters will be the parameters of the parent matrix, and the child T1.
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    coot_ptr_param_arg<eT, prefix, first_index, backend>,
    concat_str< space_semicolon >,
    typename T1_operations::template ptr_params<first_index + 1>
    >;

  constexpr const static size_t num_ptr_params = 1 + T1_operations::num_ptr_params;

  // The number of rows is the size of the (1D) child argument, and the number
  // of columns is the number of columns in the parent matrix.
  using n_rows = typename T1_operations::n_rows;
  using n_cols = concat_str< prefix, elem2_src_prefix, n_cols_name >;
  using n_slices = one_str;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename coot_pointer_access<backend, prefix>::prefix // name_ptr[
      >,
    // something like: 'name_row_index_ptr[row]'
    typename T1_operations::template elem_access<row, empty_str, empty_str>,
    concat_str
      <
      spaced_plus,                                          //  +
      open_paren,                                           // (
      col,                                                  // col
      spaced_mul,                                           //  *
      coot_concat_name,                                     // COOT_CONCAT(name,
      prefix,                                               //
      elem2_src_prefix,                                     // _src
      n_rows_name,                                          // _n_rows
      double_close_paren,                                   // ))
      typename coot_pointer_access<backend, prefix>::suffix // ]
      >
    >;
  };



//
// subview_elem2<eT, subview_elem2_all_rows<eT, T2>>
//    (Mat.cols(indices))
//
template<typename eT, typename T2, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_elem2<eT, subview_elem2_all_rows<eT, T2>>, prefix, backend >
  {

  // The T2 has "_col_index" prefixed to its arguments.
  using T2_prefix = concat_str<prefix, elem2_col_index_prefix>;
  using T2_operations = kernel_operations<T2, T2_prefix, backend>;

  // E2<eT><T2>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'E', '2', type_prefix<eT>::prefix_char() >,
    typename T2_operations::kernel_prefix
    >;

  // We need eT and any types needed by the T2.
  using elem_types = typename concat_types
    <
    std::tuple<eT>,
    typename T2_operations::elem_types
    >::result;

  //
  // We need: parent matrix pointer, n_rows from the parent matrix for element access and size,
  // and then child T2 arguments.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    concat_str
      <
      coot_pointer_arg<eT, backend, prefix>,                             // eT* name_ptr
      sep, uword_arg<n_rows_name, concat_str<prefix, elem2_src_prefix>>, // UWORD name_src_n_rows
      sep
      >,
    typename T2_operations::template params<sep>
    >;

  //
  // The pointer parameters will be the parameters of the parent matrix, and the child T2.
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    coot_ptr_param_arg<eT, prefix, first_index, backend>,
    concat_str< space_semicolon >,
    typename T2_operations::template ptr_params<first_index + 1>
    >;

  constexpr const static size_t num_ptr_params = 1 + T2_operations::num_ptr_params;

  // The number of rows is the same as the parent matrix, and the number of
  // columns is the number of elements in the (1D) children.
  using n_rows = concat_str< prefix, elem2_src_prefix, n_rows_name >;
  using n_cols = typename T2_operations::n_rows;
  using n_slices = one_str;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
      row,                                                   // row
      spaced_plus,                                           //  +
      open_paren                                             // (
      >,
    // something like: 'name_col_index_ptr[col]'
    typename T2_operations::template elem_access<col, empty_str, empty_str>,
    concat_str
      <
      spaced_mul,                                           //  *
      coot_concat_name,                                     // COOT_CONCAT(name,
      prefix,                                               //
      elem2_src_prefix,                                     // _src
      n_rows_name,                                          // _n_rows
      double_close_paren,                                   // ))
      typename coot_pointer_access<backend, prefix>::suffix // ]
      >
    >;
  };



//
// subview_each2<T1, 0, TB>
//    (Mat.each_col(indices))
//
template<typename T1, typename TB, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_each2<T1, 0 /* .each_col(TB) */, TB>, prefix, backend >
  {

  using T1_prefix = concat_str< prefix, each2_p_name >;
  using TB_prefix = concat_str< prefix, each2_i_name >;

  using T1_operations = kernel_operations<T1, T1_prefix, backend>;
  using TB_operations = kernel_operations<TB, TB_prefix, backend>;

  // e20<T1><TB>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'e', '2', '0' >,
    typename T1_operations::kernel_prefix,
    typename TB_operations::kernel_prefix
    >;

  // We need any types needed by either the T1 or TB.
  using elem_types = typename concat_types
    <
    typename T1_operations::elem_types,
    typename TB_operations::elem_types
    >::result;

  //
  // Combined parameters of the T1 and the TB, under prefixes "_p" (parent) and "_i" (indices).
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename T1_operations::template params<sep>,
    concat_str<sep>,
    typename TB_operations::template params<sep>
    >;

  //
  // The pointer parameters will be the parameters of the child T1 and TB.
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    typename T1_operations::template ptr_params<first_index>,
    concat_str< space_semicolon >,
    typename TB_operations::template ptr_params<first_index + T1_operations::num_ptr_params>
    >;

  constexpr const static size_t num_ptr_params = T1_operations::num_ptr_params + TB_operations::num_ptr_params;

  // Since this is .each_col(X), then the number of rows is the number of rows
  // in the parent, and the number of columns is the number of elements in X.
  using n_rows = typename T1_operations::n_rows;
  using n_cols = typename TB_operations::n_rows;
  using n_slices = one_str;

  template<typename col>
  using TB_elem_access = typename TB_operations::template elem_access<col, empty_str, empty_str>;

  // Element access is an indirect lookup into the T1 with the column set to
  // whatever the result of the TB lookup is.
  template<typename row, typename col, typename slice>
  using elem_access = typename T1_operations::template elem_access<row, TB_elem_access<col>, empty_str>;
  };



//
// subview_each2<T1, 1, TB>
//    (Mat.each_row(indices))
//
template<typename T1, typename TB, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_each2<T1, 1 /* .each_row(TB) */, TB>, prefix, backend >
  {

  using T1_prefix = concat_str< prefix, each2_p_name >;
  using TB_prefix = concat_str< prefix, each2_i_name >;

  using T1_operations = kernel_operations<T1, T1_prefix, backend>;
  using TB_operations = kernel_operations<TB, TB_prefix, backend>;

  // e21<T1><TB>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'e', '2', '1' >,
    typename T1_operations::kernel_prefix,
    typename TB_operations::kernel_prefix
    >;

  // We need any types needed by either the T1 or TB.
  using elem_types = typename concat_types
    <
    typename T1_operations::elem_types,
    typename TB_operations::elem_types
    >::result;

  //
  // Combined parameters of the T1 and the TB, under prefixes "_p" (parent) and "_i" (indices).
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename kernel_operations<T1, T1_prefix, backend>::template params<sep>,
    concat_str<sep>,
    typename kernel_operations<TB, TB_prefix, backend>::template params<sep>
    >;

  //
  // The pointer parameters will be the parameters of the parent matrix, and the child T1 and TB.
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    typename T1_operations::template ptr_params<first_index>,
    concat_str< space_semicolon >,
    typename TB_operations::template ptr_params<first_index + T1_operations::num_ptr_params>
    >;

  constexpr const static size_t num_ptr_params = T1_operations::num_ptr_params + TB_operations::num_ptr_params;

  // Since this is .each_row(X), then the number of rows is the number of
  // elements in X, and the number of columns is the number of columns in the
  // parent.
  using n_rows = typename TB_operations::n_rows;
  using n_cols = typename T1_operations::n_cols;
  using n_slices = one_str;

  template<typename row>
  using TB_elem_access = typename TB_operations::template elem_access<row, empty_str, empty_str>;

  // Element access is an indirect lookup into the T1 with the column set to
  // whatever the result of the TB lookup is.
  template<typename row, typename col, typename slice>
  using elem_access = typename T1_operations::template elem_access<TB_elem_access<row>, col, empty_str>;
  };



//
// Cube<eT>
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< Cube<eT>, prefix, backend >
  {
  // C<eT>
  using kernel_prefix = concat_chars2< 'C', type_prefix<eT>::prefix_char() >;

  // Only eT is needed.
  using elem_types = std::tuple<eT>;

  //
  // Parameters are the pointer and then the size (rows/cols/slices).
  //
  template<typename sep>
  using params = concat_str
    <
    coot_pointer_arg<eT, backend, prefix>, // eT* name_ptr
    sep, uword_arg<n_rows_name, prefix>,   // UWORD name_n_rows
    sep, uword_arg<n_cols_name, prefix>,   // UWORD name_n_cols
    sep, uword_arg<n_slices_name, prefix>  // UWORD name_n_slices
    >;

  //
  // The only pointer parameter is the memory of the cube itself.
  //
  template<size_t first_index>
  using ptr_params = coot_ptr_param_arg<eT, prefix, first_index, backend>;

  constexpr const static size_t num_ptr_params = 1;

  //
  // The shape of a Cube<eT> is (X_n_rows, X_n_cols, X_n_slices).
  //
  using n_rows = concat_str< prefix, n_rows_name >;
  using n_cols = concat_str< prefix, n_cols_name >;
  using n_slices = concat_str< prefix, n_slices_name >;

  //
  // Element access is a direct lookup in memory.
  //
  template<typename row, typename col, typename slice>
  using elem_access = concat_str
    <
    typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
    row,                                                   // row
    spaced_plus,                                           //  +
    col,                                                   // col
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,
    prefix,                                                //
    n_rows_name,                                           // _n_rows
    close_paren,                                           // )
    spaced_plus,                                           //  +
    slice,                                                 // slice
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,
    prefix,                                                //
    n_rows_name,                                           // _n_rows
    close_paren,                                           // )
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,
    prefix,                                                //
    n_cols_name,                                           // _n_cols
    close_paren,                                           // )
    typename coot_pointer_access<backend, prefix>::suffix  // ]
    >;

  };



//
// subview_cube<eT>
//
template<typename eT, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_cube<eT>, prefix, backend >
  {
  // S<eT>
  using kernel_prefix = concat_chars2< 'S', type_prefix<eT>::prefix_char() >;

  // Only eT is needed.
  using elem_types = std::tuple<eT>;

  //
  // Parameters are the pointer and then the size (rows/cols/slices), and the
  // number of elements per column and slice in the parent cube.
  //
  template<typename sep>
  using params = concat_str
    <
    coot_pointer_arg<eT, backend, prefix>,      // eT* name_ptr
    sep, uword_arg<n_rows_name, prefix>,        // UWORD name_n_rows
    sep, uword_arg<n_cols_name, prefix>,        // UWORD name_n_cols
    sep, uword_arg<n_slices_name, prefix>,      // UWORD name_n_slices
    sep, uword_arg<M_n_rows_name, prefix>,      // UWORD name_M_n_rows
    sep, uword_arg<M_n_elem_slice_name, prefix> // UWORD name_M_n_elem_slice
    >;

  //
  // The only pointer parameter is the memory of the cube itself.
  //
  template<size_t first_index>
  using ptr_params = coot_ptr_param_arg<eT, prefix, first_index, backend>;

  constexpr const static size_t num_ptr_params = 1;

  //
  // The shape of a subview_cube<eT> is (X_n_rows, X_n_cols, X_n_slices).
  //
  using n_rows = concat_str< prefix, n_rows_name >;
  using n_cols = concat_str< prefix, n_cols_name >;
  using n_slices = concat_str< prefix, n_slices_name >;

  //
  // Element access is a direct lookup in memory.
  //
  template<typename row, typename col, typename slice>
  using elem_access = concat_str
    <
    typename coot_pointer_access<backend, prefix>::prefix, // name_ptr[
    row,                                                   // row
    spaced_plus,                                           //  +
    col,                                                   // col
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,"
    prefix,                                                //
    M_n_rows_name,                                         // _M_n_rows
    close_paren,                                           // )
    spaced_plus,                                           //  +
    slice,                                                 // slice
    spaced_mul,                                            //  *
    coot_concat_name,                                      // COOT_CONCAT(name,"
    prefix,                                                //
    M_n_elem_slice_name,                                   // _M_n_elem_slice
    close_paren,                                           // )
    typename coot_pointer_access<backend, prefix>::suffix  // ]
    >;
  };



//
// subview_cube_each2<T1, TB>
//    (.each_slice())
//
template<typename T1, typename TB, typename prefix, coot_backend_t backend>
struct kernel_operations< subview_cube_each2<T1, TB>, prefix, backend >
  {
  using T1_operations = kernel_operations<T1, concat_str<prefix, each2_p_name>, backend>;
  using TB_operations = kernel_operations<TB, concat_str<prefix, each2_i_name>, backend>;

  // Se2<T1><TB>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'S', 'e', '2' >,
    typename T1_operations::kernel_prefix,
    typename TB_operations::kernel_prefix
    >;

  // We need the types needed by either the T1 or TB.
  using elem_types = typename concat_types
    <
    typename T1_operations::elem_types,
    typename TB_operations::elem_types
    >::result;

  //
  // We need the arguments of both the T1 and the TB.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename T1_operations::template params<sep>,
    concat_str<sep>,
    typename TB_operations::template params<sep>
    >;

  //
  // Combined parameters of the T1 and the TB, under prefixes "_p" (parent) and "_i" (indices).
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    typename T1_operations::template ptr_params<first_index>,
    concat_str< space_semicolon >,
    typename TB_operations::template ptr_params<first_index + T1_operations::num_ptr_params>
    >;

  constexpr const static size_t num_ptr_params = T1_operations::num_ptr_params + TB_operations::num_ptr_params;


  //
  // The shape of a subview_cube_each2<> is the underlying T1's rows/cols and the TB's number of elements
  // as the number of slices.
  //
  using n_rows = typename T1_operations::n_rows;
  using n_cols = typename T1_operations::n_cols;
  using n_slices = typename TB_operations::n_rows;

  template<typename col>
  using TB_elem_access = typename TB_operations::template elem_access<col, empty_str, empty_str>;

  // Element access is an indirect lookup into the T1 with the slice set to
  // whatever the result of the TB lookup is.
  template<typename row, typename col, typename slice>
  using elem_access = typename T1_operations::template elem_access<row, col, TB_elem_access<slice>>;
  };



//
// ProxyColCast<T1, 2, proxy_uses_ref>
//    (two-dimensional object interpreted as one-dimensional vector)
//
template<typename T1, bool proxy_uses_ref, typename prefix, coot_backend_t backend>
struct kernel_operations< ProxyColCast<T1, 2, proxy_uses_ref>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // P1<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'P', '1' >,
    typename child_operations::kernel_prefix
    >;

  // We need only the types needed by the T1.
  using elem_types = typename child_operations::elem_types;

  // We need the parameters of the argument, and the total output size.
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep,
      uword_arg<n_elem_name, prefix> // UWORD name_n_elem
      >
    >;

  //
  // We can depend only on the child ptr_params; ProxyColCast doesn't add any.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size is the 2D object forced into 1D.
  using n_rows = concat_str<prefix, n_elem_name>;
  using n_cols = one_str;
  using n_slices = one_str;

  // To access the right element, the row needs to be mapped to two dimensions.
  template<typename row>
  using mapped_row = concat_str
    <
    open_paren,       // (
    row,              // row
    close_paren,      // )
    spaced_mod,       //  %
    coot_concat_name, // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren
    >;

  template<typename row>
  using mapped_col = concat_str
    <
    open_paren,       // (
    row,              // row
    close_paren,      // )
    spaced_div,       //  /
    coot_concat_name, // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access<mapped_row<row>, mapped_col<row>, empty_str>;
  };



//
// ProxyColCast<T1, 3, proxy_uses_ref>
//    (three-dimensional object interpreted as one-dimensional vector)
//
template<typename T1, bool proxy_uses_ref, typename prefix, coot_backend_t backend>
struct kernel_operations< ProxyColCast<T1, 3, proxy_uses_ref>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // P1<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'P', '1' >,
    typename child_operations::kernel_prefix
    >;

  // We need only the types needed by the T1.
  using elem_types = typename child_operations::elem_types;

  // We only need the parameters of the argument.
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep,
      uword_arg<n_elem_name, prefix>
      >
    >;

  //
  // We can depend only on the child ptr_params; ProxyColCast doesn't add any.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size is the 3D object forced into 1D.
  using n_rows = concat_str<prefix, n_elem_name>;
  using n_cols = one_str;
  using n_slices = one_str;

  // To access the right element, the row needs to be mapped to two dimensions.
  template<typename row>
  using mapped_row = concat_str
    <
    open_paren,       // (
    row,              // row
    close_paren,      // )
    spaced_mod,       //  %
    coot_concat_name, // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren       // )
    >;

  template<typename row>
  using mapped_col = concat_str
    <
    double_open_paren,  // ((
    row,                // row
    close_paren,        // )
    spaced_div,         //  /
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren,        // )
    spaced_mod,         //  %
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_cols, // _n_cols
    double_close_paren  // ))
    >;

  template<typename row>
  using mapped_slice = concat_str
    <
    double_open_paren,  // ((
    row,                // row
    close_paren,        // )
    spaced_div,         //  /
    open_paren,         // (
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren,        // )
    spaced_mul,         //  *
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_cols, // _n_cols
    triple_close_paren  // )))
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access<mapped_row<row>, mapped_col<row>, mapped_slice<row>>;
  };



//
// ProxyMatCast<T1, 1, proxy_uses_ref>
//    (one-dimensional object represented as two-dimensional matrix)
//
template<typename T1, bool proxy_uses_ref, typename prefix, coot_backend_t backend>
struct kernel_operations< ProxyMatCast<T1, 1, proxy_uses_ref>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // P2<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'P', '2' >,
    typename child_operations::kernel_prefix
    >;

  // We need only the types needed by the T1.
  using elem_types = typename child_operations::elem_types;

  //
  // Use the parameters of the T1 and then also the target size of the matrix.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<n_rows_name, concat_str<prefix, target_name>>, // UWORD name_target_n_rows
      sep, uword_arg<n_cols_name, concat_str<prefix, target_name>>  // UWORD name_target_n_cols
      >
    >;

  //
  // We can depend only on the child ptr_params; ProxyMatCast doesn't add any.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the matrix is the given target size.
  using n_rows = concat_str<prefix, target_name, n_rows_name>;
  using n_cols = concat_str<prefix, target_name, n_cols_name>;
  using n_slices = one_str;

  template<typename row, typename col>
  using child_row_index = concat_str
    <
    open_paren,        // (
    row,               // row
    spaced_plus,       //  +
    col,               // col
    spaced_mul,        //  *
    coot_concat_name,  // COOT_CONCAT(name,
    prefix,            //
    target_name,       // _target
    n_rows_name,       // _n_rows
    double_close_paren // ))
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access<child_row_index<row, col>, empty_str, empty_str>;
  };



//
// ProxyMatCast<T1, 3, proxy_uses_ref>
//    (three-dimensional object represented as two-dimensional matrix)
//
template<typename T1, bool proxy_uses_ref, typename prefix, coot_backend_t backend>
struct kernel_operations< ProxyMatCast<T1, 3, proxy_uses_ref>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // P2<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'P', '2' >,
    typename child_operations::kernel_prefix
    >;

  // We need only the types needed by the T1.
  using elem_types = typename child_operations::elem_types;

  //
  // Use the parameters of the T1 and then also the target size of the matrix.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<n_rows_name, concat_str<prefix, target_name>>, // UWORD name_target_n_rows
      sep, uword_arg<n_cols_name, concat_str<prefix, target_name>>  // UWORD name_target_n_cols
      >
    >;

  //
  // We can depend only on the child ptr_params; ProxyMatCast doesn't add any.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the matrix is the given target size.
  using n_rows = concat_str<prefix, target_name, n_rows_name>;
  using n_cols = concat_str<prefix, target_name, n_cols_name>;
  using n_slices = one_str;

  // To map a 3D matrix to a 2D matrix, we have to first linearize the 2D index,
  // and then map that back to a 3D index.
  template<typename row, typename col>
  using linear_access = concat_str
    <
    row,              // row
    spaced_plus,      //  +
    col,              // col
    spaced_mul,       //  *
    coot_concat_name, // COOT_CONCAT(name,
    prefix,           //
    target_name,      // _target
    n_rows_name,      // _n_rows
    close_paren       // )
    >;

  // To access the right element, the row needs to be mapped to three dimensions.
  template<typename row>
  using mapped_row = concat_str
    <
    open_paren,       // (
    row,              // row
    close_paren,      // )
    spaced_mod,       //  %
    coot_concat_name, // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren
    >;

  template<typename row>
  using mapped_col = concat_str
    <
    double_open_paren,  // ((
    row,                // row
    close_paren,        // )
    spaced_div,         //  /
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren,        // )
    spaced_mod,         //  %
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_cols, // _n_cols
    double_close_paren  // ))
    >;

  template<typename row>
  using mapped_slice = concat_str
    <
    double_open_paren,  // ((
    row,                // row
    close_paren,        // )
    spaced_div,         //  /
    open_paren,         // (
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_rows, // _n_rows
    close_paren,        // )
    spaced_mul,         //  *
    coot_concat_name,   // COOT_CONCAT(name,
    typename child_operations::n_cols, // _n_cols
    triple_close_paren  // )))
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access
    <
    mapped_row<linear_access<row, col>>,
    mapped_col<linear_access<row, col>>,
    mapped_slice<linear_access<row, col>>
    >;
  };



//
// ProxyCubeCast<T1, 1, proxy_uses_ref>
//    (one-dimensional object represented as three-dimensional cube)
//
template<typename T1, bool proxy_uses_ref, typename prefix, coot_backend_t backend>
struct kernel_operations< ProxyCubeCast<T1, 1, proxy_uses_ref>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // P3<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'P', '3' >,
    typename child_operations::kernel_prefix
    >;

  // We need only the types needed by the T1.
  using elem_types = typename child_operations::elem_types;

  //
  // Use the parameters of the T1 and then also the target size of the cube.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<n_rows_name, concat_str<prefix, target_name>>,  // UWORD name_target_n_rows
      sep, uword_arg<n_cols_name, concat_str<prefix, target_name>>,  // UWORD name_target_n_cols
      sep, uword_arg<n_slices_name, concat_str<prefix, target_name>> // UWORD name_target_n_slices
      >
    >;

  //
  // We can depend only on the child ptr_params; ProxyCubeCast doesn't add any.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the cube is the given target size.
  using n_rows = concat_str<prefix, target_name, n_rows_name>;
  using n_cols = concat_str<prefix, target_name, n_cols_name>;
  using n_slices = concat_str<prefix, target_name, n_slices_name>;

  template<typename row, typename col, typename slice>
  using linear_index = concat_str
    <
    row,              // row
    spaced_plus,      //  +
    col,              // col
    spaced_mul,       //  *
    coot_concat_name, // COOT_CONCAT(name,
    prefix,           //
    target_name,      // _target
    n_rows_name,      // _n_rows
    close_paren,      // )
    spaced_plus,      //  +
    slice,            // slice
    spaced_mul,       //  *
    coot_concat_name, // COOT_CONCAT(name,
    prefix,           //
    target_name,      // _target
    n_rows_name,      // _n_rows
    close_paren,      // )
    spaced_mul,       //  *
    coot_concat_name, // COOT_CONCAT(name,
    prefix,           //
    target_name,      // _target
    n_cols_name,      // _n_cols
    close_paren       // )
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access<linear_index<row, col, slice>, empty_str, empty_str>;
  };



//
// ProxyCubeCast<T1, 2, proxy_uses_ref>
//    (two-dimensional object represented as three-dimensional cube)
//
template<typename T1, bool proxy_uses_ref, typename prefix, coot_backend_t backend>
struct kernel_operations< ProxyCubeCast<T1, 2, proxy_uses_ref>, prefix, backend>
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // P3<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'P', '3' >,
    typename child_operations::kernel_prefix
    >;

  // We need only the types needed by the T1.
  using elem_types = typename child_operations::elem_types;

  //
  // Use the parameters of the T1 and then also the target size of the cube.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<n_rows_name, concat_str<prefix, target_name>>,  // UWORD name_target_n_rows
      sep, uword_arg<n_cols_name, concat_str<prefix, target_name>>,  // UWORD name_target_n_cols
      sep, uword_arg<n_slices_name, concat_str<prefix, target_name>> // UWORD name_target_n_slices
      >
    >;

  //
  // We can depend only on the child ptr_params; ProxyCubeCast doesn't add any.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the cube is the given target size.
  using n_rows = concat_str<prefix, target_name, n_rows_name>;
  using n_cols = concat_str<prefix, target_name, n_cols_name>;
  using n_slices = concat_str<prefix, target_name, n_slices_name>;

  template<typename row, typename col, typename slice>
  using linear_index = concat_str
    <
    row,              // row
    spaced_plus,      //  +
    col,              // col
    spaced_mul,       //  *
    coot_concat_name, // COOT_CONCAT(name,
    prefix,           //
    target_name,      // _target
    n_rows_name,      // _n_rows
    close_paren,      // )
    spaced_plus,      //  +
    slice,            // slice
    spaced_mul,       //  *
    coot_concat_name, // COOT_CONCAT(name,
    prefix,           //
    target_name,      // _target
    n_rows_name,      // _n_rows
    close_paren,      // )
    spaced_mul,       //  *
    coot_concat_name, // COOT_CONCAT(name,
    prefix,           //
    target_name,      // _target
    n_cols_name,      // _n_cols
    close_paren       // )
    >;

  template<typename row>
  using child_row_index = concat_str
    <
    open_paren,       // (
    row,              // row
    close_paren,      // )
    spaced_mod,       //  %
    coot_concat_name, // COOT_CONCAT(name,
    typename child_operations::n_rows,
    close_paren       // )
    >;

  template<typename row>
  using child_col_index = concat_str
    <
    open_paren,       // (
    row,              // row
    close_paren,      // )
    spaced_div,       //  /
    coot_concat_name, // COOT_CONCAT(name,
    typename child_operations::n_rows,
    close_paren       // )
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access
    <
    child_row_index<linear_index<row, col, slice>>,
    child_col_index<linear_index<row, col, slice>>,
    empty_str
    >;
  };



//
// eOp with zero scalar arguments
//
template<typename T1, typename eop_type, size_t num_args, typename prefix, coot_backend_t backend>
struct kernel_operations_eop_helper
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // eo<eop_type>_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'e', 'o' >,
    typename eop_type::prefix,
    underscore,
    typename child_operations::kernel_prefix
    >;

  // We need the types needed by the T1, as well as any types needed by the eop itself.
  using elem_types = typename concat_types
    <
    typename child_operations::elem_types,
    typename eop_type::template extra_kernel_types<T1>
    >::result;

  // No extra arguments in this case.
  template<typename sep>
  using params = typename child_operations::template params<sep>;

  //
  // We can depend only on the child ptr_params.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the size of the T1.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  // Apply the function directly to the element access of the child.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename eop_type::func_name,
      func_name_suffix<typename T1::elem_type, backend>,
      open_paren
      >,
    typename child_operations::template elem_access<row, col, slice>,
    concat_str< close_paren >
    >;
  };



//
// eOp with one scalar argument
//
template<typename T1, typename eop_type, typename prefix, coot_backend_t backend>
struct kernel_operations_eop_helper< T1, eop_type, 1, prefix, backend >
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // eo<eop_type>_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'e', 'o' >,
    typename eop_type::prefix,
    underscore,
    typename child_operations::kernel_prefix
    >;

  // We need the types needed by the T1, as well as any types needed by the eop itself.
  using elem_types = typename concat_types
    <
    typename child_operations::elem_types,
    typename eop_type::template extra_kernel_types<T1>
    >::result;

  // One extra argument in this case.
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep,
      et_arg< eop_aux1_name, typename T1::elem_type, backend, prefix > // eT name_aux
      >
    >;

  //
  // We can depend only on the child ptr_params.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the size of the T1.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  // Apply the function directly to the element access of the child.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename eop_type::func_name,
      func_name_suffix<typename T1::elem_type, backend>,
      open_paren
      >,
    typename child_operations::template elem_access<row, col, slice>,
    concat_str
      <
      space_sep,         // ,
      coot_concat_name,  // COOT_CONCAT(name,
      prefix,            //
      eop_aux1_name,     // _aux
      double_close_paren // ))
      >
    >;
  };



//
// eOp with two scalar arguments
//
template<typename T1, typename eop_type, typename prefix, coot_backend_t backend>
struct kernel_operations_eop_helper< T1, eop_type, 2, prefix, backend >
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // eo<eop_type>_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'e', 'o' >,
    typename eop_type::prefix,
    underscore,
    typename child_operations::kernel_prefix
    >;

  // We need the types needed by the T1, as well as any types needed by the eop itself.
  using elem_types = typename concat_types
    <
    typename child_operations::elem_types,
    typename eop_type::template extra_kernel_types<T1>
    >::result;

  // Two extra arguments in this case.
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep,
      et_arg< eop_aux1_name, typename T1::elem_type, backend, prefix >, // eT name_aux
      sep,
      et_arg< eop_aux2_name, typename T1::elem_type, backend, prefix >  // eT name_aux2
      >
    >;

  //
  // We can depend only on the child ptr_params.
  //
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the size of the T1.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  // Apply the function directly to the element access of the child.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename eop_type::func_name,
      func_name_suffix<typename T1::elem_type, backend>,
      open_paren
      >,
    typename child_operations::template elem_access<row, col, slice>,
    concat_str
      <
      space_sep,         // ,
      coot_concat_name,  // COOT_CONCAT(name,
      prefix,            //
      eop_aux1_name,     // _aux
      close_paren,       // )
      space_sep,         // ,
      coot_concat_name,  // COOT_CONCAT(name,
      prefix,            //
      eop_aux2_name,     // _aux2
      double_close_paren // ))
      >
    >;
  };



// Dispatch to the helper with the right number of arguments.
template<typename T1, typename eop_type, typename prefix, coot_backend_t backend>
struct kernel_operations< eOp<T1, eop_type>, prefix, backend > : public kernel_operations_eop_helper< T1, eop_type, eop_type::num_args, prefix, backend > { };

// Here we pretend that the eOpCube is an eOp, because the underlying
// implementation is the same in both cases.
template<typename T1, typename eop_type, typename prefix, coot_backend_t backend>
struct kernel_operations< eOpCube<T1, eop_type>, prefix, backend > : public kernel_operations_eop_helper< T1, eop_type, eop_type::num_args, prefix, backend > { };



//
// eGlue<T1, T2, eglue_type>
//
template<typename T1, typename T2, typename eglue_type, typename prefix, coot_backend_t backend>
struct kernel_operations< eGlue<T1, T2, eglue_type>, prefix, backend >
  {
  // Assemble the prefix used for the left and right children.
  using T1_prefix = concat_str< prefix, eglue_arg1_name >;
  using T2_prefix = concat_str< prefix, eglue_arg2_name >;

  using T1_operations = kernel_operations<T1, T1_prefix, backend>;
  using T2_operations = kernel_operations<T2, T2_prefix, backend>;

  // eg<eglue_type>_<T1>_<T2>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'e', 'g' >,
    typename eglue_type::prefix,
    underscore,
    typename T1_operations::kernel_prefix,
    underscore,
    typename T2_operations::kernel_prefix
    >;

  // We need any types needed by the T1 or T2.
  using elem_types = typename concat_types
    <
    typename T1_operations::elem_types,
    typename T2_operations::elem_types
    >::result;

  // No extra arguments are necessary; just the arguments for the children.
  template<typename sep>
  using params = nested_concat_str
    <
    typename T1_operations::template params<sep>,
    concat_str<sep>,
    typename T2_operations::template params<sep>
    >;

  //
  // We can depend only on the child ptr_params.
  //
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    typename T1_operations::template ptr_params<first_index>,
    concat_str< space_semicolon >,
    typename T2_operations::template ptr_params<first_index + T1_operations::num_ptr_params>
    >;

  constexpr const static size_t num_ptr_params = T1_operations::num_ptr_params + T2_operations::num_ptr_params;

  // The size is the size of the T1.  (Which should be the same as the size of
  // the T2.)
  using n_rows = typename T1_operations::n_rows;
  using n_cols = typename T1_operations::n_cols;
  using n_slices = typename T1_operations::n_slices;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename eglue_type::func_name,
      func_name_suffix<typename T1::elem_type, backend>,
      open_paren
      >,
    typename T1_operations::template elem_access<row, col, slice>,
    concat_str< space_sep >,
    typename T2_operations::template elem_access<row, col, slice>,
    concat_str< close_paren >
    >;
  };



//
// eGlueCube<T1, T2, eglue_type>
//   The backend implementation for eGlue and eGlueCube is the same.
//
template<typename T1, typename T2, typename eglue_type, typename prefix, coot_backend_t backend>
struct kernel_operations< eGlueCube<T1, T2, eglue_type>, prefix, backend > : kernel_operations< eGlue<T1, T2, eglue_type>, prefix, backend > { };



//
// mtOp<out_eT, T1, mtop_conv_to>
//
template<typename out_eT, typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< mtOp<out_eT, T1, mtop_conv_to>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // mtc<out_eT>_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars4< 'm', 't', 'c', type_prefix<out_eT>::prefix_char() >,
    underscore,
    typename child_operations::kernel_prefix
    >;

  // We need out_eT and any types needed by the T1.
  using elem_types = typename concat_types
    <
    std::tuple<out_eT>,
    typename child_operations::elem_types
    >::result;

  // The arguments of the child are all we need.
  template<typename sep>
  using params = typename child_operations::template params<sep>;

  // We can depend only on the child ptr_params.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the size of the child.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  // For the accessor, we just need to wrap the child element access in a cast.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      conv_elem_type_str<out_eT, typename T1::elem_type, backend>,
      open_paren
      >,
    typename child_operations::template elem_access<row, col, slice>,
    concat_str< close_paren >
    >;
  };




//
// mtOpCube<out_eT, T1, mtop_conv_to>
//    The backend implementation for mtOp and mtOpCube is the same.
//
template<typename out_eT, typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< mtOpCube<out_eT, T1, mtop_conv_to>, prefix, backend > : public kernel_operations< mtOp<out_eT, T1, mtop_conv_to>, prefix, backend > { };



//
// mtOp<out_eT, T1, mtop_rel_core<mtop_type>>
//
template<typename out_eT, typename T1, typename mtop_type, typename prefix, coot_backend_t backend>
struct kernel_operations< mtOp<out_eT, T1, mtop_rel_core<mtop_type> >, prefix, backend >
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // mtr<out_eT><mtop_type>_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars4< 'm', 't', 'r', type_prefix<out_eT>::prefix_char() >,
    typename mtop_type::prefix,
    underscore,
    typename child_operations::kernel_prefix
    >;

  // We need out_eT and any types needed by the T1.
  using elem_types = typename concat_types
    <
    std::tuple<out_eT>,
    typename child_operations::elem_types
    >::result;

  //
  // The arguments we need are just the argument of the child plus the auxiliary
  // scalar.
  //
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep,
      et_arg<eop_aux1_name, typename T1::elem_type, backend, prefix> // eT name_aux
      >
    >;

  // We can depend only on the child ptr_params.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the size of the child.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  // For the accessor, we need to apply the relational operation.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename mtop_type::equiv_mtglue::func_name,
      func_name_suffix<out_eT, backend>,
      func_name_suffix<typename T1::elem_type, backend>,
      open_paren
      >,
    typename child_operations::template elem_access<row, col, slice>,
    concat_str
      <
      space_sep,
      coot_concat_name,
      prefix,
      eop_aux1_name,
      double_close_paren
      >
    >;
  };



//
// mtOpCube<out_eT, mtop_rel_core<mtop_type>>
//    The backend implementation for mtOp and mtOpCube is the same.
//
template<typename out_eT, typename T1, typename mtop_type, typename prefix, coot_backend_t backend>
struct kernel_operations< mtOpCube<out_eT, T1, mtop_rel_core<mtop_type> >, prefix, backend > : public kernel_operations< mtOp<out_eT, T1, mtop_rel_core<mtop_type> >, prefix, backend > { };



//
// mtGlue<out_eT, T1, T2, mtglue_mixed_core<mtglue_type>>
//
template<typename out_eT, typename T1, typename T2, typename mtglue_type, typename prefix, coot_backend_t backend>
struct kernel_operations< mtGlue<out_eT, T1, T2, mtglue_mixed_core<mtglue_type> >, prefix, backend >
  {
  using T1_operations = kernel_operations<T1, concat_str<prefix, eglue_arg1_name>, backend>;
  using T2_operations = kernel_operations<T2, concat_str<prefix, eglue_arg2_name>, backend>;

  // mg<out_eT><mtglue_type>_<T1>_<T2>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'm', 'g', type_prefix<out_eT>::prefix_char() >,
    typename mtglue_type::prefix,
    underscore,
    typename T1_operations::kernel_prefix,
    underscore,
    typename T2_operations::kernel_prefix
    >;

  // We need out_eT, and any types needed by either the T1 or T2.
  using elem_types = typename concat_types
    <
    std::tuple<out_eT>,
    typename T1_operations::elem_types,
    typename T2_operations::elem_types
    >::result;

  // The arguments we need are just the arguments of the two children.
  template<typename sep>
  using params = nested_concat_str
    <
    typename T1_operations::template params<sep>,
    concat_str<sep>,
    typename T2_operations::template params<sep>
    >;

  // We can depend only on the child ptr_params.
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    typename T1_operations::template ptr_params<first_index>,
    concat_str< space_semicolon >,
    typename T2_operations::template ptr_params<first_index + T1_operations::num_ptr_params>
    >;

  constexpr const static size_t num_ptr_params = T1_operations::num_ptr_params + T2_operations::num_ptr_params;

  // For the size of the output, just take the size of the first child (both
  // children should have the same size).
  using n_rows = typename T1_operations::n_rows;
  using n_cols = typename T1_operations::n_cols;
  using n_slices = typename T1_operations::n_slices;

  // Apply the elementwise operation for the element access.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename mtglue_type::func_name,
      func_name_suffix<out_eT, backend>,
      open_paren,
      conv_elem_type_str<out_eT, typename T1::elem_type, backend>,
      open_paren
      >,
    typename T1_operations::template elem_access<row, col, slice>,
    concat_str
      <
      close_space_sep, // ),
      conv_elem_type_str<out_eT, typename T2::elem_type, backend>,
      open_paren
      >,
    typename T2_operations::template elem_access<row, col, slice>,
    concat_str< double_close_paren > // ))
    >;
  };



//
// mtGlueCube<out_eT, T1, T2, mtglue_mixed_core<mtglue_type>>
//    The backend implementation for mtGlue and mtGlueCube is the same.
//
template<typename out_eT, typename T1, typename T2, typename mtglue_type, typename prefix, coot_backend_t backend>
struct kernel_operations< mtGlueCube<out_eT, T1, T2, mtglue_mixed_core<mtglue_type> >, prefix, backend > : public kernel_operations< mtGlue<out_eT, T1, T2, mtglue_mixed_core<mtglue_type> >, prefix, backend > { };



//
// mtGlue<out_eT, T1, T2, mtglue_rel_core<mtglue_type>>
//
template<typename out_eT, typename T1, typename T2, typename mtglue_type, typename prefix, coot_backend_t backend>
struct kernel_operations< mtGlue<out_eT, T1, T2, mtglue_rel_core<mtglue_type> >, prefix, backend >
  {
  using T1_operations = kernel_operations<T1, concat_str<prefix, eglue_arg1_name>, backend>;
  using T2_operations = kernel_operations<T2, concat_str<prefix, eglue_arg2_name>, backend>;

  // mg<out_eT><mtglue_type>_<T1>_<T2>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'm', 'g', type_prefix<out_eT>::prefix_char() >,
    typename mtglue_type::prefix,
    underscore,
    typename T1_operations::kernel_prefix,
    underscore,
    typename T2_operations::kernel_prefix
    >;

  // We need out_eT, and any types needed by either the T1 or T2.
  using elem_types = typename concat_types
    <
    std::tuple<out_eT>,
    typename T1_operations::elem_types,
    typename T2_operations::elem_types
    >::result;

  // The arguments we need are just the arguments of the two children.
  template<typename sep>
  using params = nested_concat_str
    <
    typename T1_operations::template params<sep>,
    concat_str<sep>,
    typename T2_operations::template params<sep>
    >;

  // We can depend only on the child ptr_params.
  template<size_t first_index>
  using ptr_params = nested_concat_str
    <
    typename T1_operations::template ptr_params<first_index>,
    concat_str< space_semicolon >,
    typename T2_operations::template ptr_params<first_index + T1_operations::num_ptr_params>
    >;

  constexpr const static size_t num_ptr_params = T1_operations::num_ptr_params + T2_operations::num_ptr_params;

  // For the size of the output, just take the size of the first child (both
  // children should have the same size).
  using n_rows = typename T1_operations::n_rows;
  using n_cols = typename T1_operations::n_cols;
  using n_slices = typename T1_operations::n_slices;

  // Apply the relational operation for the element access.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      typename mtglue_type::func_name,
      func_name_suffix<out_eT, backend>,
      func_name_suffix<typename T1::elem_type, backend>,
      open_paren
      >,
    typename T1_operations::template elem_access<row, col, slice>,
    concat_str< space_sep >,
    typename T2_operations::template elem_access<row, col, slice>,
    concat_str< close_paren >
    >;
  };



//
// mtGlueCube<out_eT, T1, T2, mtglue_rel_core<mtglue_type>>
//    The backend implementation is the same for mtGlue and mtGlueCube.
//
template<typename out_eT, typename T1, typename T2, typename mtglue_type, typename prefix, coot_backend_t backend>
struct kernel_operations< mtGlueCube<out_eT, T1, T2, mtglue_rel_core<mtglue_type> >, prefix, backend> : public kernel_operations< mtGlue<out_eT, T1, T2, mtglue_rel_core<mtglue_type> >, prefix, backend > { };



//
// Op<T1, op_htrans>
//
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< Op<T1, op_htrans>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // ht_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'h', 't', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  // We only need the child's arguments.
  template<typename sep>
  using params = typename child_operations::template params<sep>;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size is the transposed size of the child.
  using n_rows = typename child_operations::n_cols;
  using n_cols = typename child_operations::n_rows;
  using n_slices = one_str;

  // Do a transposed access to the child and compute the conjugate.
  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      conj_str, // coot_conj
      func_name_suffix< typename T1::elem_type, backend >, // optional suffix to disambiguate function names
      open_paren
      >,
    typename child_operations::template elem_access<col, row, slice>,
    concat_str<close_paren>
    >;
  };



//
// Op<T1, op_strans>
//
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< Op<T1, op_strans>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // st_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 's', 't', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  // We only need the child's arguments.
  template<typename sep>
  using params = typename child_operations::template params<sep>;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size is the transposed size of the child.
  using n_rows = typename child_operations::n_cols;
  using n_cols = typename child_operations::n_rows;
  using n_slices = one_str;

  // Do a transposed access to the child and compute the conjugate.
  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access<col, row, slice>;
  };



//
// Op<T1, op_symmatu>, non-complex implementation
//
template<typename T1, bool is_cx, typename prefix, coot_backend_t backend>
struct kernel_operations_symmatu_helper
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // su_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 's', 'u', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  // We only need the child's arguments.
  template<typename sep>
  using params = typename child_operations::template params<sep>;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the same as the size of the child.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      double_open_paren,  // ((
      row,                // row
      spaced_lteq,        //  <=
      col,                // col
      close_paren,        // )
      spaced_question     //  ?
      >,
    typename child_operations::template elem_access<row, col, empty_str>,
    concat_str< spaced_colon >,
    typename child_operations::template elem_access<col, row, empty_str>,
    concat_str< close_paren >
    >;
  };



//
// Op<T1, op_symmatu>, complex implementation
//
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations_symmatu_helper<T1, true, prefix, backend>
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // su_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 's', 'u', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  // We must also pass the 'do_conj' argument.
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<do_conj_name, prefix> // UWORD name_do_conj
      >
    >;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the same as the size of the child.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      double_open_paren,  // ((
      row,                // row
      spaced_lteq,        //  <=
      col,                // col
      close_paren,        // )
      spaced_question     //  ?
      >,
    typename child_operations::template elem_access<row, col, empty_str>,
    concat_str
      <
      spaced_colon,      //  :
      double_open_paren, // ((
      coot_concat_name,  // COOT_CONCAT(name,
      prefix,            //
      do_conj_name,      // _do_conj
      close_paren,       // )
      spaced_eq,         //  ==
      one_str,           // 1
      close_paren,       // )
      spaced_question,   //  ?
      conj_str,          // coot_conj
      func_name_suffix< typename T1::elem_type, backend >, // optional suffix to disambiguate function names
      open_paren         // (
      >,
    typename child_operations::template elem_access<col, row, empty_str>,
    concat_str< close_paren, spaced_colon >, // ) :
    typename child_operations::template elem_access<col, row, empty_str>,
    concat_str< double_close_paren > // ))
    >;
  };



// Dispatch to the correct implementation (complex or non-complex).
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< Op<T1, op_symmatu>, prefix, backend > : public kernel_operations_symmatu_helper< T1, is_cx<typename T1::elem_type>::value, prefix, backend > { };



//
// Op<T1, op_symmatl>, non-complex implementation
//
template<typename T1, bool is_cx, typename prefix, coot_backend_t backend>
struct kernel_operations_symmatl_helper
  {
  using child_operations = kernel_operations<T1, prefix, backend>;

  // sl_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 's', 'l', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  // We only need the child's arguments.
  template<typename sep>
  using params = typename child_operations::template params<sep>;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the same as the size of the child.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      double_open_paren,  // ((
      col,                // col
      spaced_lteq,        //  <=
      row,                // row
      close_paren,        // )
      spaced_question     //  ?
      >,
    typename child_operations::template elem_access<row, col, empty_str>,
    concat_str< spaced_colon >,
    typename child_operations::template elem_access<col, row, empty_str>,
    concat_str< close_paren >
    >;
  };



//
// Op<T1, op_symmatl>, complex implementation
//
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations_symmatl_helper<T1, true, prefix, backend>
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // sl_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 's', 'l', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  // We must also pass the 'do_conj' argument.
  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<do_conj_name, prefix> // UWORD name_do_conj
      >
    >;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The size of the result is the same as the size of the child.
  using n_rows = typename child_operations::n_rows;
  using n_cols = typename child_operations::n_cols;
  using n_slices = typename child_operations::n_slices;

  template<typename row, typename col, typename slice>
  using elem_access = nested_concat_str
    <
    concat_str
      <
      double_open_paren,  // ((
      col,                // col
      spaced_lteq,        //  <=
      row,                // row
      close_paren,        // )
      spaced_question     //  ?
      >,
    typename child_operations::template elem_access<row, col, empty_str>,
    concat_str
      <
      spaced_colon,      //  :
      double_open_paren, // ((
      coot_concat_name,  // COOT_CONCAT(name,
      prefix,            //
      do_conj_name,      // _do_conj
      close_paren,       // )
      spaced_eq,         //  ==
      one_str,           // 1
      close_paren,       // )
      spaced_question,   //  ?
      conj_str,          // coot_conj
      func_name_suffix< typename T1::elem_type, backend >, // optional suffix to disambiguate function names
      open_paren         // (
      >,
    typename child_operations::template elem_access<col, row, empty_str>,
    concat_str< close_paren, spaced_colon >, // ) :
    typename child_operations::template elem_access<col, row, empty_str>,
    concat_str< double_close_paren > // ))
    >;
  };



// Dispatch to the correct implementation.
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< Op<T1, op_symmatl>, prefix, backend > : public kernel_operations_symmatl_helper< T1, is_cx<typename T1::elem_type>::value, prefix, backend > { };



//
// Op<T1, op_repmat>
//
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< Op<T1, op_repmat>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // r_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars2< 'r', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<n_rows_name, prefix>,         // UWORD name_n_rows
      sep, uword_arg<n_cols_name, prefix>,         // UWORD name_n_cols
      sep, uword_arg<copies_per_row_name, prefix>, // UWORD name_copies_per_row
      sep, uword_arg<copies_per_col_name, prefix>  // UWORD name_copies_per_col
      >
    >;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The output size is specified in the parameters.
  using n_rows = concat_str<prefix, n_rows_name>;
  using n_cols = concat_str<prefix, n_cols_name>;
  using n_slices = one_str;

  // Map the row down to the source location.
  template<typename row>
  using mapped_row = concat_str
    <
    open_paren,               // (
    row,                      // row
    spaced_mod,               //  %
    coot_concat_name,         // COOT_CONCAT(name,
    typename child_operations::n_rows, // _arg_n_rows
    double_close_paren        // ))
    >;

  template<typename col>
  using mapped_col = concat_str
    <
    open_paren,               // (
    col,                      // col
    spaced_mod,               //  %
    coot_concat_name,         // COOT_CONCAT(name,
    typename child_operations::n_cols, // _arg_n_cols
    double_close_paren        // ))
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access< mapped_row<row>, mapped_col<col>, empty_str >;
  };



//
// OpCube<T1, op_repcube>
//
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< OpCube<T1, op_repcube>, prefix, backend >
  {
  using child_operations = kernel_operations<T1, concat_str<prefix, arg_prefix_name>, backend>;

  // rc_<T1>
  using kernel_prefix = concat_str
    <
    concat_chars3< 'r', 'c', '_' >,
    typename child_operations::kernel_prefix
    >;

  // Only the types held by the T1 are needed.
  using elem_types = typename child_operations::elem_types;

  template<typename sep>
  using params = nested_concat_str
    <
    typename child_operations::template params<sep>,
    concat_str
      <
      sep, uword_arg<n_rows_name, prefix>,           // UWORD name_n_rows
      sep, uword_arg<n_cols_name, prefix>,           // UWORD name_n_cols
      sep, uword_arg<n_slices_name, prefix>,         // UWORD name_n_slices
      sep, uword_arg<copies_per_row_name, prefix>,   // UWORD name_copies_per_row
      sep, uword_arg<copies_per_col_name, prefix>,   // UWORD name_copies_per_col
      sep, uword_arg<copies_per_slice_name, prefix>  // UWORD name_copies_per_slice
      >
    >;

  // The child's ptr_params are sufficient.
  template<size_t first_index>
  using ptr_params = typename child_operations::template ptr_params<first_index>;

  constexpr const static size_t num_ptr_params = child_operations::num_ptr_params;

  // The output size is specified in the parameters.
  using n_rows = concat_str<prefix, n_rows_name>;
  using n_cols = concat_str<prefix, n_cols_name>;
  using n_slices = concat_str<prefix, n_slices_name>;

  // Map the row down to the source location.
  template<typename row>
  using mapped_row = concat_str
    <
    open_paren,               // (
    row,                      // row
    spaced_mod,               //  %
    coot_concat_name,         // COOT_CONCAT(name,
    typename child_operations::n_rows, // _arg_n_rows
    double_close_paren        // ))
    >;

  template<typename col>
  using mapped_col = concat_str
    <
    open_paren,               // (
    col,                      // col
    spaced_mod,               //  %
    coot_concat_name,         // COOT_CONCAT(name,
    typename child_operations::n_cols, // _arg_n_cols
    double_close_paren        // ))
    >;

  template<typename slice>
  using mapped_slice = concat_str
    <
    open_paren,                 // (
    slice,                      // slice
    spaced_mod,                 //  %
    coot_concat_name,           // COOT_CONCAT(name,
    typename child_operations::n_slices, // _arg_n_slices
    double_close_paren          // ))
    >;

  template<typename row, typename col, typename slice>
  using elem_access = typename child_operations::template elem_access< mapped_row<row>, mapped_col<col>, mapped_slice<slice> >;
  };



//
// MatToCubeOp<T1, op_repcube>
//    Implementation is the same as OpCube<T1, op_repcube>.
//
template<typename T1, typename prefix, coot_backend_t backend>
struct kernel_operations< MatToCubeOp<T1, op_repcube>, prefix, backend > : public kernel_operations< OpCube<T1, op_repcube>, prefix, backend > { };
