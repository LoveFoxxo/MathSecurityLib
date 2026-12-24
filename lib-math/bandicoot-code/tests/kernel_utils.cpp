// Copyright 2025 Ryan Curtin (http://www.ratml.org/)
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

#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"

using namespace coot;
using namespace coot::kernel_gen;

// Make sure that the kernel generation utilities properly generate prefixes and other bits, all at compile-time.

TEST_CASE("test_element_types", "[kernel_utils]")
  {
  // Test with both static asserts and also REQUIRE() to force compile-time and run-time checking.
  static_assert( type_prefix< u8                   >::prefix_char() == 'B' );
  static_assert( type_prefix< s8                   >::prefix_char() == 'b' );
  static_assert( type_prefix< u16                  >::prefix_char() == 'S' );
  static_assert( type_prefix< s16                  >::prefix_char() == 's' );
  static_assert( type_prefix< u32                  >::prefix_char() == 'I' );
  static_assert( type_prefix< s32                  >::prefix_char() == 'i' );
  static_assert( type_prefix< u64                  >::prefix_char() == 'L' );
  static_assert( type_prefix< s64                  >::prefix_char() == 'l' );
  static_assert( type_prefix< fp16                 >::prefix_char() == 'h' );
  static_assert( type_prefix< float                >::prefix_char() == 'f' );
  static_assert( type_prefix< double               >::prefix_char() == 'd' );
  static_assert( type_prefix< std::complex<float>  >::prefix_char() == 'c' );
  static_assert( type_prefix< std::complex<double> >::prefix_char() == 'z' );

  REQUIRE( type_prefix< u8                   >::prefix_char() == 'B' );
  REQUIRE( type_prefix< s8                   >::prefix_char() == 'b' );
  REQUIRE( type_prefix< u16                  >::prefix_char() == 'S' );
  REQUIRE( type_prefix< s16                  >::prefix_char() == 's' );
  REQUIRE( type_prefix< u32                  >::prefix_char() == 'I' );
  REQUIRE( type_prefix< s32                  >::prefix_char() == 'i' );
  REQUIRE( type_prefix< u64                  >::prefix_char() == 'L' );
  REQUIRE( type_prefix< s64                  >::prefix_char() == 'l' );
  REQUIRE( type_prefix< fp16                 >::prefix_char() == 'h' );
  REQUIRE( type_prefix< float                >::prefix_char() == 'f' );
  REQUIRE( type_prefix< double               >::prefix_char() == 'd' );
  REQUIRE( type_prefix< std::complex<float>  >::prefix_char() == 'c' );
  REQUIRE( type_prefix< std::complex<double> >::prefix_char() == 'z' );
  }



TEST_CASE("test_simple_prefixes", "[kernel_utils]")
  {
  // Test with both static asserts and also REQUIRE() to force compile-time and run-time checking.
  static_assert( kernel_operations< Mat<float>, empty_str, CL_BACKEND >::kernel_prefix::len() == 2 );
  static_assert( kernel_operations< Mat<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'm' );
  static_assert( kernel_operations< Mat<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  REQUIRE( kernel_operations< Mat<float>, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<3>{ "mf" } );

  static_assert( kernel_operations< Col<float>, empty_str, CL_BACKEND >::kernel_prefix::len() == 2 );
  static_assert( kernel_operations< Col<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'c' );
  static_assert( kernel_operations< Col<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  REQUIRE( kernel_operations< Col<float>, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<3>{ "cf" } );

  static_assert( kernel_operations< Row<float>, empty_str, CL_BACKEND >::kernel_prefix::len() == 2 );
  static_assert( kernel_operations< Row<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'r' );
  static_assert( kernel_operations< Row<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  REQUIRE( kernel_operations< Row<float>, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<3>{ "rf" } );

  static_assert( kernel_operations< subview<float>, empty_str, CL_BACKEND >::kernel_prefix::len() == 2 );
  static_assert( kernel_operations< subview<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 's' );
  static_assert( kernel_operations< subview<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  REQUIRE( kernel_operations< subview<float>, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<3>{ "sf" } );

  static_assert( kernel_operations< diagview<float>, empty_str, CL_BACKEND >::kernel_prefix::len() == 2 );
  static_assert( kernel_operations< diagview<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'd' );
  static_assert( kernel_operations< diagview<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  REQUIRE( kernel_operations< diagview<float>, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<3>{ "df" } );

  static_assert( kernel_operations< Cube<float>, empty_str, CL_BACKEND >::kernel_prefix::len() == 2 );
  static_assert( kernel_operations< Cube<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'C' );
  static_assert( kernel_operations< Cube<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  REQUIRE( kernel_operations< Cube<float>, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<3>{ "Cf" } );

  static_assert( kernel_operations< subview_cube<float>, empty_str, CL_BACKEND >::kernel_prefix::len() == 2 );
  static_assert( kernel_operations< subview_cube<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'S' );
  static_assert( kernel_operations< subview_cube<float>, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  REQUIRE( kernel_operations< subview_cube<float>, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<3>{ "Sf" } );
  }



TEST_CASE("test_subview_elem1_prefixes", "[kernel_utils]")
  {
  typedef subview_elem1< float, Col<u32> > T1;
  static_assert( kernel_operations< T1, empty_str, CL_BACKEND >::kernel_prefix::len() == 4 );
  static_assert( kernel_operations< T1, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'e' );
  static_assert( kernel_operations< T1, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  static_assert( kernel_operations< T1, empty_str, CL_BACKEND >::kernel_prefix::str()[2] == 'c' );
  static_assert( kernel_operations< T1, empty_str, CL_BACKEND >::kernel_prefix::str()[3] == 'I' );
  REQUIRE( kernel_operations< T1, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<5>{ "efcI" } );

  typedef subview_elem1< float, subview<u64> > T2;
  static_assert( kernel_operations< T2, empty_str, CL_BACKEND >::kernel_prefix::len() == 4 );
  static_assert( kernel_operations< T2, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'e' );
  static_assert( kernel_operations< T2, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  static_assert( kernel_operations< T2, empty_str, CL_BACKEND >::kernel_prefix::str()[2] == 's' );
  static_assert( kernel_operations< T2, empty_str, CL_BACKEND >::kernel_prefix::str()[3] == 'L' );
  REQUIRE( kernel_operations< T2, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<5>{ "efsL" } );

  typedef subview_elem2< float, subview_elem2_both< float, Col<u32>, diagview<u32> > > T3;
  static_assert( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::len() == 6 );
  static_assert( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'E' );
  static_assert( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  static_assert( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::str()[2] == 'c' );
  static_assert( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::str()[3] == 'I' );
  static_assert( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::str()[4] == 'd' );
  static_assert( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::str()[5] == 'I' );
  REQUIRE( kernel_operations< T3, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<7>{ "EfcIdI" } );

  typedef subview_elem2< float, subview_elem2_both< float, Col<u32>, subview_elem1< u32, Col<u32> > > > T4;
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::len() == 8 );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[0] == 'E' );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[1] == 'f' );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[2] == 'c' );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[3] == 'I' );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[4] == 'e' );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[5] == 'I' );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[6] == 'c' );
  static_assert( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str()[7] == 'I' );
  REQUIRE( kernel_operations< T4, empty_str, CL_BACKEND >::kernel_prefix::str() == char_array<9>{ "EfcIeIcI" } );
  }



TEST_CASE("test_elem_types", "[kernel_utils]")
  {
  static_assert( is_same_type< elem_types< mat >::result, std::tuple<double> >::value );
  REQUIRE( is_same_type< elem_types< mat >::result, std::tuple<double> >::value );

  static_assert( is_same_type< elem_types< fvec >::result, std::tuple<float> >::value );
  REQUIRE( is_same_type< elem_types< fvec >::result, std::tuple<float> >::value );

  static_assert( is_same_type< elem_types< subview_elem1<double, Mat<u32>> >::result, std::tuple<double, u32> >::value );
  REQUIRE( is_same_type< elem_types< subview_elem1<double, Mat<u32>> >::result, std::tuple<double, u32> >::value );

  static_assert( is_same_type< elem_types< subview_elem2<double, subview_elem2_both<double, Mat<u32>, Mat<u32>>> >::result, std::tuple<double, u32> >::value );
  REQUIRE( is_same_type< elem_types< subview_elem2<double, subview_elem2_both<double, Mat<u32>, Mat<u32>>> >::result, std::tuple<double, u32> >::value );

  static_assert( is_same_type< elem_types< subview_elem1<double, subview_elem1<u32, Col<u64>>> >::result, std::tuple<double, u32, u64> >::value );
  REQUIRE( is_same_type< elem_types< subview_elem1<double, subview_elem1<u32, Col<u64>>> >::result, std::tuple<double, u32, u64> >::value );
  }



//
// OpenCL-specific tests
//

#if defined(COOT_USE_OPENCL)


TEST_CASE("test_read_kernel_opencl", "[kernel_utils]")
  {
  // Just make sure we read anything at all.
  static_assert( kernel_src<kernel_id::fill, CL_BACKEND>::len() > 0 );
  REQUIRE( kernel_src<kernel_id::fill, CL_BACKEND>::len() > 0 );

  static_assert( kernel_src<kernel_id::fill, CL_BACKEND>::str()[0] != '\0' );
  REQUIRE( kernel_src<kernel_id::fill, CL_BACKEND>::str()[0] != '\0' );

  static_assert( preamble<CL_BACKEND>::len() > 0 );
  REQUIRE( preamble<CL_BACKEND>::len() > 0 );

  static_assert( preamble<CL_BACKEND>::str()[0] != '\0' );
  REQUIRE( preamble<CL_BACKEND>::str()[0] != '\0' );
  }



TEST_CASE("test_kernel_gen_opencl", "[kernel_utils]")
  {
  std::string kernel_src_str = generator<CL_BACKEND, kernel_id::fill, mat>::kernel_source();
  REQUIRE( kernel_src_str.size() > 0 );

  // technically an invalid type, but the only type held inside is double so we should get the same result
  std::string kernel_src_str2 = generator<CL_BACKEND, kernel_id::fill, subview_elem1<double, Mat<double>> >::kernel_source();

  REQUIRE( kernel_src_str2.size() > 0 );
  REQUIRE( kernel_src_str2.size() == kernel_src_str.size() );
  REQUIRE( kernel_src_str == kernel_src_str2 );

  std::string kernel_src_str3 = generator<CL_BACKEND, kernel_id::fill, subview_elem1<double, Col<u32>> >::kernel_source();

  REQUIRE( kernel_src_str3.size() > 0 );
  REQUIRE( kernel_src_str.size() < kernel_src_str3.size() ); // since we will have two type defs included
  REQUIRE( kernel_src_str != kernel_src_str3 );
  }



TEST_CASE("test_macro_kernel_params_opencl", "[kernel_utils]")
  {
  REQUIRE( macro_kernel_params< Mat<double>, 0, CL_BACKEND >::len() == 167 );

  const std::string m1(macro_kernel_params< Mat<double>, 0, CL_BACKEND >::str().data);
  const std::string m1_ref("-D \"COOT_OBJECT_0(name)=__global double* COOT_CONCAT(name,_ptr), "
                                                    "UWORD COOT_CONCAT(name,_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_n_rows), "
                                                    "UWORD COOT_CONCAT(name,_n_cols)\"");
  REQUIRE( m1 == m1_ref );

  REQUIRE( macro_kernel_params< subview<float>, 1, CL_BACKEND >::len() == 201 );

  const std::string m2(macro_kernel_params< subview<float>, 1, CL_BACKEND >::str().data);
  const std::string m2_ref("-D \"COOT_OBJECT_1(name)=__global float* COOT_CONCAT(name,_ptr), "
                                                    "UWORD COOT_CONCAT(name,_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_n_rows), "
                                                    "UWORD COOT_CONCAT(name,_n_cols), "
                                                    "UWORD COOT_CONCAT(name,_M_n_rows)\"");
  REQUIRE( m2 == m2_ref );

  REQUIRE( macro_kernel_params< Col<u32>, 2, CL_BACKEND >::len() == 132 );

  const std::string m3(macro_kernel_params< Col<u32>, 2, CL_BACKEND >::str().data);
  const std::string m3_ref("-D \"COOT_OBJECT_2(name)=__global uint* COOT_CONCAT(name,_ptr), "
                                                    "UWORD COOT_CONCAT(name,_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_n_elem)\"");
  REQUIRE( m3 == m3_ref );

  REQUIRE( macro_kernel_params< subview_elem1<float, Col<u32>>, 2, CL_BACKEND >::len() == 227 );

  const std::string m4(macro_kernel_params< subview_elem1<float, Col<u32>>, 2, CL_BACKEND >::str().data);
  const std::string m4_ref("-D \"COOT_OBJECT_2(name)=__global float* COOT_CONCAT(name,_ptr), "
                                                    "UWORD COOT_CONCAT(name,_ptr_offset), "
                                                    "__global uint* COOT_CONCAT(name,_index_ptr), "
                                                    "UWORD COOT_CONCAT(name,_index_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_index_n_elem)\"");
  REQUIRE( m4 == m4_ref );

  REQUIRE( macro_kernel_params< subview_elem2<float, subview_elem2_both<float, Col<u32>, Col<u32>>>, 0, CL_BACKEND >::len() == 415 );

  const std::string m5(macro_kernel_params< subview_elem2<float, subview_elem2_both<float, Col<u32>, Col<u32>>>, 0, CL_BACKEND >::str().data);
  const std::string m5_ref("-D \"COOT_OBJECT_0(name)=__global float* COOT_CONCAT(name,_ptr), "
                                                    "UWORD COOT_CONCAT(name,_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_src_n_rows), "
                                                    "__global uint* COOT_CONCAT(name,_row_index_ptr), "
                                                    "UWORD COOT_CONCAT(name,_row_index_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_row_index_n_elem), "
                                                    "__global uint* COOT_CONCAT(name,_col_index_ptr), "
                                                    "UWORD COOT_CONCAT(name,_col_index_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_col_index_n_elem)\"");
  REQUIRE( m5 == m5_ref );

  // test that subview_elem2 successfully reinterprets 2D arguments as 1D
  REQUIRE( macro_kernel_params< subview_elem2<float, subview_elem2_both<float, Mat<u32>, Mat<u32>>>, 0, CL_BACKEND >::len() == 501 );

  const std::string m6(macro_kernel_params< subview_elem2<float, subview_elem2_both<float, Mat<u32>, Mat<u32>>>, 0, CL_BACKEND >::str().data);
  const std::string m6_ref("-D \"COOT_OBJECT_0(name)=__global float* COOT_CONCAT(name,_ptr), "
                                                    "UWORD COOT_CONCAT(name,_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_src_n_rows), "
                                                    "__global uint* COOT_CONCAT(name,_row_index_ptr), "
                                                    "UWORD COOT_CONCAT(name,_row_index_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_row_index_n_rows), "
                                                    "UWORD COOT_CONCAT(name,_row_index_n_cols), "
                                                    "__global uint* COOT_CONCAT(name,_col_index_ptr), "
                                                    "UWORD COOT_CONCAT(name,_col_index_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_col_index_n_rows), "
                                                    "UWORD COOT_CONCAT(name,_col_index_n_cols)\"");
  REQUIRE( m6 == m6_ref );

  // test that ColCast doesn't add any extra arguments
  REQUIRE( macro_kernel_params< ProxyColCast<Mat<double>>, 0, CL_BACKEND >::len() == 216 );

  const std::string m7(macro_kernel_params< ProxyColCast<Mat<double>>, 0, CL_BACKEND >::str().data);
  const std::string m7_ref("-D \"COOT_OBJECT_0(name)=__global double* COOT_CONCAT(name,_arg_ptr), "
                                                    "UWORD COOT_CONCAT(name,_arg_ptr_offset), "
                                                    "UWORD COOT_CONCAT(name,_arg_n_rows), "
                                                    "UWORD COOT_CONCAT(name,_arg_n_cols), "
                                                    "UWORD COOT_CONCAT(name,_n_elem)\"");
  REQUIRE( m7 == m7_ref );
  }



TEST_CASE("test_macro_elem_access_opencl", "[kernel_utils]")
  {
  REQUIRE( macro_elem_access< Mat<double>, 0, CL_BACKEND >::len() == 138 );

  const std::string m1(macro_elem_access< Mat<double>, 0, CL_BACKEND >::str().data);
  const std::string m1_ref("-D \"COOT_OBJECT_0_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[COOT_CONCAT(name,_ptr_offset) + row + col * COOT_CONCAT(name,_n_rows)]\"");
  REQUIRE( m1 == m1_ref );

  REQUIRE( macro_elem_access< Col<double>, 1, CL_BACKEND >::len() == 104 );

  const std::string m2(macro_elem_access< Col<double>, 1, CL_BACKEND >::str().data);
  const std::string m2_ref("-D \"COOT_OBJECT_1_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[COOT_CONCAT(name,_ptr_offset) + row]\"");
  REQUIRE( m2 == m2_ref );

  REQUIRE( macro_elem_access< subview_elem1<float, Col<u64>>, 2, CL_BACKEND >::len() == 172 );

  const std::string m3(macro_elem_access< subview_elem1<float, Col<u64>>, 2, CL_BACKEND >::str().data);
  const std::string m3_ref("-D \"COOT_OBJECT_2_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[COOT_CONCAT(name,_ptr_offset) + COOT_CONCAT(name,_index_ptr)[COOT_CONCAT(name,_index_ptr_offset) + row]]\"");

  REQUIRE( macro_elem_access< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CL_BACKEND >::len() == 296 );

  const std::string m4(macro_elem_access< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CL_BACKEND >::str().data);
  const std::string m4_ref("-D \"COOT_OBJECT_0_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[COOT_CONCAT(name,_ptr_offset) + COOT_CONCAT(name,_row_index_ptr)[COOT_CONCAT(name,_row_index_ptr_offset) + row] + (COOT_CONCAT(name,_col_index_ptr)[COOT_CONCAT(name,_col_index_ptr_offset) + col] * COOT_CONCAT(name,_src_n_rows))]\"");
  REQUIRE( m4 == m4_ref );

  // check that ProxyColCast turns row into row/col correctly
  REQUIRE( macro_elem_access< ProxyColCast<Mat<double>>, 0, CL_BACKEND >::len() == 218 );

  const std::string m5(macro_elem_access< ProxyColCast<Mat<double>>, 0, CL_BACKEND >::str().data);
  const std::string m5_ref("-D \"COOT_OBJECT_0_AT(name, row, col, slice)=COOT_CONCAT(name,_arg_ptr)[COOT_CONCAT(name,_arg_ptr_offset) + (row) % COOT_CONCAT(name,_arg_n_rows) + (row) / COOT_CONCAT(name,_arg_n_rows) * COOT_CONCAT(name,_arg_n_rows)]\"");
  REQUIRE( m5 == m5_ref );
  }



TEST_CASE("test_macro_bounds_check_opencl", "[kernel_utils]")
  {
  REQUIRE( macro_bounds_check< Mat<double>, 0, CL_BACKEND >::len() == 125 );

  const std::string m1(macro_bounds_check< Mat<double>, 0, CL_BACKEND >::str().data);
  const std::string m1_ref("-D \"COOT_OBJECT_0_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_n_rows)) && (col < COOT_CONCAT(name,_n_cols))\"");
  REQUIRE( m1 == m1_ref );

  REQUIRE( macro_bounds_check< Col<float>, 1, CL_BACKEND >::len() == 88 );

  const std::string m2(macro_bounds_check< Col<float>, 1, CL_BACKEND >::str().data);
  const std::string m2_ref("-D \"COOT_OBJECT_1_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_n_elem))\"");
  REQUIRE( m2 == m2_ref );

  REQUIRE( macro_bounds_check< subview_elem1<float, Col<u32>>, 2, CL_BACKEND >::len() == 94 );

  const std::string m3(macro_bounds_check< subview_elem1<float, Col<u32>>, 2, CL_BACKEND >::str().data);
  const std::string m3_ref("-D \"COOT_OBJECT_2_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_index_n_elem))\"");
  REQUIRE( m3 == m3_ref );

  REQUIRE( macro_bounds_check< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CL_BACKEND >::len() == 145 );

  const std::string m4(macro_bounds_check< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CL_BACKEND >::str().data);
  const std::string m4_ref("-D \"COOT_OBJECT_0_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_row_index_n_elem)) && (col < COOT_CONCAT(name,_col_index_n_elem))\"");
  REQUIRE( m4 == m4_ref );

  // check that ProxyColCast successfully maps a 1D bounds check to 2D
  REQUIRE( macro_bounds_check< ProxyColCast<Mat<double>>, 0, CL_BACKEND >::len() == 88 );

  const std::string m5(macro_bounds_check< ProxyColCast<Mat<double>>, 0, CL_BACKEND >::str().data);
  const std::string m5_ref("-D \"COOT_OBJECT_0_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_n_elem))\"");
  REQUIRE( m5 == m5_ref );
  }



TEST_CASE("test_macro_conv_elem_type_opencl", "[kernel_utils]")
  {
  static_assert( macro_conv_elem_type< double, 0, float, 1, CL_BACKEND >::len() == 46 );
  REQUIRE( macro_conv_elem_type< double, 0, float, 1, CL_BACKEND >::len() == 46 );

  static_assert( macro_conv_elem_type< double, 0, float, 1, CL_BACKEND >::str()[0] == '-' );
  static_assert( macro_conv_elem_type< double, 0, float, 1, CL_BACKEND >::str()[45] != '\0' );
  static_assert( macro_conv_elem_type< double, 0, float, 1, CL_BACKEND >::str()[46] == '\0' );

  const std::string m1(macro_conv_elem_type< double, 0, float, 1, CL_BACKEND >::str().data);
  const std::string m1_ref("-D \"COOT_TO_ET0_FROM_ET1=coot_to_double_float\"");
  REQUIRE( m1 == m1_ref );
  }



TEST_CASE("test_kernel_compilation_opencl", "[kernel_utils]")
  {
  if (get_rt().backend != CL_BACKEND)
    {
    return;
    }

  const std::tuple<std::string, std::string> kernel_sources = get_rt().cl_rt.generate_kernel< kernel_id::fill, Proxy<fmat> >();
  REQUIRE( std::get<0>(kernel_sources).size() > 0 );
  REQUIRE( std::get<1>(kernel_sources).size() > 0 );

  cl_kernel k = get_rt().cl_rt.get_kernel< kernel_id::fill, Proxy<fmat> >();
  REQUIRE( k != 0 );
  }



TEST_CASE("test_arg_types_opencl", "[kernel_utils]")
  {
  static_assert( is_same_type< opencl::cl_args<dev_mem_t<double>>::result, std::tuple<cl_mem, opencl::runtime_t::adapt_uword> >::value );
  REQUIRE( is_same_type< opencl::cl_args<dev_mem_t<double>>::result, std::tuple<cl_mem, opencl::runtime_t::adapt_uword> >::value );

  static_assert( is_same_type< opencl::cl_args<Proxy<mat>>::result, std::tuple<cl_mem, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword> >::value );
  REQUIRE( is_same_type< opencl::cl_args<Proxy<mat>>::result, std::tuple<cl_mem, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword> >::value );

  static_assert( is_same_type< opencl::cl_args<double>::result, std::tuple<double> >::value );
  REQUIRE( is_same_type< opencl::cl_args<double>::result, std::tuple<double> >::value );

  static_assert( is_same_type< opencl::cl_args<Proxy<mat>, double>::result, std::tuple<cl_mem, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword, double> >::value );
  REQUIRE( is_same_type< opencl::cl_args<Proxy<mat>, double>::result, std::tuple<cl_mem, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword, opencl::runtime_t::adapt_uword, double> >::value );
  }


#endif



//
// CUDA-specific tests
//

#if defined(COOT_USE_CUDA)


TEST_CASE("test_read_kernel_cuda", "[kernel_utils]")
  {
  // Just make sure we read anything at all.
  static_assert( kernel_src<kernel_id::fill, CUDA_BACKEND>::len() > 0 );
  REQUIRE( kernel_src<kernel_id::fill, CUDA_BACKEND>::len() > 0 );

  static_assert( kernel_src<kernel_id::fill, CUDA_BACKEND>::str()[0] != '\0' );
  REQUIRE( kernel_src<kernel_id::fill, CUDA_BACKEND>::str()[0] != '\0' );

  static_assert( preamble<CUDA_BACKEND>::len() > 0 );
  REQUIRE( preamble<CUDA_BACKEND>::len() > 0 );

  static_assert( preamble<CUDA_BACKEND>::str()[0] != '\0' );
  REQUIRE( preamble<CUDA_BACKEND>::str()[0] != '\0' );
  }



TEST_CASE("test_kernel_gen_cuda", "[kernel_utils]")
  {
  std::string kernel_src_str = generator<CUDA_BACKEND, kernel_id::fill, mat>::kernel_source();
  REQUIRE( kernel_src_str.size() > 0 );

  // technically an invalid type, but the only type held inside is double so we should get the same result
  std::string kernel_src_str2 = generator<CUDA_BACKEND, kernel_id::fill, subview_elem1<double, Mat<double>> >::kernel_source();

  REQUIRE( kernel_src_str2.size() > 0 );
  REQUIRE( kernel_src_str2.size() == kernel_src_str.size() );
  REQUIRE( kernel_src_str == kernel_src_str2 );

  std::string kernel_src_str3 = generator<CUDA_BACKEND, kernel_id::fill, subview_elem1<double, Col<u32>> >::kernel_source();

  REQUIRE( kernel_src_str3.size() > 0 );
  REQUIRE( kernel_src_str.size() < kernel_src_str3.size() ); // since we will have two type defs included
  REQUIRE( kernel_src_str != kernel_src_str3 );
  }



TEST_CASE("test_macro_kernel_params_cuda", "[kernel_utils]")
  {
  REQUIRE( macro_kernel_params< Mat<double>, 0, CUDA_BACKEND >::len() == 119 );

  const std::string m1(macro_kernel_params< Mat<double>, 0, CUDA_BACKEND >::str().data);
  const std::string m1_ref("-D COOT_OBJECT_0(name)=double* COOT_CONCAT(name,_ptr), "
                                                  "UWORD COOT_CONCAT(name,_n_rows), "
                                                  "UWORD COOT_CONCAT(name,_n_cols)");
  REQUIRE( m1 == m1_ref );

  REQUIRE( macro_kernel_params< subview<float>, 1, CUDA_BACKEND >::len() == 153 );

  const std::string m2(macro_kernel_params< subview<float>, 1, CUDA_BACKEND >::str().data);
  const std::string m2_ref("-D COOT_OBJECT_1(name)=float* COOT_CONCAT(name,_ptr), "
                                                  "UWORD COOT_CONCAT(name,_n_rows), "
                                                  "UWORD COOT_CONCAT(name,_n_cols), "
                                                  "UWORD COOT_CONCAT(name,_M_n_rows)");
  REQUIRE( m2 == m2_ref );

  REQUIRE( macro_kernel_params< Col<u32>, 2, CUDA_BACKEND >::len() == 84 );

  const std::string m3(macro_kernel_params< Col<u32>, 2, CUDA_BACKEND >::str().data);
  const std::string m3_ref("-D COOT_OBJECT_2(name)=uint* COOT_CONCAT(name,_ptr), "
                                                  "UWORD COOT_CONCAT(name,_n_elem)");
  REQUIRE( m3 == m3_ref );

  REQUIRE( macro_kernel_params< subview_elem1<float, Col<u32>>, 2, CUDA_BACKEND >::len() == 127 );

  const std::string m4(macro_kernel_params< subview_elem1<float, Col<u32>>, 2, CUDA_BACKEND >::str().data);
  const std::string m4_ref("-D COOT_OBJECT_2(name)=float* COOT_CONCAT(name,_ptr), "
                                                  "uint* COOT_CONCAT(name,_index_ptr), "
                                                  "UWORD COOT_CONCAT(name,_index_n_elem)");
  REQUIRE( m4 == m4_ref );

  REQUIRE( macro_kernel_params< subview_elem2<float, subview_elem2_both<float, Col<u32>, Col<u32>>>, 0, CUDA_BACKEND >::len() == 255 );

  const std::string m5(macro_kernel_params< subview_elem2<float, subview_elem2_both<float, Col<u32>, Col<u32>>>, 0, CUDA_BACKEND >::str().data);
  const std::string m5_ref("-D COOT_OBJECT_0(name)=float* COOT_CONCAT(name,_ptr), "
                                                  "UWORD COOT_CONCAT(name,_src_n_rows), "
                                                  "uint* COOT_CONCAT(name,_row_index_ptr), "
                                                  "UWORD COOT_CONCAT(name,_row_index_n_elem), "
                                                  "uint* COOT_CONCAT(name,_col_index_ptr), "
                                                  "UWORD COOT_CONCAT(name,_col_index_n_elem)");
  REQUIRE( m5 == m5_ref );

  REQUIRE( macro_kernel_params< ProxyColCast<Mat<double>>, 0, CUDA_BACKEND >::len() == 164 );

  const std::string m6(macro_kernel_params< ProxyColCast<Mat<double>>, 0, CUDA_BACKEND >::str().data);
  const std::string m6_ref("-D COOT_OBJECT_0(name)=double* COOT_CONCAT(name,_arg_ptr), "
                                                  "UWORD COOT_CONCAT(name,_arg_n_rows), "
                                                  "UWORD COOT_CONCAT(name,_arg_n_cols), "
                                                  "UWORD COOT_CONCAT(name,_n_elem)");
  REQUIRE( m6 == m6_ref );
  }



TEST_CASE("test_macro_elem_access_cuda", "[kernel_utils]")
  {
  REQUIRE( macro_elem_access< Mat<double>, 0, CUDA_BACKEND >::len() == 104 );

  const std::string m1(macro_elem_access< Mat<double>, 0, CUDA_BACKEND >::str().data);
  const std::string m1_ref("-D COOT_OBJECT_0_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[row + col * COOT_CONCAT(name,_n_rows)]");
  REQUIRE( m1 == m1_ref );

  REQUIRE( macro_elem_access< Col<double>, 1, CUDA_BACKEND >::len() == 70 );

  const std::string m2(macro_elem_access< Col<double>, 1, CUDA_BACKEND >::str().data);
  const std::string m2_ref("-D COOT_OBJECT_1_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[row]");
  REQUIRE( m2 == m2_ref );

  REQUIRE( macro_elem_access< subview_elem1<float, Col<u64>>, 2, CUDA_BACKEND >::len() == 100 );

  const std::string m3(macro_elem_access< subview_elem1<float, Col<u64>>, 2, CUDA_BACKEND >::str().data);
  const std::string m3_ref("-D COOT_OBJECT_2_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[COOT_CONCAT(name,_index_ptr)[row]]");
  REQUIRE( m3 == m3_ref );

  REQUIRE( macro_elem_access< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CUDA_BACKEND >::len() == 178 );

  const std::string m4(macro_elem_access< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CUDA_BACKEND >::str().data);
  const std::string m4_ref("-D COOT_OBJECT_0_AT(name, row, col, slice)=COOT_CONCAT(name,_ptr)[COOT_CONCAT(name,_row_index_ptr)[row] + (COOT_CONCAT(name,_col_index_ptr)[col] * COOT_CONCAT(name,_src_n_rows))]");
  REQUIRE( m4 == m4_ref );

  // check that ProxyColCast successfully maps a 1D access to 2D
  REQUIRE( macro_elem_access< ProxyColCast<Mat<double>>, 0, CUDA_BACKEND >::len() == 180 );

  const std::string m5(macro_elem_access< ProxyColCast<Mat<double>>, 0, CUDA_BACKEND >::str().data);
  const std::string m5_ref("-D COOT_OBJECT_0_AT(name, row, col, slice)=COOT_CONCAT(name,_arg_ptr)[(row) % COOT_CONCAT(name,_arg_n_rows) + (row) / COOT_CONCAT(name,_arg_n_rows) * COOT_CONCAT(name,_arg_n_rows)]");
  REQUIRE( m5 == m5_ref );
  }



TEST_CASE("test_macro_bounds_check_cuda", "[kernel_utils]")
  {
  REQUIRE( macro_bounds_check< Mat<double>, 0, CUDA_BACKEND >::len() == 123 );

  const std::string m1(macro_bounds_check< Mat<double>, 0, CUDA_BACKEND >::str().data);
  const std::string m1_ref("-D COOT_OBJECT_0_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_n_rows)) && (col < COOT_CONCAT(name,_n_cols))");
  REQUIRE( m1 == m1_ref );

  REQUIRE( macro_bounds_check< Col<float>, 1, CUDA_BACKEND >::len() == 86 );

  const std::string m2(macro_bounds_check< Col<float>, 1, CUDA_BACKEND >::str().data);
  const std::string m2_ref("-D COOT_OBJECT_1_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_n_elem))");
  REQUIRE( m2 == m2_ref );

  REQUIRE( macro_bounds_check< subview_elem1<float, Col<u32>>, 2, CUDA_BACKEND >::len() == 92 );

  const std::string m3(macro_bounds_check< subview_elem1<float, Col<u32>>, 2, CUDA_BACKEND >::str().data);
  const std::string m3_ref("-D COOT_OBJECT_2_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_index_n_elem))");
  REQUIRE( m3 == m3_ref );

  REQUIRE( macro_bounds_check< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CUDA_BACKEND >::len() == 143 );

  const std::string m4(macro_bounds_check< subview_elem2<float, subview_elem2_both<float, Col<u64>, Col<u32>>>, 0, CUDA_BACKEND >::str().data);
  const std::string m4_ref("-D COOT_OBJECT_0_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_row_index_n_elem)) && (col < COOT_CONCAT(name,_col_index_n_elem))");
  REQUIRE( m4 == m4_ref );

  // check that ProxyColCast successfully maps a 1D bounds check to 2D
  REQUIRE( macro_bounds_check< ProxyColCast<Mat<double>>, 0, CUDA_BACKEND >::len() == 86 );

  const std::string m5(macro_bounds_check< ProxyColCast<Mat<double>>, 0, CUDA_BACKEND >::str().data);
  const std::string m5_ref("-D COOT_OBJECT_0_BOUNDS_CHECK(name, row, col, slice)=(row < COOT_CONCAT(name,_n_elem))");
  REQUIRE( m5 == m5_ref );
  }



TEST_CASE("test_macro_conv_elem_type_cuda", "[kernel_utils]")
  {
  static_assert( macro_conv_elem_type< double, 0, float, 1, CUDA_BACKEND >::len() == 38 );
  REQUIRE( macro_conv_elem_type< double, 0, float, 1, CUDA_BACKEND >::len() == 38 );

  static_assert( macro_conv_elem_type< double, 0, float, 1, CUDA_BACKEND >::str()[0] == '-' );
  static_assert( macro_conv_elem_type< double, 0, float, 1, CUDA_BACKEND >::str()[37] != '\0' );
  static_assert( macro_conv_elem_type< double, 0, float, 1, CUDA_BACKEND >::str()[38] == '\0' );

  const std::string m1(macro_conv_elem_type< double, 0, float, 1, CUDA_BACKEND >::str().data);
  const std::string m1_ref("-D COOT_TO_ET0_FROM_ET1=coot_to_double");
  REQUIRE( m1 == m1_ref );
  }



TEST_CASE("test_kernel_compilation_cuda", "[kernel_utils]")
  {
  if (get_rt().backend != CUDA_BACKEND)
    {
    return;
    }

  const std::tuple<std::vector<std::string>, std::string> kernel_sources = get_rt().cuda_rt.generate_kernel< kernel_id::fill, Proxy<fmat> >();
  REQUIRE( std::get<1>(kernel_sources).size() > 0 );

  CUfunction f = get_rt().cuda_rt.get_kernel< kernel_id::fill, Proxy<fmat> >();
  REQUIRE( f != 0 );
  }


#endif



//
// Test actually running the generated fill kernel for different object types.
//



TEST_CASE("test_kernel_run", "[kernel_utils]")
  {
  fmat test(20, 20, fill::randu);
  Proxy<fmat> pt(test);

  coot_rt_t::fill(pt, 3.0);

  REQUIRE( all( all( test == 3.0f ) ) );
  }



TEST_CASE("test_kernel_subview_run", "[kernel_utils]")
  {
  fmat test(20, 20, fill::randu);
  subview<float> s = test.submat(1, 1, 18, 18);
  Proxy<subview<float>> p(s);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( all( test.submat(1, 1, 18, 18) == 3.0f ) ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_row_run", "[kernel_utils]")
  {
  frowvec test(300, fill::randu);
  Proxy<frowvec> pt(test);

  coot_rt_t::fill(pt, 3.0);

  REQUIRE( all( test == 3.0f ) );
  }



TEST_CASE("test_kernel_col_run", "[kernel_utils]")
  {
  fvec test(300, fill::randu);
  Proxy<fvec> pt(test);

  coot_rt_t::fill(pt, 3.0);

  REQUIRE( all( test == 3.0f ) );
  }



TEST_CASE("test_kernel_row_subvec_run", "[kernel_utils]")
  {
  frowvec test(300, fill::randu);
  subview_row<float> sr = test.subvec(5, 100);
  Proxy<subview_row<float>> p(sr);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( test.subvec(5, 100) == 3.0f ) );
  REQUIRE( !all( test == 3.0f ) );
  }



TEST_CASE("test_kernel_row_subvec_run_2", "[kernel_utils]")
  {
  fmat test(40, 40, fill::randu);
  subview_row<float> sr = test.row(5);
  Proxy<subview_row<float>> p(sr);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( test.row(5) == 3.0f ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_col_subvec_run", "[kernel_utils]")
  {
  fvec test(300, fill::randu);
  subview_col<float> sr = test.subvec(5, 100);
  Proxy<subview_col<float>> p(sr);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( test.subvec(5, 100) == 3.0f ) );
  REQUIRE( !all( test == 3.0f ) );
  }



TEST_CASE("test_kernel_diagview_run", "[kernel_utils]")
  {
  fmat test(20, 20, fill::randu);
  diagview<float> d = test.diag();

  Proxy<diagview<float>> p(d);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( test.diag() == 3.0f ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_diagview_run_2", "[kernel_utils]")
  {
  fmat test(20, 20, fill::randu);
  diagview<float> d = test.diag(2);

  Proxy<diagview<float>> p(d);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( test.diag(2) == 3.0f ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_cube_run", "[kernel_utils]")
  {
  fcube test(5, 5, 5, fill::randu);

  Proxy<fcube> p(test);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_subcube_run", "[kernel_utils]")
  {
  fcube test(5, 5, 5, fill::randu);
  subview_cube<float> s = test.subcube(1, 1, 1, 3, 3, 3);

  Proxy<subview_cube<float>> p(s);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( vectorise(test.subcube(1, 1, 1, 3, 3, 3)) == 3.0f ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_subview_elem1_run", "[kernel_utils]")
  {
  fmat test(20, 20, fill::randu);
  Col<uword> indices = shuffle(linspace<Col<uword>>(0, 399, 400));
  indices = indices.subvec(0, 39);

  subview_elem1<float, Mat<uword>> s = test.elem(indices);

  Proxy<subview_elem1<float, Mat<uword>>> p(s);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( test.elem(indices) == 3.0f ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_subview_elem1_nested_run", "[kernel_utils]")
  {
  fmat test(20, 20, fill::randu);
  Col<uword> indices1 = shuffle(linspace<Col<uword>>(0, 399, 400));
  Col<uword> indices2 = shuffle(linspace<Col<uword>>(0, 399, 400));
  indices2 = indices2.subvec(0, 39);

  // Create the inner subview_elem1 to avoid passing a temporary reference
  // to s (which we use later in the Proxy).
  subview_elem1<uword, Mat<uword>> s_inner = indices1.elem(indices2);
  subview_elem1<float, subview_elem1<uword, Mat<uword>>> s = test.elem(s_inner);

  Proxy<subview_elem1<float, subview_elem1<uword, Mat<uword>>>> p(s);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( test.elem(indices1.elem(indices2)) == 3.0f ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_subview_elem2_run", "[kernel_utils]")
  {
  fmat test(100, 100, fill::randu);
  Col<uword> row_indices = shuffle(linspace<Col<uword>>(0, 99, 100));
  Col<uword> col_indices = shuffle(linspace<Col<uword>>(0, 99, 100));

  row_indices = row_indices.subvec(0, 19);
  col_indices = col_indices.subvec(0, 39);

  subview_elem2<float, subview_elem2_both<float, Mat<uword>, Mat<uword>>> s = test.elem(row_indices, col_indices);

  Proxy<subview_elem2<float, subview_elem2_both<float, Mat<uword>, Mat<uword>>>> p(s);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( all( test.elem(row_indices, col_indices) == 3.0f ) ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



TEST_CASE("test_kernel_subview_elem2_nested_run", "[kernel_utils]")
  {
  fmat test(100, 100, fill::randu);
  Col<uword> row_indices = shuffle(linspace<Col<uword>>(0, 99, 100));
  Col<uword> row_indices2 = shuffle(linspace<Col<uword>>(0, 99, 100));
  Col<uword> col_indices = shuffle(linspace<Col<uword>>(0, 99, 100));
  Col<uword> col_indices2 = shuffle(linspace<Col<uword>>(0, 99, 100));

  row_indices2 = row_indices2.subvec(0, 19);
  col_indices2 = col_indices2.subvec(0, 39);

  // Manually create the subview_elem1 objects so that we are not passing temporary
  // references to test.elem().
  subview_elem1<uword, Mat<uword>> s1 = row_indices.elem(row_indices2);
  subview_elem1<uword, Mat<uword>> s2 = col_indices.elem(col_indices2);

  subview_elem2<float, subview_elem2_both<float, subview_elem1<uword, Mat<uword>>, subview_elem1<uword, Mat<uword>>>> s = test.elem(s1, s2);

  Proxy<subview_elem2<float, subview_elem2_both<float, subview_elem1<uword, Mat<uword>>, subview_elem1<uword, Mat<uword>>>>> p(s);

  coot_rt_t::fill(p, 3.0);

  REQUIRE( all( all( test.elem(row_indices.elem(row_indices2), col_indices.elem(col_indices2)) == 3.0f ) ) );
  REQUIRE( !all( vectorise(test) == 3.0f ) );
  }



//
// Ensure that using proxies to cast the dimensions of an object works successfully.
//



TEST_CASE("test_kernel_colcast_run", "[kernel_utils]")
  {
  fmat test(10, 10, fill::randu);
  Proxy<ProxyColCast<fmat>> p1(test);
  coot_rt_t::fill(p1, 3.0);

  REQUIRE( all( all( test == 3.0f ) ) );

  fcube test2(3, 3, 3, fill::randu);
  Proxy<ProxyColCast<fcube>> p2(test2);
  coot_rt_t::fill(p2, 3.0);

  REQUIRE( all( vectorise( test2 ) == 3.0f ) );
  }



TEST_CASE("test_kernel_matcast_run", "[kernel_utils]")
  {
  fvec test(100, fill::randu);
  Proxy<ProxyMatCast<fvec>> p1(test, 20, 5);
  coot_rt_t::fill(p1, 3.0);

  REQUIRE( all( test == 3.0f ) );

  fcube test2(5, 10, 2, fill::randu);
  Proxy<ProxyMatCast<fcube>> p2(test2, 10, 10);
  coot_rt_t::fill(p2, 3.0);

  REQUIRE( all( vectorise( test2 ) == 3.0f ) );
  }



TEST_CASE("test_kernel_cubecast_run", "[kernel_utils]")
  {
  fvec test(100, fill::randu);
  Proxy<ProxyCubeCast<fvec>> p1(test, 10, 5, 2);
  coot_rt_t::fill(p1, 3.0);

  REQUIRE( all( test == 3.0f ) );

  fmat test2(10, 10, fill::randu);
  Proxy<ProxyCubeCast<fmat>> p2(test2, 5, 10, 2);
  coot_rt_t::fill(p2, 3.0);

  REQUIRE( all( all( test2 == 3.0f ) ) );
  }
