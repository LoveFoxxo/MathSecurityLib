// Copyright 2023 Ryan Curtin (http://www.ratml.org)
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

// Simple hardcoded test
TEMPLATE_TEST_CASE("simple_hardcoded_join_rows", "[join_rows]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(2, 2); // [[1, 2; 3 4]]
  x(0, 0) = eT(1);
  x(1, 0) = eT(2);
  x(0, 1) = eT(3);
  x(1, 1) = eT(4);
  Mat<eT> y(2, 2); // [[5, 6; 7, 8]]
  y(0, 0) = eT(5);
  y(1, 0) = eT(6);
  y(0, 1) = eT(7);
  y(1, 1) = eT(8);

  Mat<eT> z1 = join_rows(x, y);
  Mat<eT> z2 = join_horiz(x, y);

  REQUIRE( z1.n_rows == 2 );
  REQUIRE( z1.n_cols == 4 );
  REQUIRE( z2.n_rows == 2 );
  REQUIRE( z2.n_cols == 4 );

  REQUIRE( eT(z1(0, 0)) == Approx(eT(1)).margin(1e-5) );
  REQUIRE( eT(z1(1, 0)) == Approx(eT(2)).margin(1e-5) );
  REQUIRE( eT(z1(0, 1)) == Approx(eT(3)).margin(1e-5) );
  REQUIRE( eT(z1(1, 1)) == Approx(eT(4)).margin(1e-5) );
  REQUIRE( eT(z1(0, 2)) == Approx(eT(5)).margin(1e-5) );
  REQUIRE( eT(z1(1, 2)) == Approx(eT(6)).margin(1e-5) );
  REQUIRE( eT(z1(0, 3)) == Approx(eT(7)).margin(1e-5) );
  REQUIRE( eT(z1(1, 3)) == Approx(eT(8)).margin(1e-5) );

  REQUIRE( eT(z2(0, 0)) == Approx(eT(1)).margin(1e-5) );
  REQUIRE( eT(z2(1, 0)) == Approx(eT(2)).margin(1e-5) );
  REQUIRE( eT(z2(0, 1)) == Approx(eT(3)).margin(1e-5) );
  REQUIRE( eT(z2(1, 1)) == Approx(eT(4)).margin(1e-5) );
  REQUIRE( eT(z2(0, 2)) == Approx(eT(5)).margin(1e-5) );
  REQUIRE( eT(z2(1, 2)) == Approx(eT(6)).margin(1e-5) );
  REQUIRE( eT(z2(0, 3)) == Approx(eT(7)).margin(1e-5) );
  REQUIRE( eT(z2(1, 3)) == Approx(eT(8)).margin(1e-5) );
  }



TEMPLATE_TEST_CASE("simple_hardcoded_three_join_rows", "[join_rows]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(2, 2); // [[1, 2; 3 4]]
  x(0, 0) = eT(1);
  x(1, 0) = eT(2);
  x(0, 1) = eT(3);
  x(1, 1) = eT(4);
  Mat<eT> y(2, 2); // [[5, 6; 7, 8]]
  y(0, 0) = eT(5);
  y(1, 0) = eT(6);
  y(0, 1) = eT(7);
  y(1, 1) = eT(8);
  Mat<eT> z(2, 2); // [[9, 10; 11, 12]]
  z(0, 0) = eT(9);
  z(1, 0) = eT(10);
  z(0, 1) = eT(11);
  z(1, 1) = eT(12);

  Mat<eT> z1 = join_rows(x, y, z);
  Mat<eT> z2 = join_horiz(x, y, z);

  REQUIRE( z1.n_rows == 2 );
  REQUIRE( z1.n_cols == 6 );
  REQUIRE( z2.n_rows == 2 );
  REQUIRE( z2.n_cols == 6 );

  REQUIRE( eT(z1(0, 0)) == Approx(eT(1)).margin(1e-5) );
  REQUIRE( eT(z1(1, 0)) == Approx(eT(2)).margin(1e-5) );
  REQUIRE( eT(z1(0, 1)) == Approx(eT(3)).margin(1e-5) );
  REQUIRE( eT(z1(1, 1)) == Approx(eT(4)).margin(1e-5) );
  REQUIRE( eT(z1(0, 2)) == Approx(eT(5)).margin(1e-5) );
  REQUIRE( eT(z1(1, 2)) == Approx(eT(6)).margin(1e-5) );
  REQUIRE( eT(z1(0, 3)) == Approx(eT(7)).margin(1e-5) );
  REQUIRE( eT(z1(1, 3)) == Approx(eT(8)).margin(1e-5) );
  REQUIRE( eT(z1(0, 4)) == Approx(eT(9)).margin(1e-5) );
  REQUIRE( eT(z1(1, 4)) == Approx(eT(10)).margin(1e-5) );
  REQUIRE( eT(z1(0, 5)) == Approx(eT(11)).margin(1e-5) );
  REQUIRE( eT(z1(1, 5)) == Approx(eT(12)).margin(1e-5) );

  REQUIRE( eT(z2(0, 0)) == Approx(eT(1)).margin(1e-5) );
  REQUIRE( eT(z2(1, 0)) == Approx(eT(2)).margin(1e-5) );
  REQUIRE( eT(z2(0, 1)) == Approx(eT(3)).margin(1e-5) );
  REQUIRE( eT(z2(1, 1)) == Approx(eT(4)).margin(1e-5) );
  REQUIRE( eT(z2(0, 2)) == Approx(eT(5)).margin(1e-5) );
  REQUIRE( eT(z2(1, 2)) == Approx(eT(6)).margin(1e-5) );
  REQUIRE( eT(z2(0, 3)) == Approx(eT(7)).margin(1e-5) );
  REQUIRE( eT(z2(1, 3)) == Approx(eT(8)).margin(1e-5) );
  REQUIRE( eT(z2(0, 4)) == Approx(eT(9)).margin(1e-5) );
  REQUIRE( eT(z2(1, 4)) == Approx(eT(10)).margin(1e-5) );
  REQUIRE( eT(z2(0, 5)) == Approx(eT(11)).margin(1e-5) );
  REQUIRE( eT(z2(1, 5)) == Approx(eT(12)).margin(1e-5) );
  }



TEMPLATE_TEST_CASE("simple_hardcoded_four_join_rows", "[join_rows]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(2, 2); // [[1, 2; 3 4]]
  x(0, 0) = eT(1);
  x(1, 0) = eT(2);
  x(0, 1) = eT(3);
  x(1, 1) = eT(4);
  Mat<eT> y(2, 2); // [[5, 6; 7, 8]]
  y(0, 0) = eT(5);
  y(1, 0) = eT(6);
  y(0, 1) = eT(7);
  y(1, 1) = eT(8);
  Mat<eT> z(2, 2); // [[9, 10; 11, 12]]
  z(0, 0) = eT(9);
  z(1, 0) = eT(10);
  z(0, 1) = eT(11);
  z(1, 1) = eT(12);
  Mat<eT> w(2, 2); // [[13, 14; 15, 16]]
  w(0, 0) = eT(13);
  w(1, 0) = eT(14);
  w(0, 1) = eT(15);
  w(1, 1) = eT(16);

  Mat<eT> z1 = join_rows(x, y, z, w);
  Mat<eT> z2 = join_horiz(x, y, z, w);

  REQUIRE( z1.n_rows == 2 );
  REQUIRE( z1.n_cols == 8 );
  REQUIRE( z2.n_rows == 2 );
  REQUIRE( z2.n_cols == 8 );

  REQUIRE( eT(z1(0, 0)) == Approx(eT(1)).margin(1e-5) );
  REQUIRE( eT(z1(1, 0)) == Approx(eT(2)).margin(1e-5) );
  REQUIRE( eT(z1(0, 1)) == Approx(eT(3)).margin(1e-5) );
  REQUIRE( eT(z1(1, 1)) == Approx(eT(4)).margin(1e-5) );
  REQUIRE( eT(z1(0, 2)) == Approx(eT(5)).margin(1e-5) );
  REQUIRE( eT(z1(1, 2)) == Approx(eT(6)).margin(1e-5) );
  REQUIRE( eT(z1(0, 3)) == Approx(eT(7)).margin(1e-5) );
  REQUIRE( eT(z1(1, 3)) == Approx(eT(8)).margin(1e-5) );
  REQUIRE( eT(z1(0, 4)) == Approx(eT(9)).margin(1e-5) );
  REQUIRE( eT(z1(1, 4)) == Approx(eT(10)).margin(1e-5) );
  REQUIRE( eT(z1(0, 5)) == Approx(eT(11)).margin(1e-5) );
  REQUIRE( eT(z1(1, 5)) == Approx(eT(12)).margin(1e-5) );
  REQUIRE( eT(z1(0, 6)) == Approx(eT(13)).margin(1e-5) );
  REQUIRE( eT(z1(1, 6)) == Approx(eT(14)).margin(1e-5) );
  REQUIRE( eT(z1(0, 7)) == Approx(eT(15)).margin(1e-5) );
  REQUIRE( eT(z1(1, 7)) == Approx(eT(16)).margin(1e-5) );

  REQUIRE( eT(z2(0, 0)) == Approx(eT(1)).margin(1e-5) );
  REQUIRE( eT(z2(1, 0)) == Approx(eT(2)).margin(1e-5) );
  REQUIRE( eT(z2(0, 1)) == Approx(eT(3)).margin(1e-5) );
  REQUIRE( eT(z2(1, 1)) == Approx(eT(4)).margin(1e-5) );
  REQUIRE( eT(z2(0, 2)) == Approx(eT(5)).margin(1e-5) );
  REQUIRE( eT(z2(1, 2)) == Approx(eT(6)).margin(1e-5) );
  REQUIRE( eT(z2(0, 3)) == Approx(eT(7)).margin(1e-5) );
  REQUIRE( eT(z2(1, 3)) == Approx(eT(8)).margin(1e-5) );
  REQUIRE( eT(z2(0, 4)) == Approx(eT(9)).margin(1e-5) );
  REQUIRE( eT(z2(1, 4)) == Approx(eT(10)).margin(1e-5) );
  REQUIRE( eT(z2(0, 5)) == Approx(eT(11)).margin(1e-5) );
  REQUIRE( eT(z2(1, 5)) == Approx(eT(12)).margin(1e-5) );
  REQUIRE( eT(z1(0, 6)) == Approx(eT(13)).margin(1e-5) );
  REQUIRE( eT(z1(1, 6)) == Approx(eT(14)).margin(1e-5) );
  REQUIRE( eT(z1(0, 7)) == Approx(eT(15)).margin(1e-5) );
  REQUIRE( eT(z1(1, 7)) == Approx(eT(16)).margin(1e-5) );
  }



// Large random matrices test
TEMPLATE_TEST_CASE("random_join_rows", "[join_rows]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  for (size_t t = 6; t < 12; ++t)
    {
    const uword n_rows = (uword) std::pow(2.0, (double) t) + 3;
    const uword n_cols_1 = (uword) std::pow(2.0, (double) (t - 1)) - 1;
    const uword n_cols_2 = (uword) std::pow(2.0, (double) (t - 1)) + 2;

    Mat<eT> x = randi<Mat<eT>>(n_rows, n_cols_1, distr_param(0, 100));
    Mat<eT> y = randi<Mat<eT>>(n_rows, n_cols_2, distr_param(100, 200));

    Mat<eT> z11 = join_rows(x, y);
    Mat<eT> z12 = join_horiz(x, y);

    REQUIRE( z11.n_rows == n_rows );
    REQUIRE( z11.n_cols == n_cols_1 + n_cols_2 );
    REQUIRE( z12.n_rows == n_rows );
    REQUIRE( z12.n_cols == n_cols_1 + n_cols_2 );

    Mat<eT> z11_a = z11.cols(0, n_cols_1 - 1);
    Mat<eT> z11_b = z11.cols(n_cols_1, n_cols_1 + n_cols_2 - 1);
    Mat<eT> z12_a = z12.cols(0, n_cols_1 - 1);
    Mat<eT> z12_b = z12.cols(n_cols_1, n_cols_1 + n_cols_2 - 1);

    REQUIRE( approx_equal( z11_a, x, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z11_b, y, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_a, x, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_b, y, "absdiff", eT(1e-5) ) );

    Mat<eT> z21 = join_rows(y, x);
    Mat<eT> z22 = join_horiz(y, x);

    REQUIRE( z21.n_rows == n_rows );
    REQUIRE( z21.n_cols == n_cols_2 + n_cols_1 );
    REQUIRE( z22.n_rows == n_rows );
    REQUIRE( z22.n_cols == n_cols_2 + n_cols_1 );

    Mat<eT> z21_a = z21.cols(0, n_cols_2 - 1);
    Mat<eT> z21_b = z21.cols(n_cols_2, n_cols_2 + n_cols_1 - 1);
    Mat<eT> z22_a = z22.cols(0, n_cols_2 - 1);
    Mat<eT> z22_b = z22.cols(n_cols_2, n_cols_2 + n_cols_1 - 1);

    REQUIRE( approx_equal( z21_a, y, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z21_b, x, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z22_a, y, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z22_b, x, "absdiff", eT(1e-5) ) );
    }
  }



TEMPLATE_TEST_CASE("random_three_join_rows", "[join_rows]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  for (size_t t = 6; t < 12; ++t)
    {
    const uword n_rows = (uword) std::pow(2.0, (double) t) + 3;
    const uword n_cols_1 = (uword) std::pow(2.0, (double) (t - 1)) - 1;
    const uword n_cols_2 = (uword) std::pow(2.0, (double) (t - 1)) + 2;
    const uword n_cols_3 = (uword) std::pow(2.0, (double) (t - 1)) - 2;

    Mat<eT> x = randi<Mat<eT>>(n_rows, n_cols_1, distr_param(0, 100));
    Mat<eT> y = randi<Mat<eT>>(n_rows, n_cols_2, distr_param(100, 200));
    Mat<eT> z = randi<Mat<eT>>(n_rows, n_cols_3, distr_param(200, 300));

    Mat<eT> z11 = join_rows(x, y, z);
    Mat<eT> z12 = join_horiz(x, y, z);

    REQUIRE( z11.n_rows == n_rows );
    REQUIRE( z11.n_cols == n_cols_1 + n_cols_2 + n_cols_3 );
    REQUIRE( z12.n_rows == n_rows );
    REQUIRE( z12.n_cols == n_cols_1 + n_cols_2 + n_cols_3 );

    Mat<eT> z11_a = z11.cols(0, n_cols_1 - 1);
    Mat<eT> z11_b = z11.cols(n_cols_1, n_cols_1 + n_cols_2 - 1);
    Mat<eT> z11_c = z11.cols(n_cols_1 + n_cols_2, n_cols_1 + n_cols_2 + n_cols_3 - 1);
    Mat<eT> z12_a = z12.cols(0, n_cols_1 - 1);
    Mat<eT> z12_b = z12.cols(n_cols_1, n_cols_1 + n_cols_2 - 1);
    Mat<eT> z12_c = z12.cols(n_cols_1 + n_cols_2, n_cols_1 + n_cols_2 + n_cols_3 - 1);

    REQUIRE( approx_equal( z11_a, x, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z11_b, y, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z11_c, z, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_a, x, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_b, y, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_c, z, "absdiff", eT(1e-5) ) );
    }
  }



TEMPLATE_TEST_CASE("random_four_join_rows", "[join_rows]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  for (size_t t = 6; t < 10; ++t)
    {
    const uword n_rows = (uword) std::pow(2.0, (double) t) + 3;
    const uword n_cols_1 = (uword) std::pow(2.0, (double) (t - 1)) - 1;
    const uword n_cols_2 = (uword) std::pow(2.0, (double) (t - 1)) + 2;
    const uword n_cols_3 = (uword) std::pow(2.0, (double) (t - 1)) - 2;
    const uword n_cols_4 = (uword) std::pow(2.0, (double) (t - 1)) + 3;

    Mat<eT> x = randi<Mat<eT>>(n_rows, n_cols_1, distr_param(0, 100));
    Mat<eT> y = randi<Mat<eT>>(n_rows, n_cols_2, distr_param(100, 200));
    Mat<eT> z = randi<Mat<eT>>(n_rows, n_cols_3, distr_param(200, 300));
    Mat<eT> w = randi<Mat<eT>>(n_rows, n_cols_4, distr_param(300, 400));

    Mat<eT> z11 = join_rows(x, y, z, w);
    Mat<eT> z12 = join_horiz(x, y, z, w);

    REQUIRE( z11.n_rows == n_rows );
    REQUIRE( z11.n_cols == n_cols_1 + n_cols_2 + n_cols_3 + n_cols_4 );
    REQUIRE( z12.n_rows == n_rows );
    REQUIRE( z12.n_cols == n_cols_1 + n_cols_2 + n_cols_3 + n_cols_4 );

    Mat<eT> z11_a = z11.cols(0, n_cols_1 - 1);
    Mat<eT> z11_b = z11.cols(n_cols_1, n_cols_1 + n_cols_2 - 1);
    Mat<eT> z11_c = z11.cols(n_cols_1 + n_cols_2, n_cols_1 + n_cols_2 + n_cols_3 - 1);
    Mat<eT> z11_d = z11.cols(n_cols_1 + n_cols_2 + n_cols_3, n_cols_1 + n_cols_2 + n_cols_3 + n_cols_4 - 1);
    Mat<eT> z12_a = z12.cols(0, n_cols_1 - 1);
    Mat<eT> z12_b = z12.cols(n_cols_1, n_cols_1 + n_cols_2 - 1);
    Mat<eT> z12_c = z12.cols(n_cols_1 + n_cols_2, n_cols_1 + n_cols_2 + n_cols_3 - 1);
    Mat<eT> z12_d = z12.cols(n_cols_1 + n_cols_2 + n_cols_3, n_cols_1 + n_cols_2 + n_cols_3 + n_cols_4 - 1);

    REQUIRE( approx_equal( z11_a, x, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z11_b, y, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z11_c, z, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z11_d, w, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_a, x, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_b, y, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_c, z, "absdiff", eT(1e-5) ) );
    REQUIRE( approx_equal( z12_d, w, "absdiff", eT(1e-5) ) );
    }
  }



// One matrix is empty test
TEST_CASE("one_empty_matrix_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(5, 2);
  fmat y(5, 0);

  fmat z1 = join_rows(x, y);
  fmat z2 = join_rows(y, x);
  fmat z3 = join_horiz(x, y);
  fmat z4 = join_horiz(y, x);

  REQUIRE( z1.n_rows == 5 );
  REQUIRE( z1.n_cols == 2 );
  REQUIRE( z2.n_rows == 5 );
  REQUIRE( z2.n_cols == 2 );
  REQUIRE( z3.n_rows == 5 );
  REQUIRE( z3.n_cols == 2 );
  REQUIRE( z4.n_rows == 5 );
  REQUIRE( z4.n_cols == 2 );

  REQUIRE( approx_equal( z1, x, "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( z2, x, "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( z3, x, "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( z4, x, "absdiff", 1e-5 ) );
  }



// One matrix is empty and has the wrong number of cols
TEST_CASE("one_wrong_empty_matrix_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(5, 2);
  fmat y(3, 0);

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  fmat z;
  REQUIRE_THROWS( z = join_rows(x, y) );
  REQUIRE_THROWS( z = join_rows(y, x) );
  REQUIRE_THROWS( z = join_horiz(x, y) );
  REQUIRE_THROWS( z = join_horiz(y, x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



// Matrices do not match in number of rows
TEST_CASE("mismatched_n_rows_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(5, 2);
  fmat y = randu<fmat>(6, 2);

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  fmat z;
  REQUIRE_THROWS( z = join_rows(x, y) );
  REQUIRE_THROWS( z = join_rows(y, x) );
  REQUIRE_THROWS( z = join_horiz(x, y) );
  REQUIRE_THROWS( z = join_horiz(y, x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



TEST_CASE("mismatched_n_rows_three_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(5, 2);
  fmat y(3, 7);
  fmat z(6, 1);

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  fmat out;
  REQUIRE_THROWS( out = join_rows(x, y, z) );
  REQUIRE_THROWS( out = join_horiz(x, y, z) );

  y = randu<fmat>(5, 2);
  REQUIRE_THROWS( out = join_rows(x, y, z) );
  REQUIRE_THROWS( out = join_horiz(x, y, z) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



TEST_CASE("mismatched_n_rows_four_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(5, 2);
  fmat y(3, 7);
  fmat z(6, 1);
  fmat w(12, 3);

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  fmat out;
  REQUIRE_THROWS( out = join_rows(x, y, z, w) );
  REQUIRE_THROWS( out = join_horiz(x, y, z, w) );

  y = randu<fmat>(5, 2);
  REQUIRE_THROWS( out = join_rows(x, y, z, w) );
  REQUIRE_THROWS( out = join_horiz(x, y, z, w) );

  z = randu<fmat>(5, 2);
  REQUIRE_THROWS( out = join_rows(x, y, z, w) );
  REQUIRE_THROWS( out = join_horiz(x, y, z, w) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



// Both matrices are empty but have a nonzero number of rows
TEST_CASE("empty_matrices_nonzero_rows_join_rows", "[join_rows]")
  {
  fmat x(1, 0);
  fmat y(123, 0);

  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  fmat z;
  REQUIRE_THROWS( z = join_rows(x, y) );
  REQUIRE_THROWS( z = join_rows(y, x) );
  REQUIRE_THROWS( z = join_horiz(x, y) );
  REQUIRE_THROWS( z = join_horiz(y, x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



// Both matrices are totally empty
TEST_CASE("totally_empty_matrices_join_rows", "[join_rows]")
  {
  fmat x, y;

  fmat z1 = join_rows(x, y);
  fmat z2 = join_rows(y, x);
  fmat z3 = join_horiz(x, y);
  fmat z4 = join_horiz(y, x);

  REQUIRE( z1.n_rows == 0 );
  REQUIRE( z1.n_cols == 0 );
  REQUIRE( z2.n_rows == 0 );
  REQUIRE( z2.n_cols == 0 );
  REQUIRE( z3.n_rows == 0 );
  REQUIRE( z3.n_cols == 0 );
  REQUIRE( z4.n_rows == 0 );
  REQUIRE( z4.n_cols == 0 );
  }



// One input is an expr
TEMPLATE_TEST_CASE("one_input_expr_join_rows", "[join_rows]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(250, 150, distr_param(0, 100));
  Mat<eT> y = randi<Mat<eT>>(250, 213, distr_param(100, 200));
  Mat<eT> x_mod = 3 * x + 4;
  Mat<eT> y_mod = 2 * y + 3;

  Mat<eT> z1 = join_rows(x, 2 * y + 3);
  Mat<eT> z2 = join_horiz(x, 2 * y + 3);
  Mat<eT> z3 = join_rows(3 * x + 4, y);
  Mat<eT> z4 = join_horiz(3 * x + 4, y);

  REQUIRE( z1.n_rows == 250 );
  REQUIRE( z1.n_cols == 363 );
  REQUIRE( z2.n_rows == 250 );
  REQUIRE( z2.n_cols == 363 );
  REQUIRE( z3.n_rows == 250 );
  REQUIRE( z3.n_cols == 363 );
  REQUIRE( z4.n_rows == 250 );
  REQUIRE( z4.n_cols == 363 );

  Mat<eT> z1_a = z1.cols(0, 149);
  Mat<eT> z1_b = z1.cols(150, 362);
  Mat<eT> z2_a = z2.cols(0, 149);
  Mat<eT> z2_b = z2.cols(150, 362);
  Mat<eT> z3_a = z3.cols(0, 149);
  Mat<eT> z3_b = z3.cols(150, 362);
  Mat<eT> z4_a = z4.cols(0, 149);
  Mat<eT> z4_b = z4.cols(150, 362);

  REQUIRE( approx_equal( z1_a, x,     "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z1_b, y_mod, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z2_a, x,     "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z2_b, y_mod, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z3_a, x_mod, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z3_b, y,     "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z4_a, x_mod, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z4_b, y,     "absdiff", eT(1e-5) ) );
  }



// Both inputs are an expr
TEMPLATE_TEST_CASE("two_input_exprs_join_rows", "[join_rows]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(100, 50, distr_param(0, 100));
  Mat<eT> y = randi<Mat<eT>>(50, 75, distr_param(100, 200));
  Mat<eT> x_mod = repmat(x, 3, 1);
  Mat<eT> y_mod = repmat(y, 6, 2);

  Mat<eT> z1 = join_rows(repmat(x, 3, 1), repmat(y, 6, 2));
  Mat<eT> z2 = join_horiz(repmat(x, 3, 1), repmat(y, 6, 2));

  REQUIRE( z1.n_rows == 300 );
  REQUIRE( z1.n_cols == 200 );
  REQUIRE( z2.n_rows == 300 );
  REQUIRE( z2.n_cols == 200 );

  Mat<eT> z1_a = z1.cols(0, 49);
  Mat<eT> z1_b = z1.cols(50, 199);
  Mat<eT> z2_a = z2.cols(0, 49);
  Mat<eT> z2_b = z2.cols(50, 199);

  REQUIRE( approx_equal( z1_a, x_mod, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z1_b, y_mod, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z2_a, x_mod, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z2_b, y_mod, "absdiff", eT(1e-5) ) );
  }



// The result is used in an expr
TEMPLATE_TEST_CASE("join_rows_in_expr", "[join_rows]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(15, 10, distr_param(0, 10));
  Mat<eT> y = randi<Mat<eT>>(15, 7, distr_param(10, 20));

  Mat<eT> z1 = vectorise(join_rows(x, y)) + 3;
  Mat<eT> z2 = vectorise(join_horiz(x, y)) + 3;

  Mat<eT> tmp = join_rows(x, y);
  Mat<eT> z_ref = vectorise(tmp) + 3;

  REQUIRE( approx_equal( z1, z_ref, "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( z2, z_ref, "absdiff", eT(1e-5) ) );
  }



// One arg has a conv_to
TEMPLATE_TEST_CASE("one_arg_conv_to_join_rows", "[join_rows]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x = randi<Mat<eT1>>(10, 143, distr_param(30, 40));
  Mat<eT2> y = randi<Mat<eT2>>(10, 110, distr_param(10, 30));

  Mat<eT1> z1 = join_rows(x, conv_to<Mat<eT1>>::from(y));
  Mat<eT1> z2 = join_horiz(x, conv_to<Mat<eT1>>::from(y));
  Mat<eT1> z3 = join_rows(conv_to<Mat<eT1>>::from(y), x);
  Mat<eT1> z4 = join_horiz(conv_to<Mat<eT1>>::from(y), x);

  REQUIRE( z1.n_rows == 10 );
  REQUIRE( z1.n_cols == 253 );
  REQUIRE( z2.n_rows == 10 );
  REQUIRE( z2.n_cols == 253 );
  REQUIRE( z3.n_rows == 10 );
  REQUIRE( z3.n_cols == 253 );
  REQUIRE( z4.n_rows == 10 );
  REQUIRE( z4.n_cols == 253 );

  Mat<eT1> y_ref = conv_to<Mat<eT1>>::from(y);

  Mat<eT1> z1_a = z1.cols(0, 142);
  Mat<eT1> z1_b = z1.cols(143, 252);
  Mat<eT1> z2_a = z2.cols(0, 142);
  Mat<eT1> z2_b = z2.cols(143, 252);
  Mat<eT1> z3_a = z3.cols(0, 109);
  Mat<eT1> z3_b = z3.cols(110, 252);
  Mat<eT1> z4_a = z3.cols(0, 109);
  Mat<eT1> z4_b = z3.cols(110, 252);

  REQUIRE( approx_equal( z1_a, x,     "absdiff", eT1(1e-5) ) );
  REQUIRE( approx_equal( z1_b, y_ref, "absdiff", eT1(1e-5) ) );
  REQUIRE( approx_equal( z2_a, x,     "absdiff", eT1(1e-5) ) );
  REQUIRE( approx_equal( z2_b, y_ref, "absdiff", eT1(1e-5) ) );
  REQUIRE( approx_equal( z3_a, y_ref, "absdiff", eT1(1e-5) ) );
  REQUIRE( approx_equal( z3_b, x,     "absdiff", eT1(1e-5) ) );
  REQUIRE( approx_equal( z4_a, y_ref, "absdiff", eT1(1e-5) ) );
  REQUIRE( approx_equal( z4_b, x,     "absdiff", eT1(1e-5) ) );
  }



// Both args have a conv_to
TEST_CASE("double_conv_to_join_rows", "[join_rows]")
  {
  Mat<u32> x = randi<Mat<u32>>(10, 15, distr_param(0, 10));
  Mat<s32> y = randi<Mat<s32>>(10, 20, distr_param(10, 20));

  Mat<u64> z1 = join_rows(conv_to<Mat<u64>>::from(x), conv_to<Mat<u64>>::from(y));
  Mat<u64> z2 = join_horiz(conv_to<Mat<u64>>::from(x), conv_to<Mat<u64>>::from(y));

  REQUIRE( z1.n_rows == 10 );
  REQUIRE( z1.n_cols == 35 );
  REQUIRE( z2.n_rows == 10 );
  REQUIRE( z2.n_cols == 35 );

  Mat<u64> x_ref = conv_to<Mat<u64>>::from(x);
  Mat<u64> y_ref = conv_to<Mat<u64>>::from(y);

  Mat<u64> z1_a = z1.cols(0, 14);
  Mat<u64> z1_b = z1.cols(15, 34);
  Mat<u64> z2_a = z2.cols(0, 14);
  Mat<u64> z2_b = z2.cols(15, 34);

  REQUIRE( approx_equal( z1_a, x_ref, "absdiff", 0 ) );
  REQUIRE( approx_equal( z1_b, y_ref, "absdiff", 0 ) );
  REQUIRE( approx_equal( z2_a, x_ref, "absdiff", 0 ) );
  REQUIRE( approx_equal( z2_b, y_ref, "absdiff", 0 ) );
  }



// conv_to after join_rows()
TEMPLATE_TEST_CASE("conv_to_after_join_rows", "[join_rows]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x = randi<Mat<eT1>>(10, 143, distr_param(30, 40));
  Mat<eT1> y = randi<Mat<eT1>>(10, 110, distr_param(10, 30));

  Mat<eT2> z1 = conv_to<Mat<eT2>>::from(join_rows(x, y));
  Mat<eT2> z2 = conv_to<Mat<eT2>>::from(join_horiz(x, y));

  REQUIRE( z1.n_rows == 10 );
  REQUIRE( z1.n_cols == 253 );
  REQUIRE( z2.n_rows == 10 );
  REQUIRE( z2.n_cols == 253 );

  Mat<eT2> x_ref = conv_to<Mat<eT2>>::from(x);
  Mat<eT2> y_ref = conv_to<Mat<eT2>>::from(y);

  Mat<eT2> z1_a = z1.cols(0, 142);
  Mat<eT2> z1_b = z1.cols(143, 252);
  Mat<eT2> z2_a = z2.cols(0, 142);
  Mat<eT2> z2_b = z2.cols(143, 252);

  REQUIRE( approx_equal( z1_a, x_ref, "absdiff", eT2(1e-5) ) );
  REQUIRE( approx_equal( z1_b, y_ref, "absdiff", eT2(1e-5) ) );
  REQUIRE( approx_equal( z2_a, x_ref, "absdiff", eT2(1e-5) ) );
  REQUIRE( approx_equal( z2_b, y_ref, "absdiff", eT2(1e-5) ) );
  }



TEST_CASE("alias_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(20, 10);
  fmat y = randu<fmat>(20, 15);
  fmat x_ref(x);

  x = join_rows(x, y);

  REQUIRE( x.n_rows == 20 );
  REQUIRE( x.n_cols == 25 );

  fmat x1 = x.cols(0, 9);
  fmat x2 = x.cols(10, 24);

  REQUIRE( approx_equal( x1, x_ref, "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( x2, y,     "absdiff", 1e-5 ) );
  }



TEST_CASE("alias_three_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(20, 10);
  fmat y = randu<fmat>(20, 15);
  fmat z = randu<fmat>(20, 20);
  fmat x_ref(x);

  x = join_rows(x, y, z);

  REQUIRE( x.n_rows == 20 );
  REQUIRE( x.n_cols == 45 );

  fmat x1 = x.cols(0, 9);
  fmat x2 = x.cols(10, 24);
  fmat x3 = x.cols(25, 44);

  REQUIRE( approx_equal( x1, x_ref, "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( x2, y,     "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( x3, z,     "absdiff", 1e-5 ) );
  }



TEST_CASE("alias_four_join_rows", "[join_rows]")
  {
  fmat x = randu<fmat>(20, 10);
  fmat y = randu<fmat>(20, 15);
  fmat z = randu<fmat>(20, 20);
  fmat w = randu<fmat>(20, 25);
  fmat x_ref(x);

  x = join_rows(x, y, z, w);

  REQUIRE( x.n_rows == 20 );
  REQUIRE( x.n_cols == 70 );

  fmat x1 = x.cols(0, 9);
  fmat x2 = x.cols(10, 24);
  fmat x3 = x.cols(25, 44);
  fmat x4 = x.cols(45, 69);

  REQUIRE( approx_equal( x1, x_ref, "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( x2, y,     "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( x3, z,     "absdiff", 1e-5 ) );
  REQUIRE( approx_equal( x4, w,     "absdiff", 1e-5 ) );
  }
