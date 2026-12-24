// Copyright 2023-2025 Ryan Curtin (http://www.ratml.org/)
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

#include <armadillo>
#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"

using namespace coot;

template<typename eT>
void test_zeros(const uword n_rows, const uword n_cols)
  {
  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(n_rows, n_cols);
  x.zeros();

  for (uword c = 0; c < n_cols; ++c)
    {
    for (uword r = 0; r < n_rows; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(0)).margin(1e-5) );
      }
    }
  }



TEMPLATE_TEST_CASE("zeros_1", "[zeros]", COOT_ALL_TEST_TYPES)
  {
  test_zeros<TestType>(5, 5);
  }



TEMPLATE_TEST_CASE("zeros_2", "[zeros]", COOT_ALL_TEST_TYPES)
  {
  test_zeros<TestType>(10, 50);
  }



TEMPLATE_TEST_CASE("zeros_3", "[zeros]", COOT_ALL_TEST_TYPES)
  {
  test_zeros<TestType>(50, 10);
  }



TEMPLATE_TEST_CASE("zeros_empty", "[zeros]", COOT_ALL_TEST_TYPES)
  {
  // This just checks that there is no crash.
  test_zeros<TestType>(0, 0);
  }



TEMPLATE_TEST_CASE("zeros_standalone", "[zeros]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = zeros<Mat<eT>>(10, 10);

  for (uword c = 0; c < x.n_cols; ++c)
    {
    for (uword r = 0; r < x.n_rows; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(0)).margin(1e-5) );
      }
    }
  }



TEMPLATE_TEST_CASE("zeros_standalone_sizemat", "[zeros]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> y(10, 10);
  Mat<eT> x = zeros<Mat<eT>>(size(y));

  for (uword c = 0; c < x.n_cols; ++c)
    {
    for (uword r = 0; r < x.n_rows; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(0)).margin(1e-5) );
      }
    }
  }



TEMPLATE_TEST_CASE("zeros_standalone_row_col", "[zeros]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = zeros<Col<eT>>(100);
  Row<eT> y = zeros<Row<eT>>(100);

  REQUIRE( x.n_elem == 100 );
  REQUIRE( y.n_elem == 100 );

  for (uword i = 0; i < 100; ++i)
    {
    REQUIRE( eT(x[i]) == Approx(eT(0)).margin(1e-5) );
    REQUIRE( eT(y[i]) == Approx(eT(0)).margin(1e-5) );
    }
  }



TEMPLATE_TEST_CASE("zeros_standalone_sizecube", "[zeros]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = zeros<Cube<eT>>(SizeCube(3, 4, 5));
  Cube<eT> y(5, 6, 7, fill::ones);
  y.subcube(1, 1, 1, 3, 4, 5) = zeros<Cube<eT>>(SizeCube(3, 4, 5));

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_slices == 5 );

  arma::Cube<eT> x_cpu(x);
  arma::Cube<eT> y_cpu(y);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x_cpu(r, c, s)) == eT(0) );
        REQUIRE( eT(y_cpu(1 + r, 1 + c, 1 + s)) == eT(0) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("zeros_standalone_cube", "[zeros]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = zeros<Cube<eT>>(3, 4, 5);
  Cube<eT> y(5, 6, 7, fill::ones);
  y.subcube(1, 1, 1, 3, 4, 5) = zeros<Cube<eT>>(3, 4, 5);

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_slices == 5 );

  arma::Cube<eT> x_cpu(x);
  arma::Cube<eT> y_cpu(y);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x_cpu(r, c, s)) == eT(0) );
        REQUIRE( eT(y_cpu(1 + r, 1 + c, 1 + s)) == eT(0) );
        }
      }
    }
  }
