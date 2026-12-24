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

// Make sure .each_slice() on an empty cube does nothing.
TEMPLATE_TEST_CASE("each_slice_empty", "[each_slice]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // size is 0x0x0
  Cube<eT> x;

  x.each_slice() = zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice() += zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice() -= zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice() %= zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice() /= zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );
  }



// Make sure that .each_row() on a one-slice cube is the same as just modifying the single slice of the cube.
TEMPLATE_TEST_CASE("each_slice_one_slice", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 1, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Cube<eT> orig_x(x);
  Cube<eT> y = x;

  x.each_slice() = v;
  y.slice(0) = v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() += v;
  y.slice(0) += v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() -= v;
  y.slice(0) -= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() %= v;
  y.slice(0) %= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() /= v;
  y.slice(0) /= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// .each_slice() also allows matrix multiplication, so test that too for types that support it.
TEMPLATE_TEST_CASE("each_slice_one_slice_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(50, 50, 1);
  Mat<eT> v = randu<Mat<eT>>(50, 50);
  Cube<eT> y = x;

  x.each_slice() *= v;
  y.slice(0) *= v;

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));
  REQUIRE( approx_equal(x, y, "both", tol, tol) );
  }



// Make sure that .each_slice() works correctly on a full cube.
TEMPLATE_TEST_CASE("each_slice_full_cube", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 10, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Cube<eT> orig_x(x);
  Cube<eT> y = x;

  x.each_slice() = v;
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) = v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() += v;
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) += v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() -= v;
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) -= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() %= v;
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) %= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() /= v;
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) /= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// .each_slice() also allows matrix multiplication, so test that too for types that support it.
TEMPLATE_TEST_CASE("each_slice_full_cube_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(50, 50, 10);
  Mat<eT> v = randu<Mat<eT>>(50, 50);

  Cube<eT> y = x;

  x.each_slice() *= v;
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) *= v;

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));
  REQUIRE( approx_equal(x, y, "both", tol, tol) );
  }



// Make sure that .each_slice() works correctly on an expression.
TEMPLATE_TEST_CASE("each_slice_full_cube_expr", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 10, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Cube<eT> orig_x(x);
  Cube<eT> y = x;

  x.each_slice() = (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) = (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() += (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) += (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() -= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) -= (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() %= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) %= (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() /= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) /= (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// .each_slice() also allows matrix multiplication, so test that too for types that support it.
TEMPLATE_TEST_CASE("each_slice_full_cube_expr_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(50, 50, 10);
  Mat<eT> v = randu<Mat<eT>>(50, 50);

  Cube<eT> y = x;

  x.each_slice() *= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) *= (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice() on an alias works properly.
TEMPLATE_TEST_CASE("each_slice_full_cube_alias", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 10, distr_param(1, 50)) + 50;
  x.slice(1) = randi<Mat<eT>>(50, 50, distr_param(1, 20));
  Cube<eT> orig_x(x);
  Cube<eT> y(x);

  x.each_slice() = x.slice(1);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) = orig_x.slice(1);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() += x.slice(1);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) += orig_x.slice(1);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() -= x.slice(1);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) -= orig_x.slice(1);

  // Add 1 to each element to avoid 0s in the matrices being compared
  REQUIRE( approx_equal(x + 1, y + 1, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() %= x.slice(1);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) %= orig_x.slice(1);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice() /= x.slice(1);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) /= orig_x.slice(1);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("each_slice_full_cube_alias_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(50, 50, 10);
  x.slice(1) = -randu<Mat<eT>>(50, 50);
  Cube<eT> orig_x(x);
  Cube<eT> y(x);

  x.each_slice() *= x.slice(1);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) *= orig_x.slice(1);

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));
  REQUIRE( approx_equal(x, y, "both", tol, tol) );
  }



//
// subview_cubes
//



// Make sure that .each_slice() on a one-slice subview is the same as just modifying the matrix.
TEMPLATE_TEST_CASE("each_slice_subview_one_slice", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(75, 75, 3, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Cube<eT> orig_x(x);
  Cube<eT> y = x.subcube(0, 0, 0, 49, 49, 2);
  Cube<eT> orig_y(y);

  x.subcube(0, 0, 2, 49, 49, 2).each_slice() = v;
  y.slice(2) = v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 2), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 2, 49, 49, 2) = orig_x.subcube(0, 0, 2, 49, 49, 2);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 2, 49, 49, 2).each_slice() += v;
  y.slice(2) += v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 2), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 2, 49, 49, 2) = orig_x.subcube(0, 0, 2, 49, 49, 2);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 2, 49, 49, 2).each_slice() -= v;
  y.slice(2) -= v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 2), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 2, 49, 49, 2) = orig_x.subcube(0, 0, 2, 49, 49, 2);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 2, 49, 49, 2).each_slice() %= v;
  y.slice(2) %= v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 2), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 2, 49, 49, 2) = orig_x.subcube(0, 0, 2, 49, 49, 2);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 2, 49, 49, 2).each_slice() /= v;
  y.slice(2) /= v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 2), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 2, 49, 49, 2) = orig_x.subcube(0, 0, 2, 49, 49, 2);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice() on a subview_cube works correctly on an expression.
TEMPLATE_TEST_CASE("each_slice_subview_cube_full_expr", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(75, 75, 5, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Cube<eT> orig_x(x);
  Cube<eT> y = x.subcube(15, 15, 1, 64, 64, 4);
  Cube<eT> orig_y(y);

  x.subcube(15, 15, 1, 64, 64, 4).each_slice() = (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) = (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 4), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 4) = orig_x.subcube(15, 15, 1, 64, 64, 4);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 4).each_slice() += (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) += (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 4), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 4) = orig_x.subcube(15, 15, 1, 64, 64, 4);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 4).each_slice() -= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) -= (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 4), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 4) = orig_x.subcube(15, 15, 1, 64, 64, 4);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 4).each_slice() %= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) %= (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 4), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 4) = orig_x.subcube(15, 15, 1, 64, 64, 4);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 4).each_slice() /= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) /= (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 4), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 4) = orig_x.subcube(15, 15, 1, 64, 64, 4);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("each_slice_subview_cube_full_expr_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(75, 75, 5);
  Mat<eT> v = randu<Mat<eT>>(50, 50);

  Cube<eT> orig_x(x);
  Cube<eT> y = x.subcube(15, 15, 1, 64, 64, 4);

  x.subcube(15, 15, 1, 64, 64, 4).each_slice() *= (2 * v.t() + 3);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) *= (2 * v.t() + 3);

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));
  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 4), y, "both", tol, tol) );
  x.subcube(15, 15, 1, 64, 64, 4) = orig_x.subcube(15, 15, 1, 64, 64, 4);
  REQUIRE( approx_equal(x, orig_x, "both", tol, tol) );
  }



// Make sure that .each_slice() on a subview with an alias as input works properly.
TEMPLATE_TEST_CASE("each_slice_subview_cube_full_alias", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(75, 75, 5, distr_param(1, 50)) + 50;
  x.subcube(0, 0, 1, 49, 49, 1).fill(2);
  Cube<eT> orig_x(x);
  Cube<eT> y(x.subcube(10, 10, 0, 59, 59, 3));
  Cube<eT> orig_y(y);

  x.subcube(10, 10, 0, 59, 59, 3).each_slice() = x.slice(1).submat(0, 0, 49, 49);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) = orig_x.slice(1).submat(0, 0, 49, 49);

  REQUIRE( approx_equal(x.subcube(10, 10, 0, 59, 59, 3), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 0, 59, 59, 3) = orig_x.subcube(10, 10, 0, 59, 59, 3);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 0, 59, 59, 3).each_slice() += x.slice(1).submat(0, 0, 49, 49);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) += orig_x.slice(1).submat(0, 0, 49, 49);

  REQUIRE( approx_equal(x.subcube(10, 10, 0, 59, 59, 3), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 0, 59, 59, 3) = orig_x.subcube(10, 10, 0, 59, 59, 3);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 0, 59, 59, 3).each_slice() -= x.slice(1).submat(0, 0, 49, 49);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) -= orig_x.slice(1).submat(0, 0, 49, 49);

  // The +1 is to avoid zeroes.
  REQUIRE( approx_equal(x.subcube(10, 10, 0, 59, 59, 3) + 1, y + 1, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 0, 59, 59, 3) = orig_x.subcube(10, 10, 0, 59, 59, 3);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 0, 59, 59, 3).each_slice() %= x.slice(1).submat(0, 0, 49, 49);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) %= orig_x.slice(1).submat(0, 0, 49, 49);

  REQUIRE( approx_equal(x.subcube(10, 10, 0, 59, 59, 3), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 0, 59, 59, 3) = orig_x.subcube(10, 10, 0, 59, 59, 3);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 0, 59, 59, 3).each_slice() /= x.slice(1).submat(0, 0, 49, 49);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) /= orig_x.slice(1).submat(0, 0, 49, 49);

  REQUIRE( approx_equal(x.subcube(10, 10, 0, 59, 59, 3), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 0, 59, 59, 3) = orig_x.subcube(10, 10, 0, 59, 59, 3);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;
  }



TEMPLATE_TEST_CASE("each_slice_subview_cube_full_alias_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(75, 75, 5);
  x.subcube(0, 0, 1, 49, 49, 1).fill(0.1);
  Cube<eT> orig_x(x);
  Cube<eT> y(x.subcube(10, 10, 0, 59, 59, 3));

  x.subcube(10, 10, 0, 59, 59, 3).each_slice() *= x.slice(1).submat(0, 0, 49, 49);
  for (uword s = 0; s < y.n_slices; ++s)
    y.slice(s) *= orig_x.slice(1).submat(0, 0, 49, 49);

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));
  REQUIRE( approx_equal(x.subcube(10, 10, 0, 59, 59, 3), y, "both", tol, tol) );
  x.subcube(10, 10, 0, 59, 59, 3) = orig_x.subcube(10, 10, 0, 59, 59, 3);
  REQUIRE( approx_equal(x, orig_x, "both", tol, tol) );
  }



//
// standalone operators for .each_slice()
//



TEMPLATE_TEST_CASE("each_slice_standalone", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(10, 10, 5, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(10, 10, distr_param(1, 50));
  Mat<eT> v2 = 150 + v;

  Cube<eT> z = x.each_slice() + v;
  Cube<eT> z2 = x;
  z2.each_slice() += v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.each_slice() - v;
  z2 = x;
  z2.each_slice() -= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  // Flip the arguments
  z = v2 - x.each_slice();
  for (uword s = 0; s < z2.n_slices; ++s)
    z2.slice(s) = v2 - x.slice(s);

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.each_slice() % v;
  z2 = x;
  z2.each_slice() %= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.each_slice() / v;
  z2 = x;
  z2.each_slice() /= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = v2 / x.each_slice();
  for (uword s = 0; s < z2.n_slices; ++s)
    z2.slice(s) = v2 / x.slice(s);

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("each_slice_standalone_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(50, 50, 10);
  Mat<eT> v = randu<Mat<eT>>(50, 50);

  Cube<eT> z = x.each_slice() * v;
  Cube<eT> z2 = x;
  z2.each_slice() *= v;

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));
  REQUIRE( approx_equal(z, z2, "both", tol, tol) );

  z = v * x.each_slice();
  for (uword s = 0; s < z2.n_slices; ++s)
    z2.slice(s) = v * x.slice(s);

  REQUIRE( approx_equal(z, z2, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("each_slice_standalone_subview", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(75, 75, 12, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Mat<eT> v2 = 150 + v;

  Cube<eT> z = x.subcube(10, 10, 1, 59, 59, 10).each_slice() + v;
  Cube<eT> z2 = x.subcube(10, 10, 1, 59, 59, 10);
  z2.each_slice() += v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.subcube(10, 10, 1, 59, 59, 10).each_slice() - v;
  z2 = x.subcube(10, 10, 1, 59, 59, 10);
  z2.each_slice() -= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  // Flip the arguments
  z = v - x.subcube(10, 10, 1, 59, 59, 10).each_slice();
  for (uword s = 0; s < z2.n_slices; ++s)
    z2.slice(s) = v - x.slice(1 + s).submat(10, 10, 59, 59);

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.subcube(10, 10, 1, 59, 59, 10).each_slice() % v;
  z2 = x.subcube(10, 10, 1, 59, 59, 10);
  z2.each_slice() %= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.subcube(10, 10, 1, 59, 59, 10).each_slice() / v;
  z2 = x.subcube(10, 10, 1, 59, 59, 10);
  z2.each_slice() /= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = v2 / x.subcube(10, 10, 1, 59, 59, 10).each_slice();
  for (uword s = 0; s < z2.n_slices; ++s)
    z2.slice(s) = v2 / x.slice(1 + s).submat(10, 10, 59, 59);

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("each_slice_standalone_subview_mul", "[each_slice]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randu<Cube<eT>>(75, 75, 12);
  Mat<eT> v = randu<Mat<eT>>(50, 50);

  Cube<eT> z = x.subcube(10, 10, 1, 59, 59, 10).each_slice() * v;
  Cube<eT> z2 = x.subcube(10, 10, 1, 59, 59, 10);
  z2.each_slice() *= v;

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));
  REQUIRE( approx_equal(z, z2, "both", tol, tol) );

  // Flip the arguments
  z = v * x.subcube(10, 10, 1, 59, 59, 10).each_slice();
  for (uword s = 0; s < z2.n_slices; ++s)
    z2.slice(s) = v * x.slice(1 + s).submat(10, 10, 59, 59);

  REQUIRE( approx_equal(z, z2, "both", tol, tol) );
  }



// Make sure .each_slice(x) on an empty cube does nothing.
TEMPLATE_TEST_CASE("each2_slice_empty", "[each_slice]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // size is 0x0x0
  Cube<eT> x;

  x.each_slice(uvec()) = zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice(uvec()) += zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice(uvec()) -= zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice(uvec()) %= zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );

  x.each_slice(uvec()) /= zeros<Mat<eT>>(x.n_rows, x.n_cols);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );
  }



// Make sure that .each_slice() on a one-slice cube is the same as just modifying the slice of the cube.
TEMPLATE_TEST_CASE("each2_slice_one_slice", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 1, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Cube<eT> orig_x(x);
  Cube<eT> y = x;
  uvec i(1, fill::zeros);

  x.each_slice(i) = v;
  y.slice(0) = v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(i) += v;
  y.slice(0) += v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(i) -= v;
  y.slice(0) -= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(i) %= v;
  y.slice(0) %= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(i) /= v;
  y.slice(0) /= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice(x) works correctly on a full cube.
TEMPLATE_TEST_CASE("each2_slice_full_cube", "[each2]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 10, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  uvec slices = shuffle(linspace<uvec>(0, 9, 10));
  slices = slices.subvec(0, 6);

  Cube<eT> orig_x(x);
  Cube<eT> y = x;

  x.each_slice(slices) = v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) = v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) += v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) += v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) -= v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) -= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) %= v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) %= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) /= v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) /= v;

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice(x) works correctly on an expression.
TEMPLATE_TEST_CASE("each2_slice_full_cube_expr", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 10, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  uvec slices = shuffle(linspace<uvec>(0, 9, 10));
  slices = slices.subvec(0, 6);

  Cube<eT> orig_x(x);
  Cube<eT> y = x;

  x.each_slice(slices) = (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) = (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) += (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) += (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) -= (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) -= (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) %= (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) %= (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) /= (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) /= (2 * v.t() + 3);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice(x) on an alias works properly.
TEMPLATE_TEST_CASE("each2_slice_full_cube_alias", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(50, 50, 10, distr_param(1, 50)) + 50;
  x.slice(4) = randi<Mat<eT>>(50, 50, distr_param(1, 20));
  uvec slices = shuffle(linspace<uvec>(0, 9, 10));
  slices = slices.subvec(0, 7);
  Cube<eT> orig_x(x);
  Cube<eT> y(x);

  x.each_slice(slices) = x.slice(4);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) = orig_x.slice(4);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) += x.slice(4);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) += orig_x.slice(4);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) -= x.slice(4);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) -= orig_x.slice(4);

  // Add 1 to each element to avoid 0s in the matrices being compared
  REQUIRE( approx_equal(x + 1, y + 1, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) %= x.slice(4);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) %= orig_x.slice(4);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );

  x = orig_x;
  y = orig_x;

  x.each_slice(slices) /= x.slice(4);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) /= orig_x.slice(4);

  REQUIRE( approx_equal(x, y, "both", (eT) 1e-5, (eT) 1e-5) );
  }



//
// subview_cubes
//



// Make sure that .each_slice(x) on a one-slice subcube is the same as just modifying the cube.
TEMPLATE_TEST_CASE("each2_slice_subview_one_slice", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(75, 75, 3, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  uvec s(1, fill::zeros);
  Cube<eT> orig_x(x);
  Cube<eT> y = x.subcube(0, 0, 0, 49, 49, 0);
  Cube<eT> orig_y(y);

  x.subcube(0, 0, 0, 49, 49, 0).each_slice(s) = v;
  y.slice(0) = v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 0), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 0, 49, 49, 0) = orig_x.subcube(0, 0, 0, 49, 49, 0);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 0, 49, 49, 0).each_slice(s) += v;
  y.slice(0) += v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 0), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 0, 49, 49, 0) = orig_x.subcube(0, 0, 0, 49, 49, 0);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 0, 49, 49, 0).each_slice(s) -= v;
  y.slice(0) -= v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 0), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 0, 49, 49, 0) = orig_x.subcube(0, 0, 0, 49, 49, 0);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 0, 49, 49, 0).each_slice(s) %= v;
  y.slice(0) %= v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 0), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 0, 49, 49, 0) = orig_x.subcube(0, 0, 0, 49, 49, 0);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(0, 0, 0, 49, 49, 0).each_slice(s) /= v;
  y.slice(0) /= v;

  REQUIRE( approx_equal(x.subcube(0, 0, 0, 49, 49, 0), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(0, 0, 0, 49, 49, 0) = orig_x.subcube(0, 0, 0, 49, 49, 0);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice(x) on a subview works correctly for more than one row.
TEMPLATE_TEST_CASE("each2_slice_subview_full_mat", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(75, 75, 20, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  uvec slices = shuffle(linspace<uvec>(0, 9, 10));
  slices = slices.subvec(0, 6);

  Cube<eT> orig_x(x);
  Cube<eT> y = x.subcube(10, 10, 5, 59, 59, 14);
  Cube<eT> orig_y(y);

  x.subcube(10, 10, 5, 59, 59, 14).each_slice(slices) = v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) = v;

  REQUIRE( approx_equal(x.subcube(10, 10, 5, 59, 59, 14), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 5, 59, 59, 14) = orig_x.subcube(10, 10, 5, 59, 59, 14);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 5, 59, 59, 14).each_slice(slices) += v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) += v;

  REQUIRE( approx_equal(x.subcube(10, 10, 5, 59, 59, 14), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 5, 59, 59, 14) = orig_x.subcube(10, 10, 5, 59, 59, 14);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 5, 59, 59, 14).each_slice(slices) -= v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) -= v;

  REQUIRE( approx_equal(x.subcube(10, 10, 5, 59, 59, 14), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 5, 59, 59, 14) = orig_x.subcube(10, 10, 5, 59, 59, 14);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 5, 59, 59, 14).each_slice(slices) %= v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) %= v;

  REQUIRE( approx_equal(x.subcube(10, 10, 5, 59, 59, 14), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 5, 59, 59, 14) = orig_x.subcube(10, 10, 5, 59, 59, 14);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(10, 10, 5, 59, 59, 14).each_slice(slices) /= v;
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) /= v;

  REQUIRE( approx_equal(x.subcube(10, 10, 5, 59, 59, 14), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(10, 10, 5, 59, 59, 14) = orig_x.subcube(10, 10, 5, 59, 59, 14);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice(x) on a subview works correctly on an expression.
TEMPLATE_TEST_CASE("each2_slice_subview_full_cube_expr", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(75, 75, 20, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  uvec slices = shuffle(linspace<uvec>(0, 9, 10));
  slices = slices.subvec(0, 6);

  Cube<eT> orig_x(x);
  Cube<eT> y = x.subcube(15, 15, 3, 64, 64, 12);
  Cube<eT> orig_y(y);

  x.subcube(15, 15, 3, 64, 64, 12).each_slice(slices) = (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) = (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 3, 64, 64, 12), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 3, 64, 64, 12) = orig_x.subcube(15, 15, 3, 64, 64, 12);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 3, 64, 64, 12).each_slice(slices) += (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) += (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 3, 64, 64, 12), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 3, 64, 64, 12) = orig_x.subcube(15, 15, 3, 64, 64, 12);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 3, 64, 64, 12).each_slice(slices) -= (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) -= (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 3, 64, 64, 12), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 3, 64, 64, 12) = orig_x.subcube(15, 15, 3, 64, 64, 12);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 3, 64, 64, 12).each_slice(slices) %= (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) %= (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 3, 64, 64, 12), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 3, 64, 64, 12) = orig_x.subcube(15, 15, 3, 64, 64, 12);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 3, 64, 64, 12).each_slice(slices) /= (2 * v.t() + 3);
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) /= (2 * v.t() + 3);

  REQUIRE( approx_equal(x.subcube(15, 15, 3, 64, 64, 12), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 3, 64, 64, 12) = orig_x.subcube(15, 15, 3, 64, 64, 12);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// Make sure that .each_slice(x) on a subview with an alias as input works properly.
TEMPLATE_TEST_CASE("each2_slice_subview_full_cube_alias", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Values chosen to avoid underflows and overflows.
  Cube<eT> x = 10 * randi<Cube<eT>>(75, 75, 20, distr_param(1, 50)) + 120;
  x.subcube(5, 5, 2, 54, 54, 2).fill(80);
  Cube<eT> orig_x(x);
  Cube<eT> y(x.subcube(15, 15, 1, 64, 64, 13));
  Cube<eT> orig_y(y);
  uvec slices = shuffle(linspace<uvec>(0, 11, 12));
  slices = slices.subvec(0, 9);

  x.subcube(15, 15, 1, 64, 64, 13).each_slice(slices) = x.slice(2).submat(5, 5, 54, 54).t();
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) = orig_x.slice(2).submat(5, 5, 54, 54).t();

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 13), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 13) = orig_x.subcube(15, 15, 1, 64, 64, 13);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 13).each_slice(slices) += x.slice(2).submat(5, 5, 54, 54).t();
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) += orig_x.slice(2).submat(5, 5, 54, 54).t();

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 13), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 13) = orig_x.subcube(15, 15, 1, 64, 64, 13);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 13).each_slice(slices) -= x.slice(2).submat(5, 5, 54, 54).t();
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) -= orig_x.slice(2).submat(5, 5, 54, 54).t();

  // The +1 is to prevent zeroes.
  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 13) + 1, y + 1, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 13) = orig_x.subcube(15, 15, 1, 64, 64, 13);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 13).each_slice(slices) %= x.slice(2).submat(5, 5, 54, 54).t();
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) %= orig_x.slice(2).submat(5, 5, 54, 54).t();

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 13), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 13) = orig_x.subcube(15, 15, 1, 64, 64, 13);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );

  y = orig_y;

  x.subcube(15, 15, 1, 64, 64, 13).each_slice(slices) /= x.slice(2).submat(5, 5, 54, 54).t();
  for (uword s = 0; s < slices.n_elem; ++s)
    y.slice(slices[s]) /= orig_x.slice(2).submat(5, 5, 54, 54).t();

  REQUIRE( approx_equal(x.subcube(15, 15, 1, 64, 64, 13), y, "both", (eT) 1e-5, (eT) 1e-5) );
  x.subcube(15, 15, 1, 64, 64, 13) = orig_x.subcube(15, 15, 1, 64, 64, 13);
  REQUIRE( approx_equal(x, orig_x, "both", (eT) 1e-5, (eT) 1e-5) );
  }



//
// standalone operators for .each_slice(x)
//



TEMPLATE_TEST_CASE("each2_slice_standalone", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(50, 50, 30, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Mat<eT> v2 = 150 + v;
  uvec slices = linspace<uvec>(0, 29, 30);
  slices = slices.subvec(0, 15);

  Cube<eT> z = x.each_slice(slices) + v;
  Cube<eT> z2(x.n_rows, x.n_cols, slices.n_elem);
  for (uword s = 0; s < slices.n_elem; ++s)
    z2.slice(s) = x.slice(slices[s]);
  Cube<eT> z2_orig(z2);

  z2.each_slice() += v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.each_slice(slices) - v;
  z2 = z2_orig;
  z2.each_slice() -= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  // Flip the arguments
  z = v - x.each_slice(slices);
  for (uword s = 0; s < slices.n_elem; ++s)
    z2.slice(s) = v - x.slice(slices[s]);

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.each_slice(slices) % v;
  z2 = z2_orig;
  z2.each_slice() %= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.each_slice(slices) / v;
  z2 = z2_orig;
  z2.each_slice() /= v;

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );

  z = v2 / x.each_slice(slices);
  for (uword s = 0; s < slices.n_elem; ++s)
    z2.slice(s) = v2 / x.slice(slices[s]);

  REQUIRE( approx_equal(z, z2, "both", (eT) 1e-5, (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("each2_slice_standalone_subview", "[each_slice]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(75, 75, 30, distr_param(1, 50)) + 50;
  Mat<eT> v = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Mat<eT> v2 = 150 + v;
  uvec slices = linspace<uvec>(0, 9, 15);
  slices = slices.subvec(0, 9);

  Cube<eT> z = x.subcube(10, 10, 5, 59, 59, 19).each_slice(slices) + v;
  Cube<eT> z2 = x.subcube(10, 10, 5, 59, 59, 19);
  Cube<eT> z3(z2.n_rows, z2.n_cols, slices.n_elem);
  for (uword s = 0; s < slices.n_elem; ++s)
    z3.slice(s) = z2.slice(slices[s]);
  Cube<eT> z3_orig(z3);
  z3.each_slice() += v;

  REQUIRE( approx_equal(z, z3, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.subcube(10, 10, 5, 59, 59, 19).each_slice(slices) - v;
  z3 = z3_orig;
  z3.each_slice() -= v;

  REQUIRE( approx_equal(z, z3, "both", (eT) 1e-5, (eT) 1e-5) );

  // Flip the arguments
  z = v - x.subcube(10, 10, 5, 59, 59, 19).each_slice(slices);
  for (uword s = 0; s < slices.n_elem; ++s)
    z3.slice(s) = v - x.slice(5 + slices[s]).submat(10, 10, 59, 59);

  REQUIRE( approx_equal(z, z3, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.subcube(10, 10, 5, 59, 59, 19).each_slice(slices) % v;
  z3 = z3_orig;
  z3.each_slice() %= v;

  REQUIRE( approx_equal(z, z3, "both", (eT) 1e-5, (eT) 1e-5) );

  z = x.subcube(10, 10, 5, 59, 59, 19).each_slice(slices) / v;
  z3 = z3_orig;
  z3.each_slice() /= v;

  REQUIRE( approx_equal(z, z3, "both", (eT) 1e-5, (eT) 1e-5) );

  z = v2 / x.subcube(10, 10, 5, 59, 59, 19).each_slice(slices);
  for (uword s = 0; s < slices.n_elem; ++s)
    z3.slice(s) = v2 / x.slice(5 + slices[s]).submat(10, 10, 59, 59);

  REQUIRE( approx_equal(z, z3, "both", (eT) 1e-5, (eT) 1e-5) );
  }
