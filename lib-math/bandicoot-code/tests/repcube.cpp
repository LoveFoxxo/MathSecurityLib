// Copyright 2026 Ryan Curtin (http://www.ratml.org/)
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

TEMPLATE_TEST_CASE("repcube_basic", "[repcube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(5, 5, 5, distr_param(0, 50));

  Cube<eT> y = repcube(x, 5, 5, 2);

  REQUIRE(y.n_rows == 25);
  REQUIRE(y.n_cols == 25);
  REQUIRE(y.n_slices == 10);
  for (size_t s = 0; s < 10; ++s)
    {
    for (size_t c = 0; c < 25; ++c)
      {
      for (size_t r = 0; r < 25; ++r)
        {
        // Approx() is for floating-point imprecision (though that shouldn't be an issue really).
        REQUIRE( eT(y(r, c, s)) == Approx(eT(x(r % 5, c % 5, s % 5))) );
        }
      }
    }
  }


TEMPLATE_TEST_CASE("repcube_zero_size", "[repcube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(5, 5, 5, distr_param(0, 50));
  Cube<eT> y = repcube(x, 0, 0, 0);

  REQUIRE(y.n_rows == 0);
  REQUIRE(y.n_cols == 0);
  REQUIRE(y.n_slices == 0);

  y = repcube(x, 0, 5, 1);

  REQUIRE(y.n_rows == 0);
  REQUIRE(y.n_cols == 25);
  REQUIRE(y.n_slices == 5);

  y = repcube(x, 5, 1, 0);

  REQUIRE(y.n_rows == 25);
  REQUIRE(y.n_cols == 5);
  REQUIRE(y.n_slices == 0);

  y = repcube(x, 1, 0, 0);

  REQUIRE(y.n_rows == 5);
  REQUIRE(y.n_cols == 0);
  REQUIRE(y.n_slices == 0);
  }



TEMPLATE_TEST_CASE("repcube_same_size", "[repcube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(5, 5, 5, distr_param(1, 50));
  Cube<eT> y = repcube(x, 1, 1, 1);

  REQUIRE(x.n_rows == y.n_rows);
  REQUIRE(x.n_cols == y.n_cols);
  REQUIRE(x.n_slices == y.n_slices);

  REQUIRE( approx_equal(x, y, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("repcube_alias", "[repcube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(5, 5, 5, distr_param(0, 50));
  Cube<eT> x_old(x);
  x = repcube(x, 2, 2, 2);

  REQUIRE(x.n_rows == 10);
  REQUIRE(x.n_cols == 10);
  REQUIRE(x.n_slices == 10);

  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x(r, c, s)) == Approx(eT(x_old(r % x_old.n_rows, c % x_old.n_cols, s % x_old.n_slices))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("repcube_alias_same_size", "[repcube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(5, 5, 5, distr_param(1, 50));
  Cube<eT> x_old(x);
  x = repcube(x, 1, 1, 1);

  REQUIRE(x.n_rows == 5);
  REQUIRE(x.n_cols == 5);
  REQUIRE(x.n_slices == 5);

  REQUIRE( approx_equal(x, x_old, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("repcube_from_mat_basic", "[repcube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(5, 5, distr_param(1, 50));

  Cube<eT> y = repcube(x, 1, 1, 2);

  REQUIRE(y.n_rows == 5);
  REQUIRE(y.n_cols == 5);
  REQUIRE(y.n_slices == 2);

  REQUIRE( approx_equal(x, y.slice(0), "both", eT(1e-5), eT(1e-5)) );
  REQUIRE( approx_equal(x, y.slice(1), "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("repcube_from_empty_mat", "[repcube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(0, 0);

  Cube<eT> y = repcube(x, 5, 5, 5);

  REQUIRE(y.n_rows == 0);
  REQUIRE(y.n_cols == 0);
  REQUIRE(y.n_slices == 5 /* because x has one slice */);
  }
