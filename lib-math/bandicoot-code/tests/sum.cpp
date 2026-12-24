// Copyright 2019 Ryan Curtin (http://www.ratml.org/)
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

TEMPLATE_TEST_CASE("sum_colwise_1", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = c;
      }
    }

  Mat<eT> s = sum(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(10 * c)) );
    }
  }



TEMPLATE_TEST_CASE("sum_colwise_2", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = r;
      }
    }

  Mat<eT> s = sum(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(45)) );
    }
  }



TEMPLATE_TEST_CASE("sum_rowwise_1", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = c;
      }
    }

  Mat<eT> s = sum(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(45)) );
    }
  }



TEMPLATE_TEST_CASE("sum_rowwise_2", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = r;
      }
    }

  Mat<eT> s = sum(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(10 * r)) );
    }
  }



TEMPLATE_TEST_CASE("subview_sum_colwise_1", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = c;
      }
    }

  Mat<eT> s = sum(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(8 * (c + 1))) );
    }
  }



TEMPLATE_TEST_CASE("subview_sum_colwise_2", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = r;
      }
    }

  Mat<eT> s = sum(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(36)) );
    }
  }



TEMPLATE_TEST_CASE("subview_sum_colwise_full", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = c;
      }
    }

  Mat<eT> s = sum(x.submat(0, 0, 9, 9), 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(10 * c)) );
    }
  }



TEMPLATE_TEST_CASE("subview_sum_rowwise_1", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = c;
      }
    }

  Mat<eT> s = sum(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(36)) );
    }
  }



TEMPLATE_TEST_CASE("subview_sum_rowwise_2", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = r;
      }
    }

  Mat<eT> s = sum(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(8 * (r + 1))) );
    }
  }



TEMPLATE_TEST_CASE("subview_sum_rowwise_full", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = r;
      }
    }

  Mat<eT> s = sum(x.submat(0, 0, 9, 9), 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(10 * r)) );
    }
  }



TEMPLATE_TEST_CASE("cube_sum", "[sum]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(10, 10, 10, distr_param(1, 3));

  Cube<eT> y1 = sum(x, 0);
  Cube<eT> y2 = sum(x, 1);
  Cube<eT> y3 = sum(x, 2);

  REQUIRE( y1.n_rows == 1 );
  REQUIRE( y1.n_cols == x.n_cols );
  REQUIRE( y1.n_slices == x.n_slices );

  REQUIRE( y2.n_rows == x.n_rows );
  REQUIRE( y2.n_cols == 1 );
  REQUIRE( y2.n_slices == x.n_slices );

  REQUIRE( y3.n_rows == x.n_rows );
  REQUIRE( y3.n_cols == x.n_cols );
  REQUIRE( y3.n_slices == 1 );

  arma::Cube<eT> x_cpu(x);

  arma::Cube<eT> y1_ref = sum(x_cpu, 0);
  arma::Cube<eT> y2_ref = sum(x_cpu, 1);
  arma::Cube<eT> y3_ref = sum(x_cpu, 2);

  arma::Cube<eT> y1_cpu(y1);
  arma::Cube<eT> y2_cpu(y2);
  arma::Cube<eT> y3_cpu(y3);

  REQUIRE( arma::all(arma::vectorise(y1_cpu == y1_ref)) );
  REQUIRE( arma::all(arma::vectorise(y2_cpu == y2_ref)) );
  REQUIRE( arma::all(arma::vectorise(y3_cpu == y3_ref)) );
  }



TEST_CASE("cube_sum_empty", "[sum]")
  {
  fcube c;

  fcube y1 = sum(c, 0);
  fcube y2 = sum(c, 1);
  fcube y3 = sum(c, 2);

  REQUIRE( y1.n_rows == 0 );
  REQUIRE( y1.n_cols == 0 );
  REQUIRE( y1.n_slices == 0 );

  REQUIRE( y2.n_rows == 0 );
  REQUIRE( y2.n_cols == 0 );
  REQUIRE( y2.n_slices == 0 );

  REQUIRE( y3.n_rows == 0 );
  REQUIRE( y3.n_cols == 0 );
  REQUIRE( y3.n_slices == 0 );
  }



TEMPLATE_TEST_CASE("cube_sum_alias", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(10, 10, 10, distr_param(1, 3));
  Cube<eT> x2 = x1;

  x2 = sum(x2, 0);
  Cube<eT> x3 = sum(x1, 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = sum(x2, 1);
  x3 = sum(x1, 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = sum(x2, 2);
  x3 = sum(x1, 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_sum_subcube", "[sum]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 4));
  Cube<eT> x1_sub = x1.subcube(5, 5, 5, 9, 9, 9);

  Cube<eT> x2 = sum(x1.subcube(5, 5, 5, 9, 9, 9), 0);
  Cube<eT> x2_ref = sum(x1_sub, 0);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );

  x2 = sum(x1.subcube(5, 5, 5, 9, 9, 9), 1);
  x2_ref = sum(x1_sub, 1);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );

  x2 = sum(x1.subcube(5, 5, 5, 9, 9, 9), 2);
  x2_ref = sum(x1_sub, 2);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_sum_subcube_alias", "[sum]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x2 = x1;

  x2 = sum(x2.subcube(5, 6, 7, 19, 22, 24), 0);
  Cube<eT> x3 = sum(x1.subcube(5, 6, 7, 19, 22, 24), 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = sum(x2.subcube(5, 6, 7, 19, 22, 24), 1);
  x3 = sum(x1.subcube(5, 6, 7, 19, 22, 24), 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = sum(x2.subcube(5, 6, 7, 19, 22, 24), 2);
  x3 = sum(x1.subcube(5, 6, 7, 19, 22, 24), 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );
  }
