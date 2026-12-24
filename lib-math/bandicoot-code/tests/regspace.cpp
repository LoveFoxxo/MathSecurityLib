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

TEMPLATE_TEST_CASE("regspace_default_incr", "[regspace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> a = regspace<Col<eT>>(10, 50);

  REQUIRE( a.n_elem == 41 );

  for (uword i = 0; i < 41; ++i)
    {
    REQUIRE( eT(a[i]) == eT(10 + i) );
    }

  Row<eT> b = regspace<Row<eT>>(10, 50);

  REQUIRE( b.n_elem == 41 );

  for (uword i = 0; i < 41; ++i)
    {
    REQUIRE( eT(b[i]) == eT(10 + i) );
    }

  Mat<eT> c = regspace<Mat<eT>>(10, 50);

  REQUIRE(c.n_rows == 41);
  REQUIRE(c.n_cols == 1);

  for (uword i = 0; i < 41; ++i)
    {
    REQUIRE( eT(c[i]) == eT(10 + i) );
    }
  }



TEMPLATE_TEST_CASE("regspace_default_decr", "[regspace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> a = regspace<Col<eT>>(50, 10);

  REQUIRE( a.n_elem == 41 );

  for (uword i = 0; i < 41; ++i)
    {
    REQUIRE( eT(a[i]) == eT(50 - i) );
    }

  Row<eT> b = regspace<Row<eT>>(50, 10);

  REQUIRE( b.n_elem == 41 );

  for (uword i = 0; i < 41; ++i)
    {
    REQUIRE( eT(b[i]) == eT(50 - i) );
    }

  Mat<eT> c = regspace<Mat<eT>>(50, 10);

  REQUIRE(c.n_rows == 41);
  REQUIRE(c.n_cols == 1);

  for (uword i = 0; i < 41; ++i)
    {
    REQUIRE( eT(c[i]) == eT(50 - i) );
    }
  }



TEST_CASE("regspace_default_no_type", "[regspace]")
  {
  if (!coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  vec a = regspace(50, 10);

  REQUIRE( a.n_elem == 41 );

  for (uword i = 0; i < 41; ++i)
    {
    REQUIRE( double(a[i]) == double(50 - i) );
    }
  }



TEMPLATE_TEST_CASE("regspace_delta_incr", "[regspace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> a = regspace<Col<eT>>(10, 2, 50);

  REQUIRE( a.n_elem == 21 );

  for (uword i = 0; i < 21; ++i)
    {
    REQUIRE( eT(a[i]) == eT(10 + 2 * i) );
    }

  Row<eT> b = regspace<Row<eT>>(10, 2, 50);

  REQUIRE( b.n_elem == 21 );

  for (uword i = 0; i < 21; ++i)
    {
    REQUIRE( eT(b[i]) == eT(10 + 2 * i) );
    }

  Mat<eT> c = regspace<Mat<eT>>(10, 2, 50);

  REQUIRE(c.n_rows == 21);
  REQUIRE(c.n_cols == 1);

  for (uword i = 0; i < 21; ++i)
    {
    REQUIRE( eT(c[i]) == eT(10 + 2 * i) );
    }
  }



TEMPLATE_TEST_CASE("regspace_delta_incr_float", "[regspace]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> a = regspace<Col<eT>>(eT(5.5), eT(0.5), eT(10.5));

  REQUIRE( a.n_elem == 11 );

  for (uword i = 0; i < 11; ++i)
    {
    REQUIRE( eT(a[i]) == eT(5.5 + i * 0.5) );
    }

  Row<eT> b = regspace<Row<eT>>(eT(5.5), eT(0.5), eT(10.5));

  REQUIRE( b.n_elem == 11 );

  for (uword i = 0; i < 11; ++i)
    {
    REQUIRE( eT(b[i]) == eT(5.5 + i * 0.5) );
    }

  Mat<eT> c = regspace<Mat<eT>>(eT(5.5), eT(0.5), eT(10.5));

  REQUIRE( c.n_rows == 11 );
  REQUIRE( c.n_cols == 1 );

  for (uword i = 0; i < 11; ++i)
    {
    REQUIRE( eT(c[i]) == eT(5.5 + i * 0.5) );
    }
  }



TEMPLATE_TEST_CASE("regspace_delta_decr", "[regspace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> a = regspace<Col<eT>>(50, -2, 10);

  REQUIRE( a.n_elem == 21 );

  for (uword i = 0; i < 21; ++i)
    {
    REQUIRE( eT(a[i]) == eT(50 - 2 * i) );
    }

  Row<eT> b = regspace<Row<eT>>(50, -2, 10);

  REQUIRE( b.n_elem == 21 );

  for (uword i = 0; i < 21; ++i)
    {
    REQUIRE( eT(b[i]) == eT(50 - 2 * i) );
    }

  Mat<eT> c = regspace<Mat<eT>>(50, -2, 10);

  REQUIRE(c.n_rows == 21);
  REQUIRE(c.n_cols == 1);

  for (uword i = 0; i < 21; ++i)
    {
    REQUIRE( eT(c[i]) == eT(50 - 2 * i) );
    }
  }



TEMPLATE_TEST_CASE("regspace_delta_decr_float", "[regspace]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> a = regspace<Col<eT>>(eT(10.5), eT(-0.5), eT(5.5));

  REQUIRE( a.n_elem == 11 );

  for (uword i = 0; i < 11; ++i)
    {
    REQUIRE( eT(a[i]) == eT(10.5 - i * 0.5) );
    }

  Row<eT> b = regspace<Row<eT>>(eT(10.5), eT(-0.5), eT(5.5));

  REQUIRE( b.n_elem == 11 );

  for (uword i = 0; i < 11; ++i)
    {
    REQUIRE( eT(b[i]) == eT(10.5 - i * 0.5) );
    }

  Mat<eT> c = regspace<Mat<eT>>(eT(10.5), eT(-0.5), eT(5.5));

  REQUIRE( c.n_rows == 11 );
  REQUIRE( c.n_cols == 1 );

  for (uword i = 0; i < 11; ++i)
    {
    REQUIRE( eT(c[i]) == eT(10.5 - i * 0.5) );
    }
  }



TEMPLATE_TEST_CASE("regspace_delta_incr_no_top_match", "[regspace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r = regspace<Row<eT>>(90, 2, 99);

  REQUIRE( r.n_elem == 5 );

  REQUIRE( eT(r[0]) == eT(90) );
  REQUIRE( eT(r[1]) == eT(92) );
  REQUIRE( eT(r[2]) == eT(94) );
  REQUIRE( eT(r[3]) == eT(96) );
  REQUIRE( eT(r[4]) == eT(98) );
  }



TEMPLATE_TEST_CASE("regspace_delta_decr_no_bottom_match", "[regspace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r = regspace<Row<eT>>(100, -2, 91);

  REQUIRE( r.n_elem == 5 );

  REQUIRE( eT(r[0]) == eT(100) );
  REQUIRE( eT(r[1]) == eT(98) );
  REQUIRE( eT(r[2]) == eT(96) );
  REQUIRE( eT(r[3]) == eT(94) );
  REQUIRE( eT(r[4]) == eT(92) );
  }



TEST_CASE("regspace_delta_no_type", "[regspace]")
  {
  if (!coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  vec a = regspace(50, -2, 10);

  REQUIRE( a.n_elem == 21 );

  for (uword i = 0; i < 21; ++i)
    {
    REQUIRE( double(a[i]) == double(50 - 2 * i) );
    }
  }



TEST_CASE("regspace_zero_delta", "[regspace]")
  {
  fvec a = regspace<fvec>(10, 0, 50);

  REQUIRE( a.n_elem == 0 );

  fmat b = regspace<fmat>(10, 0, 50);

  REQUIRE( b.n_elem == 0 );
  }



TEST_CASE("regspace_neg_delta", "[regspace]")
  {
  fvec a = regspace<fvec>(10.5, -1.0, 50.2);

  REQUIRE( a.n_elem == 0 );
  }
