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

TEMPLATE_TEST_CASE("replace_1", "[replace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 6);
  x.fill(eT(3));
  x(3, 4) = eT(2);
  x(4, 1) = eT(2);

  Mat<eT> y = replace(x, eT(2), eT(1));

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  for (uword c = 0; c < y.n_cols; ++c)
    {
    for (uword r = 0; r < y.n_rows; ++r)
      {
      if (r == 3 && c == 4)
        {
        REQUIRE( eT(y(r, c)) == eT(1) );
        }
      else if (r == 4 && c == 1)
        {
        REQUIRE( eT(y(r, c)) == eT(1) );
        }
      else
        {
        REQUIRE( eT(y(r, c)) == eT(3) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("replace_nan", "[replace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 6);
  x.fill(Datum<eT>::nan);
  x(3, 4) = eT(2);

  Mat<eT> y(3, 2);
  y.fill(eT(4));

  y = replace(x, Datum<eT>::nan, eT(3));

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );

  for (uword i = 0; i < y.n_elem; ++i)
    {
    if (i == (3 + 4*5))
      {
      REQUIRE( eT(y[i]) == eT(2) );
      }
    else
      {
      REQUIRE( eT(y[i]) == eT(3) );
      }
    }
  }



TEST_CASE("replace_empty", "[replace]")
  {
  fmat x;

  fmat y = replace(x, 3, 4);

  REQUIRE( x.n_elem == 0 );
  REQUIRE( y.n_elem == 0 );
  }



TEMPLATE_TEST_CASE("replace_conv_to", "[replace]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x(5, 6);
  x.fill(eT1(3));
  x(3, 4) = eT1(2);
  x(4, 1) = eT1(2);

  Mat<eT2> y = conv_to<Mat<eT2>>::from(replace(x, eT1(2), eT1(1)));

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  for (uword c = 0; c < y.n_cols; ++c)
    {
    for (uword r = 0; r < y.n_rows; ++r)
      {
      if (r == 3 && c == 4)
        {
        REQUIRE( eT2(y(r, c)) == eT2(1) );
        }
      else if (r == 4 && c == 1)
        {
        REQUIRE( eT2(y(r, c)) == eT2(1) );
        }
      else
        {
        REQUIRE( eT2(y(r, c)) == eT2(3) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("replace_cube_1", "[replace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 6, 7);
  x.fill(eT(3));
  x(3, 4, 2) = eT(2);
  x(4, 1, 4) = eT(2);

  Cube<eT> y = replace(x, eT(2), eT(1));

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_slices == x.n_slices );
  for (uword s = 0; s < y.n_slices; ++s)
    {
    for (uword c = 0; c < y.n_cols; ++c)
      {
      for (uword r = 0; r < y.n_rows; ++r)
        {
        if (r == 3 && c == 4 && s == 2)
          {
          REQUIRE( eT(y(r, c, s)) == eT(1) );
          }
        else if (r == 4 && c == 1 && s == 4)
          {
          REQUIRE( eT(y(r, c, s)) == eT(1) );
          }
        else
          {
          REQUIRE( eT(y(r, c, s)) == eT(3) );
          }
        }
      }
    }
  }



TEMPLATE_TEST_CASE("replace_cube_nan", "[replace]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 6, 4);
  x.fill(Datum<eT>::nan);
  x(3, 4, 1) = eT(2);

  Cube<eT> y;//(3, 2, 1);
  //y.fill(eT(4));

  y = replace(x, Datum<eT>::nan, eT(3));

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_slices == x.n_slices );

  for (uword i = 0; i < y.n_elem; ++i)
    {
    if (i == (3 + 4*5 + 1*5*6))
      {
      REQUIRE( eT(y[i]) == eT(2) );
      }
    else
      {
      REQUIRE( eT(y[i]) == eT(3) );
      }
    }
  }



TEST_CASE("replace_cube_empty", "[replace]")
  {
  fcube x;

  fcube y = replace(x, 3, 4);

  REQUIRE( x.n_elem == 0 );
  REQUIRE( y.n_elem == 0 );
  }



TEMPLATE_TEST_CASE("replace_cube_conv_to", "[replace]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Cube<eT1> x(5, 6, 4);
  x.fill(eT1(3));
  x(3, 4, 0) = eT1(2);
  x(4, 1, 2) = eT1(2);

  Cube<eT2> y = conv_to<Cube<eT2>>::from(replace(x, eT1(2), eT1(1)));

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_slices == x.n_slices );
  for (uword s = 0; s < y.n_slices; ++s)
    {
    for (uword c = 0; c < y.n_cols; ++c)
      {
      for (uword r = 0; r < y.n_rows; ++r)
        {
        if (r == 3 && c == 4 && s == 0)
          {
          REQUIRE( eT2(y(r, c, s)) == eT2(1) );
          }
        else if (r == 4 && c == 1 && s == 2)
          {
          REQUIRE( eT2(y(r, c, s)) == eT2(1) );
          }
        else
          {
          REQUIRE( eT2(y(r, c, s)) == eT2(3) );
          }
        }
      }
    }
  }
