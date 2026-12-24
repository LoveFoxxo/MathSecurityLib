// Copyright 2023 Ryan Curtin (http://www.ratml.org/)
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

TEMPLATE_TEST_CASE("find_nonfinite_basic", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randu<Col<eT>>(100) - eT(0.5);
  x(53) = Datum<eT>::nan;

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");

  REQUIRE( y1.n_elem == 1 );
  REQUIRE( y2.n_elem == 1 );
  REQUIRE( y3.n_elem == 1 );
  REQUIRE( y4.n_elem == 1 );
  REQUIRE( uword(y1[0]) == uword(53) );
  REQUIRE( uword(y2[0]) == uword(53) );
  REQUIRE( uword(y3[0]) == uword(53) );
  REQUIRE( uword(y4[0]) == uword(53) );
  }



TEMPLATE_TEST_CASE("find_nonfinite_basic_2", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randi<Col<eT>>(100, distr_param(-5, 5));
  x(53) = Datum<eT>::nan;
  x(77) = Datum<eT>::inf;

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");

  REQUIRE( y1.n_elem == 2 );
  REQUIRE( y2.n_elem == 2 );
  REQUIRE( y3.n_elem == 2 );
  REQUIRE( y4.n_elem == 2 );
  REQUIRE( uword(y1[0]) == uword(53) );
  REQUIRE( uword(y1[1]) == uword(77) );
  REQUIRE( uword(y2[0]) == uword(53) );
  REQUIRE( uword(y2[1]) == uword(77) );
  REQUIRE( uword(y3[0]) == uword(53) );
  REQUIRE( uword(y3[1]) == uword(77) );
  REQUIRE( uword(y4[0]) == uword(53) );
  REQUIRE( uword(y4[1]) == uword(77) );
  }



// find with 10 nonzeros
TEMPLATE_TEST_CASE("find_nonfinite_10", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randi<Col<eT>>(1000, distr_param(-3, 3));
  x(0) = Datum<eT>::inf;
  x(11) = Datum<eT>::inf;
  x(93) = Datum<eT>::inf;
  x(110) = Datum<eT>::inf;
  x(112) = Datum<eT>::inf;
  x(167) = Datum<eT>::nan;
  x(167) = Datum<eT>::nan;
  x(498) = Datum<eT>::nan;
  x(499) = Datum<eT>::nan;
  x(500) = Datum<eT>::nan;
  x(811) = Datum<eT>::nan;

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");

  REQUIRE( y1.n_elem == 10 );
  REQUIRE( uword(y1[0]) == uword(0) );
  REQUIRE( uword(y1[1]) == uword(11) );
  REQUIRE( uword(y1[2]) == uword(93) );
  REQUIRE( uword(y1[3]) == uword(110) );
  REQUIRE( uword(y1[4]) == uword(112) );
  REQUIRE( uword(y1[5]) == uword(167) );
  REQUIRE( uword(y1[6]) == uword(498) );
  REQUIRE( uword(y1[7]) == uword(499) );
  REQUIRE( uword(y1[8]) == uword(500) );
  REQUIRE( uword(y1[9]) == uword(811) );

  REQUIRE( y2.n_elem == 10 );
  REQUIRE( uword(y2[0]) == uword(0) );
  REQUIRE( uword(y2[1]) == uword(11) );
  REQUIRE( uword(y2[2]) == uword(93) );
  REQUIRE( uword(y2[3]) == uword(110) );
  REQUIRE( uword(y2[4]) == uword(112) );
  REQUIRE( uword(y2[5]) == uword(167) );
  REQUIRE( uword(y2[6]) == uword(498) );
  REQUIRE( uword(y2[7]) == uword(499) );
  REQUIRE( uword(y2[8]) == uword(500) );
  REQUIRE( uword(y2[9]) == uword(811) );

  REQUIRE( y3.n_elem == 10 );
  REQUIRE( uword(y3[0]) == uword(0) );
  REQUIRE( uword(y3[1]) == uword(11) );
  REQUIRE( uword(y3[2]) == uword(93) );
  REQUIRE( uword(y3[3]) == uword(110) );
  REQUIRE( uword(y3[4]) == uword(112) );
  REQUIRE( uword(y3[5]) == uword(167) );
  REQUIRE( uword(y3[6]) == uword(498) );
  REQUIRE( uword(y3[7]) == uword(499) );
  REQUIRE( uword(y3[8]) == uword(500) );
  REQUIRE( uword(y3[9]) == uword(811) );

  REQUIRE( y4.n_elem == 10 );
  REQUIRE( uword(y4[0]) == uword(0) );
  REQUIRE( uword(y4[1]) == uword(11) );
  REQUIRE( uword(y4[2]) == uword(93) );
  REQUIRE( uword(y4[3]) == uword(110) );
  REQUIRE( uword(y4[4]) == uword(112) );
  REQUIRE( uword(y4[5]) == uword(167) );
  REQUIRE( uword(y4[6]) == uword(498) );
  REQUIRE( uword(y4[7]) == uword(499) );
  REQUIRE( uword(y4[8]) == uword(500) );
  REQUIRE( uword(y4[9]) == uword(811) );
  }



// find top 5 of 10 nonzeros
TEMPLATE_TEST_CASE("top_5_nonfinite_values", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randu<Col<eT>>(1000);
  x(0) = Datum<eT>::nan;
  x(11) = Datum<eT>::nan;
  x(93) = Datum<eT>::inf;
  x(110) = Datum<eT>::nan;
  x(112) = Datum<eT>::nan;
  x(167) = Datum<eT>::nan;
  x(498) = Datum<eT>::nan;
  x(499) = Datum<eT>::nan;
  x(500) = Datum<eT>::nan;
  x(811) = Datum<eT>::nan;

  uvec y1 = find_nonfinite(x, 5);
  uvec y2 = find_nonfinite(x, 5, "first");

  REQUIRE( y1.n_elem == 5 );
  REQUIRE( uword(y1[0]) == uword(0) );
  REQUIRE( uword(y1[1]) == uword(11) );
  REQUIRE( uword(y1[2]) == uword(93) );
  REQUIRE( uword(y1[3]) == uword(110) );
  REQUIRE( uword(y1[4]) == uword(112) );

  REQUIRE( y2.n_elem == 5 );
  REQUIRE( uword(y2[0]) == uword(0) );
  REQUIRE( uword(y2[1]) == uword(11) );
  REQUIRE( uword(y2[2]) == uword(93) );
  REQUIRE( uword(y2[3]) == uword(110) );
  REQUIRE( uword(y2[4]) == uword(112) );
  }



// find bottom 5 of 10 nonzeros
TEMPLATE_TEST_CASE("bottom_5_nonfinite_values", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randu<Col<eT>>(1000);
  x(0) = Datum<eT>::nan;
  x(11) = Datum<eT>::nan;
  x(93) = Datum<eT>::inf;
  x(110) = Datum<eT>::nan;
  x(112) = Datum<eT>::nan;
  x(167) = Datum<eT>::nan;
  x(498) = Datum<eT>::nan;
  x(499) = Datum<eT>::nan;
  x(500) = Datum<eT>::nan;
  x(811) = Datum<eT>::nan;

  uvec y = find_nonfinite(x, 5, "last");

  REQUIRE( y.n_elem == 5 );
  REQUIRE( uword(y[0]) == uword(167) );
  REQUIRE( uword(y[1]) == uword(498) );
  REQUIRE( uword(y[2]) == uword(499) );
  REQUIRE( uword(y[3]) == uword(500) );
  REQUIRE( uword(y[4]) == uword(811) );
  }



// find where everything is nonzero
TEMPLATE_TEST_CASE("find_nonfinite_all_nonfinite", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(150);
  x.fill(Datum<eT>::inf);

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");

  REQUIRE( y1.n_elem == x.n_elem );
  REQUIRE( y2.n_elem == x.n_elem );
  REQUIRE( y3.n_elem == x.n_elem );
  REQUIRE( y4.n_elem == x.n_elem );

  uvec lin = linspace<uvec>(0, x.n_elem - 1, x.n_elem);

  REQUIRE( all( y1 == lin ) );
  REQUIRE( all( y2 == lin ) );
  REQUIRE( all( y3 == lin ) );
  REQUIRE( all( y4 == lin ) );
  }



// find where everything except one is nonzero
TEMPLATE_TEST_CASE("find_nonfinite_all_except_one_nonfinite", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(150);
  x.fill(Datum<eT>::nan);
  x(37) = eT(10);

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");

  REQUIRE( y1.n_elem == x.n_elem - 1 );
  REQUIRE( y2.n_elem == x.n_elem - 1 );
  REQUIRE( y3.n_elem == x.n_elem - 1 );
  REQUIRE( y4.n_elem == x.n_elem - 1 );

  uvec lin1 = linspace<uvec>(0, x.n_elem - 1, x.n_elem);
  uvec lin2(lin1.n_elem - 1);
  lin2.subvec(0, 36) = lin1.subvec(0, 36);
  lin2.subvec(37, lin2.n_elem - 1) = lin1.subvec(38, lin1.n_elem - 1);

  REQUIRE( all( y1 == lin2 ) );
  REQUIRE( all( y2 == lin2 ) );
  REQUIRE( all( y3 == lin2 ) );
  REQUIRE( all( y4 == lin2 ) );
  }



// find in empty vector
TEST_CASE("find_nonfinite_empty_vector", "[find_nonfinite]")
  {
  fvec x;

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");

  REQUIRE( y1.n_elem == 0 );
  REQUIRE( y2.n_elem == 0 );
  REQUIRE( y3.n_elem == 0 );
  REQUIRE( y4.n_elem == 0 );
  }



// find in matrix, check column major
TEST_CASE("col_major_find_nonfinite", "[find_nonfinite]")
  {
  fmat x(10, 12);
  x.zeros();

  x(5, 6) = Datum<float>::inf;
  x(3, 1) = Datum<float>::nan;

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");
  uvec y5 = find_nonfinite(x, 2);
  uvec y6 = find_nonfinite(x, 2, "first");
  uvec y7 = find_nonfinite(x, 2, "last");

  REQUIRE( y1.n_elem == 2 );
  REQUIRE( y2.n_elem == 2 );
  REQUIRE( y3.n_elem == 2 );
  REQUIRE( y4.n_elem == 2 );
  REQUIRE( y5.n_elem == 2 );
  REQUIRE( y6.n_elem == 2 );
  REQUIRE( y7.n_elem == 2 );

  REQUIRE( uword(y1[0]) == 13 );
  REQUIRE( uword(y1[1]) == 65 );
  REQUIRE( uword(y2[0]) == 13 );
  REQUIRE( uword(y2[1]) == 65 );
  REQUIRE( uword(y3[0]) == 13 );
  REQUIRE( uword(y3[1]) == 65 );
  REQUIRE( uword(y4[0]) == 13 );
  REQUIRE( uword(y4[1]) == 65 );
  REQUIRE( uword(y5[0]) == 13 );
  REQUIRE( uword(y5[1]) == 65 );
  REQUIRE( uword(y6[0]) == 13 );
  REQUIRE( uword(y6[1]) == 65 );
  REQUIRE( uword(y7[0]) == 13 );
  REQUIRE( uword(y7[1]) == 65 );
  }



// find with k > number of nonzeros
TEMPLATE_TEST_CASE("find_nonfinite_k_greater_than_nonzeros", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randu<Col<eT>>(5000);

  for (uword i = 0; i < 500; ++i)
    {
    x[10 * i] = Datum<eT>::inf;
    }

  uvec y1 = find_nonfinite(x, 600);
  uvec y2 = find_nonfinite(x, 600, "first");
  uvec y3 = find_nonfinite(x, 600, "last");

  REQUIRE( y1.n_elem == 500 );
  REQUIRE( y2.n_elem == 500 );
  REQUIRE( y3.n_elem == 500 );

  uvec lin = 10 * linspace<uvec>(0, 499, 500);

  REQUIRE( all( y1 == lin ) );
  REQUIRE( all( y2 == lin ) );
  REQUIRE( all( y3 == lin ) );
  }



// find inside expression
TEMPLATE_TEST_CASE("find_nonfinite_inside_expression", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randi<Col<eT>>(1000, distr_param(0, 2));
  x(55) = Datum<eT>::inf;
  x(155) = Datum<eT>::inf;
  x(210) = Datum<eT>::inf;
  x(510) = Datum<eT>::inf;
  x(611) = Datum<eT>::inf;
  x(883) = Datum<eT>::inf;

  uvec y_ref = find_nonfinite(x);

  umat y1 = repmat(find_nonfinite(x), 2, 3);
  umat y2 = repmat(find_nonfinite(x, 0), 2, 3);
  umat y3 = repmat(find_nonfinite(x, 0, "first"), 2, 3);
  umat y4 = repmat(find_nonfinite(x, 0, "last"), 2, 3);

  REQUIRE( y1.n_rows == 2 * y_ref.n_rows );
  REQUIRE( y1.n_cols == 3 * y_ref.n_cols );
  REQUIRE( y2.n_rows == 2 * y_ref.n_rows );
  REQUIRE( y2.n_cols == 3 * y_ref.n_cols );
  REQUIRE( y3.n_rows == 2 * y_ref.n_rows );
  REQUIRE( y3.n_cols == 3 * y_ref.n_cols );
  REQUIRE( y4.n_rows == 2 * y_ref.n_rows );
  REQUIRE( y4.n_cols == 3 * y_ref.n_cols );

  umat y_rep_ref = repmat(y_ref, 2, 3);

  REQUIRE( all( all( y1 == y_rep_ref ) ) );
  REQUIRE( all( all( y2 == y_rep_ref ) ) );
  REQUIRE( all( all( y3 == y_rep_ref ) ) );
  REQUIRE( all( all( y4 == y_rep_ref ) ) );
  }



// find in find
TEMPLATE_TEST_CASE("find_nonfinite_inside_find_nonfinite", "[find_nonfinite]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randi<Col<eT>>(1000, distr_param(0, 2));
  x(55) = Datum<eT>::inf;
  x(155) = Datum<eT>::inf;
  x(210) = Datum<eT>::inf;
  x(510) = Datum<eT>::inf;
  x(611) = Datum<eT>::inf;
  x(883) = Datum<eT>::inf;

  uvec z_ref = find_nonfinite(x, 10, "first");

  uvec y1 = find_nonfinite(find_nonfinite(x, 10, "first"));
  uvec y2 = find_nonfinite(find_nonfinite(x, 10, "first"), 0);
  uvec y3 = find_nonfinite(find_nonfinite(x, 10, "first"), 0, "first");
  uvec y4 = find_nonfinite(find_nonfinite(x, 10, "first"), 0, "last");

  uvec y_ref = find_nonfinite(z_ref);

  REQUIRE( y1.n_elem == y_ref.n_elem );
  REQUIRE( y2.n_elem == y_ref.n_elem );
  REQUIRE( y3.n_elem == y_ref.n_elem );
  REQUIRE( y4.n_elem == y_ref.n_elem );

  REQUIRE( all( y1 == y_ref ) );
  REQUIRE( all( y2 == y_ref ) );
  REQUIRE( all( y3 == y_ref ) );
  REQUIRE( all( y4 == y_ref ) );
  }



// invalid direction for find
TEST_CASE("find_nonfinite_invalid_direction", "[find_finite]")
  {
  fvec x;
  uvec y;

  // Suppress error output.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  REQUIRE_THROWS( y = find_nonfinite(x, 0, "hello") );
  REQUIRE_THROWS( y = find_nonfinite(x, 0, "goodbye") );
  REQUIRE_THROWS( y = find_nonfinite(x, 0, "1") );
  REQUIRE_THROWS( y = find_nonfinite(x, 0, "") );

  std::cerr.rdbuf(orig_cerr_buf);
  }



// sanity check on integer types that are always finite
TEMPLATE_TEST_CASE("find_nonfinite_integers", "[find_nonfinite]", COOT_INTEGRAL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randi<Col<eT>>(15000, distr_param(0, 1000));

  uvec y1 = find_nonfinite(x);
  uvec y2 = find_nonfinite(x, 0);
  uvec y3 = find_nonfinite(x, 0, "first");
  uvec y4 = find_nonfinite(x, 0, "last");

  REQUIRE( y1.n_elem == 0 );
  REQUIRE( y2.n_elem == 0 );
  REQUIRE( y3.n_elem == 0 );
  REQUIRE( y4.n_elem == 0 );
  }



TEST_CASE("find_nonfinite_size_computation", "[find_nonfinite]")
  {
  uvec x = randi<uvec>(1000, distr_param(1, 5));

  REQUIRE( size(find_nonfinite(x)).n_rows == 0 );
  }
