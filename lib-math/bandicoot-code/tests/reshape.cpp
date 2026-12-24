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
#include "test_function_tools.hpp"

using namespace coot;

TEMPLATE_TEST_CASE("reshape_same_size", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> y = reshape(x, 15, 60);

  REQUIRE( y.n_rows == 15 );
  REQUIRE( y.n_cols == 60 );
  REQUIRE( y.n_elem == 900 );

  REQUIRE( approx_equal( vectorise(x), vectorise(y), "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_smaller", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> y = reshape(x, 15, 30);

  REQUIRE( y.n_rows == 15 );
  REQUIRE( y.n_cols == 30 );
  REQUIRE( y.n_elem == 450 );

  Col<eT> x_vec = vectorise(x);
  Col<eT> y_vec = vectorise(y);

  REQUIRE( approx_equal( x_vec.subvec(0, 449), y_vec, "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_larger", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> y = reshape(x, 15, 70);

  REQUIRE( y.n_rows == 15 );
  REQUIRE( y.n_cols == 70 );
  REQUIRE( y.n_elem == 1050 );

  Col<eT> x_vec = vectorise(x);
  Col<eT> y_vec = vectorise(y);

  REQUIRE( approx_equal( x_vec, y_vec.subvec(0, 899), "absdiff", eT(1e-5) ) );
  REQUIRE( max( abs( y_vec.subvec(900, 1049) ) ) == Approx(eT(0)).margin(1e-5) );
  }



TEMPLATE_TEST_CASE("reshape_alias_same_size", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x1 = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> x2 = x1;
  Mat<eT> x_orig = x1;

  x1 = reshape(x1, 15, 60);
  x2.reshape(15, 60);

  REQUIRE( x1.n_rows == 15 );
  REQUIRE( x1.n_cols == 60 );
  REQUIRE( x1.n_elem == 900 );
  REQUIRE( x2.n_rows == 15 );
  REQUIRE( x2.n_cols == 60 );
  REQUIRE( x2.n_elem == 900 );

  REQUIRE( approx_equal( vectorise(x1), vectorise(x_orig), "absdiff", eT(1e-5) ) );
  REQUIRE( approx_equal( vectorise(x2), vectorise(x_orig), "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_alias_smaller", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x1 = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> x2 = x1;
  Mat<eT> x_orig = x1;

  x1 = reshape(x1, 15, 30);
  x2.reshape(15, 30);

  REQUIRE( x1.n_rows == 15 );
  REQUIRE( x1.n_cols == 30 );
  REQUIRE( x1.n_elem == 450 );
  REQUIRE( x2.n_rows == 15 );
  REQUIRE( x2.n_cols == 30 );
  REQUIRE( x2.n_elem == 450 );

  Col<eT> x_orig_vec = vectorise(x_orig);
  Col<eT> x1_vec = vectorise(x1);
  Col<eT> x2_vec = vectorise(x2);

  REQUIRE( approx_equal( x1_vec, x_orig_vec.subvec(0, 449), "absdiff", eT(1e-5)) );
  REQUIRE( approx_equal( x2_vec, x_orig_vec.subvec(0, 449), "absdiff", eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("reshape_alias_larger", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x1 = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> x2 = x1;
  Mat<eT> x_orig = x1;

  x1 = reshape(x1, 15, 70);
  x2.reshape(15, 70);

  REQUIRE( x1.n_rows == 15 );
  REQUIRE( x1.n_cols == 70 );
  REQUIRE( x1.n_elem == 1050 );
  REQUIRE( x2.n_rows == 15 );
  REQUIRE( x2.n_cols == 70 );
  REQUIRE( x2.n_elem == 1050 );

  Col<eT> x1_vec = vectorise(x1);
  Col<eT> x2_vec = vectorise(x2);
  Col<eT> x_orig_vec = vectorise(x_orig);

  REQUIRE( approx_equal( x1_vec.subvec(0, 899), x_orig_vec, "absdiff", eT(1e-5)) );
  REQUIRE( max( abs( x1_vec.subvec(900, 1049) ) ) == Approx(eT(0)).margin(1e-5) );
  REQUIRE( approx_equal( x2_vec.subvec(0, 899), x_orig_vec, "absdiff", eT(1e-5)) );
  REQUIRE( max( abs( x2_vec.subvec(900, 1049) ) ) == Approx(eT(0)).margin(1e-5) );
  }



TEMPLATE_TEST_CASE("reshape_subview_same_size", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> y = reshape(x.submat(5, 5, 24, 24), 10, 40);

  REQUIRE( y.n_rows == 10 );
  REQUIRE( y.n_cols == 40 );
  REQUIRE( y.n_elem == 400 );

  Mat<eT> xs = x.submat(5, 5, 24, 24);

  REQUIRE( approx_equal( vectorise(xs), vectorise(y), "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_subview_smaller", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> y = reshape(x.submat(5, 5, 24, 24), 10, 20);

  REQUIRE( y.n_rows == 10 );
  REQUIRE( y.n_cols == 20 );
  REQUIRE( y.n_elem == 200 );

  Mat<eT> xs = x.submat(5, 5, 24, 24);

  Col<eT> xs_vec = vectorise(xs);
  Col<eT> y_vec = vectorise(y);

  REQUIRE( approx_equal( xs_vec.subvec(0, 199), y_vec, "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_subview_larger", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> y = reshape(x.submat(5, 5, 24, 24), 10, 50);

  REQUIRE( y.n_rows == 10 );
  REQUIRE( y.n_cols == 50 );
  REQUIRE( y.n_elem == 500 );

  Mat<eT> xs = x.submat(5, 5, 24, 24);

  Col<eT> xs_vec = vectorise(xs);
  Col<eT> y_vec = vectorise(y);

  REQUIRE( approx_equal( xs_vec, y_vec.subvec(0, 399), "absdiff", eT(1e-5) ) );
  REQUIRE( max( abs( y_vec.subvec(400, 499) ) ) == Approx(eT(0)).margin(1e-5) );
  }



TEMPLATE_TEST_CASE("reshape_alias_subview_same_size", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> x_orig = x;
  x = reshape(x.submat(5, 5, 24, 24), 10, 40);

  REQUIRE( x.n_rows == 10 );
  REQUIRE( x.n_cols == 40 );
  REQUIRE( x.n_elem == 400 );

  Mat<eT> xs = x_orig.submat(5, 5, 24, 24);

  REQUIRE( approx_equal( vectorise(xs), vectorise(x), "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_alias_subview_smaller", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> x_orig = x;
  x = reshape(x.submat(5, 5, 24, 24), 10, 20);

  REQUIRE( x.n_rows == 10 );
  REQUIRE( x.n_cols == 20 );
  REQUIRE( x.n_elem == 200 );

  Mat<eT> xs = x_orig.submat(5, 5, 24, 24);

  Col<eT> xs_vec = vectorise(xs);
  Col<eT> x_vec = vectorise(x);

  REQUIRE( approx_equal( xs_vec.subvec(0, 199), x_vec, "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_alias_subview_larger", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(30, 30, distr_param(10, 20));
  Mat<eT> x_orig = x;
  x = reshape(x.submat(5, 5, 24, 24), 10, 50);

  REQUIRE( x.n_rows == 10 );
  REQUIRE( x.n_cols == 50 );
  REQUIRE( x.n_elem == 500 );

  Mat<eT> xs = x_orig.submat(5, 5, 24, 24);

  Col<eT> xs_vec = vectorise(xs);
  Col<eT> x_vec = vectorise(x);

  REQUIRE( approx_equal( xs_vec, x_vec.subvec(0, 399), "absdiff", eT(1e-5) ) );
  REQUIRE( max( abs( x_vec.subvec(400, 499) ) ) == Approx(eT(0)).margin(1e-5) );
  }



TEMPLATE_TEST_CASE("reshape_from_empty", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x;
  Mat<eT> y = reshape(x, 10, 10);

  REQUIRE( y.n_rows == 10 );
  REQUIRE( y.n_cols == 10 );
  REQUIRE( y.n_elem == 100 );

  REQUIRE( max(max(abs(y))) == Approx(eT(0)).margin(1e-5) );
  }



TEMPLATE_TEST_CASE("reshape_to_empty", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(20, 20, distr_param(10, 20));
  Mat<eT> y = reshape(x, 0, 0);
  x.reshape(0, 2);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 2 );
  REQUIRE( x.n_elem == 0 );
  REQUIRE( y.n_rows == 0 );
  REQUIRE( y.n_cols == 0 );
  REQUIRE( y.n_elem == 0 );
  }



TEMPLATE_TEST_CASE("reshape_op", "[reshape]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(20, 10, distr_param(10, 20));
  Mat<eT> op_res = (trans(x) * 3 + 4);

  Mat<eT> y = reshape(trans(x) * 3 + 4, 8, 9);

  REQUIRE( y.n_rows == 8 );
  REQUIRE( y.n_cols == 9 );
  REQUIRE( y.n_elem == 72 );

  Col<eT> op_res_vec = vectorise(op_res);

  REQUIRE( approx_equal( vectorise(y), op_res_vec.subvec(0, 71), "absdiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("reshape_conv_to", "[reshape]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x = randi<Mat<eT1>>(5, 5, distr_param(10, 20));

  Mat<eT2> y1 = reshape(conv_to<Mat<eT2>>::from(x), 6, 7);
  Mat<eT2> y2 = conv_to<Mat<eT2>>::from(reshape(x, 6, 7));

  REQUIRE( y1.n_rows == 6 );
  REQUIRE( y1.n_cols == 7 );
  REQUIRE( y1.n_elem == 42 );
  REQUIRE( y2.n_rows == 6 );
  REQUIRE( y2.n_cols == 7 );
  REQUIRE( y2.n_elem == 42 );

  Mat<eT2> x_conv = conv_to<Mat<eT2>>::from(x);

  Col<eT2> x_conv_vec = vectorise(x_conv);
  Col<eT2> y1_vec = vectorise(y1);
  Col<eT2> y2_vec = vectorise(y2);

  REQUIRE( approx_equal( y1_vec.subvec(0, 24), x_conv_vec, "absdiff", eT2(1e-5) ) );
  REQUIRE( max( abs( y1_vec.subvec(25, 41) ) ) == eT2(0) );
  REQUIRE( approx_equal( y2_vec.subvec(0, 24), x_conv_vec, "absdiff", eT2(1e-5) ) );
  REQUIRE( max( abs( y2_vec.subvec(25, 41) ) ) == eT2(0) );
  }



TEST_CASE("member_reshape_sizemat", "[reshape]")
  {
  fmat A(10, 10);
  A.randu();

  fmat B(100, 1);
  B.randu();

  B.reshape(size(A));

  REQUIRE( B.n_rows == A.n_rows );
  REQUIRE( B.n_cols == A.n_cols );
  }
