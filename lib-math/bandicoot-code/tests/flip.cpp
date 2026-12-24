// Copyright 2026 Andrew Furey (http://andrew.industries)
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

// fliplr()

TEMPLATE_TEST_CASE("fliplr_basic", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(4, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x(3, 0) = 12;
  x(3, 1) = 13;
  x(3, 2) = 14;
  x(3, 3) = 15;

  Mat<eT> y = fliplr(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( eT(y(0, 0)) == eT(3) );
  REQUIRE( eT(y(0, 1)) == eT(2) );
  REQUIRE( eT(y(0, 2)) == eT(1) );
  REQUIRE( eT(y(0, 3)) == eT(0) );
  REQUIRE( eT(y(1, 0)) == eT(7) );
  REQUIRE( eT(y(1, 1)) == eT(6) );
  REQUIRE( eT(y(1, 2)) == eT(5) );
  REQUIRE( eT(y(1, 3)) == eT(4) );
  REQUIRE( eT(y(2, 0)) == eT(11) );
  REQUIRE( eT(y(2, 1)) == eT(10) );
  REQUIRE( eT(y(2, 2)) == eT(9) );
  REQUIRE( eT(y(2, 3)) == eT(8) );
  REQUIRE( eT(y(3, 0)) == eT(15) );
  REQUIRE( eT(y(3, 1)) == eT(14) );
  REQUIRE( eT(y(3, 2)) == eT(13) );
  REQUIRE( eT(y(3, 3)) == eT(12) );
  }



TEMPLATE_TEST_CASE("fliplr_inplace_basic", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(4, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x(3, 0) = 12;
  x(3, 1) = 13;
  x(3, 2) = 14;
  x(3, 3) = 15;
  x = fliplr(x);

  REQUIRE( x.n_rows == 4 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 16 );

  REQUIRE( eT(x(0, 0)) == eT(3) );
  REQUIRE( eT(x(0, 1)) == eT(2) );
  REQUIRE( eT(x(0, 2)) == eT(1) );
  REQUIRE( eT(x(0, 3)) == eT(0) );
  REQUIRE( eT(x(1, 0)) == eT(7) );
  REQUIRE( eT(x(1, 1)) == eT(6) );
  REQUIRE( eT(x(1, 2)) == eT(5) );
  REQUIRE( eT(x(1, 3)) == eT(4) );
  REQUIRE( eT(x(2, 0)) == eT(11) );
  REQUIRE( eT(x(2, 1)) == eT(10) );
  REQUIRE( eT(x(2, 2)) == eT(9) );
  REQUIRE( eT(x(2, 3)) == eT(8) );
  REQUIRE( eT(x(3, 0)) == eT(15) );
  REQUIRE( eT(x(3, 1)) == eT(14) );
  REQUIRE( eT(x(3, 2)) == eT(13) );
  REQUIRE( eT(x(3, 3)) == eT(12) );
  }

TEMPLATE_TEST_CASE("fliplr_basic_nonsquare", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  Mat<eT> y = fliplr(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( eT(y(0, 0)) == eT(3) );
  REQUIRE( eT(y(0, 1)) == eT(2) );
  REQUIRE( eT(y(0, 2)) == eT(1) );
  REQUIRE( eT(y(0, 3)) == eT(0) );
  REQUIRE( eT(y(1, 0)) == eT(7) );
  REQUIRE( eT(y(1, 1)) == eT(6) );
  REQUIRE( eT(y(1, 2)) == eT(5) );
  REQUIRE( eT(y(1, 3)) == eT(4) );
  REQUIRE( eT(y(2, 0)) == eT(11) );
  REQUIRE( eT(y(2, 1)) == eT(10) );
  REQUIRE( eT(y(2, 2)) == eT(9) );
  REQUIRE( eT(y(2, 3)) == eT(8) );
  }



TEMPLATE_TEST_CASE("fliplr_inplace_basic_nonsquare", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x = fliplr(x);

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 12 );

  REQUIRE( eT(x(0, 0)) == eT(3) );
  REQUIRE( eT(x(0, 1)) == eT(2) );
  REQUIRE( eT(x(0, 2)) == eT(1) );
  REQUIRE( eT(x(0, 3)) == eT(0) );
  REQUIRE( eT(x(1, 0)) == eT(7) );
  REQUIRE( eT(x(1, 1)) == eT(6) );
  REQUIRE( eT(x(1, 2)) == eT(5) );
  REQUIRE( eT(x(1, 3)) == eT(4) );
  REQUIRE( eT(x(2, 0)) == eT(11) );
  REQUIRE( eT(x(2, 1)) == eT(10) );
  REQUIRE( eT(x(2, 2)) == eT(9) );
  REQUIRE( eT(x(2, 3)) == eT(8) );
  }


TEMPLATE_TEST_CASE("fliplr_basic_subview", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  Mat<eT> y = fliplr(x.submat(1, 1, 2, 2));

  REQUIRE( y.n_rows == 2 );
  REQUIRE( y.n_cols == 2 );
  REQUIRE( y.n_elem == 4 );

  REQUIRE( eT(y(0, 0)) == eT(6) );
  REQUIRE( eT(y(0, 1)) == eT(5) );
  REQUIRE( eT(y(1, 0)) == eT(10) );
  REQUIRE( eT(y(1, 1)) == eT(9) );
  }



TEMPLATE_TEST_CASE("fliplr_inplace_basic_subview", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x.submat(1, 1, 2, 2) = fliplr(x.submat(1, 1, 2, 2));

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 12 );

  REQUIRE( eT(x(0, 0)) == eT(0) );
  REQUIRE( eT(x(0, 1)) == eT(1) );
  REQUIRE( eT(x(0, 2)) == eT(2) );
  REQUIRE( eT(x(0, 3)) == eT(3) );

  REQUIRE( eT(x(1, 0)) == eT(4) );
  REQUIRE( eT(x(1, 1)) == eT(6) );
  REQUIRE( eT(x(1, 2)) == eT(5) );
  REQUIRE( eT(x(1, 3)) == eT(7) );

  REQUIRE( eT(x(2, 0)) == eT(8) );
  REQUIRE( eT(x(2, 1)) == eT(10) );
  REQUIRE( eT(x(2, 2)) == eT(9) );
  REQUIRE( eT(x(2, 3)) == eT(11) );
  }


TEMPLATE_TEST_CASE("fliplr_inplace_subview_offset", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x.submat(1, 1, 2, 2) = fliplr(x.submat(0, 0, 1, 1));

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 12 );

  REQUIRE( eT(x(0, 0)) == eT(0) );
  REQUIRE( eT(x(0, 1)) == eT(1) );
  REQUIRE( eT(x(0, 2)) == eT(2) );
  REQUIRE( eT(x(0, 3)) == eT(3) );

  REQUIRE( eT(x(1, 0)) == eT(4) );
  REQUIRE( eT(x(1, 1)) == eT(1) );
  REQUIRE( eT(x(1, 2)) == eT(0) );
  REQUIRE( eT(x(1, 3)) == eT(7) );

  REQUIRE( eT(x(2, 0)) == eT(8) );
  REQUIRE( eT(x(2, 1)) == eT(5) );
  REQUIRE( eT(x(2, 2)) == eT(4) );
  REQUIRE( eT(x(2, 3)) == eT(11) );
  }


TEST_CASE("fliplr_empty", "[flip]")
  {
  fmat x;

  fmat y = fliplr(x);

  REQUIRE( y.n_rows == 0 );
  REQUIRE( y.n_cols == 0 );
  REQUIRE( y.n_elem == 0 );
  }



TEST_CASE("fliplr_empty_inplace", "[flip]")
  {
  fmat x;

  x = fliplr(x);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_elem == 0 );
  }



TEST_CASE("fliplr_one_element", "[flip]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  fmat y = fliplr(x);

  REQUIRE( y.n_rows == 1 );
  REQUIRE( y.n_cols == 1 );
  REQUIRE( y.n_elem == 1 );

  REQUIRE( float(y(0, 0)) == Approx(3.0) );
  }



TEST_CASE("fliplr_one_element_inplace", "[flip]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  x = fliplr(x);

  REQUIRE( x.n_rows == 1 );
  REQUIRE( x.n_cols == 1 );
  REQUIRE( x.n_elem == 1 );

  REQUIRE( float(x(0, 0)) == Approx(3.0) );
  }



TEMPLATE_TEST_CASE("fliplr_big_random", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = fliplr(x);

  REQUIRE( y.n_rows == 1500 );
  REQUIRE( y.n_cols == 1500 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::fliplr(x_cpu);

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("fliplr_big_random_inplace", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x = fliplr(x);

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy = arma::fliplr(x_cpu_copy);

  REQUIRE( arma::approx_equal( x_cpu_copy, x_gpu_to_cpu, "reldiff", (eT) 1e-5 ) );
  }


TEMPLATE_TEST_CASE("fliplr_big_random_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = fliplr(x.submat(10, 10, 103, 103));

  REQUIRE( y.n_rows == 94 );
  REQUIRE( y.n_cols == 94 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::fliplr(x_cpu.submat(10, 10, 103, 103));

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("fliplr_big_random_inplace_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x.submat(1, 1, 1001, 1001) = fliplr(x.submat(15, 15, 1015, 1015));

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy.submat(1, 1, 1001, 1001) = arma::fliplr(x_cpu_copy.submat(15, 15, 1015, 1015));

  REQUIRE( arma::approx_equal( x_gpu_to_cpu, x_cpu_copy, "reldiff", (eT) 1e-5 ) );
  }

TEMPLATE_TEST_CASE("fliplr_in_expr", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(153, 153, distr_param(1, 100));

  Mat<eT> y = repmat(fliplr(x), 3, 2);

  REQUIRE( y.n_rows == x.n_rows * 3 );
  REQUIRE( y.n_cols == x.n_cols * 2 );

  Mat<eT> z = fliplr(x);
  Mat<eT> y_ref = repmat(z, 3, 2);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("expr_in_fliplr", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(20, 40, distr_param(1, 100));

  Mat<eT> y = fliplr(repmat(x, 2, 1).t() + 4);

  REQUIRE( y.n_rows == x.n_cols );
  REQUIRE( y.n_cols == x.n_cols );

  Mat<eT> z = repmat(x, 2, 1).t() + 4;
  Mat<eT> y_ref = fliplr(z);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }


TEST_CASE("fliplr_zero_rows", "[flip]")
  {
  fmat x(0, 5);
  fmat y;

  REQUIRE_NOTHROW( y = fliplr(x) );

  }

TEST_CASE("fliplr_zero_cols", "[flip]")
  {
  fmat x(5, 0);
  fmat y;

  REQUIRE_NOTHROW( y = fliplr(x) );
  }


// flipud()

TEMPLATE_TEST_CASE("flipud_basic", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(4, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x(3, 0) = 12;
  x(3, 1) = 13;
  x(3, 2) = 14;
  x(3, 3) = 15;

  Mat<eT> y = flipud(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( eT(y(0, 0)) == eT(12) );
  REQUIRE( eT(y(0, 1)) == eT(13) );
  REQUIRE( eT(y(0, 2)) == eT(14) );
  REQUIRE( eT(y(0, 3)) == eT(15) );
  REQUIRE( eT(y(1, 0)) == eT(8) );
  REQUIRE( eT(y(1, 1)) == eT(9) );
  REQUIRE( eT(y(1, 2)) == eT(10) );
  REQUIRE( eT(y(1, 3)) == eT(11) );
  REQUIRE( eT(y(2, 0)) == eT(4) );
  REQUIRE( eT(y(2, 1)) == eT(5) );
  REQUIRE( eT(y(2, 2)) == eT(6) );
  REQUIRE( eT(y(2, 3)) == eT(7) );
  REQUIRE( eT(y(3, 0)) == eT(0) );
  REQUIRE( eT(y(3, 1)) == eT(1) );
  REQUIRE( eT(y(3, 2)) == eT(2) );
  REQUIRE( eT(y(3, 3)) == eT(3) );
  }



TEMPLATE_TEST_CASE("flipud_inplace_basic", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(4, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x(3, 0) = 12;
  x(3, 1) = 13;
  x(3, 2) = 14;
  x(3, 3) = 15;
  x = flipud(x);

  REQUIRE( x.n_rows == 4 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 16 );

  REQUIRE( eT(x(0, 0)) == eT(12) );
  REQUIRE( eT(x(0, 1)) == eT(13) );
  REQUIRE( eT(x(0, 2)) == eT(14) );
  REQUIRE( eT(x(0, 3)) == eT(15) );
  REQUIRE( eT(x(1, 0)) == eT(8) );
  REQUIRE( eT(x(1, 1)) == eT(9) );
  REQUIRE( eT(x(1, 2)) == eT(10) );
  REQUIRE( eT(x(1, 3)) == eT(11) );
  REQUIRE( eT(x(2, 0)) == eT(4) );
  REQUIRE( eT(x(2, 1)) == eT(5) );
  REQUIRE( eT(x(2, 2)) == eT(6) );
  REQUIRE( eT(x(2, 3)) == eT(7) );
  REQUIRE( eT(x(3, 0)) == eT(0) );
  REQUIRE( eT(x(3, 1)) == eT(1) );
  REQUIRE( eT(x(3, 2)) == eT(2) );
  REQUIRE( eT(x(3, 3)) == eT(3) );

  }

TEMPLATE_TEST_CASE("flipud_basic_nonsquare", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  Mat<eT> y = flipud(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( eT(y(0, 0)) == eT(8) );
  REQUIRE( eT(y(0, 1)) == eT(9) );
  REQUIRE( eT(y(0, 2)) == eT(10) );
  REQUIRE( eT(y(0, 3)) == eT(11) );
  REQUIRE( eT(y(1, 0)) == eT(4) );
  REQUIRE( eT(y(1, 1)) == eT(5) );
  REQUIRE( eT(y(1, 2)) == eT(6) );
  REQUIRE( eT(y(1, 3)) == eT(7) );
  REQUIRE( eT(y(2, 0)) == eT(0) );
  REQUIRE( eT(y(2, 1)) == eT(1) );
  REQUIRE( eT(y(2, 2)) == eT(2) );
  REQUIRE( eT(y(2, 3)) == eT(3) );
  }



TEMPLATE_TEST_CASE("flipud_inplace_basic_nonsquare", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x = flipud(x);

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 12 );

  REQUIRE( eT(x(0, 0)) == eT(8) );
  REQUIRE( eT(x(0, 1)) == eT(9) );
  REQUIRE( eT(x(0, 2)) == eT(10) );
  REQUIRE( eT(x(0, 3)) == eT(11) );
  REQUIRE( eT(x(1, 0)) == eT(4) );
  REQUIRE( eT(x(1, 1)) == eT(5) );
  REQUIRE( eT(x(1, 2)) == eT(6) );
  REQUIRE( eT(x(1, 3)) == eT(7) );
  REQUIRE( eT(x(2, 0)) == eT(0) );
  REQUIRE( eT(x(2, 1)) == eT(1) );
  REQUIRE( eT(x(2, 2)) == eT(2) );
  REQUIRE( eT(x(2, 3)) == eT(3) );
  }


TEMPLATE_TEST_CASE("flipud_basic_subview", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  Mat<eT> y = flipud(x.submat(1, 1, 2, 2));

  REQUIRE( y.n_rows == 2 );
  REQUIRE( y.n_cols == 2 );
  REQUIRE( y.n_elem == 4 );

  REQUIRE( eT(y(0, 0)) == eT(9) );
  REQUIRE( eT(y(0, 1)) == eT(10) );
  REQUIRE( eT(y(1, 0)) == eT(5) );
  REQUIRE( eT(y(1, 1)) == eT(6) );
  }



TEMPLATE_TEST_CASE("flipud_inplace_basic_subview", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x.submat(1, 1, 2, 2) = flipud(x.submat(1, 1, 2, 2));

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 12 );

  REQUIRE( eT(x(0, 0)) == eT(0) );
  REQUIRE( eT(x(0, 1)) == eT(1) );
  REQUIRE( eT(x(0, 2)) == eT(2) );
  REQUIRE( eT(x(0, 3)) == eT(3) );

  REQUIRE( eT(x(1, 0)) == eT(4) );
  REQUIRE( eT(x(1, 1)) == eT(9) );
  REQUIRE( eT(x(1, 2)) == eT(10) );
  REQUIRE( eT(x(1, 3)) == eT(7) );

  REQUIRE( eT(x(2, 0)) == eT(8) );
  REQUIRE( eT(x(2, 1)) == eT(5) );
  REQUIRE( eT(x(2, 2)) == eT(6) );
  REQUIRE( eT(x(2, 3)) == eT(11) );
  }


TEMPLATE_TEST_CASE("flipud_inplace_subview_offset", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(3, 4);
  x(0, 0) = 0;
  x(0, 1) = 1;
  x(0, 2) = 2;
  x(0, 3) = 3;

  x(1, 0) = 4;
  x(1, 1) = 5;
  x(1, 2) = 6;
  x(1, 3) = 7;

  x(2, 0) = 8;
  x(2, 1) = 9;
  x(2, 2) = 10;
  x(2, 3) = 11;

  x.submat(1, 1, 2, 2) = flipud(x.submat(0, 0, 1, 1));

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 12 );

  REQUIRE( eT(x(0, 0)) == eT(0) );
  REQUIRE( eT(x(0, 1)) == eT(1) );
  REQUIRE( eT(x(0, 2)) == eT(2) );
  REQUIRE( eT(x(0, 3)) == eT(3) );

  REQUIRE( eT(x(1, 0)) == eT(4) );
  REQUIRE( eT(x(1, 1)) == eT(4) );
  REQUIRE( eT(x(1, 2)) == eT(5) );
  REQUIRE( eT(x(1, 3)) == eT(7) );

  REQUIRE( eT(x(2, 0)) == eT(8) );
  REQUIRE( eT(x(2, 1)) == eT(0) );
  REQUIRE( eT(x(2, 2)) == eT(1) );
  REQUIRE( eT(x(2, 3)) == eT(11) );
  }


TEST_CASE("flipud_empty", "[flip]")
  {
  fmat x;

  fmat y = flipud(x);

  REQUIRE( y.n_rows == 0 );
  REQUIRE( y.n_cols == 0 );
  REQUIRE( y.n_elem == 0 );
  }



TEST_CASE("flipud_empty_inplace", "[flip]")
  {
  fmat x;

  x = flipud(x);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_elem == 0 );
  }



TEST_CASE("flipud_one_element", "[flip]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  fmat y = flipud(x);

  REQUIRE( y.n_rows == 1 );
  REQUIRE( y.n_cols == 1 );
  REQUIRE( y.n_elem == 1 );

  REQUIRE( float(y(0, 0)) == Approx(3.0) );
  }



TEST_CASE("flipud_one_element_inplace", "[flip]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  x = flipud(x);

  REQUIRE( x.n_rows == 1 );
  REQUIRE( x.n_cols == 1 );
  REQUIRE( x.n_elem == 1 );

  REQUIRE( float(x(0, 0)) == Approx(3.0) );
  }



TEMPLATE_TEST_CASE("flipud_big_random", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = flipud(x);

  REQUIRE( y.n_rows == 1500 );
  REQUIRE( y.n_cols == 1500 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::flipud(x_cpu);

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("flipud_big_random_inplace", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x = flipud(x);

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy = arma::flipud(x_cpu_copy);

  REQUIRE( arma::approx_equal( x_cpu_copy, x_gpu_to_cpu, "reldiff", (eT) 1e-5 ) );
  }


TEMPLATE_TEST_CASE("flipud_big_random_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = flipud(x.submat(10, 10, 103, 103));

  REQUIRE( y.n_rows == 94 );
  REQUIRE( y.n_cols == 94 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::flipud(x_cpu.submat(10, 10, 103, 103));

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("flipud_big_random_inplace_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x.submat(1, 1, 1001, 1001) = flipud(x.submat(15, 15, 1015, 1015));

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy.submat(1, 1, 1001, 1001) = arma::flipud(x_cpu_copy.submat(15, 15, 1015, 1015));

  REQUIRE( arma::approx_equal( x_gpu_to_cpu, x_cpu_copy, "reldiff", (eT) 1e-5 ) );
  }

TEMPLATE_TEST_CASE("flipud_in_expr", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(153, 153, distr_param(1, 100));

  Mat<eT> y = repmat(flipud(x), 3, 2);

  REQUIRE( y.n_rows == x.n_rows * 3 );
  REQUIRE( y.n_cols == x.n_cols * 2 );

  Mat<eT> z = flipud(x);
  Mat<eT> y_ref = repmat(z, 3, 2);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("expr_in_flipud", "[flip]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(20, 40, distr_param(1, 100));

  Mat<eT> y = flipud(repmat(x, 2, 1).t() + 4);

  REQUIRE( y.n_rows == x.n_cols );
  REQUIRE( y.n_cols == x.n_cols );

  Mat<eT> z = repmat(x, 2, 1).t() + 4;
  Mat<eT> y_ref = flipud(z);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }


TEST_CASE("flipud_zero_rows", "[flip]")
  {
  fmat x(0, 5);
  fmat y;

  REQUIRE_NOTHROW( y = flipud(x) );

  }

TEST_CASE("flipud_zero_cols", "[flip]")
  {
  fmat x(5, 0);
  fmat y;

  REQUIRE_NOTHROW( y = flipud(x) );
  }



TEMPLATE_TEST_CASE("fliplr_flipud_big_random", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = fliplr(flipud(x));

  REQUIRE( y.n_rows == 1500 );
  REQUIRE( y.n_cols == 1500 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::fliplr(arma::flipud(x_cpu));

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("fliplr_flipud_big_random_inplace", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x = fliplr(flipud(x));

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy = arma::fliplr(arma::flipud(x_cpu_copy));

  REQUIRE( arma::approx_equal( x_cpu_copy, x_gpu_to_cpu, "reldiff", (eT) 1e-5 ) );
  }


TEMPLATE_TEST_CASE("fliplr_flipud_big_random_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = fliplr(flipud(x.submat(10, 10, 103, 103)));

  REQUIRE( y.n_rows == 94 );
  REQUIRE( y.n_cols == 94 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::fliplr(arma::flipud(x_cpu.submat(10, 10, 103, 103)));

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("fliplr_flipud_big_random_inplace_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x.submat(1, 1, 1001, 1001) = fliplr(flipud(x.submat(15, 15, 1015, 1015)));

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy.submat(1, 1, 1001, 1001) = arma::fliplr(arma::flipud(x_cpu_copy.submat(15, 15, 1015, 1015)));

  REQUIRE( arma::approx_equal( x_gpu_to_cpu, x_cpu_copy, "reldiff", (eT) 1e-5 ) );
  }


TEMPLATE_TEST_CASE("flipud_fliplr_big_random", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = flipud(fliplr(x));

  REQUIRE( y.n_rows == 1500 );
  REQUIRE( y.n_cols == 1500 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::flipud(arma::fliplr(x_cpu));

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("flipud_fliplr_big_random_inplace", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x = flipud(fliplr(x));

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy = arma::flipud(arma::fliplr(x_cpu_copy));

  REQUIRE( arma::approx_equal( x_cpu_copy, x_gpu_to_cpu, "reldiff", (eT) 1e-5 ) );
  }


TEMPLATE_TEST_CASE("flipud_fliplr_big_random_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = flipud(fliplr(x.submat(10, 10, 103, 103)));

  REQUIRE( y.n_rows == 94 );
  REQUIRE( y.n_cols == 94 );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_cpu(y);
  arma::Mat<eT> y_ref_cpu = arma::flipud(arma::fliplr(x_cpu.submat(10, 10, 103, 103)));

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("flipud_fliplr_big_random_inplace_subview", "[flip]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  arma::Mat<eT> x_cpu_copy = arma::Mat<eT>(x);

  x.submat(1, 1, 1001, 1001) = flipud(fliplr(x.submat(15, 15, 1015, 1015)));

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_gpu_to_cpu = arma::Mat<eT>(x);
  x_cpu_copy.submat(1, 1, 1001, 1001) = arma::flipud(arma::fliplr(x_cpu_copy.submat(15, 15, 1015, 1015)));

  REQUIRE( arma::approx_equal( x_gpu_to_cpu, x_cpu_copy, "reldiff", (eT) 1e-5 ) );
  }
