// Copyright 2022 Ryan Curtin (http://www.ratml.org/)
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

// symmatu()

TEMPLATE_TEST_CASE("symmatu_basic", "[symmat]", COOT_ALL_TEST_TYPES)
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
  x(1, 1) = 4;
  x(1, 2) = 5;
  x(1, 3) = 6;
  x(2, 2) = 7;
  x(2, 3) = 8;
  x(3, 3) = 9;

  Mat<eT> y = symmatu(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( eT(y(0, 0)) == eT(0) );
  REQUIRE( eT(y(1, 0)) == eT(1) );
  REQUIRE( eT(y(2, 0)) == eT(2) );
  REQUIRE( eT(y(3, 0)) == eT(3) );
  REQUIRE( eT(y(0, 1)) == eT(1) );
  REQUIRE( eT(y(1, 1)) == eT(4) );
  REQUIRE( eT(y(2, 1)) == eT(5) );
  REQUIRE( eT(y(3, 1)) == eT(6) );
  REQUIRE( eT(y(0, 2)) == eT(2) );
  REQUIRE( eT(y(1, 2)) == eT(5) );
  REQUIRE( eT(y(2, 2)) == eT(7) );
  REQUIRE( eT(y(3, 2)) == eT(8) );
  REQUIRE( eT(y(0, 3)) == eT(3) );
  REQUIRE( eT(y(1, 3)) == eT(6) );
  REQUIRE( eT(y(2, 3)) == eT(8) );
  REQUIRE( eT(y(3, 3)) == eT(9) );
  }



TEMPLATE_TEST_CASE("symmatu_inplace_basic", "[symmat]", COOT_ALL_TEST_TYPES)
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
  x(1, 1) = 4;
  x(1, 2) = 5;
  x(1, 3) = 6;
  x(2, 2) = 7;
  x(2, 3) = 8;
  x(3, 3) = 9;

  x = symmatu(x);

  REQUIRE( x.n_rows == 4 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 16 );

  REQUIRE( eT(x(0, 0)) == eT(0) );
  REQUIRE( eT(x(1, 0)) == eT(1) );
  REQUIRE( eT(x(2, 0)) == eT(2) );
  REQUIRE( eT(x(3, 0)) == eT(3) );
  REQUIRE( eT(x(0, 1)) == eT(1) );
  REQUIRE( eT(x(1, 1)) == eT(4) );
  REQUIRE( eT(x(2, 1)) == eT(5) );
  REQUIRE( eT(x(3, 1)) == eT(6) );
  REQUIRE( eT(x(0, 2)) == eT(2) );
  REQUIRE( eT(x(1, 2)) == eT(5) );
  REQUIRE( eT(x(2, 2)) == eT(7) );
  REQUIRE( eT(x(3, 2)) == eT(8) );
  REQUIRE( eT(x(0, 3)) == eT(3) );
  REQUIRE( eT(x(1, 3)) == eT(6) );
  REQUIRE( eT(x(2, 3)) == eT(8) );
  REQUIRE( eT(x(3, 3)) == eT(9) );

  }



TEST_CASE("symmatu_empty", "[symmat]")
  {
  fmat x;

  fmat y = symmatu(x);

  REQUIRE( y.n_rows == 0 );
  REQUIRE( y.n_cols == 0 );
  REQUIRE( y.n_elem == 0 );
  }



TEST_CASE("symmatu_empty_inplace", "[symmat]")
  {
  fmat x;

  x = symmatu(x);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_elem == 0 );
  }



TEST_CASE("symmatu_one_element", "[symmat]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  fmat y = symmatu(x);

  REQUIRE( y.n_rows == 1 );
  REQUIRE( y.n_cols == 1 );
  REQUIRE( y.n_elem == 1 );

  REQUIRE( float(y(0, 0)) == Approx(3.0) );
  }



TEST_CASE("symmatu_one_element_inplace", "[symmat]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  x = symmatu(x);

  REQUIRE( x.n_rows == 1 );
  REQUIRE( x.n_cols == 1 );
  REQUIRE( x.n_elem == 1 );

  REQUIRE( float(x(0, 0)) == Approx(3.0) );
  }



TEMPLATE_TEST_CASE("symmatu_big_random", "[symmat]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = symmatu(x, false /* ignored parameter */);

  REQUIRE( y.n_rows == 1500 );
  REQUIRE( y.n_cols == 1500 );

  arma::Mat<eT> y_cpu(y);

  REQUIRE( y_cpu.is_symmetric() );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_ref_cpu = arma::symmatu(x_cpu);

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("symmatu_big_random_inplace", "[symmat]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  Mat<eT> x_ref(x);

  x = symmatu(x);

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_cpu(x);

  REQUIRE( x_cpu.is_symmetric() );

  arma::Mat<eT> x_ref_cpu(x);
  arma::Mat<eT> x_symm_ref_cpu = arma::symmatu(x_cpu);

  REQUIRE( arma::approx_equal( x_cpu, x_symm_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("symmatu_in_expr", "[symmat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(153, 153, distr_param(1, 100));

  Mat<eT> y = repmat(symmatu(x), 3, 2);

  REQUIRE( y.n_rows == x.n_rows * 3 );
  REQUIRE( y.n_cols == x.n_cols * 2 );

  Mat<eT> z = symmatu(x);
  Mat<eT> y_ref = repmat(z, 3, 2);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("expr_in_symmatu", "[symmat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(20, 40, distr_param(1, 100));

  Mat<eT> y = symmatu(repmat(x, 2, 1).t() + 4);

  REQUIRE( y.n_rows == x.n_cols );
  REQUIRE( y.n_cols == x.n_cols );

  Mat<eT> z = repmat(x, 2, 1).t() + 4;
  Mat<eT> y_ref = symmatu(z);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("symmatu_conv_to_1", "[symmat]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x = randi<Mat<eT1>>(65, 65, distr_param(1, 10));
  Mat<eT2> y = symmatu(conv_to<Mat<eT2>>::from(x));

  Mat<eT2> x_conv = conv_to<Mat<eT2>>::from(x);
  Mat<eT2> y_ref = symmatu(x_conv);

  REQUIRE( y.n_rows == y_ref.n_rows );
  REQUIRE( y.n_cols == y_ref.n_cols );

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT2(1e-5) ) );
  }



TEMPLATE_TEST_CASE("symmatu_conv_to_2", "[symmat]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x = randi<Mat<eT1>>(65, 65, distr_param(1, 10));
  Mat<eT2> y = conv_to<Mat<eT2>>::from(symmatu(x));

  Mat<eT1> x_sym = symmatu(x);
  Mat<eT2> y_ref = conv_to<Mat<eT2>>::from(x_sym);

  REQUIRE( y.n_rows == y_ref.n_rows );
  REQUIRE( y.n_cols == y_ref.n_cols );

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT2(1e-5) ) );
  }



TEST_CASE("symmatu_nonsquare_matrix_1", "[symmat]")
  {
  fmat x(5, 6);
  x.zeros();
  fmat y;

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  REQUIRE_THROWS( y = symmatu(x) );
  REQUIRE_THROWS( y = symmatu(x, false) );
  REQUIRE_THROWS( x = symmatu(x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



TEST_CASE("symmatu_nonsquare_matrix_2", "[symmat]")
  {
  fmat x(5, 0);
  x.zeros();
  fmat y;

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  REQUIRE_THROWS( y = symmatu(x) );
  REQUIRE_THROWS( y = symmatu(x, false) );
  REQUIRE_THROWS( x = symmatu(x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



TEST_CASE("symmatu_nonsquare_matrix_3", "[symmat]")
  {
  fmat x(0, 5);
  x.zeros();
  fmat y;

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  REQUIRE_THROWS( y = symmatu(x) );
  REQUIRE_THROWS( y = symmatu(x, false) );
  REQUIRE_THROWS( x = symmatu(x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



// symmatl()

TEMPLATE_TEST_CASE("symmatl_basic", "[symmat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(4, 4);
  x(0, 0) = 0;
  x(1, 0) = 1;
  x(2, 0) = 2;
  x(3, 0) = 3;
  x(1, 1) = 4;
  x(2, 1) = 5;
  x(3, 1) = 6;
  x(2, 2) = 7;
  x(3, 2) = 8;
  x(3, 3) = 9;

  Mat<eT> y = symmatl(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( eT(y(0, 0)) == eT(0) );
  REQUIRE( eT(y(1, 0)) == eT(1) );
  REQUIRE( eT(y(2, 0)) == eT(2) );
  REQUIRE( eT(y(3, 0)) == eT(3) );
  REQUIRE( eT(y(0, 1)) == eT(1) );
  REQUIRE( eT(y(1, 1)) == eT(4) );
  REQUIRE( eT(y(2, 1)) == eT(5) );
  REQUIRE( eT(y(3, 1)) == eT(6) );
  REQUIRE( eT(y(0, 2)) == eT(2) );
  REQUIRE( eT(y(1, 2)) == eT(5) );
  REQUIRE( eT(y(2, 2)) == eT(7) );
  REQUIRE( eT(y(3, 2)) == eT(8) );
  REQUIRE( eT(y(0, 3)) == eT(3) );
  REQUIRE( eT(y(1, 3)) == eT(6) );
  REQUIRE( eT(y(2, 3)) == eT(8) );
  REQUIRE( eT(y(3, 3)) == eT(9) );
  }



TEMPLATE_TEST_CASE("symmatl_inplace_basic", "[symmat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(4, 4);
  x(0, 0) = 0;
  x(1, 0) = 1;
  x(2, 0) = 2;
  x(3, 0) = 3;
  x(1, 1) = 4;
  x(2, 1) = 5;
  x(3, 1) = 6;
  x(2, 2) = 7;
  x(3, 2) = 8;
  x(3, 3) = 9;

  x = symmatl(x);

  REQUIRE( x.n_rows == 4 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_elem == 16 );

  REQUIRE( eT(x(0, 0)) == eT(0) );
  REQUIRE( eT(x(1, 0)) == eT(1) );
  REQUIRE( eT(x(2, 0)) == eT(2) );
  REQUIRE( eT(x(3, 0)) == eT(3) );
  REQUIRE( eT(x(0, 1)) == eT(1) );
  REQUIRE( eT(x(1, 1)) == eT(4) );
  REQUIRE( eT(x(2, 1)) == eT(5) );
  REQUIRE( eT(x(3, 1)) == eT(6) );
  REQUIRE( eT(x(0, 2)) == eT(2) );
  REQUIRE( eT(x(1, 2)) == eT(5) );
  REQUIRE( eT(x(2, 2)) == eT(7) );
  REQUIRE( eT(x(3, 2)) == eT(8) );
  REQUIRE( eT(x(0, 3)) == eT(3) );
  REQUIRE( eT(x(1, 3)) == eT(6) );
  REQUIRE( eT(x(2, 3)) == eT(8) );
  REQUIRE( eT(x(3, 3)) == eT(9) );

  }



TEST_CASE("symmatl_empty", "[symmat]")
  {
  fmat x;

  fmat y = symmatl(x);

  REQUIRE( y.n_rows == 0 );
  REQUIRE( y.n_cols == 0 );
  REQUIRE( y.n_elem == 0 );
  }



TEST_CASE("symmatl_empty_inplace", "[symmat]")
  {
  fmat x;

  x = symmatl(x);

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_elem == 0 );
  }



TEST_CASE("symmatl_one_element", "[symmat]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  fmat y = symmatl(x);

  REQUIRE( y.n_rows == 1 );
  REQUIRE( y.n_cols == 1 );
  REQUIRE( y.n_elem == 1 );

  REQUIRE( float(y(0, 0)) == Approx(3.0) );
  }



TEST_CASE("symmatl_one_element_inplace", "[symmat]")
  {
  fmat x(1, 1);
  x(0, 0) = 3.0;

  x = symmatl(x);

  REQUIRE( x.n_rows == 1 );
  REQUIRE( x.n_cols == 1 );
  REQUIRE( x.n_elem == 1 );

  REQUIRE( float(x(0, 0)) == Approx(3.0) );
  }



TEMPLATE_TEST_CASE("symmatl_big_random", "[symmat]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));

  Mat<eT> y = symmatl(x, false /* ignored parameter */);

  REQUIRE( y.n_rows == 1500 );
  REQUIRE( y.n_cols == 1500 );

  arma::Mat<eT> y_cpu(y);

  REQUIRE( y_cpu.is_symmetric() );

  arma::Mat<eT> x_cpu(x);
  arma::Mat<eT> y_ref_cpu = arma::symmatl(x_cpu);

  REQUIRE( arma::approx_equal( y_cpu, y_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("symmatl_big_random_inplace", "[symmat]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(1500, 1500, distr_param(1, 1000));
  Mat<eT> x_ref(x);

  x = symmatu(x);

  REQUIRE( x.n_rows == 1500 );
  REQUIRE( x.n_cols == 1500 );

  arma::Mat<eT> x_cpu(x);

  REQUIRE( x_cpu.is_symmetric() );

  arma::Mat<eT> x_ref_cpu(x);
  arma::Mat<eT> x_symm_ref_cpu = arma::symmatl(x_cpu);

  REQUIRE( arma::approx_equal( x_cpu, x_symm_ref_cpu, "reldiff", (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("symmatl_in_expr", "[symmat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(153, 153, distr_param(1, 100));

  Mat<eT> y = repmat(symmatl(x), 3, 2);

  REQUIRE( y.n_rows == x.n_rows * 3 );
  REQUIRE( y.n_cols == x.n_cols * 2 );

  Mat<eT> z = symmatl(x);
  Mat<eT> y_ref = repmat(z, 3, 2);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("expr_in_symmatl", "[symmat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(20, 40, distr_param(1, 100));

  Mat<eT> y = symmatl(repmat(x, 2, 1).t() + 4);

  REQUIRE( y.n_rows == x.n_cols );
  REQUIRE( y.n_cols == x.n_cols );

  Mat<eT> z = repmat(x, 2, 1).t() + 4;
  Mat<eT> y_ref = symmatl(z);

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT(1e-5) ) );
  }



TEMPLATE_TEST_CASE("symmatl_conv_to_1", "[symmat]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x = randi<Mat<eT1>>(65, 65, distr_param(1, 10));
  Mat<eT2> y = symmatl(conv_to<Mat<eT2>>::from(x));

  Mat<eT2> x_conv = conv_to<Mat<eT2>>::from(x);
  Mat<eT2> y_ref = symmatl(x_conv);

  REQUIRE( y.n_rows == y_ref.n_rows );
  REQUIRE( y.n_cols == y_ref.n_cols );

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT2(1e-5) ) );
  }



TEMPLATE_TEST_CASE("symmatl_conv_to_2", "[symmat]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x = randi<Mat<eT1>>(65, 65, distr_param(1, 10));
  Mat<eT2> y = conv_to<Mat<eT2>>::from(symmatl(x));

  Mat<eT1> x_sym = symmatl(x);
  Mat<eT2> y_ref = conv_to<Mat<eT2>>::from(x_sym);

  REQUIRE( y.n_rows == y_ref.n_rows );
  REQUIRE( y.n_cols == y_ref.n_cols );

  REQUIRE( approx_equal( y, y_ref, "reldiff", eT2(1e-5) ) );
  }



TEST_CASE("symmatl_nonsquare_matrix_1", "[symmat]")
  {
  fmat x(5, 6);
  x.zeros();
  fmat y;

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  REQUIRE_THROWS( y = symmatl(x) );
  REQUIRE_THROWS( y = symmatl(x, false) );
  REQUIRE_THROWS( x = symmatl(x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



TEST_CASE("symmatl_nonsquare_matrix_2", "[symmat]")
  {
  fmat x(5, 0);
  x.zeros();
  fmat y;

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  REQUIRE_THROWS( y = symmatl(x) );
  REQUIRE_THROWS( y = symmatl(x, false) );
  REQUIRE_THROWS( x = symmatl(x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



TEST_CASE("symmatl_nonsquare_matrix_3", "[symmat]")
  {
  fmat x(0, 5);
  x.zeros();
  fmat y;

  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  REQUIRE_THROWS( y = symmatl(x) );
  REQUIRE_THROWS( y = symmatl(x, false) );
  REQUIRE_THROWS( x = symmatl(x) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);
  }



//
// additional tests for generated kernels and their interactions with other operations
//

TEST_CASE("symmatu_alias", "[symmat]")
  {
  fmat x(50, 50, fill::randu);

  fmat x_ref = symmatu(x);
  x = symmatu(x);

  REQUIRE( approx_equal(x, x_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatu_inexact_alias", "[symmat]")
  {
  fmat x(50, 50, fill::randu);

  fmat x_ref = x;
  x_ref.submat(0, 0, 20, 20) = symmatu(x.submat(10, 10, 30, 30));
  x.submat(0, 0, 20, 20) = symmatu(x.submat(10, 10, 30, 30));

  REQUIRE( approx_equal(x, x_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatu_trans", "[symmat]")
  {
  fmat x(50, 50, fill::randu);

  fmat xt = x.t();

  fmat y_ref = symmatu(xt);
  fmat y = symmatu(x.t());

  REQUIRE( approx_equal(y, y_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatu_alias_trans", "[symmat]")
  {
  fmat x(50, 50, fill::randu);
  fmat xt = x.t();

  fmat x_ref = symmatu(xt);
  x = symmatu(x.t());

  REQUIRE( approx_equal(x, x_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatu_inexact_alias_trans", "[symmat]")
  {
  fmat x(50, 50, fill::randu);
  fmat xt = trans(x.submat(10, 10, 30, 30));

  fmat x_ref = x;
  x_ref.submat(0, 0, 20, 20) = symmatu(xt);
  x.submat(0, 0, 20, 20) = symmatu(trans(x.submat(10, 10, 30, 30)));

  REQUIRE( approx_equal(x, x_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatl_alias", "[symmat]")
  {
  fmat x(50, 50, fill::randu);

  fmat x_ref = symmatl(x);
  x = symmatl(x);

  REQUIRE( approx_equal(x, x_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatl_inexact_alias", "[symmat]")
  {
  fmat x(50, 50, fill::randu);

  fmat x_ref = x;
  x_ref.submat(0, 0, 20, 20) = symmatl(x.submat(10, 10, 30, 30));
  x.submat(0, 0, 20, 20) = symmatl(x.submat(10, 10, 30, 30));

  REQUIRE( approx_equal(x, x_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatl_trans", "[symmat]")
  {
  fmat x(50, 50, fill::randu);

  fmat xt = x.t();

  fmat y_ref = symmatl(xt);
  fmat y = symmatl(x.t());

  REQUIRE( approx_equal(y, y_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatl_alias_trans", "[symmat]")
  {
  fmat x(50, 50, fill::randu);
  fmat xt = x.t();

  fmat x_ref = symmatl(xt);
  x = symmatl(x.t());

  REQUIRE( approx_equal(x, x_ref, "both", 1e-5f, 1e-5f) );
  }



TEST_CASE("symmatl_inexact_alias_trans", "[symmat]")
  {
  fmat x(50, 50, fill::randu);
  fmat xt = trans(x.submat(10, 10, 30, 30));

  fmat x_ref = x;
  x_ref.submat(0, 0, 20, 20) = symmatl(xt);
  x.submat(0, 0, 20, 20) = symmatl(trans(x.submat(10, 10, 30, 30)));
  }



TEMPLATE_TEST_CASE("cx_symmatu_no_conj_basic", "[symmat]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(4, 4);
  x(0, 0) = T(0, 1);
  x(0, 1) = T(1, 2);
  x(0, 2) = T(2, 3);
  x(0, 3) = T(3, 4);
  x(1, 1) = T(4, 5);
  x(1, 2) = T(5, 6);
  x(1, 3) = T(6, 7);
  x(2, 2) = T(7, 8);
  x(2, 3) = T(8, 9);
  x(3, 3) = T(9, 10);

  Mat<T> y = symmatu(x, false);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( T(y(0, 0)).real() == eT(0)  );
  REQUIRE( T(y(0, 0)).imag() == eT(1)  );
  REQUIRE( T(y(1, 0)).real() == eT(1)  );
  REQUIRE( T(y(1, 0)).imag() == eT(2)  );
  REQUIRE( T(y(2, 0)).real() == eT(2)  );
  REQUIRE( T(y(2, 0)).imag() == eT(3)  );
  REQUIRE( T(y(3, 0)).real() == eT(3)  );
  REQUIRE( T(y(3, 0)).imag() == eT(4)  );
  REQUIRE( T(y(0, 1)).real() == eT(1)  );
  REQUIRE( T(y(0, 1)).imag() == eT(2)  );
  REQUIRE( T(y(1, 1)).real() == eT(4)  );
  REQUIRE( T(y(1, 1)).imag() == eT(5)  );
  REQUIRE( T(y(2, 1)).real() == eT(5)  );
  REQUIRE( T(y(2, 1)).imag() == eT(6)  );
  REQUIRE( T(y(3, 1)).real() == eT(6)  );
  REQUIRE( T(y(3, 1)).imag() == eT(7)  );
  REQUIRE( T(y(0, 2)).real() == eT(2)  );
  REQUIRE( T(y(0, 2)).imag() == eT(3)  );
  REQUIRE( T(y(1, 2)).real() == eT(5)  );
  REQUIRE( T(y(1, 2)).imag() == eT(6)  );
  REQUIRE( T(y(2, 2)).real() == eT(7)  );
  REQUIRE( T(y(2, 2)).imag() == eT(8)  );
  REQUIRE( T(y(3, 2)).real() == eT(8)  );
  REQUIRE( T(y(3, 2)).imag() == eT(9)  );
  REQUIRE( T(y(0, 3)).real() == eT(3)  );
  REQUIRE( T(y(0, 3)).imag() == eT(4)  );
  REQUIRE( T(y(1, 3)).real() == eT(6)  );
  REQUIRE( T(y(1, 3)).imag() == eT(7)  );
  REQUIRE( T(y(2, 3)).real() == eT(8)  );
  REQUIRE( T(y(2, 3)).imag() == eT(9)  );
  REQUIRE( T(y(3, 3)).real() == eT(9)  );
  REQUIRE( T(y(3, 3)).imag() == eT(10) );
  }



TEMPLATE_TEST_CASE("cx_symmatu_conj_basic", "[symmat]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(4, 4);
  x(0, 0) = T(0, 1);
  x(0, 1) = T(1, 2);
  x(0, 2) = T(2, 3);
  x(0, 3) = T(3, 4);
  x(1, 1) = T(4, 5);
  x(1, 2) = T(5, 6);
  x(1, 3) = T(6, 7);
  x(2, 2) = T(7, 8);
  x(2, 3) = T(8, 9);
  x(3, 3) = T(9, 10);

  Mat<T> y = symmatu(x, true);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( T(y(0, 0)).real() == eT(0)  );
  REQUIRE( T(y(0, 0)).imag() == eT(1)  );
  REQUIRE( T(y(1, 0)).real() == eT(1)  );
  REQUIRE( T(y(1, 0)).imag() == eT(-2) );
  REQUIRE( T(y(2, 0)).real() == eT(2)  );
  REQUIRE( T(y(2, 0)).imag() == eT(-3) );
  REQUIRE( T(y(3, 0)).real() == eT(3)  );
  REQUIRE( T(y(3, 0)).imag() == eT(-4) );
  REQUIRE( T(y(0, 1)).real() == eT(1)  );
  REQUIRE( T(y(0, 1)).imag() == eT(2)  );
  REQUIRE( T(y(1, 1)).real() == eT(4)  );
  REQUIRE( T(y(1, 1)).imag() == eT(5)  );
  REQUIRE( T(y(2, 1)).real() == eT(5)  );
  REQUIRE( T(y(2, 1)).imag() == eT(-6) );
  REQUIRE( T(y(3, 1)).real() == eT(6)  );
  REQUIRE( T(y(3, 1)).imag() == eT(-7) );
  REQUIRE( T(y(0, 2)).real() == eT(2)  );
  REQUIRE( T(y(0, 2)).imag() == eT(3)  );
  REQUIRE( T(y(1, 2)).real() == eT(5)  );
  REQUIRE( T(y(1, 2)).imag() == eT(6)  );
  REQUIRE( T(y(2, 2)).real() == eT(7)  );
  REQUIRE( T(y(2, 2)).imag() == eT(8)  );
  REQUIRE( T(y(3, 2)).real() == eT(8)  );
  REQUIRE( T(y(3, 2)).imag() == eT(-9) );
  REQUIRE( T(y(0, 3)).real() == eT(3)  );
  REQUIRE( T(y(0, 3)).imag() == eT(4)  );
  REQUIRE( T(y(1, 3)).real() == eT(6)  );
  REQUIRE( T(y(1, 3)).imag() == eT(7)  );
  REQUIRE( T(y(2, 3)).real() == eT(8)  );
  REQUIRE( T(y(2, 3)).imag() == eT(9)  );
  REQUIRE( T(y(3, 3)).real() == eT(9)  );
  REQUIRE( T(y(3, 3)).imag() == eT(10) );
  }



TEMPLATE_TEST_CASE("cx_symmatl_no_conj_basic", "[symmat]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(4, 4);
  x(0, 0) = T(0, 1);
  x(1, 0) = T(1, 2);
  x(2, 0) = T(2, 3);
  x(3, 0) = T(3, 4);
  x(1, 1) = T(4, 5);
  x(2, 1) = T(5, 6);
  x(3, 1) = T(6, 7);
  x(2, 2) = T(7, 8);
  x(3, 2) = T(8, 9);
  x(3, 3) = T(9, 10);

  Mat<T> y = symmatl(x, false);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( T(y(0, 0)).real() == eT(0)  );
  REQUIRE( T(y(0, 0)).imag() == eT(1)  );
  REQUIRE( T(y(1, 0)).real() == eT(1)  );
  REQUIRE( T(y(1, 0)).imag() == eT(2)  );
  REQUIRE( T(y(2, 0)).real() == eT(2)  );
  REQUIRE( T(y(2, 0)).imag() == eT(3)  );
  REQUIRE( T(y(3, 0)).real() == eT(3)  );
  REQUIRE( T(y(3, 0)).imag() == eT(4)  );
  REQUIRE( T(y(0, 1)).real() == eT(1)  );
  REQUIRE( T(y(0, 1)).imag() == eT(2)  );
  REQUIRE( T(y(1, 1)).real() == eT(4)  );
  REQUIRE( T(y(1, 1)).imag() == eT(5)  );
  REQUIRE( T(y(2, 1)).real() == eT(5)  );
  REQUIRE( T(y(2, 1)).imag() == eT(6)  );
  REQUIRE( T(y(3, 1)).real() == eT(6)  );
  REQUIRE( T(y(3, 1)).imag() == eT(7)  );
  REQUIRE( T(y(0, 2)).real() == eT(2)  );
  REQUIRE( T(y(0, 2)).imag() == eT(3)  );
  REQUIRE( T(y(1, 2)).real() == eT(5)  );
  REQUIRE( T(y(1, 2)).imag() == eT(6)  );
  REQUIRE( T(y(2, 2)).real() == eT(7)  );
  REQUIRE( T(y(2, 2)).imag() == eT(8)  );
  REQUIRE( T(y(3, 2)).real() == eT(8)  );
  REQUIRE( T(y(3, 2)).imag() == eT(9)  );
  REQUIRE( T(y(0, 3)).real() == eT(3)  );
  REQUIRE( T(y(0, 3)).imag() == eT(4)  );
  REQUIRE( T(y(1, 3)).real() == eT(6)  );
  REQUIRE( T(y(1, 3)).imag() == eT(7)  );
  REQUIRE( T(y(2, 3)).real() == eT(8)  );
  REQUIRE( T(y(2, 3)).imag() == eT(9)  );
  REQUIRE( T(y(3, 3)).real() == eT(9)  );
  REQUIRE( T(y(3, 3)).imag() == eT(10) );
  }



TEMPLATE_TEST_CASE("cx_symmatl_conj_basic", "[symmat]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(4, 4);
  x(0, 0) = T(0, 1);
  x(1, 0) = T(1, 2);
  x(2, 0) = T(2, 3);
  x(3, 0) = T(3, 4);
  x(1, 1) = T(4, 5);
  x(2, 1) = T(5, 6);
  x(3, 1) = T(6, 7);
  x(2, 2) = T(7, 8);
  x(3, 2) = T(8, 9);
  x(3, 3) = T(9, 10);

  Mat<T> y = symmatl(x, true);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_elem == x.n_elem );

  REQUIRE( T(y(0, 0)).real() == eT(0)  );
  REQUIRE( T(y(0, 0)).imag() == eT(1)  );
  REQUIRE( T(y(1, 0)).real() == eT(1)  );
  REQUIRE( T(y(1, 0)).imag() == eT(2)  );
  REQUIRE( T(y(2, 0)).real() == eT(2)  );
  REQUIRE( T(y(2, 0)).imag() == eT(3)  );
  REQUIRE( T(y(3, 0)).real() == eT(3)  );
  REQUIRE( T(y(3, 0)).imag() == eT(4)  );
  REQUIRE( T(y(0, 1)).real() == eT(1)  );
  REQUIRE( T(y(0, 1)).imag() == eT(-2) );
  REQUIRE( T(y(1, 1)).real() == eT(4)  );
  REQUIRE( T(y(1, 1)).imag() == eT(5)  );
  REQUIRE( T(y(2, 1)).real() == eT(5)  );
  REQUIRE( T(y(2, 1)).imag() == eT(6)  );
  REQUIRE( T(y(3, 1)).real() == eT(6)  );
  REQUIRE( T(y(3, 1)).imag() == eT(7)  );
  REQUIRE( T(y(0, 2)).real() == eT(2)  );
  REQUIRE( T(y(0, 2)).imag() == eT(-3) );
  REQUIRE( T(y(1, 2)).real() == eT(5)  );
  REQUIRE( T(y(1, 2)).imag() == eT(-6) );
  REQUIRE( T(y(2, 2)).real() == eT(7)  );
  REQUIRE( T(y(2, 2)).imag() == eT(8)  );
  REQUIRE( T(y(3, 2)).real() == eT(8)  );
  REQUIRE( T(y(3, 2)).imag() == eT(9)  );
  REQUIRE( T(y(0, 3)).real() == eT(3)  );
  REQUIRE( T(y(0, 3)).imag() == eT(-4) );
  REQUIRE( T(y(1, 3)).real() == eT(6)  );
  REQUIRE( T(y(1, 3)).imag() == eT(-7) );
  REQUIRE( T(y(2, 3)).real() == eT(8)  );
  REQUIRE( T(y(2, 3)).imag() == eT(-9) );
  REQUIRE( T(y(3, 3)).real() == eT(9)  );
  REQUIRE( T(y(3, 3)).imag() == eT(10) );
  }



TEST_CASE("symmat_alias_op", "[symmat]")
  {
  fmat A(200, 200, fill::randu);
  fmat B = A;

  A = symmatl(2 * A);
  fmat A_ref = symmatl(2 * B);

  REQUIRE( approx_equal(A, A_ref, "both", 1e-5f, 1e-5f) );

  B = symmatl(2 * fmat(B));

  REQUIRE( approx_equal(B, A_ref, "both", 1e-5f, 1e-5f) );
  }
