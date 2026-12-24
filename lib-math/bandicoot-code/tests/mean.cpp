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

#include <armadillo>
#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"

using namespace coot;

TEMPLATE_TEST_CASE("simple_mean_test", "[mean]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(12, 10);
  x.ones();
  for (uword c = 1; c < 10; ++c)
    {
    x.col(c) *= (c + 1);
    }

  Row<eT> col_means = mean(x);
  Row<eT> col_means2 = mean(x, 0);
  Col<eT> row_means = mean(x, 1);

  REQUIRE( col_means.n_elem == 10 );
  REQUIRE( col_means2.n_elem == 10 );
  REQUIRE( row_means.n_elem == 12 );

  for (uword i = 0; i < 10; ++i)
    {
    REQUIRE( eT(col_means[i]) == Approx(eT(i + 1)) );
    REQUIRE( eT(col_means2[i]) == Approx(eT(i + 1)) );
    }

  for (uword i = 0; i < 12; ++i)
    {
    // Values are between 1 and 10; the mean is 5.5.
    REQUIRE( eT(row_means[i]) == Approx(eT(5.5)) );
    }
  }



TEMPLATE_TEST_CASE("random_mean_test", "[mean]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(500, 700);
  x.randu();

  Row<eT> col_means = mean(x);
  Row<eT> col_means2 = mean(x, 0);
  Col<eT> row_means = mean(x, 1);

  REQUIRE( col_means.n_elem == 700 );
  REQUIRE( col_means2.n_elem == 700 );
  REQUIRE( row_means.n_elem == 500 );

  arma::Mat<eT> x_cpu(x);

  arma::Row<eT> col_means_ref_cpu = arma::mean(x_cpu, 0);
  arma::Col<eT> row_means_ref_cpu = arma::mean(x_cpu, 1);

  arma::Row<eT> col_means_cpu(col_means);
  arma::Row<eT> col_means2_cpu(col_means2);
  arma::Col<eT> row_means_cpu(row_means);

  REQUIRE( arma::approx_equal(col_means_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(col_means2_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(row_means_cpu, row_means_ref_cpu, "reldiff", (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("random_mean_randi_test", "[mean]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(500, 700, distr_param(0, 50));

  Row<eT> col_means = mean(x);
  Row<eT> col_means2 = mean(x, 0);
  Col<eT> row_means = mean(x, 1);

  REQUIRE( col_means.n_elem == 700 );
  REQUIRE( col_means2.n_elem == 700 );
  REQUIRE( row_means.n_elem == 500 );

  arma::Mat<eT> x_cpu(x);

  arma::Row<eT> col_means_ref_cpu = arma::mean(x_cpu, 0);
  arma::Col<eT> row_means_ref_cpu = arma::mean(x_cpu, 1);

  arma::Row<eT> col_means_cpu(col_means);
  arma::Row<eT> col_means2_cpu(col_means2);
  arma::Col<eT> row_means_cpu(row_means);

  REQUIRE( arma::approx_equal(col_means_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(col_means2_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(row_means_cpu, row_means_ref_cpu, "reldiff", (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("simple_subview_mean_test", "[mean]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(12, 10);
  x.ones();
  for(uword c = 1; c < 10; ++c)
    {
    x.col(c) *= (c + 1);
    }

  Mat<eT> y(20, 25);
  y.zeros();
  y.submat(5, 5, 16, 14) = x;

  Row<eT> col_means = mean(y.submat(5, 5, 16, 14));
  Row<eT> col_means2 = mean(y.submat(5, 5, 16, 14), 0);
  Col<eT> row_means = mean(y.submat(5, 5, 16, 14), 1);

  REQUIRE( col_means.n_elem == 10 );
  REQUIRE( col_means2.n_elem == 10 );
  REQUIRE( row_means.n_elem == 12 );

  for (uword i = 0; i < 10; ++i)
    {
    REQUIRE( eT(col_means[i]) == Approx(eT(i + 1)) );
    REQUIRE( eT(col_means2[i]) == Approx(eT(i + 1)) );
    }

  for (uword i = 0; i < 12; ++i)
    {
    // Values are between 1 and 10; the mean is 5.5.
    REQUIRE( eT(row_means[i]) == Approx(eT(5.5)) );
    }
  }



TEMPLATE_TEST_CASE("random_subview_mean_test", "[mean]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(500, 700);
  x.randu();

  Row<eT> col_means = mean(x.submat(10, 10, 490, 690));
  Row<eT> col_means2 = mean(x.submat(10, 10, 490, 690), 0);
  Col<eT> row_means = mean(x.submat(10, 10, 490, 690), 1);

  REQUIRE( col_means.n_elem == 681 );
  REQUIRE( col_means2.n_elem == 681 );
  REQUIRE( row_means.n_elem == 481 );

  arma::Mat<eT> x_cpu(x);

  arma::Row<eT> col_means_ref_cpu = arma::mean(x_cpu.submat(10, 10, 490, 690), 0);
  arma::Col<eT> row_means_ref_cpu = arma::mean(x_cpu.submat(10, 10, 490, 690), 1);

  arma::Row<eT> col_means_cpu(col_means);
  arma::Row<eT> col_means2_cpu(col_means2);
  arma::Col<eT> row_means_cpu(row_means);

  REQUIRE( arma::approx_equal(col_means_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(col_means2_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(row_means_cpu, row_means_ref_cpu, "reldiff", (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("random_subview_mean_randi_test", "[mean]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(500, 700, distr_param(0, 10));

  Row<eT> col_means = mean(x.submat(10, 10, 490, 690));
  Row<eT> col_means2 = mean(x.submat(10, 10, 490, 690), 0);
  Col<eT> row_means = mean(x.submat(10, 10, 490, 690), 1);

  REQUIRE( col_means.n_elem == 681 );
  REQUIRE( col_means2.n_elem == 681 );
  REQUIRE( row_means.n_elem == 481 );

  arma::Mat<eT> x_cpu(x);

  arma::Row<eT> col_means_ref_cpu = arma::mean(x_cpu.submat(10, 10, 490, 690), 0);
  arma::Col<eT> row_means_ref_cpu = arma::mean(x_cpu.submat(10, 10, 490, 690), 1);

  arma::Row<eT> col_means_cpu(col_means);
  arma::Row<eT> col_means2_cpu(col_means2);
  arma::Col<eT> row_means_cpu(row_means);

  REQUIRE( arma::approx_equal(col_means_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(col_means2_cpu, col_means_ref_cpu, "reldiff", (eT) 1e-5) );
  REQUIRE( arma::approx_equal(row_means_cpu, row_means_ref_cpu, "reldiff", (eT) 1e-5) );
  }



TEST_CASE("empty_mean_test", "[mean]")
  {
  fmat x;
  frowvec m1 = mean(x);
  frowvec m2 = mean(x, 0);
  fvec m3 = mean(x, 1);

  REQUIRE( m1.n_elem == 0 );
  REQUIRE( m2.n_elem == 0 );
  REQUIRE( m3.n_elem == 0 );
  }



TEMPLATE_TEST_CASE("simple_mean_vec_test", "[mean]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(1000);
  x.ones();

  REQUIRE( eT(mean(x)) == Approx(eT(1)) );
  }



TEMPLATE_TEST_CASE("random_mean_vec_test", "[mean]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(100000);
  x.randu();

  arma::Col<eT> x_cpu(x);

  const eT mean_val = mean(x);
  const eT cpu_mean_val = arma::mean(x_cpu);

  REQUIRE( mean_val == Approx(cpu_mean_val) );
  }



TEMPLATE_TEST_CASE("random_mean_vec_randi_test", "[mean]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x = randi<Col<eT>>(100000, distr_param(0, 100));

  arma::Col<eT> x_cpu(x);

  const eT mean_val = mean(x);
  const eT cpu_mean_val = arma::mean(x_cpu);

  REQUIRE( mean_val == Approx(cpu_mean_val) );
  }



TEST_CASE("empty_mean_vec_test", "[mean]")
  {
  fvec x;
  const float mean_val = mean(x);

  REQUIRE( mean_val == 0.0 );
  }



TEST_CASE("mean_op_test", "[mean]")
  {
  fmat x(50, 50);
  x.randu();

  frowvec m1 = mean(2 * x + 3);
  fmat y = 2 * x + 3;
  frowvec m2 = mean(y);

  REQUIRE( m1.n_elem == m2.n_elem );
  for (size_t i = 0; i < m1.n_elem; ++i)
    {
    REQUIRE( float(m1[i]) == Approx(float(m2[i])) );
    }
  }



TEMPLATE_TEST_CASE("cube_mean", "[mean]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));

  Cube<eT> y1 = mean(x, 0);
  Cube<eT> y2 = mean(x, 1);
  Cube<eT> y3 = mean(x, 2);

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

  arma::Cube<eT> y1_ref = mean(x_cpu, 0);
  arma::Cube<eT> y2_ref = mean(x_cpu, 1);
  arma::Cube<eT> y3_ref = mean(x_cpu, 2);

  arma::Cube<eT> y1_cpu(y1);
  arma::Cube<eT> y2_cpu(y2);
  arma::Cube<eT> y3_cpu(y3);

  REQUIRE( arma::approx_equal(y1_cpu, y1_ref, "both", eT(1e-5), eT(1e-5)) );
  REQUIRE( arma::approx_equal(y2_cpu, y2_ref, "both", eT(1e-5), eT(1e-5)) );
  REQUIRE( arma::approx_equal(y3_cpu, y3_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEST_CASE("cube_mean_empty", "[mean]")
  {
  fcube c;

  fcube y1 = mean(c, 0);
  fcube y2 = mean(c, 1);
  fcube y3 = mean(c, 2);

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



TEMPLATE_TEST_CASE("cube_mean_alias", "[mean]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 5));
  Cube<eT> x2 = x1;

  x2 = mean(x2, 0);
  Cube<eT> x3 = mean(x1, 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = mean(x2, 1);
  x3 = mean(x1, 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = mean(x2, 2);
  x3 = mean(x1, 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_mean_subcube", "[mean]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 4));
  Cube<eT> x1_sub = x1.subcube(5, 5, 5, 19, 19, 19);

  Cube<eT> x2 = mean(x1.subcube(5, 5, 5, 19, 19, 19), 0);
  Cube<eT> x2_ref = mean(x1_sub, 0);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );

  x2 = mean(x1.subcube(5, 5, 5, 19, 19, 19), 1);
  x2_ref = mean(x1_sub, 1);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );

  x2 = mean(x1.subcube(5, 5, 5, 19, 19, 19), 2);
  x2_ref = mean(x1_sub, 2);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_mean_subcube_alias", "[mean]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 15));
  Cube<eT> x2 = x1;

  x2 = mean(x2.subcube(5, 6, 7, 19, 22, 24), 0);
  Cube<eT> x3 = mean(x1.subcube(5, 6, 7, 19, 22, 24), 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = mean(x2.subcube(5, 6, 7, 19, 22, 24), 1);
  x3 = mean(x1.subcube(5, 6, 7, 19, 22, 24), 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = mean(x2.subcube(5, 6, 7, 19, 22, 24), 2);
  x3 = mean(x1.subcube(5, 6, 7, 19, 22, 24), 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );
  }
