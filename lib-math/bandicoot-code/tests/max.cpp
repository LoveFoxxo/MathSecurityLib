// Copyright 2019-2025 Ryan Curtin (http://www.ratml.org/)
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

TEMPLATE_TEST_CASE("max_small", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(16);
  for (uword i = 0; i < 16; ++i)
    x[i] = i + 1;

  eT max_val = max(x);

  REQUIRE(max_val == Approx(eT(16)) );
  }



TEMPLATE_TEST_CASE("max_1", "[max]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(6400);
  for (uword i = 0; i < 6400; ++i)
    x[i] = i + 1;

  eT max_val = max(x);

  REQUIRE(max_val == Approx(eT(6400)) );
  }



TEMPLATE_TEST_CASE("max_strange_size", "[max]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(608);

  for(uword i = 0; i < 608; ++i)
    x[i] = i + 1;

  eT max_val = max(x);

  REQUIRE(max_val == Approx(eT(608)));
  }



TEMPLATE_TEST_CASE("max_large", "[max]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Col<eT> cpu_x = arma::conv_to<arma::Col<eT>>::from(arma::randu<arma::Col<double>>(100000) * 10.0);
  cpu_x.randu();
  Col<eT> x(cpu_x);

  eT cpu_max = max(cpu_x);
  eT max_val = max(x);

  REQUIRE(max_val == Approx(cpu_max));
  }


TEMPLATE_TEST_CASE("max_2", "[max]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(50);
  x.randu();
  x += eT(1);

  eT max_val = max(x);

  REQUIRE( max_val >= eT(1) );
  REQUIRE( max_val <= eT(2) );
  }



TEMPLATE_TEST_CASE("max_3", "[max]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 1);
  x[0] = eT(4.73);
  x[1] = eT(4.72);
  x[2] = eT(6.22);
  x[3] = eT(4.58);
  x[4] = eT(4.44);
  x[5] = eT(4.73);
  x[6] = eT(4.74);
  x[7] = eT(3.81);
  x[8] = eT(4.14);
  x[9] = eT(5.23);

  eT max_val  = max(max(x));
  eT max_val2 = max(max(abs(x)));

  const double tolerance = is_fp16<eT>::value ? 0.01 : 1e-5;

  REQUIRE( max_val  == Approx(eT(6.22)).epsilon(tolerance) );
  REQUIRE( max_val2 == Approx(eT(6.22)).epsilon(tolerance) );
  }




TEMPLATE_TEST_CASE("max_colwise_1", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(c)) );
    }
  }



TEMPLATE_TEST_CASE("max_colwise_2", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(9)) );
    }
  }



TEMPLATE_TEST_CASE("max_rowwise_1", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(9)) );
    }
  }



TEMPLATE_TEST_CASE("max_rowwise_2", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(r)) );
    }
  }



TEMPLATE_TEST_CASE("subview_max_colwise_1", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(c + 1)) );
    }
  }



TEMPLATE_TEST_CASE("subview_max_colwise_2", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(8)) );
    }
  }



TEMPLATE_TEST_CASE("subview_max_colwise_full", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x.submat(0, 0, 9, 9), 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( eT(s[c]) == Approx(eT(c)) );
    }
  }



TEMPLATE_TEST_CASE("subview_max_rowwise_1", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(8)) );
    }
  }



TEMPLATE_TEST_CASE("subview_max_rowwise_2", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(r + 1)) );
    }
  }



TEMPLATE_TEST_CASE("subview_max_rowwise_full", "[max]", COOT_ALL_TEST_TYPES)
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

  Mat<eT> s = max(x.submat(0, 0, 9, 9), 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( eT(s[r]) == Approx(eT(r)) );
    }
  }



TEMPLATE_TEST_CASE("two_mat_max_simple", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(50, 50);
  x.zeros();
  Mat<eT> y(50, 50);
  y.ones();

  Mat<eT> z = max(x, y);

  REQUIRE( z.n_rows == 50 );
  REQUIRE( z.n_cols == 50 );

  REQUIRE( all( all( z == eT(1) ) ) );
  }



TEMPLATE_TEST_CASE("two_mat_max_expr", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 100, fill::randu);
  Mat<eT> y(100, 100, fill::randn);

  Mat<eT> z = max(x.t(), (3 * y + 1));

  Mat<eT> x_expr = x.t();
  Mat<eT> y_expr = (3 * y + 1);
  Mat<eT> z_expr = max(x_expr, y_expr);

  REQUIRE( z.n_rows == 100 );
  REQUIRE( z.n_cols == 100 );

  REQUIRE( all( all( z == z_expr ) ) );
  }



TEMPLATE_TEST_CASE("two_mat_max_conv_to_inputs", "[max]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> in_a(150, 150, fill::randu);
  Mat<eT2> in_b(150, 150, fill::randu);

  Mat<eT1> out = max(in_a, conv_to<Mat<eT1>>::from(in_b));

  Mat<eT1> in_b_conv = conv_to<Mat<eT1>>::from(in_b);
  Mat<eT1> out_ref = max(in_a, in_b_conv);

  REQUIRE( out.n_rows == out_ref.n_rows );
  REQUIRE( out.n_cols == out_ref.n_cols );
  REQUIRE( all( all( out == out_ref ) ) );

  Mat<eT2> out2 = max(conv_to<Mat<eT2>>::from(in_a), in_b);

  Mat<eT2> in_a_conv = conv_to<Mat<eT2>>::from(in_a);
  Mat<eT2> out2_ref = max(in_a_conv, in_b);

  REQUIRE( out2.n_rows == out2_ref.n_rows );
  REQUIRE( out2.n_cols == out2_ref.n_cols );
  REQUIRE( all( all( out2 == out2_ref ) ) );

  Mat<eT2> out3 = max(conv_to<Mat<eT2>>::from(in_a), conv_to<Mat<eT2>>::from(in_b_conv));

  Mat<eT2> in_b_conv2 = conv_to<Mat<eT2>>::from(in_b_conv);
  Mat<eT2> out3_ref = max(in_a_conv, in_b_conv2);

  REQUIRE( out3.n_rows == out3_ref.n_rows );
  REQUIRE( out3.n_cols == out3_ref.n_cols );
  REQUIRE( all( all( out3 == out3_ref ) ) );
  }



TEMPLATE_TEST_CASE("two_mat_max_conv_to_outputs", "[max]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> in_a(150, 150, fill::randu);
  Mat<eT1> in_b(150, 150, fill::randu);

  Mat<eT2> out = conv_to<Mat<eT2>>::from(max(in_a, in_b));

  Mat<eT1> out_pre_conv = max(in_a, in_b);
  Mat<eT2> out_ref = conv_to<Mat<eT2>>::from(out_pre_conv);

  REQUIRE( out.n_rows == out_ref.n_rows );
  REQUIRE( out.n_cols == out_ref.n_cols );
  REQUIRE( all( all( out == out_ref ) ) );
  }



TEMPLATE_TEST_CASE("two_subview_max", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 100, fill::randu);
  Mat<eT> y(100, 100, fill::randn);

  Mat<eT> z = max(x.submat(50, 50, 74, 74), y.submat(25, 25, 49, 49));

  Mat<eT> x_extracted = x.submat(50, 50, 74, 74);
  Mat<eT> y_extracted = y.submat(25, 25, 49, 49);

  Mat<eT> z_ref = max(x_extracted, y_extracted);

  REQUIRE( z.n_rows == 25 );
  REQUIRE( z.n_cols == 25 );
  REQUIRE( all( all( z == z_ref ) ) );
  }



TEMPLATE_TEST_CASE("member_max", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 100, fill::randu);

  eT max1 = max(max(x));
  eT max2 = x.max();

  REQUIRE( max1 == max2 );

  Col<eT> y(100, fill::randu);

  max1 = max(y);
  max2 = y.max();

  REQUIRE( max1 == max2 );

  Row<eT> z(100, fill::randu);

  max1 = max(z);
  max2 = z.max();

  REQUIRE( max1 == max2 );
  }



TEMPLATE_TEST_CASE("expr_member_max", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 50, fill::randu);
  Mat<eT> y(50, 100, fill::randu);

  Mat<eT> z = (3 + (x % y.t()));

  eT max1 = (3 + (x % y.t())).max();
  eT max2 = z.max();

  REQUIRE( max1 == max2 );
  }



TEMPLATE_TEST_CASE("cube_max", "[max]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));

  Cube<eT> y1 = max(x, 0);
  Cube<eT> y2 = max(x, 1);
  Cube<eT> y3 = max(x, 2);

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

  arma::Cube<eT> y1_ref = max(x_cpu, 0);
  arma::Cube<eT> y2_ref = max(x_cpu, 1);
  arma::Cube<eT> y3_ref = max(x_cpu, 2);

  arma::Cube<eT> y1_cpu(y1);
  arma::Cube<eT> y2_cpu(y2);
  arma::Cube<eT> y3_cpu(y3);

  REQUIRE( arma::all(arma::vectorise(y1_cpu == y1_ref)) );
  REQUIRE( arma::all(arma::vectorise(y2_cpu == y2_ref)) );
  REQUIRE( arma::all(arma::vectorise(y3_cpu == y3_ref)) );
  }



TEST_CASE("cube_max_empty", "[max]")
  {
  fcube c;

  fcube y1 = max(c, 0);
  fcube y2 = max(c, 1);
  fcube y3 = max(c, 2);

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



TEMPLATE_TEST_CASE("cube_max_alias", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x2 = x1;

  x2 = max(x2, 0);
  Cube<eT> x3 = max(x1, 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = max(x2, 1);
  x3 = max(x1, 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = max(x2, 2);
  x3 = max(x1, 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_max_subcube", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x1_sub = x1.subcube(5, 5, 5, 19, 19, 19);

  Cube<eT> x2 = max(x1.subcube(5, 5, 5, 19, 19, 19), 0);
  Cube<eT> x2_ref = max(x1_sub, 0);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );

  x2 = max(x1.subcube(5, 5, 5, 19, 19, 19), 1);
  x2_ref = max(x1_sub, 1);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );

  x2 = max(x1.subcube(5, 5, 5, 19, 19, 19), 2);
  x2_ref = max(x1_sub, 2);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_max_subcube_alias", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x2 = x1;

  x2 = max(x2.subcube(5, 6, 7, 19, 22, 24), 0);
  Cube<eT> x3 = max(x1.subcube(5, 6, 7, 19, 22, 24), 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = max(x2.subcube(5, 6, 7, 19, 22, 24), 1);
  x3 = max(x1.subcube(5, 6, 7, 19, 22, 24), 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );

  x2 = x1;
  x2 = max(x2.subcube(5, 6, 7, 19, 22, 24), 2);
  x3 = max(x1.subcube(5, 6, 7, 19, 22, 24), 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_elementwise_max", "[max]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(20, 30, 40, distr_param(1, 150));
  Cube<eT> y = randi<Cube<eT>>(20, 30, 40, distr_param(5, 200));

  arma::Cube<eT> x_cpu(x);
  arma::Cube<eT> y_cpu(y);

  Cube<eT> z = max(x, y);
  arma::Cube<eT> z_ref = max(x_cpu, y_cpu);

  arma::Cube<eT> z_cpu(z);

  REQUIRE( z.n_rows == x.n_rows );
  REQUIRE( z.n_cols == x.n_cols );
  REQUIRE( z.n_slices == x.n_slices );

  REQUIRE( arma::approx_equal(z_cpu, z_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEST_CASE("cube_empty_elementwise_max", "[max]")
  {
  fcube x, y;

  fcube z = max(x, y);

  REQUIRE( z.n_rows == 0 );
  REQUIRE( z.n_cols == 0 );
  REQUIRE( z.n_slices == 0 );
  REQUIRE( z.n_elem == 0 );
  }



TEST_CASE("cube_wrong_size_elementwise_max", "[max]")
  {
  fcube x = randi<fcube>(10, 20, 30, distr_param(1, 150));
  fcube y = randi<fcube>(20, 30, 40, distr_param(1, 150));

  fcube z;
  REQUIRE_THROWS( z = max(x, y) );
  }



TEMPLATE_TEST_CASE("cube_expr_elementwise_max", "[max]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(20, 30, 40, distr_param(1, 100));
  Cube<eT> y = randi<Cube<eT>>(20, 30, 40, distr_param(5, 100));
  Cube<eT> e = randi<Cube<eT>>(20, 30, 40, distr_param(1, 5));

  arma::Cube<eT> x_cpu(Cube<eT>(x * 2 + 4));
  arma::Cube<eT> y_cpu(Cube<eT>(y * 2 - e));

  Cube<eT> z = max(x * 2 + 4, y * 2 - e);
  arma::Cube<eT> z_ref = max(x_cpu, y_cpu);

  arma::Cube<eT> z_cpu(z);

  REQUIRE( z.n_rows == x.n_rows );
  REQUIRE( z.n_cols == x.n_cols );
  REQUIRE( z.n_slices == x.n_slices );

  REQUIRE( arma::approx_equal(z_cpu, z_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_alias_elementwise_max", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(20, 30, 40, distr_param(1, 100));
  Cube<eT> y = randi<Cube<eT>>(20, 30, 40, distr_param(5, 100));

  Cube<eT> x_ref = max(x, y);
  x = max(x, y);

  REQUIRE( x.n_rows == x_ref.n_rows );
  REQUIRE( x.n_cols == x_ref.n_cols );
  REQUIRE( x.n_slices == x_ref.n_slices );
  REQUIRE( approx_equal(x, x_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_subcube_elementwise_max", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(20, 30, 40, distr_param(1, 100));
  Cube<eT> y = randi<Cube<eT>>(20, 30, 40, distr_param(5, 100));

  Cube<eT> x_sub = x.subcube(1, 2, 3, 7, 10, 15);
  Cube<eT> y_sub = y.subcube(2, 3, 4, 8, 11, 16);

  Cube<eT> out_ref = max(x_sub, y_sub);
  Cube<eT> out = max(x.subcube(1, 2, 3, 7, 10, 15), y.subcube(2, 3, 4, 8, 11, 16));

  REQUIRE( out.n_rows == out_ref.n_rows );
  REQUIRE( out.n_cols == out_ref.n_cols );
  REQUIRE( out.n_slices == out_ref.n_slices );
  REQUIRE( approx_equal(out, out_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEMPLATE_TEST_CASE("cube_subcube_alias_elementwise_max", "[max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(20, 30, 40, distr_param(1, 100));
  Cube<eT> y = randi<Cube<eT>>(20, 30, 40, distr_param(5, 100));

  Cube<eT> x_sub = x.subcube(1, 2, 3, 7, 10, 15);
  Cube<eT> y_sub = y.subcube(2, 3, 4, 8, 11, 16);

  Cube<eT> out_ref = max(x_sub, y_sub);
  x = max(x.subcube(1, 2, 3, 7, 10, 15), y.subcube(2, 3, 4, 8, 11, 16));

  REQUIRE( x.n_rows == out_ref.n_rows );
  REQUIRE( x.n_cols == out_ref.n_cols );
  REQUIRE( x.n_slices == out_ref.n_slices );
  REQUIRE( approx_equal(x, out_ref, "both", eT(1e-5), eT(1e-5)) );
  }



TEST_CASE("cx_float_glue_max", "[max]")
  {
  cx_fmat x(3, 3);
  cx_fmat y(3, 3);

  for (size_t i = 0; i < 9; ++i)
    {
    x[i] = cx_float(float(i), -float(i));
    y[i] = cx_float(9.0f - float(i), -(9.0f - float(i)));
    }

  cx_fmat z = coot::max(x, y);

  REQUIRE( cx_float(z[0]).real() == Approx(cx_float(y[0]).real()) );
  REQUIRE( cx_float(z[0]).imag() == Approx(cx_float(y[0]).imag()) );
  REQUIRE( cx_float(z[1]).real() == Approx(cx_float(y[1]).real()) );
  REQUIRE( cx_float(z[1]).imag() == Approx(cx_float(y[1]).imag()) );
  REQUIRE( cx_float(z[2]).real() == Approx(cx_float(y[2]).real()) );
  REQUIRE( cx_float(z[2]).imag() == Approx(cx_float(y[2]).imag()) );
  REQUIRE( cx_float(z[3]).real() == Approx(cx_float(y[3]).real()) );
  REQUIRE( cx_float(z[3]).imag() == Approx(cx_float(y[3]).imag()) );
  REQUIRE( cx_float(z[4]).real() == Approx(cx_float(y[4]).real()) );
  REQUIRE( cx_float(z[4]).imag() == Approx(cx_float(y[4]).imag()) );
  REQUIRE( cx_float(z[5]).real() == Approx(cx_float(x[5]).real()) );
  REQUIRE( cx_float(z[5]).imag() == Approx(cx_float(x[5]).imag()) );
  REQUIRE( cx_float(z[6]).real() == Approx(cx_float(x[6]).real()) );
  REQUIRE( cx_float(z[6]).imag() == Approx(cx_float(x[6]).imag()) );
  REQUIRE( cx_float(z[7]).real() == Approx(cx_float(x[7]).real()) );
  REQUIRE( cx_float(z[7]).imag() == Approx(cx_float(x[7]).imag()) );
  REQUIRE( cx_float(z[8]).real() == Approx(cx_float(x[8]).real()) );
  REQUIRE( cx_float(z[8]).imag() == Approx(cx_float(x[8]).imag()) );
  }



TEMPLATE_TEST_CASE("max_abs_neg", "[max]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c(10000, fill::randu);
  c[2] = eT(-3.5);

  REQUIRE( max(abs(c)) == Approx(eT(3.5)) );
  }
