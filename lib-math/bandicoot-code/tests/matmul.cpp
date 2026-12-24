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

#include <armadillo>
#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"
#include "test_function_tools.hpp"

using namespace coot;

TEMPLATE_TEST_CASE("mat_mul_square", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y;

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24) * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24) * y;

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y.submat(5, 10, 24, 29);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y.submat(5, 10, 24, 29);

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_subviews", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24) * cpu_y.submat(5, 10, 24, 29);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24) * y.submat(5, 10, 24, 29);

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t() * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y;

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24).t() * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24).t() * y;

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_a_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t() * cpu_y.submat(5, 10, 24, 29);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y.submat(5, 10, 24, 29);

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_a_subviews", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24).t() * cpu_y.submat(5, 10, 24, 29);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24).t() * y.submat(5, 10, 24, 29);

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y.t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_b_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24) * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24) * y.t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y.submat(5, 10, 24, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y.submat(5, 10, 24, 29).t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_b_subviews", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24) * cpu_y.submat(5, 10, 24, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24) * y.submat(5, 10, 24, 29).t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_both", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t()  * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y.t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_both_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24).t()  * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24).t() * y.t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_both_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t()  * cpu_y.submat(5, 10, 24, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y.submat(5, 10, 24, 29).t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_square_trans_subview_both", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 30, arma::fill::randu);
  arma::Mat<eT> cpu_y(30, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 24).t()  * cpu_y.submat(5, 10, 24, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 24).t() * y.submat(5, 10, 24, 29).t();

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_y(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y;

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_y(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 54) * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 54) * y;

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_y(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y.submat(5, 10, 54, 29);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y.submat(5, 10, 54, 29);

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_subviews", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_y(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 54) * cpu_y.submat(5, 10, 54, 29);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 54) * y.submat(5, 10, 54, 29);

  for (uword c = 0; c < 20; ++c)
    {
    for (uword r = 0; r < 20; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t() * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y;

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_y(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 54).t() * cpu_y;

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 54).t() * y;

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_a_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_y(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t() * cpu_y.submat(10, 5, 29, 54);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y.submat(10, 5, 29, 54);

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_a_subviews", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_y(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 54).t() * cpu_y.submat(10, 5, 29, 54);

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 54).t() * y.submat(10, 5, 29, 54);

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y.t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_b_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_y(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(5, 10, 54, 29) * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(5, 10, 54, 29) * y.t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_y(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x * cpu_y.submat(5, 10, 54, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x * y.submat(5, 10, 54, 29).t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_b_subviews", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_y(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(5, 10, 54, 29) * cpu_y.submat(5, 10, 54, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(5, 10, 54, 29) * y.submat(5, 10, 54, 29).t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_both", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_y(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t() * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y.t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_both_subview_a", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_y(50, 20, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 54).t() * cpu_y.t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 54).t() * y.t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_both_subview_b", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(20, 50, arma::fill::randu);
  arma::Mat<eT> cpu_y(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.t() * cpu_y.submat(5, 10, 54, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.t() * y.submat(5, 10, 54, 29).t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_mul_nonsquare_trans_subview_both", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_x(40, 60, arma::fill::randu);
  arma::Mat<eT> cpu_y(60, 40, arma::fill::randu);
  arma::Mat<eT> cpu_z = cpu_x.submat(10, 5, 29, 54).t() * cpu_y.submat(5, 10, 54, 29).t();

  Mat<eT> x(cpu_x);
  Mat<eT> y(cpu_y);

  Mat<eT> z = x.submat(10, 5, 29, 54).t() * y.submat(5, 10, 54, 29).t();

  for (uword c = 0; c < 50; ++c)
    {
    for (uword r = 0; r < 50; ++r)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(cpu_z(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("mat_vec_mul_square", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(50, 50, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A * cpu_x;

  Mat<eT> A(cpu_A);
  Mat<eT> x(cpu_x);
  Mat<eT> y = A * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_vec_mul_square", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(70, 80, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(10, 15, 59, 64) * cpu_x;

  Mat<eT> A(cpu_A);
  Mat<eT> x(cpu_x);
  Mat<eT> y = A.submat(10, 15, 59, 64) * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("mat_subvec_mul_square", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(50, 50, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A * cpu_x.subvec(20, 69);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A * x.subvec(20, 69);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_subvec_mul_square", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(70, 60, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(10, 5, 59, 54) * cpu_x.subvec(10, 59);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.submat(10, 5, 59, 54) * x.subvec(10, 59);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("mat_vec_mul_square_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(50, 50, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.t() * cpu_x;

  Mat<eT> A(cpu_A);
  Mat<eT> x(cpu_x);
  Mat<eT> y = A.t() * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_vec_mul_square_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(70, 80, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(10, 15, 59, 64).t() * cpu_x;

  Mat<eT> A(cpu_A);
  Mat<eT> x(cpu_x);
  Mat<eT> y = A.submat(10, 15, 59, 64).t() * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("mat_subvec_mul_square_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(50, 50, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.t() * cpu_x.subvec(15, 64);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.t() * x.subvec(15, 64);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_subvec_mul_square_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(70, 75, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(10, 15, 59, 64).t() * cpu_x.subvec(10, 59);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.submat(10, 15, 59, 64).t() * x.subvec(10, 59);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("mat_vec_mul_nonsquare", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(10, 50, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A * cpu_x;

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_vec_mul_nonsquare", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(20, 70, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(5, 10, 14, 59) * cpu_x;

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.submat(5, 10, 14, 59) * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("mat_subvec_mul_nonsquare", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(10, 50, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A * cpu_x.subvec(15, 64);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A * x.subvec(15, 64);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_subvec_mul_nonsquare", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(40, 70, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(10, 5, 29, 54) * cpu_x.subvec(15, 64);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.submat(10, 5, 29, 54) * x.subvec(15, 64);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("mat_vec_mul_nonsquare_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(50, 10, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.t() * cpu_x;

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.t() * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_vec_mul_nonsquare_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(70, 20, arma::fill::randu);
  arma::Col<eT> cpu_x(50, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(10, 5, 59, 14).t() * cpu_x;

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.submat(10, 5, 59, 14).t() * x;

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("mat_subvec_mul_nonsquare_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(50, 10, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.t() * cpu_x.subvec(15, 64);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.t() * x.subvec(15, 64);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



TEMPLATE_TEST_CASE("submat_subvec_mul_nonsquare_trans", "[matmul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> cpu_A(70, 20, arma::fill::randu);
  arma::Col<eT> cpu_x(80, arma::fill::randu);
  arma::Col<eT> cpu_y = cpu_A.submat(10, 5, 59, 14).t() * cpu_x.subvec(15, 64);

  Mat<eT> A(cpu_A);
  Col<eT> x(cpu_x);
  Col<eT> y = A.submat(10, 5, 59, 14).t() * x.subvec(15, 64);

  REQUIRE( y.n_elem == cpu_y.n_elem );
  for (uword i = 0; i < y.n_elem; ++i)
    {
    REQUIRE( eT(y(i)) == Approx(eT(cpu_y(i))) );
    }
  }



// This reproduces a bug that was reported.
TEST_CASE("diagmat_subvec_bug_test", "[matmul]")
  {
  fmat x(10, 10, fill::randu);
  fvec v(10, fill::randu);

  fmat c = x.cols(0, 3) * diagmat(v.subvec(0, 3)) * x.cols(0, 3).t();

  REQUIRE( c.n_rows == 10 );
  REQUIRE( c.n_cols == 10 );
  }



TEMPLATE_TEST_CASE("matmul_randi_lowprec", "[matmul]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND && is_fp16<eT>::value)
    {
    return;
    }
  #endif

  fmat Xr = randi<fmat>(10, 10, distr_param(1, 5));
  fmat Yr = randi<fmat>(10, 10, distr_param(1, 5));
  Mat<eT> X = conv_to<Mat<eT>>::from(Xr);
  Mat<eT> Y = conv_to<Mat<eT>>::from(Yr);

  fmat Zr = Xr * Yr;
  Mat<eT> Z = X * Y;

  Mat<eT> Zr_conv = conv_to<Mat<eT>>::from(Zr);

  check_matrices(Z, Zr_conv);
  }



TEMPLATE_TEST_CASE("matmul_randi_lowprec_xt", "[matmul]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND && is_fp16<eT>::value)
    {
    return;
    }
  #endif

  fmat Xr = randi<fmat>(10, 10, distr_param(1, 5));
  fmat Yr = randi<fmat>(10, 10, distr_param(1, 5));
  Mat<eT> X = conv_to<Mat<eT>>::from(Xr);
  Mat<eT> Y = conv_to<Mat<eT>>::from(Yr);

  fmat Zr = Xr.t() * Yr;
  Mat<eT> Z = X.t() * Y;

  Mat<eT> Zr_conv = conv_to<Mat<eT>>::from(Zr);

  check_matrices(Z, Zr_conv);
  }



TEMPLATE_TEST_CASE("matmul_randi_yt_lowprec", "[matmul]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND && is_fp16<eT>::value)
    {
    return;
    }
  #endif

  fmat Xr = randi<fmat>(10, 10, distr_param(1, 5));
  fmat Yr = randi<fmat>(10, 10, distr_param(1, 5));
  Mat<eT> X = conv_to<Mat<eT>>::from(Xr);
  Mat<eT> Y = conv_to<Mat<eT>>::from(Yr);

  fmat Zr = Xr * Yr.t();
  Mat<eT> Z = X * Y.t();

  Mat<eT> Zr_conv = conv_to<Mat<eT>>::from(Zr);

  check_matrices(Z, Zr_conv);
  }



TEMPLATE_TEST_CASE("matmul_randi_2t_lowprec", "[matmul]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND && is_fp16<eT>::value)
    {
    return;
    }
  #endif

  fmat Xr = randi<fmat>(10, 10, distr_param(1, 5));
  fmat Yr = randi<fmat>(10, 10, distr_param(1, 5));
  Mat<eT> X = conv_to<Mat<eT>>::from(Xr);
  Mat<eT> Y = conv_to<Mat<eT>>::from(Yr);

  fmat Zr = Xr.t() * Yr.t();
  Mat<eT> Z = X.t() * Y.t();

  Mat<eT> Zr_conv = conv_to<Mat<eT>>::from(Zr);

  check_matrices(Z, Zr_conv);
  }



TEMPLATE_TEST_CASE("matvecmul_randi_lowprec", "[matmul]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND && is_fp16<eT>::value)
    {
    return;
    }
  #endif

  fmat Xr = randi<fmat>(10, 10, distr_param(1, 5));
  fvec yr = randi<fvec>(10, distr_param(1, 5));
  Mat<eT> X = conv_to<Mat<eT>>::from(Xr);
  Col<eT> y = conv_to<Col<eT>>::from(yr);

  fvec zr = Xr * yr;
  Col<eT> z = X * y;

  Col<eT> zr_conv = conv_to<Col<eT>>::from(zr);

  check_matrices(z, zr_conv);
  }



TEMPLATE_TEST_CASE("matvecmul_randi_xt_lowprec", "[matmul]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND && is_fp16<eT>::value)
    {
    return;
    }
  #endif

  fmat Xr = randi<fmat>(10, 10, distr_param(1, 5));
  fvec yr = randi<fvec>(10, distr_param(1, 5));
  Mat<eT> X = conv_to<Mat<eT>>::from(Xr);
  Col<eT> y = conv_to<Col<eT>>::from(yr);

  fvec zr = Xr.t() * yr;
  Col<eT> z = X.t() * y;

  Col<eT> zr_conv = conv_to<Col<eT>>::from(zr);

  check_matrices(z, zr_conv);
  }



TEST_CASE("matmul_mixed", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  mat X(20, 20, fill::randu);
  fmat Y(20, 20, fill::randu);

  mat Yc = conv_to<mat>::from(Y);

  mat Z = X * Y.t();
  mat Zr = X * Yc.t();

  REQUIRE( approx_equal( Z, Zr, "both", 1e-5, 1e-5) );
  }



TEST_CASE("matmul_mixed_2", "[matmul]")
  {
  fmat X(20, 20, fill::randu);
  umat Y = randi<umat>(20, 20, distr_param(0, 1));

  fmat Yc = conv_to<fmat>::from(Y);

  fmat Z = X * Y.t();
  fmat Zr = X * Yc.t();

  REQUIRE( approx_equal( Z, Zr, "both", 1e-5, 1e-5) );
  }



// fp16-related tests don't work with older CUDA when not using C++23
#undef DO_LOWPREC_CONV_MATMUL_TESTS
#if !defined(COOT_USE_CUDA)
#define DO_LOWPREC_CONV_MATMUL_TESTS
#elif defined(COOT_HAVE_CXX23)
#define DO_LOWPREC_CONV_MATMUL_TESTS
#elif CUDA_VERSION >= 12040
#define DO_LOWPREC_CONV_MATMUL_TESTS
#endif


#ifdef DO_LOWPREC_CONV_MATMUL_TESTS
TEST_CASE("conv_to_matmul_1", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<fp16>() || !coot_rt_t::is_supported_type<float>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND)
    {
    return;
    }
  #endif

  hmat X(10, 10, fill::randu);
  hmat Y(10, 10, fill::randu);

  fmat Z = conv_to<fmat>::from(X * Y.t());
  hmat Zt1 = X * Y.t();
  fmat Z_ref = conv_to<fmat>::from(Zt1);

  // A large tolerance is okay, since these multiplications will be performed at different precision levels.
  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif



TEST_CASE("conv_to_matmul_2", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<float>() || !coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  fmat X(10, 10, fill::randu);
  fmat Y(10, 10, fill::randu);

  mat Z = conv_to<mat>::from(X * Y.t());
  fmat Zt1 = X * Y.t();
  mat Z_ref = conv_to<mat>::from(Zt1);

  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }



#ifdef DO_LOWPREC_CONV_MATMUL_TESTS
TEST_CASE("conv_to_matmul_3", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<fp16>() || !coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND)
    {
    return;
    }
  #endif

  hmat X(10, 10, fill::randu);
  hmat Y(10, 10, fill::randu);

  mat Z = conv_to<mat>::from(X * Y.t());
  hmat Zt1 = X * Y.t();
  mat Z_ref = conv_to<mat>::from(Zt1);

  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif



#if defined(DO_LOWPREC_CONV_MATMUL_TESTS) && defined(COOT_HAVE_BF16)
TEST_CASE("conv_to_matmul_4", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<bf16>() || !coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  bmat X(10, 10, fill::randu);
  bmat Y(10, 10, fill::randu);

  mat Z = conv_to<mat>::from(X * Y.t());
  bmat Zt1 = X * Y.t();
  mat Z_ref = conv_to<mat>::from(Zt1);

  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif



#if defined(DO_LOWPREC_CONV_MATMUL_TESTS) && defined(COOT_HAVE_BF16)
TEST_CASE("conv_to_matmul_5", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<bf16>() || !coot_rt_t::is_supported_type<float>())
    {
    return;
    }

  bmat X(10, 10, fill::randu);
  bmat Y(10, 10, fill::randu);

  fmat Z = conv_to<fmat>::from(X * Y.t());
  bmat Zt1 = X * Y.t();
  fmat Z_ref = conv_to<fmat>::from(Zt1);

  // A large tolerance is okay, since these multiplications will be performed at different precision levels.
  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif



#ifdef DO_LOWPREC_CONV_MATMUL_TESTS
TEST_CASE("conv_to_matvecmul_1", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<fp16>() || !coot_rt_t::is_supported_type<float>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND)
    {
    return;
    }
  #endif

  hmat X(12, 10, fill::randu);
  hvec Y(10, fill::randu);

  fvec Z = conv_to<fmat>::from(X * Y);
  hvec Zt1 = X * Y;
  fvec Z_ref = conv_to<fmat>::from(Zt1);

  // A large tolerance is okay, since these multiplications will be performed at different precision levels.
  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif



TEST_CASE("conv_to_matvecmul_2", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<float>() || !coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  fmat X(12, 10, fill::randu);
  fvec Y(10, fill::randu);

  mat Z = conv_to<mat>::from(X * Y);
  fmat Zt1 = X * Y;
  mat Z_ref = conv_to<mat>::from(Zt1);

  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }



#ifdef DO_LOWPREC_CONV_MATMUL_TESTS
TEST_CASE("conv_to_matvecmul_3", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<fp16>() || !coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND)
    {
    return;
    }
  #endif

  hmat X(12, 10, fill::randu);
  hvec Y(12, fill::randu);

  vec Z = conv_to<mat>::from(X.t() * Y);
  hvec Zt1 = X.t() * Y;
  vec Z_ref = conv_to<mat>::from(Zt1);

  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif



#if defined(DO_LOWPREC_CONV_MATMUL_TESTS) && defined(COOT_HAVE_BF16)
TEST_CASE("conv_to_matvecmul_4", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<bf16>() || !coot_rt_t::is_supported_type<double>())
    {
    return;
    }

  bmat X(12, 10, fill::randu);
  bvec Y(12, fill::randu);

  vec Z = conv_to<mat>::from(X.t() * Y);
  bvec Zt1 = X.t() * Y;
  vec Z_ref = conv_to<mat>::from(Zt1);

  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif



#if defined(DO_LOWPREC_CONV_MATMUL_TESTS) && defined(COOT_HAVE_BF16)
TEST_CASE("conv_to_matvecmul_5", "[matmul]")
  {
  if (!coot_rt_t::is_supported_type<bf16>() || !coot_rt_t::is_supported_type<float>())
    {
    return;
    }

  bmat X(12, 10, fill::randu);
  bvec Y(10, fill::randu);

  fvec Z = conv_to<fmat>::from(X * Y);
  bvec Zt1 = X * Y;
  fvec Z_ref = conv_to<fmat>::from(Zt1);

  // A large tolerance is okay, since these multiplications will be performed at different precision levels.
  REQUIRE( norm(Z - Z_ref, 2) < 0.04 );
  }
#endif

#undef DO_LOWPREX_CONV_MATMUL_TESTS
