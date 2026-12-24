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

#include <armadillo>
#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"

using namespace coot;

TEMPLATE_TEST_CASE("eop_neg_cube", "[eop_scalar_cube]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 5, 3);
  x.fill(eT(3));

  Cube<eT> y = -x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(-eT(x(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_neg_cx_cube", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Cube<T> x(5, 5, 2);
  x.fill(T(3, 4));

  Cube<T> y = -x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( T(y(r, c, s)).real() == Approx(-T(x(r, c, s)).real()) );
        REQUIRE( T(y(r, c, s)).imag() == Approx(-T(x(r, c, s)).imag()) );
        }
      }
    }
  }




TEMPLATE_TEST_CASE("eop_scalar_minus_pre_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 5, 2);
  x.fill(eT(3));

  Cube<eT> y = eT(5) - x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(5) - eT(x(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_minus_pre_cube", "[eop_scalar_cube]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Cube<T> x(5, 5, 2);
  x.fill(T(3, 4));

  Cube<T> y = T(5, 6) - x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( T(y(r, c, s)).real() == Approx(eT(5) - T(x(r, c, s)).real()) );
        REQUIRE( T(y(r, c, s)).imag() == Approx(eT(6) - T(x(r, c, s)).imag()) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_minus_post_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 5, 2);
  x.fill(eT(3));

  Cube<eT> y = x - eT(1);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(2)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_minus_post_cube", "[eop_scalar_cube]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Cube<T> x(5, 5, 2);
  x.fill(T(3, 4));

  Cube<T> y = x - T(1, 3);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( T(y(r, c, s)).real() == Approx(eT(2)) );
        REQUIRE( T(y(r, c, s)).imag() == Approx(eT(1)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_times_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 5, 2);
  x.fill(eT(3));

  Cube<eT> y = eT(2) * x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( eT(y(r, c, s)) == Approx( eT(2) * eT(x(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_times_cube", "[eop_scalar_cube]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Cube<T> x(5, 5, 2);
  x.fill(T(3, 6));

  Cube<T> y = T(2, 3) * x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( T(y(r, c, s)).real() == Approx( eT(-12) ) );
        REQUIRE( T(y(r, c, s)).imag() == Approx( eT(21) ) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_div_pre_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 5, 2);
  x.fill(eT(3));

  Cube<eT> y = eT(9) / x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(9) / eT(x(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_div_pre_cube", "[eop_scalar_cube]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Cube<T> x(5, 5, 2);
  x.fill(T(3, 1));

  Cube<T> y = T(90, 80) / x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( T(y(r, c, s)).real() == Approx(eT(35)) );
        REQUIRE( T(y(r, c, s)).imag() == Approx(eT(15)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_div_post_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(5, 5, 2);
  x.fill(eT(4));

  Cube<eT> y = x / eT(2);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(x(r, c, s)) / eT(2)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_div_post_cube", "[eop_scalar_cube]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Cube<T> x(5, 5, 2);
  x.fill(T(40, 60));

  Cube<T> y = x / T(2, 6);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      for (uword s = 0; s < 2; ++s)
        {
        REQUIRE( T(y(r, c, s)).real() == Approx(eT(11)) );
        REQUIRE( T(y(r, c, s)).imag() == Approx(eT(-3)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_square_cube", "[eop_scalar_cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  Cube<eT> y = square(x);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(x(r, c, s)) * eT(x(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_square_cube", "[eop_scalar_cube]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  arma::Cube<T> x_cpu(5, 5, 4, arma::fill::randu);
  Cube<T> x(x_cpu);

  arma::Cube<T> y_ref = square(x_cpu);
  Cube<T> y = square(x);

  arma::Cube<T> y_cpu = conv_to<arma::Cube<T>>::from(y);

  const eT tol = (is_same_type<eT, float>::yes ? 1e-4 : 1e-7);
  REQUIRE( arma::approx_equal( y_cpu, y_ref, "both", tol, tol ) );
  }



TEMPLATE_TEST_CASE("eop_sqrt_cube", "[eop_scalar_cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i * i);
    }

  Cube<eT> y = sqrt(x);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x(r, c, s)) == Approx( eT(y(r, c, s)) * eT(y(r, c, s)) ) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sqrt_cube", "[eop_scalar_cube]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  arma::Cube<T> x_cpu(5, 5, 4, arma::fill::randu);
  Cube<T> x(x_cpu);

  arma::Cube<T> y_ref = sqrt(x_cpu);
  Cube<T> y = sqrt(x);

  arma::Cube<T> y_cpu = conv_to<arma::Cube<T>>::from(y);

  const eT tol = (is_same_type<eT, float>::yes ? 1e-4 : 1e-7);
  REQUIRE( arma::approx_equal( y_cpu, y_ref, "both", tol, tol ) );
  }



TEMPLATE_TEST_CASE("eop_log_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i + 1);
    }

  Cube<eT> y = log(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(std::log(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_exp_cube", "[eop_scalar_cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // The cube needs to stay small so we don't overflow.
  Cube<eT> x(2, 2, 2);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  Cube<eT> y = exp(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(std::exp(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_abs_cube", "[eop_scalar_cube]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = -eT(i);
    }

  Cube<eT> y = abs(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(std::abs(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_abs_cube_2", "[eop_scalar_cube]", COOT_UNSIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  Cube<eT> y = abs(x);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(x(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_log2_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(2 * i + 1);
    }

  Cube<eT> y = log2(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(std::log2(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_log10_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i + 1);
    }

  Cube<eT> y = log10(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(std::log10(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }


TEMPLATE_TEST_CASE("eop_trunc_log_cube", "[eop_scalar_cube]", COOT_SIGNED_LARGE_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(3, 2, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }
  x[0] = Datum<eT>::inf;
  x[1] = eT(0);
  x[2] = eT(-1);

  Cube<eT> y = trunc_log(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        // If the device does not support double, we can't match Armadillo
        // exactly and have to change our test just a little.
        typedef typename arma_type<eT>::type aT;
        if (is_same_type<eT, fp16>::yes)
          {
          // Testing FP16 requires manual intervention for the special values,
          // as Armadillo will perform the operation in FP32.
          if (r == 0 && c == 0 && s == 0)
            {
            // log(FP16_MAX)
            REQUIRE( eT(y(r, c, s)) == Approx(eT(11.089866)).epsilon(tolerance) );
            }
          else if ((r == 1 || r == 2) && c == 0 && s == 0)
            {
            // log(FP16_MIN)
            REQUIRE( eT(y(r, c, s)) == Approx(eT(-16.6355323)).epsilon(tolerance) );
            }
          else
            {
            REQUIRE( float(eT(y(r, c, s))) == Approx(float(eT(arma::trunc_log(aT(eT(x(r, c, s))))))).epsilon(tolerance) );
            }
          }
        else if (coot_rt_t::is_supported_type<double>())
          {
          REQUIRE( eT(y(r, c, s)) == Approx(eT(arma::trunc_log(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
          }
        else
          {
          REQUIRE( eT(y(r, c, s)) == Approx(eT(arma::trunc_log(float(eT(x(r, c, s)))))).epsilon(tolerance) );
          }
        }
      }
    }
  }



// We can't test anything that will return a negative value for unsigned types.
TEMPLATE_TEST_CASE("eop_trunc_log_pos_cube", "[eop_scalar_cube]", COOT_UNSIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i + 1);
    }

  Cube<eT> y = trunc_log(x);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        // If the device does not support double, we can't match Armadillo
        // exactly and have to change our test just a little.
        typedef typename arma_type<eT>::type aT;
        if (coot_rt_t::is_supported_type<double>())
          {
          REQUIRE( eT(y(r, c, s)) == Approx(eT(arma::trunc_log(eT(aT(x(r, c, s)))))) );
          }
        else
          {
          REQUIRE( eT(y(r, c, s)) == Approx(eT(arma::trunc_log(float(eT(x(r, c, s)))))) );
          }
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_exp2_cube", "[eop_scalar_cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 3, 4);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  Cube<eT> y = exp2(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(exp2(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_exp10_cube", "[eop_scalar_cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Keep the cube small to prevent overflow.
  Cube<eT> x(2, 2, 2);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  Cube<eT> y = exp10(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(exp10(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_trunc_exp_cube", "[eop_scalar_cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 2, 2);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }
  x[0] = eT(10);
  x[1] = eT(100);
  x[2] = eT(1000);
  if ((double) Datum<eT>::max < exp(100))
    {
    x[1] = eT(log(double(Datum<eT>::max)));
    x[2] = eT(x[1]);
    }
  else if ((double) Datum<eT>::max < exp(100))
    {
    x[2] = eT(log(double(Datum<eT>::max)));
    }

  Cube<eT> y = trunc_exp(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(arma::trunc_exp(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_cos_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu *= 50;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = cos(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;
  const double margin = is_float<eT>::value ? 1e-4 : 0.0;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(cos(aT(eT(x(r, c, s)))))).epsilon(tolerance).margin(margin) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sin_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu *= 50;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = sin(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;
  const double margin = is_float<eT>::value ? 1e-4 : 0.0;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(sin(aT(eT(x(r, c, s)))))).epsilon(tolerance).margin(margin) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_tan_1_cube", "[eop_scalar_cube]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu *= 50;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = tan(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : (is_float<eT>::value ? 1e-2 : 1e-5);
  const double margin    = is_float<eT>::value ? 1e-4 : 0.0;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        if (std::is_integral<eT>::value && (abs(tan(float(eT(x(r, c, s))))) > float(std::numeric_limits<eT>::max())))
          {
          // Skip elements that don't fit in the range of the type.
          continue;
          }

        REQUIRE( eT(y(r, c, s)) == Approx(eT(tan(aT(eT(x(r, c, s)))))).epsilon(tolerance).margin(margin) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_tan_2_cube", "[eop_scalar_cube]", COOT_UNSIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  // Keep the tan value from being negative by limiting inputs to [0, pi/2].
  x_cpu *= float(M_PI / 2.0);
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = tan(x);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(tan(aT(eT(x(r, c, s)))))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_acos_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu[3] = 1.0f;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = acos(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 5e-4;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(acos(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_asin_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu[3] = 1.0f;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = asin(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 5e-4;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(asin(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_atan_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu *= 50;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = atan(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(atan(aT(eT(x(r, c, s)))))).epsilon(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_cosh_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  // Valid range is between [-pi, pi].
  x_cpu *= float(2 * M_PI);
  if (std::is_signed<eT>::value)
    {
    x_cpu -= M_PI;
    }
  else
    {
    x_cpu /= 2.0;
    }

  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = cosh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(cosh(aT(eT(x(r, c, s)))))).margin(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sinh_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  // Valid range is [-pi, pi].
  x_cpu *= float(2 * M_PI);
  if (std::is_signed<eT>::value)
    {
    x_cpu -= float(M_PI);
    }
  else
    {
    x_cpu /= 2.0f;
    }

  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = sinh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(sinh(aT(eT(x(r, c, s)))))).margin(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_tanh_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  // Try to stay in a small range to avoid casting errors.
  x_cpu *= 5;
  // One very large value should be 1 after tanh.
  x_cpu[6] = 200.0f;
  if (!std::is_unsigned<eT>::value)
    {
    // Shift to include negative values too.
    x_cpu -= 2.5;
    }

  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = tanh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        // For integral types, it's reasonable for the tanh() implementation to *not* round up,
        // so we allow the value to be within 1.
        typedef typename arma_type<eT>::type aT;
        if (!is_real<eT>::value)
          {
          REQUIRE( eT(y(r, c, s)) == Approx(eT(tanh(aT(eT(x(r, c, s)))))).margin(eT(1)) );
          }
        else
          {
          REQUIRE( eT(y(r, c, s)) == Approx(eT(tanh(aT(eT(x(r, c, s)))))).margin(tolerance) );
          }
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_acosh_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu *= 50;
  x_cpu += 1;
  x_cpu[2] = 1.0f;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = acosh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(acosh(aT(eT(x(r, c, s)))))).margin(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_asinh_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  x_cpu *= 50;
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = asinh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(asinh(aT(eT(x(r, c, s)))))).margin(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_atanh_cube", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<float> x_cpu(2, 3, 4, arma::fill::randu);
  // arctanh should take inputs in [-1, 1].
  if (!std::is_unsigned<eT>::value)
    {
    x_cpu *= 2.0f;
    x_cpu -= 1.0f;
    }
  Cube<eT> x(conv_to<Cube<eT>>::from(conv_to<fcube>::from(x_cpu)));

  Cube<eT> y = atanh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        typedef typename arma_type<eT>::type aT;
        REQUIRE( eT(y(r, c, s)) == Approx(eT(atanh(aT(eT(x(r, c, s)))))).margin(tolerance) );
        }
      }
    }
  }



//TEMPLATE_TEST_CASE("eglue_atan2", "[eop_scalar]", double, float)
//  {
//  typedef TestType eT;
//
//  if (!coot_rt_t::is_supported_type<eT>())
//    {
//    return;
//    }
//
//  arma::Mat<eT> x_cpu(5, 5, arma::fill::randn);
//  x_cpu *= 50;
//  arma::Mat<eT> y_cpu(5, 5, arma::fill::randn);
//  y_cpu *= 50;
//
//  Mat<eT> x(x_cpu);
//  Mat<eT> y(y_cpu);
//
//  Mat<eT> z = atan2(x, y);
//
//  arma::Mat<eT> z_cpu = arma::atan2(x_cpu, y_cpu);
//
//  for (uword r = 0; r < 5; ++r)
//    {
//    for (uword c = 0; c < 5; ++c)
//      {
//      REQUIRE( eT(z(r, c)) == Approx(eT(z_cpu(r, c))) );
//      }
//    }
//  }
//
//
//
//TEMPLATE_TEST_CASE("eglue_hypot", "[eop_scalar]", double, float)
//  {
//  typedef TestType eT;
//
//  if (!coot_rt_t::is_supported_type<eT>())
//    {
//    return;
//    }
//
//  arma::Mat<eT> x_cpu(5, 5, arma::fill::randu);
//  x_cpu *= 50;
//  arma::Mat<eT> y_cpu(5, 5, arma::fill::randu);
//  y_cpu *= 50;
//
//  Mat<eT> x(x_cpu);
//  Mat<eT> y(y_cpu);
//
//  Mat<eT> z = hypot(x, y);
//  arma::Mat<eT> z_cpu = arma::hypot(x_cpu, y_cpu);
//
//  for (uword r = 0; r < 5; ++r)
//    {
//    for (uword c = 0; c < 5; ++c)
//      {
//      REQUIRE( eT(z(r, c)) == Approx(eT(z_cpu(r, c))) );
//      }
//    }
//  }



TEMPLATE_TEST_CASE("eop_sinc_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randn);
  xd_cpu *= 50;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = sinc(x);
  arma::Cube<eT> y_cpu = arma::sinc(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))).epsilon(0.01) );
        }
      }
    }
  }



template<typename eT>
void test_pow(eT exponent)
  {
  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randn);
  xd_cpu *= 20;
  xd_cpu[0] = 5;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = pow(x, exponent);
  arma::Cube<eT> y_cpu = pow(x_cpu, exponent);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        // Casting issues combined with pow() implementational differences could result in the GPU solution appearing to be off by 1.
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))).margin(1) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_pow_cube_1", "[eop_scalar_cube]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  test_pow<eT>(0);
  test_pow<eT>(1);
  test_pow<eT>(2);
  test_pow<eT>(3);
  test_pow<eT>(-1);
  }



TEMPLATE_TEST_CASE("eop_pow_cube_2", "[eop_scalar_cube]", COOT_INTEGRAL_TEST_TYPES)
  {
  typedef TestType eT;

  test_pow<eT>(0);
  test_pow<eT>(1);
  test_pow<eT>(2);
  test_pow<eT>(3);
  }



TEMPLATE_TEST_CASE("eop_floor_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 50;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = floor(x);
  arma::Cube<eT> y_cpu = floor(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_ceil_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 50;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = ceil(x);
  arma::Cube<eT> y_cpu = ceil(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_round_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 50;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = round(x);
  arma::Cube<eT> y_cpu = round(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_trunc_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 50;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = trunc(x);
  arma::Cube<eT> y_cpu = trunc(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sign_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 50;
  xd_cpu -= 25;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = sign(x);
  arma::Cube<eT> y_cpu = sign(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_erf_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 50;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = erf(x);
  arma::Cube<eT> y_cpu = erf(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        // Small floating-point implementational differences can result in an off-by-one error.
        if (!is_real<eT>::value)
          REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))).margin(1) );
        else
          REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_erfc_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 50;
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = erfc(x);
  arma::Cube<eT> y_cpu = erfc(x_cpu);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        // Small floating-point implementational differences can result in an off-by-one error.
        if (!is_real<eT>::value)
          REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))).margin(1) );
        else
          REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))).margin(1e-5) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_lgamma_cube", "[eop_scalar_cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::cube xd_cpu(2, 3, 4, arma::fill::randu);
  xd_cpu *= 5;
  xd_cpu += 1; // lgamma(x) is undefined for x <= 0
  arma::Cube<eT> x_cpu = arma::conv_to<arma::Cube<eT>>::from(xd_cpu);

  Cube<eT> x(x_cpu);

  Cube<eT> y = lgamma(x);
  arma::Cube<eT> y_cpu = lgamma(x_cpu);

  const double tolerance = 5e-4;

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(y(r, c, s)) == Approx(eT(y_cpu(r, c, s))).epsilon(tolerance) );
        }
      }
    }
  }



// Ensure that a doubly-applied eOpCube still compiles correctly to a single
// generated kernel.
TEMPLATE_TEST_CASE("eopcube_double", "[eop_scalar_cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> X = randi<Cube<eT>>(100, 100, 5, distr_param(1, 25));

  Cube<eT> Y1 = replace(replace(X, (eT) 2, (eT) 3), (eT) 3, (eT) 4);

  Cube<eT> Y2a = replace(X, (eT) 2, (eT) 3);
  Cube<eT> Y2 = replace(Y2a, (eT) 3, (eT) 4);

  REQUIRE( approx_equal( Y1, Y2, "both", eT(1e-5), eT(1e-5) ) );
  }



// Ensure that a doubly-applied eOp that uses different types still compiles
// correctly to a single generated kernel.
TEMPLATE_TEST_CASE("eopcube_double_mtop", "[eop_scalar_cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  fcube X = randi<fcube>(100, 100, 5, distr_param(50, 100));

  Cube<eT> Y1 = log(conv_to<Cube<eT>>::from(log(X)));

  fcube Y2a = log(X);
  Cube<eT> Y2b = conv_to<Cube<eT>>::from(Y2a);
  Cube<eT> Y2 = log(Y2b);

  REQUIRE( approx_equal( Y1, Y2, "both", eT(1e-5), eT(1e-5) ) );
  }
