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

using namespace coot;

TEMPLATE_TEST_CASE("fill_1", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);

  x.fill(eT(0));

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(0)) );
      }
    }
  }



TEMPLATE_TEST_CASE("fill_2", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);

  x.fill(eT(50));

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(50)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_plus", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(0));

  x += eT(1);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(1)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_plus_cx", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(0, 0));

  x += T(1, 2);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( T(x(r, c)).real() == Approx(eT(1)) );
      REQUIRE( T(x(r, c)).imag() == Approx(eT(2)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_minus", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  x -= eT(5);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(5)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_minus_cx", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(10, 8));

  x -= T(5, 4);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( T(x(r, c)).real() == Approx(eT(5)) );
      REQUIRE( T(x(r, c)).imag() == Approx(eT(4)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_mul", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(1));

  x *= eT(10);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(10)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_mul_cx", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(1, 2));

  x *= T(10, 3);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( T(x(r, c)).real() == Approx(eT(4)) );
      REQUIRE( T(x(r, c)).imag() == Approx(eT(23)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_div", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  x /= eT(2);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( eT(x(r, c)) == Approx(eT(5)) );
      }
    }
  }



TEMPLATE_TEST_CASE("scalar_div_cx", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(100, 90));

  x /= T(2, 4);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      REQUIRE( T(x(r, c)).real() == Approx(eT(28)) );
      REQUIRE( T(x(r, c)).imag() == Approx(eT(-11)) );
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_fill", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  x.submat(1, 1, 3, 3).fill(eT(5));

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(5)) );
        }
      else
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(10)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_add", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  x.submat(1, 1, 3, 3) += eT(5);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(15)) );
        }
      else
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(10)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_cx_add", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(10, 4));

  x.submat(1, 1, 3, 3) += T(5, 1);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(15)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(5)) );
        }
      else
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(10)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(4)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_minus", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  x.submat(1, 1, 3, 3) -= eT(5);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(5)) );
        }
      else
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(10)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_cx_minus", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(10, 3));

  x.submat(1, 1, 3, 3) -= T(5, 1);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(5)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(2)) );
        }
      else
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(10)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(3)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_mul", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  x.submat(1, 1, 3, 3) *= eT(5);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(50)) );
        }
      else
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(10)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_cx_mul", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(10, 2));

  x.submat(1, 1, 3, 3) *= T(5, 6);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(38)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(70)) );
        }
      else
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(10)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(2)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_div", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  x.submat(1, 1, 3, 3) /= eT(5);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(2)) );
        }
      else
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(10)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("submat_scalar_cx_div", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(100, 90));

  x.submat(1, 1, 3, 3) /= T(1, 2);

  for (uword c = 0; c < 5; ++c)
    {
    for (uword r = 0; r < 5; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 3)
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(56)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(-22)) );
        }
      else
        {
        REQUIRE( T(x(r, c)).real() == Approx(eT(100)) );
        REQUIRE( T(x(r, c)).imag() == Approx(eT(90)) );
        }
      }
    }
  }



/* (this one takes a long time; best to leave it commented out)
template<typename eT>
void test_huge_submat_fill()
  {
  Mat<eT> x(50000, 10);
  x.fill(eT(10));

  x.submat(1, 1, 49999, 3).fill(eT(5));

  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 50000; ++r)
      {
      if (c >= 1 && c <= 3 && r >= 1 && r <= 49999)
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(5)) );
        }
      else
        {
        REQUIRE( eT(x(r, c)) == Approx(eT(10)) );
        }
      }
    }
  }



TEST_CASE("submat_huge_scalar_fill")
  {
  test_huge_submat_fill<float>();
  test_huge_submat_fill<double>();
  test_huge_submat_fill<u32>();
  test_huge_submat_fill<s32>();
  test_huge_submat_fill<u64>();
  test_huge_submat_fill<s64>();
  }
*/



TEMPLATE_TEST_CASE
  (
  "eop_scalar_plus",
  "[eop_scalar]",
  (std::pair<double, double>), (std::pair<double, float>), (std::pair<double, u32>), (std::pair<double, s32>), (std::pair<double, u64>), (std::pair<double, s64>),
  (std::pair<float, float>), (std::pair<float, double>), (std::pair<float, u32>), (std::pair<float, s32>), (std::pair<float, u64>), (std::pair<float, s64>),
  (std::pair<u32, u32>), (std::pair<u32, double>), (std::pair<u32, float>), (std::pair<u32, s32>), (std::pair<u32, u64>), (std::pair<u32, s64>),
  (std::pair<s32, s32>), (std::pair<s32, double>), (std::pair<s32, float>), (std::pair<s32, u32>), (std::pair<s32, u64>), (std::pair<s32, s64>),
  (std::pair<u64, u64>), (std::pair<u64, double>), (std::pair<u64, float>), (std::pair<u64, u32>), (std::pair<u64, s32>), (std::pair<u64, s64>),
  (std::pair<s64, s64>), (std::pair<s64, double>), (std::pair<s64, float>), (std::pair<s64, u32>), (std::pair<s64, s32>), (std::pair<s64, u64>)
  )
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x(5, 5);
  x.fill(eT1(3));

  Mat<eT2> y = conv_to<Mat<eT2>>::from(x) + eT2(1);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT2(y(r, c)) == Approx(eT2(eT1(x(r, c)) + eT2(1))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_neg", "[eop_scalar]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = -x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(-eT(x(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_neg_cx", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(3, 4));

  Mat<T> y = -x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( T(y(r, c)).real() == Approx(-T(x(r, c)).real()) );
      REQUIRE( T(y(r, c)).imag() == Approx(-T(x(r, c)).imag()) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_minus_pre", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = eT(5) - x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(5) - eT(x(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_minus_pre", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(3, 4));

  Mat<T> y = T(5, 6) - x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( T(y(r, c)).real() == Approx(eT(5) - T(x(r, c)).real()) );
      REQUIRE( T(y(r, c)).imag() == Approx(eT(6) - T(x(r, c)).imag()) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_minus_post", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = x - eT(1);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(2)) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_minus_post", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(3, 4));

  Mat<T> y = x - T(1, 3);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( T(y(r, c)).real() == Approx(eT(2)) );
      REQUIRE( T(y(r, c)).imag() == Approx(eT(1)) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_times", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = eT(2) * x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx( eT(2) * eT(x(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_times", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(3, 6));

  Mat<T> y = T(2, 3) * x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( T(y(r, c)).real() == Approx( eT(-12) ) );
      REQUIRE( T(y(r, c)).imag() == Approx( eT(21) ) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_div_pre", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = eT(9) / x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(9) / eT(x(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_div_pre", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(3, 1));

  Mat<T> y = T(90, 80) / x;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( T(y(r, c)).real() == Approx(eT(35)) );
      REQUIRE( T(y(r, c)).imag() == Approx(eT(15)) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_div_post", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(4));

  Mat<eT> y = x / eT(2);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(x(r, c)) / eT(2)) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_scalar_cx_div_post", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  Mat<T> x(5, 5);
  x.fill(T(40, 60));

  Mat<T> y = x / T(2, 6);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( T(y(r, c)).real() == Approx(eT(11)) );
      REQUIRE( T(y(r, c)).imag() == Approx(eT(-3)) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_square", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = square(x);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(x(r, c)) * eT(x(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_square", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  arma::Mat<T> x_cpu(5, 5, arma::fill::randu);
  Mat<T> x(x_cpu);

  arma::Mat<T> y_ref = square(x_cpu);
  Mat<T> y = square(x);

  arma::Mat<T> y_cpu = conv_to<arma::Mat<T>>::from(y);

  const eT tol = (is_same_type<eT, float>::yes ? 1e-4 : 1e-7);
  REQUIRE( arma::approx_equal( y_cpu, y_ref, "both", tol, tol ) );
  }



TEMPLATE_TEST_CASE("eop_sqrt", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(9));

  Mat<eT> y = sqrt(x);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(x(r, c)) == Approx( eT(y(r, c)) * eT(y(r, c)) ) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sqrt", "[eop_scalar]", COOT_CX_TEST_TYPES)
  {
  typedef TestType T;
  typedef typename T::value_type eT;

  if (!coot_rt_t::is_supported_type<T>())
    {
    return;
    }

  arma::Mat<T> x_cpu(5, 5, arma::fill::randu);
  Mat<T> x(x_cpu);

  arma::Mat<T> y_ref = sqrt(x_cpu);
  Mat<T> y = sqrt(x);

  arma::Mat<T> y_cpu = conv_to<arma::Mat<T>>::from(y);

  const eT tol = (is_same_type<eT, float>::yes ? 1e-4 : 1e-7);
  REQUIRE( arma::approx_equal( y_cpu, y_ref, "both", tol, tol ) );
  }



TEMPLATE_TEST_CASE("eop_log", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(10));

  Mat<eT> y = log(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(std::log(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_exp", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = exp(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(std::exp(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_abs", "[eop_scalar]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(-3));

  Mat<eT> y = abs(x);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(std::abs(aT(eT(x(r, c)))))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_abs_2", "[eop_scalar]", COOT_UNSIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(5));

  Mat<eT> y = abs(x);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(x(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_log2", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(2 * i + 1);
    }

  Mat<eT> y = log2(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(std::log2(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_log10", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = log10(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(std::log10(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_trunc_log", "[eop_scalar]", COOT_SIGNED_LARGE_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));
  x[0] = Datum<eT>::inf;
  x[1] = eT(0);
  x[2] = eT(-1);

  Mat<eT> y = trunc_log(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      // If the device does not support double, we can't match Armadillo
      // exactly and have to change our test just a little.
      typedef typename arma_type<eT>::type aT;
      if (is_fp16<eT>::value)
        {
        // Testing FP16 requires manual intervention for the special values,
        // as Armadillo will perform the operation in FP32.
        if (r == 0 && c == 0)
          {
          // log(FP16_MAX)
          REQUIRE( eT(y(r, c)) == Approx(eT(11.089866)).epsilon(tolerance) );
          }
        else if ((r == 1 || r == 2) && c == 0)
          {
          // log(FP16_MIN)
          REQUIRE( eT(y(r, c)) == Approx(eT(-16.6355323)).epsilon(tolerance) );
          }
        else
          {
          REQUIRE( float(eT(y(r, c))) == Approx(float(eT(arma::trunc_log(aT(eT(x(r, c))))))).epsilon(tolerance) );
          }
        }
      else if (coot_rt_t::is_supported_type<double>())
        {
        REQUIRE( eT(y(r, c)) == Approx(eT(arma::trunc_log(aT(eT(x(r, c)))))).epsilon(tolerance) );
        }
      else
        {
        REQUIRE( eT(y(r, c)) == Approx(eT(arma::trunc_log(float(eT(x(r, c)))))).epsilon(tolerance) );
        }
      }
    }
  }



// We can't test anything that will return a negative value for unsigned types.
TEMPLATE_TEST_CASE("eop_trunc_log_pos", "[eop_scalar]", COOT_UNSIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));
  x[1] = eT(1);
  x[2] = eT(2);

  Mat<eT> y = trunc_log(x);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(arma::trunc_log(aT(eT(x(r, c)))))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_exp2", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));

  Mat<eT> y = exp2(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(exp2(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_exp10", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(2));

  Mat<eT> y = exp10(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(std::pow(10.0, aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_trunc_exp", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(5, 5);
  x.fill(eT(3));
  x[0] = eT(10);
  x[1] = eT(100);
  x[2] = eT(1000);
  if ((double) Datum<eT>::max < exp(10))
    {
    x[0] = eT(log(double(Datum<eT>::max)));
    x[1] = eT(log(double(Datum<eT>::max)));
    x[2] = eT(log(double(Datum<eT>::max)));
    }
  else if((double) Datum<eT>::max < exp(100))
    {
    x[1] = eT(log(double(Datum<eT>::max)));
    x[2] = eT(log(double(Datum<eT>::max)));
    }
  else if ((double) Datum<eT>::max < exp(1000))
    {
    x[2] = eT(log(double(Datum<eT>::max)));
    }

  Mat<eT> y = trunc_exp(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( aT(y(r, c)) == Approx(aT(arma::trunc_exp(aT(x(r, c))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_cos", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= 50;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = cos(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;
  const double margin = is_float<eT>::value ? 1e-4 : 0.0;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(cos(aT(eT(x(r, c)))))).epsilon(tolerance).margin(margin) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sin", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= 50;
  Mat<eT> x = conv_to<Mat<eT>>::from(conv_to<Mat<float>>::from(x_cpu));

  Mat<eT> y = sin(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;
  const double margin = is_float<eT>::value ? 1e-4 : 0.0;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(sin(aT(eT(x(r, c)))))).epsilon(tolerance).margin(margin) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_tan_1", "[eop_scalar]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= 50;
  Mat<eT> x = conv_to<Mat<eT>>::from(conv_to<Mat<float>>::from(x_cpu));

  Mat<eT> y = tan(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : (is_float<eT>::value ? 1e-2 : 1e-5);
  const double margin    = is_float<eT>::value ? 1e-4 : 0.0;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      if (std::is_integral<eT>::value && (abs(tan(float(eT(x(r, c))))) > float(std::numeric_limits<eT>::max())))
        {
        // Skip elements that don't fit in the range of the type.
        continue;
        }

      REQUIRE( eT(y(r, c)) == Approx(eT(tan(aT(eT(x(r, c)))))).epsilon(tolerance).margin(margin) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_tan_2", "[eop_scalar]", COOT_UNSIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Tan on unsigned values can't go negative, so, keep values between 0 and pi/2.
  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= float(M_PI / 2.0);
  Mat<eT> x = conv_to<Mat<eT>>::from(conv_to<Mat<float>>::from(x_cpu));

  Mat<eT> y = tan(x);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(tan(aT(eT(x(r, c)))))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_acos", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu[3] = 1.0;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = asin(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 5e-4;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(asin(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_asin", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu[3] = 1.0;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = asin(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 5e-4;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(asin(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_atan", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= 50;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = atan(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.01 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(atan(aT(eT(x(r, c)))))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_cosh_1", "[eop_scalar]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  // Valid range is between [-pi, pi].
  x_cpu *= float(2 * M_PI);
  x_cpu -= float(M_PI);
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = cosh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(cosh(aT(eT(x(r, c)))))).margin(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_cosh_2", "[eop_scalar]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  // Valid range is between [0, pi] for unsigned values.
  x_cpu *= M_PI;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = cosh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(cosh(aT(eT(x(r, c)))))).margin(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sinh_1", "[eop_scalar]", COOT_SIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  // Valid range is [-pi, pi].
  x_cpu *= 2 * M_PI;
  x_cpu -= M_PI;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = sinh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(sinh(aT(eT(x(r, c)))))).margin(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sinh_2", "[eop_scalar]", COOT_UNSIGNED_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  // Valid range is between [0, pi] for unsigned values.
  x_cpu *= M_PI;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = sinh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(sinh(aT(eT(x(r, c)))))).margin(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_tanh", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  // Try to stay in a small range to avoid casting errors.
  x_cpu *= 5;
  // One very large value should be 1 after tanh.
  x_cpu[6] = 200.0f;
  if (!std::is_unsigned<eT>::value)
    {
    // Shift to include negative values too.
    x_cpu -= 2.5;
    }

  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));
  Mat<eT> y = tanh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      // For integral types, it's reasonable for the tanh() implementation to *not* round up,
      // so we allow the value to be within 1.
      typedef typename arma_type<eT>::type aT;
      if (!is_real<eT>::value)
        {
        REQUIRE( eT(y(r, c)) == Approx(eT(tanh(aT(eT(x(r, c)))))).margin(eT(1)) );
        }
      else
        {
        REQUIRE( eT(y(r, c)) == Approx(eT(tanh(aT(eT(x(r, c)))))).margin(tolerance) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("eop_acosh", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= 50;
  x_cpu += 1;
  x_cpu[2] = 1.0;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = acosh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(acosh(aT(eT(x(r, c)))))).margin(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_asinh", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= 50;
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = asinh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(asinh(aT(eT(x(r, c)))))).margin(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_atanh", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<float> x_cpu(5, 5, arma::fill::randu);
  // arctanh should take inputs in [-1, 1].
  if (!std::is_unsigned<eT>::value)
    {
    x_cpu *= 2.0f;
    x_cpu -= 1.0f;
    }
  Mat<eT> x(conv_to<Mat<eT>>::from(conv_to<fmat>::from(x_cpu)));

  Mat<eT> y = atanh(x);

  const double tolerance = (is_fp16<eT>::value || is_bf16<eT>::value) ? 0.1 : 1e-5;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      typedef typename arma_type<eT>::type aT;
      REQUIRE( eT(y(r, c)) == Approx(eT(atanh(aT(eT(x(r, c)))))).margin(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eglue_atan2", "[eop_scalar]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> x_cpu(5, 5, arma::fill::randn);
  x_cpu *= 50;
  arma::Mat<eT> y_cpu(5, 5, arma::fill::randn);
  y_cpu *= 50;

  Mat<eT> x(x_cpu);
  Mat<eT> y(y_cpu);

  Mat<eT> z = atan2(x, y);

  arma::Mat<eT> z_cpu = arma::atan2(x_cpu, y_cpu);

  const double tolerance = 5e-4;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(z_cpu(r, c))).epsilon(tolerance) );
      }
    }
  }



TEMPLATE_TEST_CASE("eglue_hypot", "[eop_scalar]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Mat<eT> x_cpu(5, 5, arma::fill::randu);
  x_cpu *= 50;
  arma::Mat<eT> y_cpu(5, 5, arma::fill::randu);
  y_cpu *= 50;

  Mat<eT> x(x_cpu);
  Mat<eT> y(y_cpu);

  Mat<eT> z = hypot(x, y);
  arma::Mat<eT> z_cpu = arma::hypot(x_cpu, y_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(z(r, c)) == Approx(eT(z_cpu(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sinc", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randn);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = sinc(x);
  arma::Mat<eT> y_cpu = arma::sinc(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))).epsilon(0.01) );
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

  arma::mat xd_cpu(5, 5, arma::fill::randn);
  xd_cpu *= 20;
  xd_cpu[0] = 5;

  // Make sure we don't overflow on small integral types.
  if (is_u8<eT>::value)
    xd_cpu = clamp(xd_cpu, 0, 6);
  else if (is_s8<eT>::value)
    xd_cpu = clamp(xd_cpu, -5, 5);
  else if (is_u16<eT>::value)
    xd_cpu = clamp(xd_cpu, 0, 40);
  else if (is_s16<eT>::value)
    xd_cpu = clamp(xd_cpu, -31, 31);

  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = pow(x, exponent);
  arma::Mat<eT> y_cpu = pow(x_cpu, exponent);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      // Casting issues combined with pow() implementational differences could result in the GPU solution appearing to be off by 1.
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))).margin(1) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_pow_1", "[eop_scalar]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  test_pow<eT>(0);
  test_pow<eT>(1);
  test_pow<eT>(2);
  test_pow<eT>(3);
  test_pow<eT>(-1);
  }



TEMPLATE_TEST_CASE("eop_pow_2", "[eop_scalar]", COOT_INTEGRAL_TEST_TYPES)
  {
  typedef TestType eT;

  test_pow<eT>(0);
  test_pow<eT>(1);
  test_pow<eT>(2);
  test_pow<eT>(3);
  }



TEMPLATE_TEST_CASE("eop_floor", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = floor(x);
  arma::Mat<eT> y_cpu = floor(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_ceil", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = ceil(x);
  arma::Mat<eT> y_cpu = ceil(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_round", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = round(x);
  arma::Mat<eT> y_cpu = round(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_trunc", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = trunc(x);
  arma::Mat<eT> y_cpu = trunc(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_sign", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = sign(x);
  arma::Mat<eT> y_cpu = sign(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_erf", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = erf(x);
  arma::Mat<eT> y_cpu = erf(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      // Small floating-point implementational differences can result in an off-by-one error.
      if (!is_real<eT>::value)
        REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))).margin(1) );
      else
        REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_erfc", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 50;
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = erfc(x);
  arma::Mat<eT> y_cpu = erfc(x_cpu);

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      // Small floating-point implementational differences can result in an off-by-one error.
      if (!is_real<eT>::value)
        REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))).margin(1) );
      else
        REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))).margin(1e-5) );
      }
    }
  }



TEMPLATE_TEST_CASE("eop_lgamma", "[eop_scalar]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::mat xd_cpu(5, 5, arma::fill::randu);
  xd_cpu *= 5;
  xd_cpu += 1; // lgamma(x) is undefined for x <= 0
  arma::Mat<eT> x_cpu = arma::conv_to<arma::Mat<eT>>::from(xd_cpu);

  Mat<eT> x(x_cpu);

  Mat<eT> y = lgamma(x);
  arma::Mat<eT> y_cpu = lgamma(x_cpu);

  const double tolerance = 5e-4;

  for (uword r = 0; r < 5; ++r)
    {
    for (uword c = 0; c < 5; ++c)
      {
      REQUIRE( eT(y(r, c)) == Approx(eT(y_cpu(r, c))).epsilon(tolerance) );
      }
    }
  }



// Ensure that a doubly-applied eOp still compiles correctly to a single
// generated kernel.
TEMPLATE_TEST_CASE("eop_double", "[eop_scalar]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(100, 100, distr_param(1, 25));

  Mat<eT> Y1 = replace(replace(X, (eT) 2, (eT) 3), (eT) 3, (eT) 4);

  Mat<eT> Y2a = replace(X, (eT) 2, (eT) 3);
  Mat<eT> Y2 = replace(Y2a, (eT) 3, (eT) 4);

  REQUIRE( approx_equal( Y1, Y2, "both", eT(1e-5), eT(1e-5) ) );
  }



// Ensure that a doubly-applied eOp that uses different types still compiles
// correctly to a single generated kernel.
TEMPLATE_TEST_CASE("eop_double_mtop", "[eop_scalar]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  fmat X = randi<fmat>(100, 100, distr_param(50, 100));

  Mat<eT> Y1 = log(conv_to<Mat<eT>>::from(log(X)));

  fmat Y2a = log(X);
  Mat<eT> Y2b = conv_to<Mat<eT>>::from(Y2a);
  Mat<eT> Y2 = log(Y2b);

  REQUIRE( approx_equal( Y1, Y2, "both", eT(1e-5), eT(1e-5) ) );
  }
