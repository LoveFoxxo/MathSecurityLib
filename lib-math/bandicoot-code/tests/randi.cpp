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

TEMPLATE_TEST_CASE("randi_1", "[randi]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> f = randi<Mat<eT>>(1000, 1000);
  arma::Mat<eT> f_cpu(f);

  for (uword c = 0; c < 1000; ++c)
    {
    for (uword r = 0; r < 1000; ++r)
      {
      REQUIRE( eT(f_cpu(r, c)) >= eT(0) );
      REQUIRE( eT(f_cpu(r, c)) <= eT(Datum<int>::max) );
      }
    }
  }



template<typename eT>
void test_randi_range(int lo, int hi)
  {
  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> f = randi<Mat<eT>>(1000, 1000, distr_param(lo, hi));

  REQUIRE( all( all( f >= eT(lo) ) ) );
  REQUIRE( all( all( f <= eT(hi) ) ) );
  }



TEMPLATE_TEST_CASE("randi_range_1", "[randi]", COOT_ALL_TEST_TYPES)
  {
  test_randi_range<TestType>(0, 50);
  }



TEMPLATE_TEST_CASE("randi_range_2", "[randi]", COOT_SIGNED_TEST_TYPES)
  {
  test_randi_range<TestType>(-75, 12);
  }



// Test Row/Col randi().
template<typename eT>
void test_row_col_randi(int lo, int hi)
  {
  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r1 = randi<Row<eT>>(1000, distr_param(lo, hi));
  Row<eT> r2 = randi<Row<eT>>(1, 1000, distr_param(lo, hi));

  Col<eT> c1 = randi<Col<eT>>(1000, distr_param(lo, hi));
  Col<eT> c2 = randi<Col<eT>>(1000, 1, distr_param(lo, hi));

  REQUIRE( r1.n_elem == 1000 );
  REQUIRE( r2.n_elem == 1000 );
  REQUIRE( c1.n_elem == 1000 );
  REQUIRE( c2.n_elem == 1000 );

  REQUIRE( all( r1 >= eT(lo) ) );
  REQUIRE( all( r1 <= eT(hi) ) );
  REQUIRE( all( r2 >= eT(lo) ) );
  REQUIRE( all( r2 <= eT(hi) ) );
  REQUIRE( all( c1 >= eT(lo) ) );
  REQUIRE( all( c1 <= eT(hi) ) );
  REQUIRE( all( c2 >= eT(lo) ) );
  REQUIRE( all( c2 <= eT(hi) ) );
  }



TEMPLATE_TEST_CASE("randi_row_col_1", "[randi]", COOT_TEST_TYPES)
  {
  test_row_col_randi<TestType>(0, 500);
  }



TEMPLATE_TEST_CASE("randi_row_col_2", "[randi]", COOT_SIGNED_TEST_TYPES)
  {
  test_row_col_randi<TestType>(-125, 125);
  }



template<typename eT>
void test_randi_distr(int lo, int hi)
  {
  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Sample a large number of random values.
  // They are already binned, so the empirically observed probability of each value is (1 / (hi - lo)).

  Row<eT> f = randi<Row<eT>>(10000, distr_param(lo, hi));
  arma::Row<size_t> bin_counts(hi - lo + 1);
  bin_counts.zeros();
  typedef typename arma_type<eT>::type aT;
  Row<aT> f_conv = conv_to<Row<aT>>::from(f);
  arma::Row<aT> f_cpu(f_conv);
  for (uword i = 0; i < 10000; ++i)
    {
    const aT val = f_cpu[i];
    bin_counts[val - lo]++;
    }

  // Each bin contains the sum of samples of n = 10k Bernoulli trials with p = (1 / (hi - lo)).
  // These bounds are computed in the same way as the randn() tests.

  arma::rowvec log_facts(10001);
  log_facts[0] = 0.0;
  log_facts[1] = 0.0;
  for (uword i = 2; i < 10001; ++i)
    {
    log_facts[i] = log_facts[i - 1] + std::log(i);
    }

  arma::rowvec log_combs(10001);
  for (uword i = 0; i < 10001; ++i)
    {
    // Fill with log(10k! / (i! * (10k - i)!))
    log_combs[i] = log_facts[10000] - (log_facts[i] + log_facts[10000 - i]);
    }

  size_t x = 0;
  size_t lower = 10001, upper = 0;
  double cdf = 0.0;
  const double p = 1.0 / double(hi - lo);
  while (x <= 10000)
    {
    const double log_comb = log_combs[x];
    const double log_prob = x * std::log(p) + (10000 - x) * std::log(1.0 - p);
    const double log_pdf = log_comb + log_prob;
    cdf += std::exp(log_pdf);
    if (cdf > 0.5e-9 && lower > 10000) // only set it once
      {
      lower = x - 1;
      }
    else if (cdf > 0.9999999)
      {
      upper = x;
      break;
      }

    ++x;
    }

  for (size_t i = 0; i < bin_counts.n_elem; ++i)
    {
    REQUIRE( bin_counts[i] > lower );
    REQUIRE( bin_counts[i] < upper );
    }
  }



TEMPLATE_TEST_CASE("randi_distr_1", "[randi]", COOT_ALL_TEST_TYPES)
  {
  test_randi_distr<TestType>(0, 67);
  }



TEMPLATE_TEST_CASE("randi_distr_2", "[randi]", COOT_SIGNED_TEST_TYPES)
  {
  test_randi_distr<TestType>(-11, 17);
  }



TEMPLATE_TEST_CASE("randi_standalone_sizecube", "[randi]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(SizeCube(3, 4, 5), distr_param(5, 50));
  Cube<eT> y(5, 6, 7);
  y.fill(eT(3));
  y.subcube(1, 1, 1, 3, 4, 5) = randi<Cube<eT>>(SizeCube(3, 4, 5), distr_param(5, 50));

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_slices == 5 );

  arma::Cube<eT> x_cpu(x);
  arma::Cube<eT> y_cpu(y);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x_cpu(r, c, s)) >= eT(5) );
        REQUIRE( eT(x_cpu(r, c, s)) <= eT(50) );
        REQUIRE( eT(y_cpu(1 + r, 1 + c, 1 + s)) >= eT(5) );
        REQUIRE( eT(y_cpu(1 + r, 1 + c, 1 + s)) <= eT(50) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("randi_standalone_cube", "[randi]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(3, 4, 5, distr_param(5, 50));
  Cube<eT> y(5, 6, 7);
  y.fill(eT(3));
  y.subcube(1, 1, 1, 3, 4, 5) = randi<Cube<eT>>(3, 4, 5, distr_param(5, 50));

  REQUIRE( x.n_rows == 3 );
  REQUIRE( x.n_cols == 4 );
  REQUIRE( x.n_slices == 5 );

  arma::Cube<eT> x_cpu(x);
  arma::Cube<eT> y_cpu(y);

  for (uword s = 0; s < x.n_slices; ++s)
    {
    for (uword c = 0; c < x.n_cols; ++c)
      {
      for (uword r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x_cpu(r, c, s)) >= eT(5) );
        REQUIRE( eT(x_cpu(r, c, s)) <= eT(50) );
        REQUIRE( eT(y_cpu(1 + r, 1 + c, 1 + s)) >= eT(5) );
        REQUIRE( eT(y_cpu(1 + r, 1 + c, 1 + s)) <= eT(50) );
        }
      }
    }
  }
