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

#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"
#include <typeinfo>

using namespace coot;

// The simplest possible conv_to test; however, Armadillo is not included, so this tests that conv_to will still work even without Armadillo fully defined.
TEMPLATE_TEST_CASE("conv_to_simple_no_arma", "[conv_to]", COOT_ALL_TWOWAY_TEST_TYPES)
  {
  typedef typename TestType::first_type eT1;
  typedef typename TestType::second_type eT2;

  if (!coot_rt_t::is_supported_type<eT1>() || !coot_rt_t::is_supported_type<eT2>())
    {
    return;
    }

  Mat<eT1> x(5, 5);
  for (uword i = 0; i < 25; ++i)
    x[i] = i + 1;

  Mat<eT2> y = conv_to<Mat<eT2>>::from(x);

  for (uword i = 0; i < 25; ++i)
    REQUIRE( (eT2) y[i] == Approx((eT2) (i + 1)) );
  }
