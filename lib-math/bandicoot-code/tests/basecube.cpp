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

TEMPLATE_TEST_CASE("basecube_is_finite", "[basecube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> a = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));
  Cube<eT> b = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));

  REQUIRE( (a + b).is_finite() );
  REQUIRE( (a * 2).is_finite() );
  REQUIRE( conv_to<Cube<u32>>::from(a).is_finite() );
  }



TEMPLATE_TEST_CASE("basecube_is_finite_not_finite", "[basecube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> a = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));
  Cube<eT> b = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));

  a[3] = Datum<eT>::nan;
  b[4] = Datum<eT>::nan;

  REQUIRE( !(a + b).is_finite() );
  REQUIRE( !(a * 2).is_finite() );
  REQUIRE( conv_to<Cube<u32>>::from(a).is_finite() );

  a[3] = Datum<eT>::inf;
  b[4] = Datum<eT>::inf;

  REQUIRE( !(a + b).is_finite() );
  REQUIRE( !(a * 2).is_finite() );
  REQUIRE( conv_to<Cube<u32>>::from(a).is_finite() );

  a[3] = -Datum<eT>::inf;
  b[4] = -Datum<eT>::inf;

  REQUIRE( !(a + b).is_finite() );
  REQUIRE( !(a * 2).is_finite() );
  REQUIRE( conv_to<Cube<u32>>::from(a).is_finite() );

  a[3] = eT(0);
  b[4] = eT(0);

  REQUIRE( (a + b).is_finite() );
  REQUIRE( (a * 2).is_finite() );
  REQUIRE( conv_to<Cube<u32>>::from(a).is_finite() );
  }



TEMPLATE_TEST_CASE("basecube_has_inf", "[basecube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> a = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));
  Cube<eT> b = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));

  REQUIRE( !(a + b).has_inf() );
  REQUIRE( !(a * 2).has_inf() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_inf() );
  }



TEMPLATE_TEST_CASE("basecube_has_inf_not_finite", "[basecube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> a = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));
  Cube<eT> b = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));

  a[3] = Datum<eT>::nan;
  b[4] = Datum<eT>::nan;

  REQUIRE( !(a + b).has_inf() );
  REQUIRE( !(a * 2).has_inf() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_inf() );

  a[3] = Datum<eT>::inf;
  b[4] = Datum<eT>::inf;

  REQUIRE( (a + b).has_inf() );
  REQUIRE( (a * 2).has_inf() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_inf() );

  a[3] = -Datum<eT>::inf;
  b[4] = -Datum<eT>::inf;

  REQUIRE( (a + b).has_inf() );
  REQUIRE( (a * 2).has_inf() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_inf() );

  a[3] = eT(0);
  b[4] = eT(0);

  REQUIRE( !(a + b).has_inf() );
  REQUIRE( !(a * 2).has_inf() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_inf() );
  }



TEMPLATE_TEST_CASE("basecube_has_nan", "[basecube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> a = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));
  Cube<eT> b = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));

  REQUIRE( !(a + b).has_nan() );
  REQUIRE( !(a * 2).has_nan() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_nan() );
  }



TEMPLATE_TEST_CASE("basecube_has_nan_not_finite", "[basecube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> a = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));
  Cube<eT> b = randi<Cube<eT>>(10, 20, 30, distr_param(1, 10));

  a[3] = Datum<eT>::nan;
  b[4] = Datum<eT>::nan;

  REQUIRE( (a + b).has_nan() );
  REQUIRE( (a * 2).has_nan() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_nan() );

  a[3] = Datum<eT>::inf;
  b[4] = Datum<eT>::inf;

  REQUIRE( !(a + b).has_nan() );
  REQUIRE( !(a * 2).has_nan() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_nan() );

  a[3] = -Datum<eT>::inf;
  b[4] = -Datum<eT>::inf;

  REQUIRE( !(a + b).has_nan() );
  REQUIRE( !(a * 2).has_nan() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_nan() );

  a[3] = eT(0);
  b[4] = eT(0);

  REQUIRE( !(a + b).has_nan() );
  REQUIRE( !(a * 2).has_nan() );
  REQUIRE( !conv_to<Cube<u32>>::from(a).has_nan() );
  }
