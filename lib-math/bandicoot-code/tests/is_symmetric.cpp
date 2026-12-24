// Copyright 2026 Conrad Sanderson (https://conradsanderson.id.au)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// https://www.apache.org/licenses/LICENSE-2.0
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

using namespace coot;

TEMPLATE_TEST_CASE("is_symmetric_1", "[is_symmetric]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  Mat<eT> A(10, 10, fill::randu);  // square, but not symmetric
  
  Mat<eT> B = A + A.t();  // should be symmetric
  Mat<eT> C = A * A.t();  // should be symmetric (and likely positive definite)
  
  Mat<eT> D(9, 10, fill::randu);  // non-square
  
  bool status1_A = A.is_symmetric();
  bool status1_B = B.is_symmetric();
  bool status1_C = C.is_symmetric();
  bool status1_D = D.is_symmetric();
  
  bool status2_A = A.is_symmetric(datum::eps);
  bool status2_B = B.is_symmetric(datum::eps);
  bool status2_C = C.is_symmetric(datum::eps);
  bool status2_D = D.is_symmetric(datum::eps);
  
  REQUIRE(status1_A == false);
  REQUIRE(status1_B == true );
  REQUIRE(status1_C == true );
  REQUIRE(status1_D == false);
  
  REQUIRE(status2_A == false);
  REQUIRE(status2_B == true );
  REQUIRE(status2_C == true );
  REQUIRE(status2_D == false);
  }


// TODO: add tests for .is_hermitian() once support for complex numbers is added
