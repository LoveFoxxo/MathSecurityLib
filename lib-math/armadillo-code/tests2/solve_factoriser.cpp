// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2015 Conrad Sanderson (http://conradsanderson.id.au)
// Copyright 2015 National ICT Australia (NICTA)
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
#include "catch.hpp"
#include "utils.hpp"

using namespace arma;



TEST_CASE("solve_factoriser_1", "[solve_factoriser]")
  {
  mat A(16, 16, fill::randu);
  mat B(16,  2, fill::randu);
  
  solve_factoriser sf;
  
  bool sf_status = sf.factorise(A);
  
  REQUIRE( sf_status == true );
  
  mat X1;
  mat X2;
  
  bool status1 = sf.solve(X1, B);
  bool status2 = solve(X2, A, B);
  
  REQUIRE( status1 == true );
  REQUIRE( status2 == true );
  
  REQUIRE( accu(abs(X1 - X2)) == Approx(0.0).margin(0.001) );
  }



TEST_CASE("solve_factoriser_2", "[solve_factoriser]")
  {
  mat A(16, 16, fill::randu);
  mat B(16,  2, fill::randu);
  
  A = A.t() * A;
  
  solve_factoriser sf;
  
  bool sf_status = sf.factorise(A, solve_opts::likely_sympd);
  
  REQUIRE( sf_status == true );
  
  mat X1;
  mat X2;
  
  bool status1 = sf.solve(X1, B);
  bool status2 = solve(X2, A, B, solve_opts::likely_sympd);
  
  REQUIRE( status1 == true );
  REQUIRE( status2 == true );
  
  REQUIRE( accu(abs(X1 - X2)) == Approx(0.0).margin(0.001) );
  }
