// Copyright 2026 Conrad Sanderson (https://conradsanderson.id.au)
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

using namespace coot;



TEMPLATE_TEST_CASE("smoke_test_inv", "[inv]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  Mat<eT> A(10, 10, fill::randu);
  
  Mat<eT> B;
  
  try
    {
    B = inv(A);
    }
  catch(...)
    {
    // std::cout << "*** smoke_test_inv: inv() failed" << std::endl;
    
    const bool inv_status1 = false;
    
    REQUIRE( inv_status1 == true );
    }
  
  Mat<eT> C;
  
  bool inv_status2 = inv(C, A);
  
  REQUIRE( inv_status2 == true );
  
  REQUIRE( B.n_rows == C.n_rows );
  REQUIRE( B.n_cols == C.n_cols );
  
  REQUIRE( accu(abs(B-C)) == eT(0) );
  
  if(false)
    {
    // for visual inspection; AB and BA should be approximately identity matrices
    
    std::cout << "*** smoke_test_inv: sizeof(eT): " << sizeof(eT) << std::endl;
    
    A.print("*** smoke_test_inv: A:");
    B.print("*** smoke_test_inv: B:");
    
    Mat<eT> AB = A * B;
    Mat<eT> BA = B * A;
    
    AB.print("*** smoke_test_inv: AB:");
    BA.print("*** smoke_test_inv: BA:");
    }
  }



TEMPLATE_TEST_CASE("inv_converted_to_solve", "[inv]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  Mat<eT> A(10, 10, fill::randu);
  
  Mat<eT> B(10, 10, fill::randu);
  
  Mat<eT> X1;
  
  try
    {
    X1 = inv(A) * B; // should be internally converted to solve(A,B);
    }
  catch(...)
    {
    // std::cout << "*** inv_converted_to_solve: inv(A)*B failed" << std::endl;
    
    const bool inv_status = false;
    
    REQUIRE( inv_status == true );
    }
  
  Mat<eT> X2;
  
  bool solve_status = solve(X2, A, B);
  
  REQUIRE( solve_status == true );
  
  REQUIRE( X1.n_rows == X2.n_rows );
  REQUIRE( X1.n_cols == X2.n_cols );
  
  REQUIRE( accu(abs(X1-X2)) == eT(0) );
  
  if(false)
    {
    // for visual inspection
    
    std::cout << "*** inv_converted_to_solve: sizeof(eT): " << sizeof(eT) << std::endl;
    
    A.print("*** inv_converted_to_solve: A:");
    B.print("*** inv_converted_to_solve: B:");
    
    X1.print("*** inv_converted_to_solve: X1:");
    }
  }
