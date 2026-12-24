// Copyright 2019 Ryan Curtin (http://www.ratml.org/)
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

#include <armadillo>
#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"
#include "test_function_tools.hpp"

using namespace coot;

TEMPLATE_TEST_CASE("plain_cube_times_plain_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(5, 4, 3, fill::randu);
  const Cube<eT> B(4, 5, 3, fill::randu);
  
  const Cube<eT> C = cubemul(A, B);
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = A.slice(s) * B.slice(s);
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("plain_cube_times_trans_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(5, 4, 3, fill::randu);
  const Cube<eT> B(5, 4, 3, fill::randu);
  
  const Cube<eT> C = cubemul(A, B.t());
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = A.slice(s) * B.slice(s).t();
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("trans_cube_times_plain_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(4, 5, 3, fill::randu);
  const Cube<eT> B(4, 5, 3, fill::randu);
  
  const Cube<eT> C = cubemul(trans(A), B);
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = trans(A.slice(s)) * B.slice(s);
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("trans_cube_times_trans_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(4, 5, 3, fill::randu);
  const Cube<eT> B(5, 4, 3, fill::randu);
  
  const Cube<eT> C = cubemul(trans(A), B.t());
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = trans(A.slice(s)) * B.slice(s).t();
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



//



TEMPLATE_TEST_CASE("plain_cube_times_plain_mat", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(5, 4, 3, fill::randu);
  const  Mat<eT> M(4, 5,    fill::randu);
  
  const Cube<eT> C = cubemul(A, M);
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = A.slice(s) * M;
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("plain_cube_times_trans_mat", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(5, 4, 3, fill::randu);
  const  Mat<eT> M(5, 4,    fill::randu);
  
  const Cube<eT> C = cubemul(A, M.t());
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = A.slice(s) * M.t();
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("trans_cube_times_plain_mat", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(4, 5, 3, fill::randu);
  const  Mat<eT> M(4, 5,    fill::randu);
  
  const Cube<eT> C = cubemul(trans(A), M);
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = trans(A.slice(s)) * M;
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("trans_cube_times_trans_mat", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const Cube<eT> A(5, 4, 3, fill::randu);
  const  Mat<eT> M(4, 5,    fill::randu);
  
  const Cube<eT> C = cubemul(trans(A), M.t());
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = trans(A.slice(s)) * M.t();
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



//



TEMPLATE_TEST_CASE("plain_mat_times_plain_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const  Mat<eT> M(5, 4,    fill::randu);
  const Cube<eT> B(4, 5, 3, fill::randu);
  
  const Cube<eT> C = cubemul(M, B);
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = M * B.slice(s);
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("plain_mat_times_trans_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const  Mat<eT> M(5, 4,    fill::randu);
  const Cube<eT> B(5, 4, 3, fill::randu);
  
  const Cube<eT> C = cubemul(M, B.t());
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = M * B.slice(s).t();
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("trans_mat_times_plain_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const  Mat<eT> M(4, 5,    fill::randu);
  const Cube<eT> B(4, 5, 3, fill::randu);
  
  const Cube<eT> C = cubemul(trans(M), B);
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = trans(M) * B.slice(s);
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }



TEMPLATE_TEST_CASE("trans_mat_times_trans_cube", "[cubemul]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;
  
  if(!coot_rt_t::is_supported_type<eT>())  { return; }
  
  const  Mat<eT> M(5, 4,    fill::randu);
  const Cube<eT> B(4, 5, 3, fill::randu);
  
  const Cube<eT> C = cubemul(trans(M), B.t());
  
  for(uword s=0; s < C.n_slices; ++s)
    {
    const Mat<eT> tmp = trans(M) * B.slice(s).t();
    
    const eT error = accu(abs(C.slice(s) - tmp));
    
    REQUIRE(error == eT(0));
    }
  }
