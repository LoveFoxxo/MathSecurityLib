// Copyright 2023 Ryan Curtin (http://www.ratml.org/)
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

TEMPLATE_TEST_CASE("approx_equal_trivial", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> A = randi<Mat<eT>>(3, 3, distr_param(1, 10));
  Mat<eT> B = A;

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == true );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == true );

  B += 10;

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == false );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == false );
  }



TEST_CASE("approx_equal_empty", "[approx_equal]")
  {
  fmat A, B;

  REQUIRE( approx_equal(A, B, "absdiff", 1e-5)       == true );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5)       == true );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == true );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5, 1e-5) == true );
  REQUIRE( approx_equal(A, B, "both",    1e-5, 1e-5) == true );
  }



TEST_CASE("approx_equal_invalid_method", "[approx_equal]")
  {
  fmat A(10, 10, fill::randu);
  fmat B(10, 10, fill::randu);

  bool result;
  REQUIRE_THROWS( result = approx_equal(A, B, "what", 1e-5) );
  }



TEST_CASE("approx_equal_different_size_1", "[approx_equal]")
  {
  fmat A(5, 3, fill::randu);
  fmat B = A.submat(0, 0, 3, 2);

  REQUIRE( approx_equal(A, B, "absdiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "both",    1e-5, 1e-5) == false );
  }



TEST_CASE("approx_equal_different_size_2", "[approx_equal]")
  {
  fmat A(5, 3, fill::randu);
  fmat B;

  REQUIRE( approx_equal(A, B, "absdiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "both",    1e-5, 1e-5) == false );

  REQUIRE( approx_equal(B, A, "absdiff", 1e-5)       == false );
  REQUIRE( approx_equal(B, A, "reldiff", 1e-5)       == false );
  REQUIRE( approx_equal(B, A, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(B, A, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(B, A, "both",    1e-5, 1e-5) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_rand", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  for (size_t trial = 0; trial < 10; ++trial)
    {
    Mat<eT> A = randi<Mat<eT>>(1000, 200, distr_param(1, 100));
    Mat<eT> B = randi<Mat<eT>>(1000, 200, distr_param(1, 100));

    typedef typename arma_type<eT>::type aT;
    Mat<aT> conv_A = conv_to<Mat<aT>>::from(A);
    Mat<aT> conv_B = conv_to<Mat<aT>>::from(B);
    arma::Mat<aT> A_cpu(conv_A);
    arma::Mat<aT> B_cpu(conv_B);

    REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == arma::approx_equal(A_cpu, B_cpu, "absdiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == arma::approx_equal(A_cpu, B_cpu, "reldiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(A_cpu, B_cpu, "absdiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(A_cpu, B_cpu, "reldiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == arma::approx_equal(A_cpu, B_cpu, "both",    aT(1e-5), aT(1e-5)) );

    REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == arma::approx_equal(B_cpu, A_cpu, "absdiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == arma::approx_equal(B_cpu, A_cpu, "reldiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(B_cpu, A_cpu, "absdiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(B_cpu, A_cpu, "reldiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == arma::approx_equal(B_cpu, A_cpu, "both",    aT(1e-5), aT(1e-5)) );
    }
  }



TEMPLATE_TEST_CASE("approx_equal_add_random_noise", "[approx_equal]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> A(250, 750, fill::randu);
  // Remove all zeros from the matrix.
  A.replace(eT(0), eT(0.5));
  Mat<eT> B = A;

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == true );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == true );

  A += 1;
  B += 1;
  B += (eT) 1e-7; // also add a little bit extra so they are not exactly the same

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-3), eT(1e-3)) == true );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-3), eT(1e-3)) == true );
  }



TEMPLATE_TEST_CASE("approx_equal_abstol_checks", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> A(1, 1);
  Mat<eT> B(1, 1);

  A(0, 0) = (eT) 1;
  B(0, 0) = (eT) 3;

  REQUIRE( approx_equal(A, B, "absdiff", 3)           == true );
  REQUIRE( approx_equal(A, B, "absdiff", 3, eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "absdiff", 3)           == true );
  REQUIRE( approx_equal(B, A, "absdiff", 3, eT(1e-5)) == true );

  REQUIRE( approx_equal(A, B, "absdiff", 1)           == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1, eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "absdiff", 1)           == false );
  REQUIRE( approx_equal(B, A, "absdiff", 1, eT(1e-5)) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_abstol_checks_2", "[approx_equal]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> A(1, 1);
  Mat<eT> B(1, 1);

  A(0, 0) = (eT) 0.0;
  B(0, 0) = (eT) 0.1;

  REQUIRE( approx_equal(A, B, "absdiff", eT(0.101))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(0.101), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.101))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.101), eT(1e-5)) == true );

  REQUIRE( approx_equal(A, B, "absdiff", eT(0.099))           == false );
  REQUIRE( approx_equal(A, B, "absdiff", eT(0.099), eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.099))           == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.099), eT(1e-5)) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_reltol_checks", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> A(1, 1);
  Mat<eT> B(1, 1);

  A(0, 0) = (eT) 1;
  B(0, 0) = (eT) 3;

  REQUIRE( approx_equal(A, B, "reldiff", eT(1))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1)) == true );
  }



TEMPLATE_TEST_CASE("approx_equal_reltol_checks_2", "[approx_equal]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // bf16 is too low-tolerance for this test.
  if (is_bf16<eT>::value)
    {
    return;
    }

  Mat<eT> A(1, 1);
  Mat<eT> B(1, 1);

  A(0, 0) = (eT) 10.1;
  B(0, 0) = (eT) 10.2;

  REQUIRE( approx_equal(A, B, "reldiff", eT(0.01))             == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(0.01))             == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.0001), eT(0.01)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.0001), eT(0.01)) == true );

  REQUIRE( approx_equal(A, B, "reldiff", eT(0.0097))      == false );
  REQUIRE( approx_equal(A, B, "reldiff", eT(0.0097))      == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.1), eT(0.0097)) == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.1), eT(0.0097)) == false );
  }



// Note: tolerances are too close for fp16.
TEMPLATE_TEST_CASE("approx_equal_both_diff_tols", "[approx_equal]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> A(1, 1);
  Mat<eT> B(1, 1);

  A(0, 0) = (eT) 10.1;
  B(0, 0) = (eT) 10.2;

  // Use the smallest possible passing tolerances.
  REQUIRE( approx_equal(A, B, "both", 0.101, 0.01) == true );
  REQUIRE( approx_equal(B, A, "both", 0.101, 0.01) == true );

  // Break the absolute tolerance.
  REQUIRE( approx_equal(A, B, "both", 0.099, 0.01) == false );
  REQUIRE( approx_equal(B, A, "both", 0.099, 0.01) == false );

  // Break the relative tolerance.
  REQUIRE( approx_equal(A, B, "both", 0.101, 0.0097) == false );
  REQUIRE( approx_equal(B, A, "both", 0.101, 0.0097) == false );

  // Break both tolerances.
  REQUIRE( approx_equal(A, B, "both", 0.099, 0.0097) == false );
  REQUIRE( approx_equal(B, A, "both", 0.099, 0.0097) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_subviews", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {

  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> A = randi<Mat<eT>>(100, 250, distr_param(1, 10));
  Mat<eT> C = randi<Mat<eT>>(100, 250, distr_param(1, 10));
  Mat<eT> D = C;
  D.submat(3, 3, 5, 5) = A.submat(3, 3, 5, 5);
  D.submat(7, 7, 9, 9) = A.submat(3, 3, 5, 5);

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));

  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(4, 4, 6, 6), "absdiff", tol)      == false );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(4, 4, 6, 6), "reldiff", tol)      == false );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(4, 4, 6, 6), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(4, 4, 6, 6), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(4, 4, 6, 6), "both",    tol, tol) == false );

  REQUIRE( approx_equal(D.submat(4, 4, 6, 6), A.submat(3, 3, 5, 5), "absdiff", tol)      == false );
  REQUIRE( approx_equal(D.submat(4, 4, 6, 6), A.submat(3, 3, 5, 5), "reldiff", tol)      == false );
  REQUIRE( approx_equal(D.submat(4, 4, 6, 6), A.submat(3, 3, 5, 5), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(D.submat(4, 4, 6, 6), A.submat(3, 3, 5, 5), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(D.submat(4, 4, 6, 6), A.submat(3, 3, 5, 5), "both",    tol, tol) == false );

  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(3, 3, 5, 5), "absdiff", tol)      == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(3, 3, 5, 5), "reldiff", tol)      == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(3, 3, 5, 5), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(3, 3, 5, 5), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(3, 3, 5, 5), "both",    tol, tol) == true );

  REQUIRE( approx_equal(D.submat(3, 3, 5, 5), A.submat(3, 3, 5, 5), "absdiff", tol)      == true );
  REQUIRE( approx_equal(D.submat(3, 3, 5, 5), A.submat(3, 3, 5, 5), "reldiff", tol)      == true );
  REQUIRE( approx_equal(D.submat(3, 3, 5, 5), A.submat(3, 3, 5, 5), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(D.submat(3, 3, 5, 5), A.submat(3, 3, 5, 5), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(D.submat(3, 3, 5, 5), A.submat(3, 3, 5, 5), "both",    tol, tol) == true );

  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(7, 7, 9, 9), "absdiff", tol)      == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(7, 7, 9, 9), "reldiff", tol)      == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(7, 7, 9, 9), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(7, 7, 9, 9), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A.submat(3, 3, 5, 5), D.submat(7, 7, 9, 9), "both",    tol, tol) == true );

  REQUIRE( approx_equal(D.submat(7, 7, 9, 9), A.submat(3, 3, 5, 5), "absdiff", tol)      == true );
  REQUIRE( approx_equal(D.submat(7, 7, 9, 9), A.submat(3, 3, 5, 5), "reldiff", tol)      == true );
  REQUIRE( approx_equal(D.submat(7, 7, 9, 9), A.submat(3, 3, 5, 5), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(D.submat(7, 7, 9, 9), A.submat(3, 3, 5, 5), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(D.submat(7, 7, 9, 9), A.submat(3, 3, 5, 5), "both",    tol, tol) == true );
  }



TEMPLATE_TEST_CASE("approx_equal_vector_subviews", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> A = randi<Col<eT>>(10000, distr_param(1, 10));
  Col<eT> B = A;
  Col<eT> C = randi<Col<eT>>(10000, distr_param(1, 10));
  Col<eT> D = C;
  D.subvec(0, 5000) = A.subvec(0, 5000);

  const eT tol = (is_fp16<eT>::value ? eT(0.01) : eT(1e-5));

  REQUIRE( approx_equal(A, B, "absdiff", tol)      == true );
  REQUIRE( approx_equal(A, B, "reldiff", tol)      == true );
  REQUIRE( approx_equal(A, B, "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A, B, "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A, B, "both",    tol, tol) == true );

  REQUIRE( approx_equal(B, A, "absdiff", tol)      == true );
  REQUIRE( approx_equal(B, A, "reldiff", tol)      == true );
  REQUIRE( approx_equal(B, A, "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(B, A, "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(B, A, "both",    tol, tol) == true );

  REQUIRE( approx_equal(A, C, "absdiff", tol)      == false );
  REQUIRE( approx_equal(A, C, "reldiff", tol)      == false );
  REQUIRE( approx_equal(A, C, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A, C, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A, C, "both",    tol, tol) == false );

  REQUIRE( approx_equal(C, A, "absdiff", tol)      == false );
  REQUIRE( approx_equal(C, A, "reldiff", tol)      == false );
  REQUIRE( approx_equal(C, A, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(C, A, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(C, A, "both",    tol, tol) == false );

  REQUIRE( approx_equal(A, D, "absdiff", tol)      == false );
  REQUIRE( approx_equal(A, D, "reldiff", tol)      == false );
  REQUIRE( approx_equal(A, D, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A, D, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A, D, "both",    tol, tol) == false );

  REQUIRE( approx_equal(D, A, "absdiff", tol)      == false );
  REQUIRE( approx_equal(D, A, "reldiff", tol)      == false );
  REQUIRE( approx_equal(D, A, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(D, A, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(D, A, "both",    tol, tol) == false );

  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "absdiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "absdiff", tol)      == true );

  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );

  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "absdiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "reldiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "absdiff", tol)      == false );

  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "reldiff", tol)      == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == false );

  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "absdiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "absdiff", tol)      == true );

  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );

  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "reldiff", tol)      == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "both",    tol, tol) == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "both",    tol, tol) == false );

  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "absdiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "reldiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "absdiff", tol)      == false );
  }



TEMPLATE_TEST_CASE("approx_equal_row_subviews", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> A = randi<Row<eT>>(10000, distr_param(1, 10));
  Row<eT> B = A;
  Row<eT> C = randi<Row<eT>>(10000, distr_param(1, 10));
  Row<eT> D = C;
  D.subvec(0, 5000) = A.subvec(0, 5000);

  const eT tol = (is_fp16<eT>::value ? eT(0.001) : eT(1e-5));

  REQUIRE( approx_equal(A, B, "absdiff", tol)      == true );
  REQUIRE( approx_equal(A, B, "reldiff", tol)      == true );
  REQUIRE( approx_equal(A, B, "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A, B, "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A, B, "both",    tol, tol) == true );

  REQUIRE( approx_equal(B, A, "absdiff", tol)      == true );
  REQUIRE( approx_equal(B, A, "reldiff", tol)      == true );
  REQUIRE( approx_equal(B, A, "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(B, A, "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(B, A, "both",    tol, tol) == true );

  REQUIRE( approx_equal(A, C, "absdiff", tol)      == false );
  REQUIRE( approx_equal(A, C, "reldiff", tol)      == false );
  REQUIRE( approx_equal(A, C, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A, C, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A, C, "both",    tol, tol) == false );

  REQUIRE( approx_equal(C, A, "absdiff", tol)      == false );
  REQUIRE( approx_equal(C, A, "reldiff", tol)      == false );
  REQUIRE( approx_equal(C, A, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(C, A, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(C, A, "both",    tol, tol) == false );

  REQUIRE( approx_equal(A, D, "absdiff", tol)      == false );
  REQUIRE( approx_equal(A, D, "reldiff", tol)      == false );
  REQUIRE( approx_equal(A, D, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A, D, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A, D, "both",    tol, tol) == false );

  REQUIRE( approx_equal(D, A, "absdiff", tol)      == false );
  REQUIRE( approx_equal(D, A, "reldiff", tol)      == false );
  REQUIRE( approx_equal(D, A, "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(D, A, "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(D, A, "both",    tol, tol) == false );

  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "absdiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), B.subvec(100, 250), "absdiff", tol)      == true );

  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );
  REQUIRE( approx_equal(B.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );

  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "absdiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "reldiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 250), C.subvec(100, 250), "absdiff", tol)      == false );

  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "reldiff", tol)      == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == false );
  REQUIRE( approx_equal(C.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == false );

  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "absdiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(A.subvec(100, 250), D.subvec(100, 250), "absdiff", tol)      == true );

  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "reldiff", tol)      == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "absdiff", tol, tol) == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "reldiff", tol, tol) == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );
  REQUIRE( approx_equal(D.subvec(100, 250), A.subvec(100, 250), "both",    tol, tol) == true );

  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "reldiff", tol)      == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "both",    tol, tol) == false );
  REQUIRE( approx_equal(D.subvec(100, 5010), A.subvec(100, 5010), "both",    tol, tol) == false );

  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "absdiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "reldiff", tol)      == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "absdiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "reldiff", tol, tol) == false );
  REQUIRE( approx_equal(A.subvec(100, 5010), D.subvec(100, 5010), "absdiff", tol)      == false );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_trivial", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> A = randi<Cube<eT>>(3, 3, 3, distr_param(1, 10));
  Cube<eT> B = A;

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == true );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == true );

  B += 10;

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == false );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == false );
  }



TEST_CASE("approx_equal_cube_empty", "[approx_equal]")
  {
  fcube A, B;

  REQUIRE( approx_equal(A, B, "absdiff", 1e-5)       == true );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5)       == true );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == true );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5, 1e-5) == true );
  REQUIRE( approx_equal(A, B, "both",    1e-5, 1e-5) == true );
  }



TEST_CASE("approx_equal_cube_invalid_method", "[approx_equal]")
  {
  fcube A(10, 10, 10, fill::randu);
  fcube B(10, 10, 10, fill::randu);

  bool result;
  REQUIRE_THROWS( result = approx_equal(A, B, "what", 1e-5) );
  }



TEST_CASE("approx_equal_cube_different_size_1", "[approx_equal]")
  {
  fcube A(5, 6, 8, fill::randu);
  fcube B = A.subcube(0, 0, 3, 4, 1, 4);

  REQUIRE( approx_equal(A, B, "absdiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "both",    1e-5, 1e-5) == false );
  }



TEST_CASE("approx_equal_cube_different_size_2", "[approx_equal]")
  {
  fcube A(5, 3, 1, fill::randu);
  fcube B;

  REQUIRE( approx_equal(A, B, "absdiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "reldiff", 1e-5)       == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(A, B, "both",    1e-5, 1e-5) == false );

  REQUIRE( approx_equal(B, A, "absdiff", 1e-5)       == false );
  REQUIRE( approx_equal(B, A, "reldiff", 1e-5)       == false );
  REQUIRE( approx_equal(B, A, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(B, A, "absdiff", 1e-5, 1e-5) == false );
  REQUIRE( approx_equal(B, A, "both",    1e-5, 1e-5) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_rand", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  for (size_t trial = 0; trial < 10; ++trial)
    {
    Cube<eT> A = randi<Cube<eT>>(1000, 200, 3, distr_param(1, 100));
    Cube<eT> B = randi<Cube<eT>>(1000, 200, 3, distr_param(1, 100));

    typedef typename arma_type<eT>::type aT;
    Cube<aT> conv_A = conv_to<Cube<aT>>::from(A);
    Cube<aT> conv_B = conv_to<Cube<aT>>::from(B);
    arma::Cube<aT> A_cpu(conv_A);
    arma::Cube<aT> B_cpu(conv_B);

    REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == arma::approx_equal(A_cpu, B_cpu, "absdiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == arma::approx_equal(A_cpu, B_cpu, "reldiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(A_cpu, B_cpu, "absdiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(A_cpu, B_cpu, "reldiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == arma::approx_equal(A_cpu, B_cpu, "both",    aT(1e-5), aT(1e-5)) );

    REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == arma::approx_equal(B_cpu, A_cpu, "absdiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == arma::approx_equal(B_cpu, A_cpu, "reldiff", aT(1e-5)          ) );
    REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(B_cpu, A_cpu, "absdiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == arma::approx_equal(B_cpu, A_cpu, "reldiff", aT(1e-5), aT(1e-5)) );
    REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == arma::approx_equal(B_cpu, A_cpu, "both",    aT(1e-5), aT(1e-5)) );
    }
  }



TEMPLATE_TEST_CASE("approx_equal_cube_add_random_noise", "[approx_equal]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> A(250, 150, 3, fill::randu);
  // Remove all zeros from the matrix.
  A.replace(eT(0), eT(0.5));
  Cube<eT> B = A;

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-5), eT(1e-5)) == true );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-5), eT(1e-5)) == true );

  A += 1;
  B += 1;
  B += (eT) 1e-7; // also add a little bit extra so they are not exactly the same

  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(A, B, "both",    eT(1e-3), eT(1e-3)) == true );

  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-3))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-3), eT(1e-3)) == true );
  REQUIRE( approx_equal(B, A, "both",    eT(1e-3), eT(1e-3)) == true );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_abstol_checks", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> A(1, 1, 1);
  Cube<eT> B(1, 1, 1);

  A(0, 0, 0) = (eT) 1;
  B(0, 0, 0) = (eT) 3;

  REQUIRE( approx_equal(A, B, "absdiff", eT(3))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(3), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(3))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(3), eT(1e-5)) == true );

  REQUIRE( approx_equal(A, B, "absdiff", eT(1))           == false );
  REQUIRE( approx_equal(A, B, "absdiff", eT(1), eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1))           == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(1), eT(1e-5)) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_abstol_checks_2", "[approx_equal]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> A(1, 1, 1);
  Cube<eT> B(1, 1, 1);

  A(0, 0, 0) = (eT) 0.0;
  B(0, 0, 0) = (eT) 0.1;

  REQUIRE( approx_equal(A, B, "absdiff", eT(0.101))           == true );
  REQUIRE( approx_equal(A, B, "absdiff", eT(0.101), eT(1e-5)) == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.101))           == true );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.101), eT(1e-5)) == true );

  REQUIRE( approx_equal(A, B, "absdiff", eT(0.099))           == false );
  REQUIRE( approx_equal(A, B, "absdiff", eT(0.099), eT(1e-5)) == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.099))           == false );
  REQUIRE( approx_equal(B, A, "absdiff", eT(0.099), eT(1e-5)) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_reltol_checks", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> A(1, 1, 1);
  Cube<eT> B(1, 1, 1);

  A(0, 0, 0) = (eT) 1;
  B(0, 0, 0) = (eT) 3;

  REQUIRE( approx_equal(A, B, "reldiff", eT(1))           == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(1e-5), eT(1)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1))           == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(1e-5), eT(1)) == true );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_reltol_checks_2", "[approx_equal]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // bf16 does not have enough precision for this.
  if (is_bf16<eT>::value)
    {
    return;
    }

  Cube<eT> A(1, 1, 1);
  Cube<eT> B(1, 1, 1);

  A(0, 0, 0) = (eT) 10.1;
  B(0, 0, 0) = (eT) 10.2;

  REQUIRE( approx_equal(A, B, "reldiff", eT(0.01))             == true );
  REQUIRE( approx_equal(A, B, "reldiff", eT(0.01))             == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.0001), eT(0.01)) == true );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.0001), eT(0.01)) == true );

  REQUIRE( approx_equal(A, B, "reldiff", eT(0.0097))          == false );
  REQUIRE( approx_equal(A, B, "reldiff", eT(0.0097))          == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.1), eT(0.0097)) == false );
  REQUIRE( approx_equal(B, A, "reldiff", eT(0.1), eT(0.0097)) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_both_diff_tols", "[approx_equal]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> A(1, 1, 1);
  Cube<eT> B(1, 1, 1);

  A(0, 0, 0) = (eT) 10.1;
  B(0, 0, 0) = (eT) 10.2;

  // Use the smallest possible passing tolerances.
  REQUIRE( approx_equal(A, B, "both", eT(0.101), eT(0.01)) == true );
  REQUIRE( approx_equal(B, A, "both", eT(0.101), eT(0.01)) == true );

  // Break the absolute tolerance.
  REQUIRE( approx_equal(A, B, "both", eT(0.099), eT(0.01)) == false );
  REQUIRE( approx_equal(B, A, "both", eT(0.099), eT(0.01)) == false );

  // Break the relative tolerance.
  REQUIRE( approx_equal(A, B, "both", eT(0.101), eT(0.0097)) == false );
  REQUIRE( approx_equal(B, A, "both", eT(0.101), eT(0.0097)) == false );

  // Break both tolerances.
  REQUIRE( approx_equal(A, B, "both", eT(0.099), eT(0.0097)) == false );
  REQUIRE( approx_equal(B, A, "both", eT(0.099), eT(0.0097)) == false );
  }



TEMPLATE_TEST_CASE("approx_equal_cube_subcubes", "[approx_equal]", COOT_ALL_TEST_TYPES)
  {

  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> A = randi<Cube<eT>>(100, 15, 25, distr_param(1, 10));
  Cube<eT> C = randi<Cube<eT>>(100, 15, 25, distr_param(1, 10));
  Cube<eT> D = C;
  D.subcube(3, 3, 3, 5, 5, 5) = A.subcube(3, 3, 3, 5, 5, 5);
  D.subcube(7, 7, 7, 9, 9, 9) = A.subcube(3, 3, 3, 5, 5, 5);

  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(4, 4, 4, 6, 6, 6), "absdiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(4, 4, 4, 6, 6, 6), "reldiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(4, 4, 4, 6, 6, 6), "absdiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(4, 4, 4, 6, 6, 6), "reldiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(4, 4, 4, 6, 6, 6), "both",    eT(1e-5), eT(1e-5)) == false );

  REQUIRE( approx_equal(D.subcube(4, 4, 4, 6, 6, 6), A.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(D.subcube(4, 4, 4, 6, 6, 6), A.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5))           == false );
  REQUIRE( approx_equal(D.subcube(4, 4, 4, 6, 6, 6), A.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(D.subcube(4, 4, 4, 6, 6, 6), A.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5), eT(1e-5)) == false );
  REQUIRE( approx_equal(D.subcube(4, 4, 4, 6, 6, 6), A.subcube(3, 3, 3, 5, 5, 5), "both",    eT(1e-5), eT(1e-5)) == false );

  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(3, 3, 3, 5, 5, 5), "both",    eT(1e-5), eT(1e-5)) == true );

  REQUIRE( approx_equal(D.subcube(3, 3, 3, 5, 5, 5), A.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(D.subcube(3, 3, 3, 5, 5, 5), A.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(D.subcube(3, 3, 3, 5, 5, 5), A.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(D.subcube(3, 3, 3, 5, 5, 5), A.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(D.subcube(3, 3, 3, 5, 5, 5), A.subcube(3, 3, 3, 5, 5, 5), "both",    eT(1e-5), eT(1e-5)) == true );

  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(7, 7, 7, 9, 9, 9), "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(7, 7, 7, 9, 9, 9), "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(7, 7, 7, 9, 9, 9), "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(7, 7, 7, 9, 9, 9), "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(A.subcube(3, 3, 3, 5, 5, 5), D.subcube(7, 7, 7, 9, 9, 9), "both",    eT(1e-5), eT(1e-5)) == true );

  REQUIRE( approx_equal(D.subcube(7, 7, 7, 9, 9, 9), A.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(D.subcube(7, 7, 7, 9, 9, 9), A.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5))           == true );
  REQUIRE( approx_equal(D.subcube(7, 7, 7, 9, 9, 9), A.subcube(3, 3, 3, 5, 5, 5), "absdiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(D.subcube(7, 7, 7, 9, 9, 9), A.subcube(3, 3, 3, 5, 5, 5), "reldiff", eT(1e-5), eT(1e-5)) == true );
  REQUIRE( approx_equal(D.subcube(7, 7, 7, 9, 9, 9), A.subcube(3, 3, 3, 5, 5, 5), "both",    eT(1e-5), eT(1e-5)) == true );
  }
