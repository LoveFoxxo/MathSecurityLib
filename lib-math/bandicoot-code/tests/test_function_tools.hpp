// Copyright 2021 Marcus Edel (http://kurg.org/)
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
#ifndef BANDICOOT_TESTS_TEST_FUNCTION_TOOLS_HPP
#define BANDICOOT_TESTS_TEST_FUNCTION_TOOLS_HPP

#include <armadillo>
#include <bandicoot>
#include "types.hpp"

using namespace coot;

// Check the values of two matrices.
template<typename MatType>
inline void check_matrices(const MatType& a, const MatType& b, double tolerance = 1e-5)
  {
  REQUIRE(a.n_rows == b.n_rows);
  REQUIRE(a.n_cols == b.n_cols);
  REQUIRE(a.n_elem == b.n_elem);

  // Convert to an Armadillo matrix for checking, since that is faster.
  typedef typename MatType::elem_type eT;
  typedef typename arma_type<eT>::type aT;
  Mat<aT> a_conv = conv_to<Mat<aT>>::from(a);
  Mat<aT> b_conv = conv_to<Mat<aT>>::from(b);

  arma::Mat<aT> a_cpu(a_conv);
  arma::Mat<aT> b_cpu(b_conv);

  for(uword i = 0; i < a_cpu.n_elem; ++i)
    {
    if(std::abs(double(a_cpu(i))) < tolerance / 2)
      {
      REQUIRE(b_cpu(i) == Approx(0.0).margin(tolerance / 2.0));
      }
    else
      {
      REQUIRE(a_cpu(i) == Approx(b_cpu(i)).epsilon(tolerance));
      }
    }
  }

#endif
