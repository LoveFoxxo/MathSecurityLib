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

// basic extraction of a subview_elem1
TEMPLATE_TEST_CASE("mat_subview_elem1_extract", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 200));

  uvec indices = { 1, 3, 7, 17, 5 };

  Mat<eT> Y1 = X.elem(indices);
  Mat<eT> Y2 = X(indices);

  REQUIRE( Y1.n_elem == 5 );
  REQUIRE( Y1.n_rows == 5 );
  REQUIRE( Y1.n_cols == 1 );

  REQUIRE( Y2.n_elem == 5 );
  REQUIRE( Y2.n_rows == 5 );
  REQUIRE( Y2.n_cols == 1 );

  REQUIRE( eT(Y1[0]) == eT(X[1]) );
  REQUIRE( eT(Y1[1]) == eT(X[3]) );
  REQUIRE( eT(Y1[2]) == eT(X[7]) );
  REQUIRE( eT(Y1[3]) == eT(X[17]) );
  REQUIRE( eT(Y1[4]) == eT(X[5]) );

  REQUIRE( eT(Y2[0]) == eT(X[1]) );
  REQUIRE( eT(Y2[1]) == eT(X[3]) );
  REQUIRE( eT(Y2[2]) == eT(X[7]) );
  REQUIRE( eT(Y2[3]) == eT(X[17]) );
  REQUIRE( eT(Y2[4]) == eT(X[5]) );
  }



// in-place operations on a subview_elem1
TEMPLATE_TEST_CASE("mat_subview_elem1_inplace_ops", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(10, 10, distr_param(2, 100));
  Mat<eT> X_ref(X);

  uvec indices = { 1, 3, 7, 17, 5, 66, 31 };

  // assumes extraction passed the tests above
  Col<eT> X_sub_ref = X.elem(indices);

  X.elem(indices) += eT(6);
  X_sub_ref += eT(6);

  for (uword i = 0; i < indices.n_elem; ++i)
    {
    REQUIRE( eT(X[indices[i]]) == Approx(eT(X_sub_ref[i])) );
    }

  X.elem(indices) -= eT(4);
  X_sub_ref -= eT(4);

  for (uword i = 0; i < indices.n_elem; ++i)
    {
    REQUIRE( eT(X[indices[i]]) == Approx(eT(X_sub_ref[i])) );
    }

  X.elem(indices) *= eT(2);
  X_sub_ref *= eT(2);

  for (uword i = 0; i < indices.n_elem; ++i)
    {
    REQUIRE( eT(X[indices[i]]) == Approx(eT(X_sub_ref[i])) );
    }

  X.elem(indices) /= eT(4);
  X_sub_ref /= eT(4);

  for (uword i = 0; i < indices.n_elem; ++i)
    {
    REQUIRE( eT(X[indices[i]]) == Approx(eT(X_sub_ref[i])) );
    }

  // Set back to the original values.
  for (uword i = 0; i < indices.n_elem; ++i)
    {
    X[indices[i]] = X_ref[indices[i]];
    }

  REQUIRE( approx_equal(X, X_ref, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// in-place matrix multiplication on a subview_elem1
TEMPLATE_TEST_CASE("mat_subview_elem1_inplace_matmul", "[subview_elem1]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // fp16 multiplication is not supported with clBLAS
  #if !defined(COOT_USE_CLBLAST)
  if (get_rt().backend == CL_BACKEND && is_fp16<eT>::value)
    {
    return;
    }
  #endif

  Mat<eT> X(10, 20, fill::randu);
  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 199, 200));
  indices = indices.subvec(0, 19);
  Mat<eT> Y(10, 20, fill::randu);

  Col<eT> Y_ref = Y.elem(indices);
  Mat<eT> X_ref(X);

  X *= Y.elem(indices);
  X_ref *= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// in-place operations on a matrix with a subview_elem1 as the argument
TEMPLATE_TEST_CASE("mat_inplace_operations_subview_elem1", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 1, distr_param(1, 50));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 5));

  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 2499, 2500));
  indices = indices.subvec(0, 49);

  Mat<eT> X_ref(X);
  Mat<eT> Y_ref = Y.elem(indices);

  X += Y.elem(indices);
  X_ref += Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X -= Y.elem(indices);
  X_ref -= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X %= Y.elem(indices);
  X_ref %= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X /= Y.elem(indices);
  X_ref /= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// expression involving a subview_elem1
TEMPLATE_TEST_CASE("mat_expr_subview_elem1", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 20));

  // Make sure the indices are non-repeating.
  uvec indices1 = shuffle(linspace<uvec>(2, 2399, 2398));
  uvec indices2 = shuffle(linspace<uvec>(2, 1199, 1198));
  indices1 = indices1.subvec(0, 19);
  indices2 = indices2.subvec(0, 19);

  Mat<eT> Z = (X.elem(indices1 + 1) % Y.elem(indices2 * 2) + eT(3)).t() - eT(1);

  uvec indices1a = indices1 + 1;
  Mat<eT> X_sub = X.elem(indices1a);

  uvec indices2a = indices2 * 2;
  Mat<eT> Y_sub = Y.elem(indices2a);

  Mat<eT> Z_ref = (X_sub % Y_sub + eT(3)).t() - eT(1);

  REQUIRE( approx_equal( Z, Z_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// expression involving two subview_elem1s
TEMPLATE_TEST_CASE("mat_expr_double_subview_elem1", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  // Make sure the indices are non-repeating.
  uvec i1 = shuffle(linspace<uvec>(0, 2499, 2500));
  uvec i2 = shuffle(linspace<uvec>(0, 999, 1000));
  i1 = i1.subvec(0, 999);
  i2 = i2.subvec(0, 49);

  Mat<eT> Y = X.elem(i1.elem(i2));
  uvec i1a = i1.elem(i2);
  Mat<eT> Y_ref = X.elem(i1a);

  REQUIRE( approx_equal( Y, Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }


// extract a subview_elem1 back into its source matrix (aliasing test)
TEMPLATE_TEST_CASE("mat_subview_elem1_extract_alias", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 999, 1000));
  indices = indices.subvec(0, 99);
  Mat<eT> X_ref = X.elem(indices);

  X = X.elem(indices);

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// do extraction from a subview_elem1 whose indices are a subview
TEMPLATE_TEST_CASE("mat_subview_elem1_extract_subview", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 999, 1000));
  indices = indices.subvec(0, 99);
  uvec indices_sub = indices.subvec(0, 49);
  Mat<eT> Y_ref = X.elem(indices_sub);

  Mat<eT> Y = X.elem(indices.subvec(0, 49));

  REQUIRE( approx_equal( Y, Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }


// do inplace operations on a subview_elem1 where the indices are a subview
TEMPLATE_TEST_CASE("subview_elem1_inplace_subview", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Mat<eT> X_ref(X);

  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 999, 1000));
  indices = indices.subvec(0, 99);
  uvec indices_sub = indices.subvec(0, 49);

  X.elem(indices.subvec(0, 49)) += eT(2);
  X_ref.elem(indices_sub) += eT(2);

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem1_fill", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(20, 20, distr_param(1, 10));
  Mat<eT> X2 = randi<Mat<eT>>(20, 20, distr_param(1, 10));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);

  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 399, 4000));
  indices = indices.subvec(0, 49);
  uvec sorted_indices = sort(indices);

  X1.elem(indices).fill(eT(12));
  X2(indices).fill(eT(12));

  uword sort_loc = 0;
  for (uword i = 0; i < 400; ++i)
    {
    if (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
      {
      while (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
        {
        ++sort_loc;
        }

      REQUIRE( eT(X1[i]) == eT(12) );
      REQUIRE( eT(X2[i]) == eT(12) );
      }
    else
      {
      REQUIRE( eT(X1[i]) == Approx(eT(X1_ref[i])) );
      REQUIRE( eT(X2[i]) == Approx(eT(X2_ref[i])) );
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem1_zeros", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(20, 20, distr_param(1, 10));
  Mat<eT> X2 = randi<Mat<eT>>(20, 20, distr_param(1, 10));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);

  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 399, 4000));
  indices = indices.subvec(0, 49);
  uvec sorted_indices = sort(indices);

  X1.elem(indices).zeros();
  X2(indices).zeros();

  uword sort_loc = 0;
  for (uword i = 0; i < 400; ++i)
    {
    if (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
      {
      while (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
        {
        ++sort_loc;
        }

      REQUIRE( eT(X1[i]) == eT(0) );
      REQUIRE( eT(X2[i]) == eT(0) );
      }
    else
      {
      REQUIRE( eT(X1[i]) == Approx(eT(X1_ref[i])) );
      REQUIRE( eT(X2[i]) == Approx(eT(X2_ref[i])) );
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem1_ones", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(20, 20, distr_param(5, 20));
  Mat<eT> X2 = randi<Mat<eT>>(20, 20, distr_param(5, 20));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);

  // Make sure the indices are non-repeating.
  uvec indices = shuffle(linspace<uvec>(0, 399, 4000));
  indices = indices.subvec(0, 49);
  uvec sorted_indices = sort(indices);

  X1.elem(indices).ones();
  X2(indices).ones();

  uword sort_loc = 0;
  for (uword i = 0; i < 400; ++i)
    {
    if (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
      {
      while (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
        {
        ++sort_loc;
        }

      REQUIRE( eT(X1[i]) == eT(1) );
      REQUIRE( eT(X2[i]) == eT(1) );
      }
    else
      {
      REQUIRE( eT(X1[i]) == Approx(eT(X1_ref[i])) );
      REQUIRE( eT(X2[i]) == Approx(eT(X2_ref[i])) );
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem1_randu", "[subview_elem1]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X;
  X.set_size(20, 20);
  X.fill(eT(10));

  uvec indices = shuffle(linspace<uvec>(0, 399, 400));
  indices = indices.subvec(0, 49);

  uvec sorted_indices = sort(indices);

  X.elem(indices).randu();

  uword sort_loc = 0;
  for (uword i = 0; i < 400; ++i)
    {
    if (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
      {
      REQUIRE( eT(X[i]) >= eT(0) );
      REQUIRE( eT(X[i]) <= eT(1) );
      ++sort_loc;
      }
    else
      {
      REQUIRE( eT(X[i]) == Approx(eT(10)) );
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem1_randn", "[subview_elem1]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X;
  X.set_size(20, 20);
  X.fill(eT(10));

  uvec indices = shuffle(linspace<uvec>(0, 399, 400));
  indices = indices.subvec(0, 49);

  uvec sorted_indices = sort(indices);

  X.elem(indices).randn();

  uword sort_loc = 0;
  for (uword i = 0; i < 400; ++i)
    {
    if (sort_loc < sorted_indices.n_elem && sorted_indices[sort_loc] == i)
      {
      REQUIRE( eT(X[i]) >= eT(-8) );
      REQUIRE( eT(X[i]) <= eT(8) );
      ++sort_loc;
      }
    else
      {
      REQUIRE( eT(X[i]) == Approx(eT(10)) );
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem1_transpose", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 25));
  uvec indices = shuffle(linspace<uvec>(0, 2499, 2500));
  indices = indices.subvec(0, 299);

  Row<eT> Y1 = X.elem(indices).t();
  Row<eT> Y2 = X.elem(indices).ht();
  Row<eT> Y3 = X.elem(indices).st();

  REQUIRE( Y1.n_rows == 1 );
  REQUIRE( Y1.n_cols == indices.n_elem);
  REQUIRE( Y2.n_rows == 1 );
  REQUIRE( Y2.n_cols == indices.n_elem);
  REQUIRE( Y3.n_rows == 1 );
  REQUIRE( Y3.n_cols == indices.n_elem);

  Col<eT> Y_ref = X.elem(indices);

  REQUIRE( approx_equal( Y1.t(), Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  REQUIRE( approx_equal( Y2.t(), Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  REQUIRE( approx_equal( Y3.t(), Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem1_double_transpose", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 25));
  uvec indices = shuffle(linspace<uvec>(0, 2499, 2500));
  indices = indices.subvec(0, 299);

  Col<eT> Y1 = X.elem(indices).t().t();
  Col<eT> Y2 = X.elem(indices).ht().ht();
  Col<eT> Y3 = X.elem(indices).st().st();

  REQUIRE( Y1.n_rows == indices.n_elem);
  REQUIRE( Y1.n_cols == 1 );
  REQUIRE( Y2.n_rows == indices.n_elem);
  REQUIRE( Y2.n_cols == 1 );
  REQUIRE( Y3.n_rows == indices.n_elem);
  REQUIRE( Y3.n_cols == 1 );

  Col<eT> Y_ref = X.elem(indices);

  REQUIRE( approx_equal( Y1, Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  REQUIRE( approx_equal( Y2, Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  REQUIRE( approx_equal( Y3, Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem1_inplace_subview_elem1_operations", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(10, 20));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(3, 10));
  Mat<eT> X_ref = X;

  // Make sure the indices are non-repeating.
  uvec indices_x = shuffle(linspace<uvec>(0, 2499, 2500));
  uvec indices_y = shuffle(linspace<uvec>(0, 2499, 2500));
  indices_x = indices_x.subvec(0, 149);
  indices_y = indices_y.subvec(0, 149);

  Col<eT> y_extracted = Y.elem(indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword i = 0; i < indices_y.n_elem; ++i)
    {
    y_ref[indices_x[i]] = y_extracted[i];
    }

  X.elem(indices_x) += Y.elem(indices_y);
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) -= Y.elem(indices_y);
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) %= Y.elem(indices_y);
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) /= Y.elem(indices_y);
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) = Y.elem(indices_y);
  for (uword i = 0; i < indices_y.n_elem; ++i)
    {
    X_ref[indices_x[i]] = y_extracted[i];
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem1_inplace_base_operations", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(10, 20));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(3, 10));
  Mat<eT> X_ref = X;

  // Make sure the indices are non-repeating.
  uvec indices_x = shuffle(linspace<uvec>(0, 2499, 2500));
  uvec indices_y = shuffle(linspace<uvec>(0, 2499, 2500));
  indices_x = indices_x.subvec(0, 149);
  indices_y = indices_y.subvec(0, 149);

  Col<eT> y_extracted = Y.elem(indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword i = 0; i < indices_y.n_elem; ++i)
    {
    y_ref[indices_x[i]] = y_extracted[i];
    }

  X.elem(indices_x) += vectorise(y_extracted);
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) -= (y_extracted + eT(1));
  for (uword i = 0; i < indices_y.n_elem; ++i)
    {
    y_ref[indices_x[i]] += eT(1);
    }
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) %= y_extracted;
  for (uword i = 0; i < indices_y.n_elem; ++i)
    {
    y_ref[indices_x[i]] -= eT(1);
    }
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) /= y_extracted * eT(2);
  for (uword i = 0; i < indices_y.n_elem; ++i)
    {
    y_ref[indices_x[i]] *= eT(2);
    }
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(indices_x) = (y_extracted - eT(1));;
  for (uword i = 0; i < indices_y.n_elem; ++i)
    {
    X_ref[indices_x[i]] = (y_extracted[i] - eT(1));
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem1_replace", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 15));
  uvec indices = shuffle(linspace<uvec>(0, 2499, 2500));
  indices = indices.subvec(0, 149);

  // first set the values to 20...
  X.elem(indices).fill(eT(20));

  // now replace them and check that we don't find them anymore
  X.elem(indices).replace(eT(20), eT(16));

  uvec gt_ind = find(X > eT(16));
  REQUIRE( gt_ind.n_elem == 0 );

  for (uword i = 0; i < indices.n_elem; ++i)
    {
    REQUIRE( eT(X[indices[i]]) == Approx(eT(16)) );
    }
  }



TEMPLATE_TEST_CASE("subview_elem1_clamp", "[subview_elem1]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(20, 20, distr_param(1, 200));
  uvec indices = shuffle(linspace<uvec>(0, 399, 400));
  indices = indices.subvec(0, 49);

  X.elem(indices).clamp(eT(20), eT(40));

  for (uword i = 0; i < indices.n_elem; ++i)
    {
    REQUIRE( eT(X[indices[i]]) >= eT(20) );
    REQUIRE( eT(X[indices[i]]) <= eT(40) );
    }
  }
