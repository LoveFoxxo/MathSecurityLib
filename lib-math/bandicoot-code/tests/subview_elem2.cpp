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

// basic extraction of a subview_elem2
TEMPLATE_TEST_CASE("mat_subview_elem2_extract", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 200));

  uvec row_indices = { 1, 3, 17 };
  uvec col_indices = { 3, 0, 0 };

  Mat<eT> Y1 = X.elem(row_indices, col_indices);
  Mat<eT> Y2 = X.submat(row_indices, col_indices);
  Mat<eT> Y3 = X(row_indices, col_indices);

  REQUIRE( Y1.n_elem == 9 );
  REQUIRE( Y1.n_rows == 3 );
  REQUIRE( Y1.n_cols == 3 );

  REQUIRE( Y2.n_elem == 9 );
  REQUIRE( Y2.n_rows == 3 );
  REQUIRE( Y2.n_cols == 3 );

  REQUIRE( Y3.n_elem == 9 );
  REQUIRE( Y3.n_rows == 3 );
  REQUIRE( Y3.n_cols == 3 );

  REQUIRE( eT(Y1(0, 0)) == eT(X(1, 3)) );
  REQUIRE( eT(Y1(1, 0)) == eT(X(3, 3)) );
  REQUIRE( eT(Y1(2, 0)) == eT(X(17, 3)) );
  REQUIRE( eT(Y1(0, 1)) == eT(X(1, 0)) );
  REQUIRE( eT(Y1(1, 1)) == eT(X(3, 0)) );
  REQUIRE( eT(Y1(2, 1)) == eT(X(17, 0)) );
  REQUIRE( eT(Y1(0, 2)) == eT(X(1, 0)) );
  REQUIRE( eT(Y1(1, 2)) == eT(X(3, 0)) );
  REQUIRE( eT(Y1(2, 2)) == eT(X(17, 0)) );

  REQUIRE( eT(Y2(0, 0)) == eT(X(1, 3)) );
  REQUIRE( eT(Y2(1, 0)) == eT(X(3, 3)) );
  REQUIRE( eT(Y2(2, 0)) == eT(X(17, 3)) );
  REQUIRE( eT(Y2(0, 1)) == eT(X(1, 0)) );
  REQUIRE( eT(Y2(1, 1)) == eT(X(3, 0)) );
  REQUIRE( eT(Y2(2, 1)) == eT(X(17, 0)) );
  REQUIRE( eT(Y2(0, 2)) == eT(X(1, 0)) );
  REQUIRE( eT(Y2(1, 2)) == eT(X(3, 0)) );
  REQUIRE( eT(Y2(2, 2)) == eT(X(17, 0)) );

  REQUIRE( eT(Y3(0, 0)) == eT(X(1, 3)) );
  REQUIRE( eT(Y3(1, 0)) == eT(X(3, 3)) );
  REQUIRE( eT(Y3(2, 0)) == eT(X(17, 3)) );
  REQUIRE( eT(Y3(0, 1)) == eT(X(1, 0)) );
  REQUIRE( eT(Y3(1, 1)) == eT(X(3, 0)) );
  REQUIRE( eT(Y3(2, 1)) == eT(X(17, 0)) );
  REQUIRE( eT(Y3(0, 2)) == eT(X(1, 0)) );
  REQUIRE( eT(Y3(1, 2)) == eT(X(3, 0)) );
  REQUIRE( eT(Y3(2, 2)) == eT(X(17, 0)) );
  }



// test subview_elem2 extraction with all cols
TEMPLATE_TEST_CASE("mat_subview_elem2_all_cols_extract", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 7, distr_param(1, 200));

  uvec row_indices = { 1, 3, 17, 4, 11 };

  Mat<eT> Y1 = X.rows(row_indices);

  REQUIRE( Y1.n_elem == 35 );
  REQUIRE( Y1.n_rows == 5 );
  REQUIRE( Y1.n_cols == 7 );

  for (uword i = 0; i < Y1.n_cols; ++i)
    {
    Col<eT> X_tmp(5);
    X_tmp[0] = X(1, i);
    X_tmp[1] = X(3, i);
    X_tmp[2] = X(17, i);
    X_tmp[3] = X(4, i);
    X_tmp[4] = X(11, i);

    REQUIRE( approx_equal( X_tmp, Y1.col(i), "both", (eT) 1e-5, (eT) 1e-5 ) );
    }
  }



// test subview_elem2 extraction with all rows
TEMPLATE_TEST_CASE("mat_subview_elem2_all_rows_extract", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(7, 50, distr_param(1, 200));

  uvec col_indices = { 1, 3, 17, 4, 11 };

  Mat<eT> Y1 = X.cols(col_indices);

  REQUIRE( Y1.n_elem == 35 );
  REQUIRE( Y1.n_rows == 7 );
  REQUIRE( Y1.n_cols == 5 );

  for (uword i = 0; i < Y1.n_rows; ++i)
    {
    Row<eT> X_tmp(5);
    X_tmp[0] = X(i, 1);
    X_tmp[1] = X(i, 3);
    X_tmp[2] = X(i, 17);
    X_tmp[3] = X(i, 4);
    X_tmp[4] = X(i, 11);

    REQUIRE( approx_equal( X_tmp, Y1.row(i), "both", (eT) 1e-5, (eT) 1e-5 ) );
    }
  }



// in-place operations on a subview_elem2
TEMPLATE_TEST_CASE("mat_subview_elem2_inplace_ops", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(10, 10, distr_param(2, 100));
  Mat<eT> X_ref(X);

  uvec row_indices = { 1, 3, 7, 4 };
  uvec col_indices = { 0, 2, 1, 8 };

  // assumes extraction passed the tests above
  Mat<eT> X_sub_ref = X.elem(row_indices, col_indices);

  X.elem(row_indices, col_indices) += eT(6);
  X_sub_ref += eT(6);

  Mat<eT> X_sub = X.elem(row_indices, col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices, col_indices) -= eT(4);
  X_sub_ref -= eT(4);

  X_sub = X.elem(row_indices, col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices, col_indices) *= eT(2);
  X_sub_ref *= eT(2);

  X_sub = X.elem(row_indices, col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices, col_indices) /= eT(4);
  X_sub_ref /= eT(4);

  X_sub = X.elem(row_indices, col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  // Set back to the original values.
  for (uword c = 0; c < col_indices.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices.n_elem; ++r)
      {
      X.at(row_indices[r], col_indices[c]) = X_ref.at(row_indices[r], col_indices[c]);
      }
    }

  REQUIRE( approx_equal(X, X_ref, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// in-place operations on a subview_elem2 where all rows are selected
TEMPLATE_TEST_CASE("mat_subview_elem2_inplace_ops_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(10, 10, distr_param(2, 100));
  Mat<eT> X_ref(X);

  uvec col_indices = { 0, 2, 1, 8 };

  // assumes extraction passed the tests above
  Mat<eT> X_sub_ref = X.cols(col_indices);

  X.cols(col_indices) += eT(6);
  X_sub_ref += eT(6);

  Mat<eT> X_sub = X.cols(col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices) -= eT(4);
  X_sub_ref -= eT(4);

  X_sub = X.cols(col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices) *= eT(2);
  X_sub_ref *= eT(2);

  X_sub = X.cols(col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices) /= eT(4);
  X_sub_ref /= eT(4);

  X_sub = X.cols(col_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  // Set back to the original values.
  for (uword c = 0; c < col_indices.n_elem; ++c)
    {
    for (uword r = 0; r < X.n_rows; ++r)
      {
      X.at(r, col_indices[c]) = X_ref.at(r, col_indices[c]);
      }
    }

  REQUIRE( approx_equal(X, X_ref, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// in-place operations on a subview_elem2 where all columns are selected
TEMPLATE_TEST_CASE("mat_subview_elem2_inplace_ops_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(10, 10, distr_param(2, 100));
  Mat<eT> X_ref(X);

  uvec row_indices = { 0, 2, 1, 8 };

  // assumes extraction passed the tests above
  Mat<eT> X_sub_ref = X.rows(row_indices);

  X.rows(row_indices) += eT(6);
  X_sub_ref += eT(6);

  Mat<eT> X_sub = X.rows(row_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices) -= eT(4);
  X_sub_ref -= eT(4);

  X_sub = X.rows(row_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices) *= eT(2);
  X_sub_ref *= eT(2);

  X_sub = X.rows(row_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices) /= eT(4);
  X_sub_ref /= eT(4);

  X_sub = X.rows(row_indices);
  REQUIRE( approx_equal( X_sub, X_sub_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  // Set back to the original values.
  for (uword c = 0; c < X.n_cols; ++c)
    {
    for (uword r = 0; r < row_indices.n_elem; ++r)
      {
      X.at(row_indices[r], c) = X_ref.at(row_indices[r], c);
      }
    }

  REQUIRE( approx_equal(X, X_ref, "both", (eT) 1e-5, (eT) 1e-5) );
  }



// in-place matrix multiplication on a subview_elem2
TEMPLATE_TEST_CASE("mat_subview_elem2_inplace_matmul", "[subview_elem2]", COOT_FP_TEST_TYPES)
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

  Mat<eT> X(20, 10, fill::randu);
  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 99, 100));
  row_indices = row_indices.subvec(0, 9);
  uvec col_indices = shuffle(linspace<uvec>(0, 99, 100));
  col_indices = col_indices.subvec(0, 19);
  Mat<eT> Y(100, 100, fill::randu);

  Mat<eT> Y_ref = Y.elem(row_indices, col_indices);
  Mat<eT> X_ref(X);

  X *= Y.elem(row_indices, col_indices);
  X_ref *= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// in-place matrix multiplication on a subview_elem2 with all rows
TEMPLATE_TEST_CASE("mat_subview_elem2_inplace_matmul_all_rows", "[subview_elem2]", COOT_FP_TEST_TYPES)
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

  Mat<eT> X(20, 10, fill::randu);
  // Make sure the indices are non-repeating.
  uvec col_indices = shuffle(linspace<uvec>(0, 99, 100));
  col_indices = col_indices.subvec(0, 19);
  Mat<eT> Y(10, 100, fill::randu);

  Mat<eT> Y_ref = Y.cols(col_indices);
  Mat<eT> X_ref(X);

  X *= Y.cols(col_indices);
  X_ref *= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// in-place matrix multiplication on a subview_elem2 with all cols
TEMPLATE_TEST_CASE("mat_subview_elem2_inplace_matmul_all_cols", "[subview_elem2]", COOT_FP_TEST_TYPES)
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

  Mat<eT> X(20, 10, fill::randu);
  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 99, 100));
  row_indices = row_indices.subvec(0, 9);
  Mat<eT> Y(100, 10, fill::randu);

  Mat<eT> Y_ref = Y.rows(row_indices);
  Mat<eT> X_ref(X);

  X *= Y.rows(row_indices);
  X_ref *= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// in-place operations on a matrix with a subview_elem2 as the argument
TEMPLATE_TEST_CASE("mat_inplace_operations_subview_elem2", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(30, 30, distr_param(1, 50));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 5));

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 29);

  Mat<eT> X_ref(X);
  Mat<eT> Y_ref = Y.elem(row_indices, col_indices);

  X += Y.elem(row_indices, col_indices);
  X_ref += Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X -= Y.elem(row_indices, col_indices);
  X_ref -= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X %= Y.elem(row_indices, col_indices);
  X_ref %= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X /= Y.elem(row_indices, col_indices);
  X_ref /= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// in-place operations on a matrix with a subview_elem2 using all cols as the argument
TEMPLATE_TEST_CASE("mat_inplace_operations_subview_elem2_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(30, 50, distr_param(1, 50));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 5));

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);

  Mat<eT> X_ref(X);
  Mat<eT> Y_ref = Y.rows(row_indices);

  X += Y.rows(row_indices);
  X_ref += Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X -= Y.rows(row_indices);
  X_ref -= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X %= Y.rows(row_indices);
  X_ref %= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X /= Y.rows(row_indices);
  X_ref /= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// in-place operations on a matrix with a subview_elem2 using all rows as the argument
TEMPLATE_TEST_CASE("mat_inplace_operations_subview_elem2_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 30, distr_param(1, 50));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 5));

  // Make sure the indices are non-repeating.
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 29);

  Mat<eT> X_ref(X);
  Mat<eT> Y_ref = Y.cols(col_indices);

  X += Y.cols(col_indices);
  X_ref += Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X -= Y.cols(col_indices);
  X_ref -= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X %= Y.cols(col_indices);
  X_ref %= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X /= Y.cols(col_indices);
  X_ref /= Y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// expression involving a subview_elem2
TEMPLATE_TEST_CASE("mat_expr_subview_elem2", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 20));

  // Make sure the indices are non-repeating.
  uvec row_indices1 = shuffle(linspace<uvec>(2, 49, 48));
  uvec col_indices1 = shuffle(linspace<uvec>(2, 49, 48));
  uvec row_indices2 = shuffle(linspace<uvec>(2, 24, 23));
  uvec col_indices2 = shuffle(linspace<uvec>(2, 24, 23));
  row_indices1 = row_indices1.subvec(0, 19);
  col_indices1 = col_indices1.subvec(0, 19);
  row_indices2 = row_indices2.subvec(0, 19);
  col_indices2 = col_indices2.subvec(0, 19);

  Mat<eT> Z = (X.elem(row_indices1 - 1, col_indices1 - 1) % Y.elem(row_indices2 * 2, col_indices2 * 2) + eT(3)).t() - eT(1);

  uvec row_indices1a = row_indices1 - 1;
  uvec col_indices1a = col_indices1 - 1;
  Mat<eT> X_sub = X.elem(row_indices1a, col_indices1a);

  uvec row_indices2a = row_indices2 * 2;
  uvec col_indices2a = col_indices2 * 2;
  Mat<eT> Y_sub = Y.elem(row_indices2a, col_indices2a);

  Mat<eT> Z_ref = (X_sub % Y_sub + eT(3)).t() - eT(1);

  REQUIRE( approx_equal( Z, Z_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// expression involving a subview_elem2 using all rows
TEMPLATE_TEST_CASE("mat_expr_subview_elem2_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 20));

  // Make sure the indices are non-repeating.
  uvec col_indices1 = shuffle(linspace<uvec>(2, 49, 48));
  uvec col_indices2 = shuffle(linspace<uvec>(2, 24, 23));
  col_indices1 = col_indices1.subvec(0, 19);
  col_indices2 = col_indices2.subvec(0, 19);

  Mat<eT> Z = (X.cols(col_indices1 - 1) % Y.cols(col_indices2 * 2) + eT(3)).t() - eT(1);

  uvec col_indices1a = col_indices1 - 1;
  Mat<eT> X_sub = X.cols(col_indices1a);

  uvec col_indices2a = col_indices2 * 2;
  Mat<eT> Y_sub = Y.cols(col_indices2a);

  Mat<eT> Z_ref = (X_sub % Y_sub + eT(3)).t() - eT(1);

  REQUIRE( approx_equal( Z, Z_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// expression involving a subview_elem2
TEMPLATE_TEST_CASE("mat_expr_subview_elem2_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> Y = randi<Mat<eT>>(50, 50, distr_param(1, 20));

  // Make sure the indices are non-repeating.
  uvec row_indices1 = shuffle(linspace<uvec>(2, 49, 48));
  uvec row_indices2 = shuffle(linspace<uvec>(2, 24, 23));
  row_indices1 = row_indices1.subvec(0, 19);
  row_indices2 = row_indices2.subvec(0, 19);

  Mat<eT> Z = (X.rows(row_indices1 - 1) % Y.rows(row_indices2 * 2) + eT(3)).t() - eT(1);

  uvec row_indices1a = row_indices1 - 1;
  Mat<eT> X_sub = X.rows(row_indices1a);

  uvec row_indices2a = row_indices2 * 2;
  Mat<eT> Y_sub = Y.rows(row_indices2a);

  Mat<eT> Z_ref = (X_sub % Y_sub + eT(3)).t() - eT(1);

  REQUIRE( approx_equal( Z, Z_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// expression involving two subview_elem2s
TEMPLATE_TEST_CASE("mat_expr_double_subview_elem2", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  // Since we are just extracting elements, we can allow them to repeat.
  umat I = randi<umat>(50, 50, distr_param(0, 49));
  uvec ri1 = shuffle(linspace<uvec>(0, 49, 50));
  uvec ci1 = shuffle(linspace<uvec>(0, 49, 50));
  ri1 = ri1.subvec(0, 4);
  ci1 = ci1.subvec(0, 4);
  uvec ri2 = shuffle(linspace<uvec>(0, 49, 50));
  uvec ci2 = shuffle(linspace<uvec>(0, 49, 50));
  ri2 = ri2.subvec(0, 4);
  ci2 = ci2.subvec(0, 4);

  Mat<eT> Y = X.elem(vectorise(I.elem(ri1, ci1)), vectorise(I.elem(ri2, ci2)));
  uvec i1a = vectorise(I.elem(ri1, ci1));
  uvec i2a = vectorise(I.elem(ri2, ci2));
  Mat<eT> Y_ref = X.elem(i1a, i2a);

  REQUIRE( approx_equal( Y, Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }


// extract a subview_elem1 back into its source matrix (aliasing test)
TEMPLATE_TEST_CASE("mat_subview_elem2_extract_alias", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);
  Mat<eT> X_ref = X.elem(row_indices, col_indices);

  X = X.elem(row_indices, col_indices);

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



// do extraction from a subview_elem2 whose indices are a subview
TEMPLATE_TEST_CASE("mat_subview_elem2_extract_subview", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));

  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);

  uvec row_indices_sub = row_indices.subvec(0, 19);
  uvec col_indices_sub = col_indices.subvec(0, 19);

  Mat<eT> Y_ref = X.elem(row_indices_sub, col_indices_sub);
  Mat<eT> Y = X.elem(row_indices.subvec(0, 19), col_indices.subvec(0, 19));

  REQUIRE( approx_equal( Y, Y_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }


// do inplace operations on a subview_elem2 where the indices are a subview
TEMPLATE_TEST_CASE("subview_elem2_inplace_subview", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 50));
  Mat<eT> X_ref(X);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);
  uvec row_indices_sub = row_indices.subvec(0, 19);
  uvec col_indices_sub = col_indices.subvec(0, 19);

  X.elem(row_indices.subvec(0, 19), col_indices.subvec(0, 19)) += eT(2);
  X_ref.elem(row_indices_sub, col_indices_sub) += eT(2);

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_fill", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X2 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X3 = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);
  Mat<eT> X3_ref(X3);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);
  uvec sorted_col_indices = sort(col_indices);

  X1.elem(row_indices, col_indices).fill(eT(12));
  X2(row_indices, col_indices).fill(eT(12));
  X3.submat(row_indices, col_indices).fill(eT(12));

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    uword sort_row_loc = 0;
    for (uword r = 0; r < 50; ++r)
      {
      if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c &&
          sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        REQUIRE( eT(X1(r, c)) == Approx(eT(12)) );
        REQUIRE( eT(X2(r, c)) == Approx(eT(12)) );
        REQUIRE( eT(X3(r, c)) == Approx(eT(12)) );
        }
      else
        {
        REQUIRE( eT(X1(r, c)) == Approx(eT(X1_ref(r, c))) );
        REQUIRE( eT(X2(r, c)) == Approx(eT(X2_ref(r, c))) );
        REQUIRE( eT(X3(r, c)) == Approx(eT(X3_ref(r, c))) );
        }

      while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        ++sort_row_loc;
        }
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_fill_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_col_indices = sort(col_indices);

  X1.cols(col_indices).fill(eT(12));

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      REQUIRE( all( abs( X1.col(c) - eT(12) ) <= eT(1e-5) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.col(c), X1_ref.col(c), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_fill_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);

  X1.rows(row_indices).fill(eT(12));

  uword sort_row_loc = 0;
  for (uword r = 0; r < 50; ++r)
    {
    if (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      REQUIRE( all( abs( X1.row(r) - eT(12) ) <= eT(1e-5) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.row(r), X1_ref.row(r), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      ++sort_row_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_zeros", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X2 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X3 = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);
  Mat<eT> X3_ref(X3);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);
  uvec sorted_col_indices = sort(col_indices);

  X1.elem(row_indices, col_indices).zeros();
  X2(row_indices, col_indices).zeros();
  X3.submat(row_indices, col_indices).zeros();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    uword sort_row_loc = 0;
    for (uword r = 0; r < 50; ++r)
      {
      if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c &&
          sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        REQUIRE( eT(X1(r, c)) == eT(0) );
        REQUIRE( eT(X2(r, c)) == eT(0) );
        REQUIRE( eT(X3(r, c)) == eT(0) );
        }
      else
        {
        REQUIRE( eT(X1(r, c)) == Approx(eT(X1_ref(r, c))) );
        REQUIRE( eT(X2(r, c)) == Approx(eT(X2_ref(r, c))) );
        REQUIRE( eT(X3(r, c)) == Approx(eT(X3_ref(r, c))) );
        }

      while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        ++sort_row_loc;
        }
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_zeros_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_col_indices = sort(col_indices);

  X1.cols(col_indices).zeros();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      REQUIRE( all( X1.col(c) == eT(0) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.col(c), X1_ref.col(c), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_zeros_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);

  X1.rows(row_indices).zeros();

  uword sort_row_loc = 0;
  for (uword r = 0; r < 50; ++r)
    {
    if (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      REQUIRE( all( X1.row(r) == eT(0) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.row(r), X1_ref.row(r), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      ++sort_row_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_ones", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X2 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X3 = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);
  Mat<eT> X3_ref(X3);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);
  uvec sorted_col_indices = sort(col_indices);

  X1.elem(row_indices, col_indices).ones();
  X2(row_indices, col_indices).ones();
  X3.submat(row_indices, col_indices).ones();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    uword sort_row_loc = 0;
    for (uword r = 0; r < 50; ++r)
      {
      if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c &&
          sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        REQUIRE( eT(X1(r, c)) == eT(1) );
        REQUIRE( eT(X2(r, c)) == eT(1) );
        REQUIRE( eT(X3(r, c)) == eT(1) );
        }
      else
        {
        REQUIRE( eT(X1(r, c)) == Approx(eT(X1_ref(r, c))) );
        REQUIRE( eT(X2(r, c)) == Approx(eT(X2_ref(r, c))) );
        REQUIRE( eT(X3(r, c)) == Approx(eT(X3_ref(r, c))) );
        }

      while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        ++sort_row_loc;
        }
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_ones_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_col_indices = sort(col_indices);

  X1.cols(col_indices).ones();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      REQUIRE( all( X1.col(c) == eT(1) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.col(c), X1_ref.col(c), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_ones_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);

  X1.rows(row_indices).ones();

  uword sort_row_loc = 0;
  for (uword r = 0; r < 50; ++r)
    {
    if (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      REQUIRE( all( X1.row(r) == eT(1) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.row(r), X1_ref.row(r), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      ++sort_row_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_randu", "[subview_elem2]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X2 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X3 = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);
  Mat<eT> X3_ref(X3);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);
  uvec sorted_col_indices = sort(col_indices);

  X1.elem(row_indices, col_indices).randu();
  X2(row_indices, col_indices).randu();
  X3.submat(row_indices, col_indices).randu();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    uword sort_row_loc = 0;
    for (uword r = 0; r < 50; ++r)
      {
      if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c &&
          sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        REQUIRE( eT(X1(r, c)) >= eT(0) );
        REQUIRE( eT(X1(r, c)) <= eT(1) );
        REQUIRE( eT(X2(r, c)) >= eT(0) );
        REQUIRE( eT(X2(r, c)) <= eT(1) );
        REQUIRE( eT(X3(r, c)) >= eT(0) );
        REQUIRE( eT(X3(r, c)) <= eT(1) );
        }
      else
        {
        REQUIRE( eT(X1(r, c)) == Approx(eT(X1_ref(r, c))) );
        REQUIRE( eT(X2(r, c)) == Approx(eT(X2_ref(r, c))) );
        REQUIRE( eT(X3(r, c)) == Approx(eT(X3_ref(r, c))) );
        }

      while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        ++sort_row_loc;
        }
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_randu_all_rows", "[subview_elem2]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_col_indices = sort(col_indices);

  X1.cols(col_indices).randu();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      REQUIRE( all( X1.col(c) >= eT(0) ) );
      REQUIRE( all( X1.col(c) <= eT(1) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.col(c), X1_ref.col(c), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_randu_all_cols", "[subview_elem2]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 19);
  uvec sorted_row_indices = sort(row_indices);

  X1.rows(row_indices).randu();

  uword sort_row_loc = 0;
  for (uword r = 0; r < 50; ++r)
    {
    if (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      REQUIRE( all( X1.row(r) >= eT(0) ) );
      REQUIRE( all( X1.row(r) <= eT(1) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.row(r), X1_ref.row(r), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      ++sort_row_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_randn", "[subview_elem2]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X2 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X3 = randi<Mat<eT>>(50, 50, distr_param(1, 10));

  Mat<eT> X1_ref(X1);
  Mat<eT> X2_ref(X2);
  Mat<eT> X3_ref(X3);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);
  uvec sorted_col_indices = sort(col_indices);

  X1.elem(row_indices, col_indices).randn();
  X2(row_indices, col_indices).randn();
  X3.submat(row_indices, col_indices).randn();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    uword sort_row_loc = 0;
    for (uword r = 0; r < 50; ++r)
      {
      if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c &&
          sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        REQUIRE( eT(X1(r, c)) >= eT(-8) );
        REQUIRE( eT(X1(r, c)) <= eT(8) );
        REQUIRE( eT(X2(r, c)) >= eT(-8) );
        REQUIRE( eT(X2(r, c)) <= eT(8) );
        REQUIRE( eT(X3(r, c)) >= eT(-8) );
        REQUIRE( eT(X3(r, c)) <= eT(8) );
        }
      else
        {
        REQUIRE( eT(X1(r, c)) == Approx(eT(X1_ref(r, c))) );
        REQUIRE( eT(X2(r, c)) == Approx(eT(X2_ref(r, c))) );
        REQUIRE( eT(X3(r, c)) == Approx(eT(X3_ref(r, c))) );
        }

      while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
        {
        ++sort_row_loc;
        }
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_randn_all_rows", "[subview_elem2]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 29);
  uvec sorted_col_indices = sort(col_indices);

  X1.cols(col_indices).randn();

  uword sort_col_loc = 0;
  for (uword c = 0; c < 50; ++c)
    {
    if (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      REQUIRE( all( X1.col(c) >= eT(-8) ) );
      REQUIRE( all( X1.col(c) <= eT(8) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.col(c), X1_ref.col(c), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_col_loc < sorted_col_indices.n_elem && sorted_col_indices[sort_col_loc] == c)
      {
      ++sort_col_loc;
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_randn_all_cols", "[subview_elem2]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X1 = randi<Mat<eT>>(50, 50, distr_param(1, 10));
  Mat<eT> X1_ref(X1);

  // Make sure the indices are non-repeating.
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 29);
  uvec sorted_row_indices = sort(row_indices);

  X1.rows(row_indices).randn();

  uword sort_row_loc = 0;
  for (uword r = 0; r < 50; ++r)
    {
    if (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      REQUIRE( all( X1.row(r) >= eT(-8) ) );
      REQUIRE( all( X1.row(r) <= eT(8) ) );
      }
    else
      {
      REQUIRE( approx_equal( X1.row(r), X1_ref.row(r), "both", (eT) 1e-5, (eT) 1e-5 ) );
      }

    while (sort_row_loc < sorted_row_indices.n_elem && sorted_row_indices[sort_row_loc] == r)
      {
      ++sort_row_loc;
      }
    }
  }




TEMPLATE_TEST_CASE("subview_elem2_inplace_subview_elem2_operations", "[subview_elem2]", COOT_ALL_TEST_TYPES)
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
  uvec row_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec row_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  row_indices_x = row_indices_x.subvec(0, 19);
  col_indices_x = col_indices_x.subvec(0, 19);
  row_indices_y = row_indices_y.subvec(0, 19);
  col_indices_y = col_indices_y.subvec(0, 19);

  Mat<eT> y_extracted = Y.elem(row_indices_y, col_indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices_y.n_elem; ++r)
      {
      y_ref(row_indices_x[r], col_indices_x[c]) = y_extracted(r, c);
      }
    }

  X.elem(row_indices_x, col_indices_x) += Y.elem(row_indices_y, col_indices_y);
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) -= Y.elem(row_indices_y, col_indices_y);
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) %= Y.elem(row_indices_y, col_indices_y);
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) /= Y.elem(row_indices_y, col_indices_y);
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) = Y.elem(row_indices_y, col_indices_y);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices_y.n_elem; ++r)
      {
      X_ref(row_indices_x(r), col_indices_x(c)) = y_extracted(r, c);
      }
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_inplace_subview_elem2_operations_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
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
  uvec col_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  col_indices_x = col_indices_x.subvec(0, 19);
  col_indices_y = col_indices_y.subvec(0, 19);

  Mat<eT> y_extracted = Y.cols(col_indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    y_ref.col(col_indices_x[c]) = y_extracted.col(c);
    }

  X.cols(col_indices_x) += Y.cols(col_indices_y);
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) -= Y.cols(col_indices_y);
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) %= Y.cols(col_indices_y);
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) /= Y.cols(col_indices_y);
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) = Y.cols(col_indices_y);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    X_ref.col(col_indices_x(c)) = y_extracted.col(c);
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_inplace_subview_elem2_operations_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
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
  uvec row_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec row_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  row_indices_x = row_indices_x.subvec(0, 19);
  row_indices_y = row_indices_y.subvec(0, 19);

  Mat<eT> y_extracted = Y.rows(row_indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword c = 0; c < row_indices_y.n_elem; ++c)
    {
    y_ref.row(row_indices_x[c]) = y_extracted.row(c);
    }

  X.rows(row_indices_x) += Y.rows(row_indices_y);
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) -= Y.rows(row_indices_y);
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) %= Y.rows(row_indices_y);
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) /= Y.rows(row_indices_y);
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) = Y.rows(row_indices_y);
  for (uword c = 0; c < row_indices_y.n_elem; ++c)
    {
    X_ref.row(row_indices_x(c)) = y_extracted.row(c);
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_inplace_base_operations", "[subview_elem2]", COOT_ALL_TEST_TYPES)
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
  uvec row_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec row_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  row_indices_x = row_indices_x.subvec(0, 49);
  col_indices_x = col_indices_x.subvec(0, 49);
  row_indices_y = row_indices_y.subvec(0, 49);
  col_indices_y = col_indices_y.subvec(0, 49);

  Mat<eT> y_extracted = Y.elem(row_indices_y, col_indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices_y.n_elem; ++r)
      {
      y_ref(row_indices_x[r], col_indices_x[c]) = y_extracted(r, c);
      }
    }

  X.elem(row_indices_x, col_indices_x) += y_extracted;
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) -= (y_extracted + eT(1));
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices_y.n_elem; ++r)
      {
      y_ref(row_indices_x[r], col_indices_x[c]) += eT(1);
      }
    }
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) %= y_extracted;
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices_y.n_elem; ++r)
      {
      y_ref(row_indices_x[r], col_indices_x[c]) -= eT(1);
      }
    }
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) /= y_extracted * eT(2);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices_y.n_elem; ++r)
      {
      y_ref(row_indices_x[r], col_indices_x[c]) *= eT(2);
      }
    }
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.elem(row_indices_x, col_indices_x) = (y_extracted - eT(1));;
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices_y.n_elem; ++r)
      {
      X_ref(row_indices_x[r], col_indices_x[c]) = (y_extracted(r, c) - eT(1));
      }
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_inplace_base_operations_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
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
  uvec col_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  col_indices_x = col_indices_x.subvec(0, 49);
  col_indices_y = col_indices_y.subvec(0, 49);

  Mat<eT> y_extracted = Y.cols(col_indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    y_ref.col(col_indices_x[c]) = y_extracted.col(c);
    }

  X.cols(col_indices_x) += y_extracted;
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) -= (y_extracted + eT(1));
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    y_ref.col(col_indices_x[c]) += eT(1);
    }
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) %= y_extracted;
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    y_ref.col(col_indices_x[c]) -= eT(1);
    }
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) /= y_extracted * eT(2);
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    y_ref.col(col_indices_x[c]) *= eT(2);
    }
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.cols(col_indices_x) = (y_extracted - eT(1));
  for (uword c = 0; c < col_indices_y.n_elem; ++c)
    {
    X_ref.col(col_indices_x[c]) = (y_extracted.col(c) - eT(1));
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_inplace_base_operations_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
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
  uvec row_indices_x = shuffle(linspace<uvec>(0, 49, 50));
  uvec row_indices_y = shuffle(linspace<uvec>(0, 49, 50));
  row_indices_x = row_indices_x.subvec(0, 49);
  row_indices_y = row_indices_y.subvec(0, 49);

  Mat<eT> y_extracted = Y.rows(row_indices_y);
  Mat<eT> y_ref(50, 50, fill::zeros);
  for (uword r = 0; r < row_indices_y.n_elem; ++r)
    {
    y_ref.row(row_indices_x[r]) = y_extracted.row(r);
    }

  X.rows(row_indices_x) += y_extracted;
  X_ref += y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) -= (y_extracted + eT(1));
  for (uword r = 0; r < row_indices_y.n_elem; ++r)
    {
    y_ref.row(row_indices_x[r]) += eT(1);
    }
  X_ref -= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) %= y_extracted;
  for (uword r = 0; r < row_indices_y.n_elem; ++r)
    {
    y_ref.row(row_indices_x[r]) -= eT(1);
    }
  y_ref.replace(eT(0), eT(1));
  X_ref %= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) /= y_extracted * eT(2);
  for (uword r = 0; r < row_indices_y.n_elem; ++r)
    {
    y_ref.row(row_indices_x[r]) *= eT(2);
    }
  X_ref /= y_ref;

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );

  X.rows(row_indices_x) = (y_extracted - eT(1));
  for (uword r = 0; r < row_indices_y.n_elem; ++r)
    {
    X_ref.row(row_indices_x[r]) = (y_extracted.row(r) - eT(1));
    }

  REQUIRE( approx_equal( X, X_ref, "both", (eT) 1e-5, (eT) 1e-5 ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_replace", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 15));
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 9);
  col_indices = col_indices.subvec(0, 9);

  // first set the values to 20...
  X.elem(row_indices, col_indices).fill(eT(20));

  // now replace them and check that we don't find them anymore
  X.elem(row_indices, col_indices).replace(eT(20), eT(16));

  uvec gt_ind = find(X > eT(16));
  REQUIRE( gt_ind.n_elem == 0 );

  for (uword c = 0; c < col_indices.n_elem; ++c)
    {
    for (uword r = 0; r < row_indices.n_elem; ++r)
      {
      REQUIRE( eT(X(row_indices[r], col_indices[c])) == Approx(eT(16)) );
      }
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_replace_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 15));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 9);

  // first set the values to 20...
  X.cols(col_indices).fill(eT(20));

  // now replace them and check that we don't find them anymore
  X.cols(col_indices).replace(eT(20), eT(16));

  uvec gt_ind = find(X > eT(16));
  REQUIRE( gt_ind.n_elem == 0 );

  for (uword c = 0; c < col_indices.n_elem; ++c)
    {
    REQUIRE( all( abs(X.col(col_indices[c]) - eT(16)) <= eT(1e-5) ) );
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_replace_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 15));
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 9);

  // first set the values to 20...
  X.rows(row_indices).fill(eT(20));

  // now replace them and check that we don't find them anymore
  X.rows(row_indices).replace(eT(20), eT(16));

  uvec gt_ind = find(X > eT(16));
  REQUIRE( gt_ind.n_elem == 0 );

  for (uword r = 0; r < row_indices.n_elem; ++r)
    {
    REQUIRE( all( abs(X.row(row_indices[r]) - eT(16)) <= eT(1e-5) ) );
    }
  }



TEMPLATE_TEST_CASE("subview_elem2_clamp", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 200));
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 19);
  col_indices = col_indices.subvec(0, 19);

  X.elem(row_indices, col_indices).clamp(eT(20), eT(40));

  Mat<eT> X_extracted = X.elem(row_indices, col_indices);
  REQUIRE( all( all( X_extracted >= eT(20) ) ) );
  REQUIRE( all( all( X_extracted <= eT(40) ) ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_clamp_all_rows", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 200));
  uvec col_indices = shuffle(linspace<uvec>(0, 49, 50));
  col_indices = col_indices.subvec(0, 19);

  X.cols(col_indices).clamp(eT(20), eT(40));

  Mat<eT> X_extracted = X.cols(col_indices);
  REQUIRE( all( all( X_extracted >= eT(20) ) ) );
  REQUIRE( all( all( X_extracted <= eT(40) ) ) );
  }



TEMPLATE_TEST_CASE("subview_elem2_clamp_all_cols", "[subview_elem2]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> X = randi<Mat<eT>>(50, 50, distr_param(1, 200));
  uvec row_indices = shuffle(linspace<uvec>(0, 49, 50));
  row_indices = row_indices.subvec(0, 19);

  X.rows(row_indices).clamp(eT(20), eT(40));

  Mat<eT> X_extracted = X.rows(row_indices);
  REQUIRE( all( all( X_extracted >= eT(20) ) ) );
  REQUIRE( all( all( X_extracted <= eT(40) ) ) );
  }
