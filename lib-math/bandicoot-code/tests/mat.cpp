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

#ifdef COOT_USE_OPENCL

TEMPLATE_TEST_CASE("mat_advanced_cl", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  if (coot::get_rt().backend != CL_BACKEND)
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(10, 10, distr_param(1, 10));
  cl_mem ptr = x.get_dev_mem(false).cl_mem_ptr.ptr;

  Mat<eT> y(ptr, 10, 10);

  REQUIRE( all(all(x == y)) );
  }

#endif



#ifdef COOT_USE_CUDA

TEMPLATE_TEST_CASE("mat_advanced_cuda", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  if (coot::get_rt().backend != CUDA_BACKEND)
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(10, 10, distr_param(1, 10));
  typedef typename cuda_type<eT>::type ceT;
  ceT* ptr = x.get_dev_mem(false).cuda_mem_ptr;

  Mat<eT> y(ptr, 10, 10);

  REQUIRE( all(all(x == y)) );
  }

#endif



TEMPLATE_TEST_CASE("clear_empty_test", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x;
  x.randu(50, 100);

  x.clear();

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.empty() == true );
  }



TEMPLATE_TEST_CASE("size_test", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(15, 20);

  REQUIRE( x.size() == 300 );

  x.zeros(3, 6);

  REQUIRE( x.size() == 18 );

  x.clear();

  REQUIRE( x.size() == 0 );

  x.set_size(100, 0);

  REQUIRE( x.size() == 0 );
  }



TEMPLATE_TEST_CASE("front_back_test", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x;
  x.randu(75, 55);
  x.at(0, 0) = (eT) 3;
  x.at(74, 54) = (eT) 6;
  x.at(10, 10) = (eT) 4;
  x.at(64, 44) = (eT) 5;

  REQUIRE( x.front() == Approx((eT) 3) );
  REQUIRE( x.back()  == Approx((eT) 6) );

  REQUIRE( x.submat(10, 10, 64, 44).front() == Approx((eT) 4) );
  REQUIRE( x.submat(10, 10, 64, 44).back()  == Approx((eT) 5) );
  }



TEST_CASE("front_back_empty_test", "[mat]")
  {
  Mat<u32> m;

  REQUIRE_THROWS( m.front() );
  REQUIRE_THROWS( m.back() );
  }



TEMPLATE_TEST_CASE("subview_operators_test", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(50, 50, fill::zeros);
  x(11, 11) = (eT) 5;
  subview<eT> y = x.submat(10, 10, 30, 30);
  Mat<eT> z = x.submat(10, 10, 30, 30);

  REQUIRE( ((eT) y[0])     == (eT) 0 );
  REQUIRE( ((eT) y[22])    == (eT) 5 );
  REQUIRE( ((eT) y.at(0))  == (eT) 0 );
  REQUIRE( ((eT) y.at(22)) == (eT) 5 );
  REQUIRE( ((eT) y(0))     == (eT) 0 );
  REQUIRE( ((eT) y(22))    == (eT) 5 );

  REQUIRE( ((eT) y(0, 0))    == (eT) 0 );
  REQUIRE( ((eT) y(1, 1))    == (eT) 5 );
  REQUIRE( ((eT) y.at(0, 0)) == (eT) 0 );
  REQUIRE( ((eT) y.at(1, 1)) == (eT) 5 );

  // Now set the values with the different versions.
  y[1] = (eT) 1;
  y(4) = (eT) 4;
  y.at(6) = (eT) 6;
  y(5, 7) = (eT) 30;
  y.at(8, 9) = (eT) 44;

  REQUIRE( ((eT) x.at(11, 10)) == (eT) 1  );
  REQUIRE( ((eT) x.at(14, 10)) == (eT) 4  );
  REQUIRE( ((eT) x.at(16, 10)) == (eT) 6  );
  REQUIRE( ((eT) x.at(15, 17)) == (eT) 30 );
  REQUIRE( ((eT) x.at(18, 19)) == (eT) 44 );
  }



TEST_CASE("mat_print", "[mat]")
  {
  fmat m(3, 3, fill::randu);

  std::ostringstream oss;
  oss << m;

  REQUIRE( oss.str().size() > 0 );
  }



TEST_CASE("mat_cx_print", "[mat]")
  {
  cx_fmat m(3, 3, fill::zeros);

  std::ostringstream oss;
  oss << m;

  REQUIRE( oss.str().size() > 0 );
  }



TEMPLATE_TEST_CASE("mat_is_finite_all_finite", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(50, 40, distr_param(1, 150));

  REQUIRE( x.is_finite() );
  }



TEMPLATE_TEST_CASE("mat_is_finite_float_nonfinite", "[mat]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(50, 40, distr_param(1, 150));
  x[10] = Datum<eT>::nan;

  REQUIRE( !x.is_finite() );

  x[10] = Datum<eT>::inf;

  REQUIRE ( !x.is_finite() );

  x[10] = -Datum<eT>::inf;

  REQUIRE( !x.is_finite() );

  x[10] = eT(0);

  REQUIRE( x.is_finite() );
  }



TEMPLATE_TEST_CASE("mat_has_inf_all_finite", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(50, 40, distr_param(1, 150));

  REQUIRE( !x.has_inf() );
  }



TEMPLATE_TEST_CASE("mat_has_inf_not_all_finite", "[mat]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(50, 40, distr_param(1, 150));
  x[10] = Datum<eT>::inf;

  REQUIRE( x.has_inf() );

  x[10] = -Datum<eT>::inf;

  REQUIRE( x.has_inf() );

  x[10] = Datum<eT>::nan;

  REQUIRE( !x.has_inf() );
  }



TEMPLATE_TEST_CASE("mat_has_nan_all_finite", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(50, 40, distr_param(1, 150));

  REQUIRE( !x.has_nan() );
  }



TEMPLATE_TEST_CASE("mat_has_nan_not_all_finite", "[mat]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x = randi<Mat<eT>>(50, 40, distr_param(1, 150));
  x[10] = Datum<eT>::nan;

  REQUIRE( x.has_nan() );

  x[10] = Datum<eT>::inf;

  REQUIRE( !x.has_nan() );
  }



TEMPLATE_TEST_CASE("mat_is_square", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> sq(5, 5);
  REQUIRE(  sq.is_square() );

  Mat<eT> nonsq(3, 7);
  REQUIRE( !nonsq.is_square() );

  Mat<eT> row(1, 10);
  REQUIRE( !row.is_square() );

  Mat<eT> col(10, 1);
  REQUIRE( !col.is_square() );

  Mat<eT> scalar(1, 1);
  REQUIRE(  scalar.is_square() );

  Mat<eT> empty;
  REQUIRE(  empty.is_square() );
  }



TEMPLATE_TEST_CASE("mat_is_vec", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> row(1, 10);
  REQUIRE(  row.is_vec() );
  REQUIRE(  row.is_rowvec() );
  REQUIRE( !row.is_colvec() );

  Mat<eT> col(10, 1);
  REQUIRE(  col.is_vec() );
  REQUIRE( !col.is_rowvec() );
  REQUIRE(  col.is_colvec() );

  Mat<eT> mat(3, 4);
  REQUIRE( !mat.is_vec() );
  REQUIRE( !mat.is_rowvec() );
  REQUIRE( !mat.is_colvec() );

  Mat<eT> scalar(1, 1);
  REQUIRE(  scalar.is_vec() );
  REQUIRE(  scalar.is_rowvec() );
  REQUIRE(  scalar.is_colvec() );

  Mat<eT> empty;
  REQUIRE( !empty.is_vec() );
  REQUIRE( !empty.is_rowvec() );
  REQUIRE( !empty.is_colvec() );
  }



TEMPLATE_TEST_CASE("mat_construct_empty", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x;

  REQUIRE(x.n_rows == 0);
  REQUIRE(x.n_cols == 0);
  REQUIRE(x.n_elem == 0);

  REQUIRE(x.is_empty());
  REQUIRE(x.empty());
  REQUIRE(x.size() == 0);
  }



TEST_CASE("copy_size", "[mat]")
  {
  fmat x(30, 40);
  fmat y(5, 6);

  y.copy_size(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );

  uvec x2(100);
  urowvec x3(150);

  y.copy_size(x2);

  REQUIRE( y.n_rows == x2.n_rows );
  REQUIRE( y.n_cols == x2.n_cols );

  y.copy_size(x3);

  REQUIRE( y.n_rows == x3.n_rows );
  REQUIRE( y.n_cols == x3.n_cols );

  y.copy_size(x2 + x3.subvec(0, 99).t());

  REQUIRE( y.n_rows == 100 );
  REQUIRE( y.n_cols == 1 );

  y.copy_size(x.t() + 3.0);

  REQUIRE( y.n_rows == 40 );
  REQUIRE( y.n_cols == 30 );

  y.copy_size(fmat());

  REQUIRE( y.n_rows == 0 );
  REQUIRE( y.n_cols == 0 );

  y.copy_size(x.rows(0, 19));

  REQUIRE( y.n_rows == 20 );
  REQUIRE( y.n_cols == 40 );
  }



TEST_CASE("steal_mem_alias_copy_mat", "[mat]")
  {
  fmat m1(10, 20, fill::randu);
  fmat a(m1.get_dev_mem(false), 10, 20);

  fmat m2(10, 20, fill::randu);
  a = m2;

  REQUIRE( a.get_dev_mem(false) != m2.get_dev_mem(false) );
  REQUIRE( a.get_dev_mem(false) == m1.get_dev_mem(false) );
  REQUIRE( approx_equal(a, m2, "both", 1e-5, 1e-5) );
  REQUIRE( approx_equal(m1, m2, "both", 1e-5, 1e-5) );
  }



TEMPLATE_TEST_CASE("mat_string_constructor_operator", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x1("1 0; 0 1");
  Mat<eT> x2(5, 5, fill::randu);
  x2 = "1 0; 0 1";

  REQUIRE( x1.n_rows == 2 );
  REQUIRE( x1.n_cols == 2 );
  REQUIRE( eT(x1(0, 0)) == eT(1) );
  REQUIRE( eT(x1(1, 0)) == eT(0) );
  REQUIRE( eT(x1(0, 1)) == eT(0) );
  REQUIRE( eT(x1(1, 1)) == eT(1) );

  REQUIRE( x2.n_rows == 2 );
  REQUIRE( x2.n_cols == 2 );
  REQUIRE( eT(x2(0, 0)) == eT(1) );
  REQUIRE( eT(x2(1, 0)) == eT(0) );
  REQUIRE( eT(x2(0, 1)) == eT(0) );
  REQUIRE( eT(x2(1, 1)) == eT(1) );
  }



TEMPLATE_TEST_CASE("mat_std_vector_constructor_operator", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  std::vector<eT> v = {1, 2, 3, 4, 5, 10};

  Mat<eT> x1(v);
  Mat<eT> x2(5, 5, fill::randu);
  x2 = v;

  REQUIRE( x1.n_rows == 6 );
  REQUIRE( x1.n_cols == 1 );
  REQUIRE( eT(x1[0]) == eT(1) );
  REQUIRE( eT(x1[1]) == eT(2) );
  REQUIRE( eT(x1[2]) == eT(3) );
  REQUIRE( eT(x1[3]) == eT(4) );
  REQUIRE( eT(x1[4]) == eT(5) );
  REQUIRE( eT(x1[5]) == eT(10) );

  REQUIRE( x2.n_rows == 6 );
  REQUIRE( x2.n_cols == 1 );
  REQUIRE( eT(x2[0]) == eT(1) );
  REQUIRE( eT(x2[1]) == eT(2) );
  REQUIRE( eT(x2[2]) == eT(3) );
  REQUIRE( eT(x2[3]) == eT(4) );
  REQUIRE( eT(x2[4]) == eT(5) );
  REQUIRE( eT(x2[5]) == eT(10) );
  }



TEMPLATE_TEST_CASE("mat_single_initializer_list_constructor_operator", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x1({ 1, 2, 3, 4, 5, 10 });
  Mat<eT> x2(5, 5, fill::randu);
  x2 = { 1, 2, 3, 4, 5, 10 };

  REQUIRE( x1.n_rows == 1 );
  REQUIRE( x1.n_cols == 6 );
  REQUIRE( eT(x1[0]) == eT(1) );
  REQUIRE( eT(x1[1]) == eT(2) );
  REQUIRE( eT(x1[2]) == eT(3) );
  REQUIRE( eT(x1[3]) == eT(4) );
  REQUIRE( eT(x1[4]) == eT(5) );
  REQUIRE( eT(x1[5]) == eT(10) );

  REQUIRE( x2.n_rows == 1 );
  REQUIRE( x2.n_cols == 6 );
  REQUIRE( eT(x2[0]) == eT(1) );
  REQUIRE( eT(x2[1]) == eT(2) );
  REQUIRE( eT(x2[2]) == eT(3) );
  REQUIRE( eT(x2[3]) == eT(4) );
  REQUIRE( eT(x2[4]) == eT(5) );
  REQUIRE( eT(x2[5]) == eT(10) );
  }



TEMPLATE_TEST_CASE("mat_double_initializer_list_constructor_operator", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x1({{ 1, 2, 3 }, { 4, 5, 6 }});
  Mat<eT> x2(5, 5, fill::randu);
  x2 = {{ 1, 2, 3 }, { 4, 5, 6 }};

  REQUIRE( x1.n_rows == 2 );
  REQUIRE( x1.n_cols == 3 );
  REQUIRE( eT(x1(0, 0)) == eT(1) );
  REQUIRE( eT(x1(0, 1)) == eT(2) );
  REQUIRE( eT(x1(0, 2)) == eT(3) );
  REQUIRE( eT(x1(1, 0)) == eT(4) );
  REQUIRE( eT(x1(1, 1)) == eT(5) );
  REQUIRE( eT(x1(1, 2)) == eT(6) );

  REQUIRE( x2.n_rows == 2 );
  REQUIRE( x2.n_cols == 3 );
  REQUIRE( eT(x2(0, 0)) == eT(1) );
  REQUIRE( eT(x2(0, 1)) == eT(2) );
  REQUIRE( eT(x2(0, 2)) == eT(3) );
  REQUIRE( eT(x2(1, 0)) == eT(4) );
  REQUIRE( eT(x2(1, 1)) == eT(5) );
  REQUIRE( eT(x2(1, 2)) == eT(6) );
  }



TEMPLATE_TEST_CASE("mat_double_initializer_list_uneven_constructor_operator", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x1({{ 1, 2, 3 }, { 4, 5 }, {}, { 6, 7, 8 }});
  Mat<eT> x2(5, 5, fill::randu);
  x2 = {{ 1, 2, 3 }, { 4, 5 }, {}, { 6, 7, 8 }};

  REQUIRE( x1.n_rows == 4 );
  REQUIRE( x1.n_cols == 3 );
  REQUIRE( eT(x1(0, 0)) == eT(1) );
  REQUIRE( eT(x1(0, 1)) == eT(2) );
  REQUIRE( eT(x1(0, 2)) == eT(3) );
  REQUIRE( eT(x1(1, 0)) == eT(4) );
  REQUIRE( eT(x1(1, 1)) == eT(5) );
  REQUIRE( eT(x1(1, 2)) == eT(0) );
  REQUIRE( eT(x1(2, 0)) == eT(0) );
  REQUIRE( eT(x1(2, 1)) == eT(0) );
  REQUIRE( eT(x1(2, 2)) == eT(0) );
  REQUIRE( eT(x1(3, 0)) == eT(6) );
  REQUIRE( eT(x1(3, 1)) == eT(7) );
  REQUIRE( eT(x1(3, 2)) == eT(8) );

  REQUIRE( x2.n_rows == 4 );
  REQUIRE( x2.n_cols == 3 );
  REQUIRE( eT(x2(0, 0)) == eT(1) );
  REQUIRE( eT(x2(0, 1)) == eT(2) );
  REQUIRE( eT(x2(0, 2)) == eT(3) );
  REQUIRE( eT(x2(1, 0)) == eT(4) );
  REQUIRE( eT(x2(1, 1)) == eT(5) );
  REQUIRE( eT(x2(1, 2)) == eT(0) );
  REQUIRE( eT(x2(2, 0)) == eT(0) );
  REQUIRE( eT(x2(2, 1)) == eT(0) );
  REQUIRE( eT(x2(2, 2)) == eT(0) );
  REQUIRE( eT(x2(3, 0)) == eT(6) );
  REQUIRE( eT(x2(3, 1)) == eT(7) );
  REQUIRE( eT(x2(3, 2)) == eT(8) );
  }



TEST_CASE("mat_empty_string_constructor_operator", "[mat]")
  {
  fmat x1("");
  fmat x2(5, 5, fill::randu);
  x2 = "";

  const std::string empty_str;
  fmat x3(empty_str);
  fmat x4(5, 5, fill::randu);
  x4 = empty_str;

  REQUIRE( x1.n_rows == 0 );
  REQUIRE( x1.n_cols == 0 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 0 );
  REQUIRE( x2.n_cols == 0 );
  REQUIRE( x2.n_elem == 0 );

  REQUIRE( x3.n_rows == 0 );
  REQUIRE( x3.n_cols == 0 );
  REQUIRE( x3.n_elem == 0 );

  REQUIRE( x4.n_rows == 0 );
  REQUIRE( x4.n_cols == 0 );
  REQUIRE( x4.n_elem == 0 );
  }



TEST_CASE("mat_empty_std_vector_constructor_operator", "[mat]")
  {
  std::vector<float> empty_vec;
  fmat x1(empty_vec);
  fmat x2(5, 5, fill::randu);
  x2 = empty_vec;

  REQUIRE( x1.n_rows == 0 );
  REQUIRE( x1.n_cols == 1 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 0 );
  REQUIRE( x2.n_cols == 1 );
  REQUIRE( x2.n_elem == 0 );
  }



TEST_CASE("mat_empty_single_initializer_list_constructor_operator", "[mat]")
  {
  std::initializer_list<float> l;
  fmat x1(l);
  fmat x2(5, 5, fill::randu);
  x2 = l;

  REQUIRE( x1.n_rows == 1 );
  REQUIRE( x1.n_cols == 0 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 1 );
  REQUIRE( x2.n_cols == 0 );
  REQUIRE( x2.n_elem == 0 );
  }



TEST_CASE("mat_empty_double_initializer_list_constructor_operator", "[mat]")
  {
  std::initializer_list<std::initializer_list<float>> l;
  fmat x1(l);
  fmat x2(5, 5, fill::randu);
  x2 = l;

  REQUIRE( x1.n_rows == 0 );
  REQUIRE( x1.n_cols == 0 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 0 );
  REQUIRE( x2.n_cols == 0 );
  REQUIRE( x2.n_elem == 0 );
  }



TEMPLATE_TEST_CASE("mat_member_replace", "[mat]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> c(4, 5);
  c[0] = eT(1);
  for (uword i = 1; i < c.n_elem; ++i)
    {
    c[i] = eT(3);
    }

  c.replace(eT(3), eT(2));

  REQUIRE( eT(c[0]) == eT(1) );

  for (uword i = 1; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(2) );
    }
  }



TEMPLATE_TEST_CASE("mat_member_replace_nan", "[mat]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> c(4, 5);
  c[0] = Datum<eT>::nan;
  for (uword i = 1; i < c.n_elem; ++i)
    {
    c[i] = eT(3);
    }

  c.replace(Datum<eT>::nan, eT(2));

  REQUIRE( eT(c[0]) == eT(2) );

  for (uword i = 1; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(3) );
    }
  }
