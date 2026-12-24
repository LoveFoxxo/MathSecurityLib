// Copyright 2020 Ryan Curtin (http://www.ratml.org/)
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

TEMPLATE_TEST_CASE("create_col_1", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  for (uword i = 0; i < 10; ++i)
    {
    Col<eT> c = Col<eT>(x.col(i));

    REQUIRE(c.n_rows == x.n_rows);
    REQUIRE(c.n_cols == 1);

    for (uword j = 0; j < 10; ++j)
      {
      REQUIRE((eT) c[j] == Approx(eT(x(j, i))) );
      }
    }
  }



TEMPLATE_TEST_CASE("create_col_2", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  for (uword i = 0; i < 10; ++i)
    {
    Col<eT> c(x.col(i));

    REQUIRE(c.n_rows == x.n_rows);
    REQUIRE(c.n_cols == 1);

    for (uword j = 0; j < 10; ++j)
      {
      REQUIRE((eT) c[j] == Approx(eT(x(j, i))) );
      }
    }
  }



TEMPLATE_TEST_CASE("empty_col_constructors", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c1;
  Col<eT> c2(100);
  Col<eT> c3(100, 1);

  REQUIRE(c1.n_rows == 0);
  REQUIRE(c1.n_cols == 0);
  REQUIRE(c2.n_rows == 100);
  REQUIRE(c2.n_cols == 1);
  REQUIRE(c3.n_rows == 100);
  REQUIRE(c3.n_cols == 1);
  }



TEMPLATE_TEST_CASE("col_move_constructor_and_operator", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c1(100);
  c1.fill(eT(2));
  Col<eT> c2(std::move(c1));

  REQUIRE(c1.n_rows == 0);
  REQUIRE(c1.n_cols == 0);
  REQUIRE(c2.n_rows == 100);
  REQUIRE(c2.n_cols == 1);
  for (uword i = 0; i < 100; ++i)
    {
    REQUIRE( (eT) c2[i] == Approx(eT(2)) );
    }

  c1.set_size(50);
  c1.fill(eT(3));
  c2 = std::move(c1);

  REQUIRE(c1.n_rows == 0);
  REQUIRE(c1.n_cols == 0);
  REQUIRE(c2.n_rows == 50);
  REQUIRE(c2.n_cols == 1);
  for (uword i = 0; i < 50; ++i)
    {
    REQUIRE( (eT) c2[i] == Approx(eT(3)) );
    }
  }



TEMPLATE_TEST_CASE("col_arma_conversion", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c1(100);
  for (uword i = 0; i < c1.n_elem; ++i)
    {
    c1[i] = eT(i);
    }

  typedef typename arma_type<eT>::type aT;
  Col<aT> c1_conv = conv_to<Col<aT>>::from(c1);
  arma::Col<aT> c2(c1_conv);

  REQUIRE(c2.n_rows == c1.n_rows);
  REQUIRE(c2.n_cols == c1.n_cols);
  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE(eT(c1[i]) == Approx(eT(c2[i])));
    }
  }



TEMPLATE_TEST_CASE("col_rows_1", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c(100);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  Col<eT> c_sub = c.rows(5, 15);

  REQUIRE(c_sub.n_rows == 11);
  REQUIRE(c_sub.n_cols == 1);
  for (uword i = 0; i < c_sub.n_elem; ++i)
    {
    REQUIRE( eT(c_sub[i]) == Approx(eT(c[i + 5])) );
    }
  }



TEMPLATE_TEST_CASE("col_rows_2", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c(100);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }
  Col<eT> c_orig(c);

  c.rows(5, 15) *= eT(2);

  for (uword i = 0; i < 5; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(eT(c_orig[i])) );
    }

  for (uword i = 5; i < 16; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(2 * eT(c_orig[i])) );
    }

  for (uword i = 16; i < 100; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(eT(c_orig[i])) );
    }
  }



TEMPLATE_TEST_CASE("col_subvec_1", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c(100);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  Col<eT> c_sub = c.subvec(5, 15);

  REQUIRE(c_sub.n_rows == 11);
  REQUIRE(c_sub.n_cols == 1);
  for (uword i = 0; i < c_sub.n_elem; ++i)
    {
    REQUIRE( eT(c_sub[i]) == Approx(eT(c[i + 5])) );
    }
  }



TEMPLATE_TEST_CASE("col_subvec_2", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c(100);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }
  Col<eT> c_orig(c);

  c.subvec(5, 15) *= eT(2);

  for (uword i = 0; i < 5; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(eT(c_orig[i])) );
    }

  for (uword i = 5; i < 16; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(2 * eT(c_orig[i])) );
    }

  for (uword i = 16; i < 100; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(eT(c_orig[i])) );
    }
  }



TEST_CASE("col_invalid_size", "[col]")
  {
  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  fvec x;
  REQUIRE_THROWS( x = randi<frowvec>(100, distr_param(0, 10)) );
  REQUIRE_THROWS( x.set_size(1, 2) );
  REQUIRE_THROWS( x = frowvec(5) );
  REQUIRE_THROWS( x = fmat(10, 5) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);

  // This one needs to not throw.
  x = fmat(10, 1);
  }



#ifdef COOT_USE_OPENCL

TEMPLATE_TEST_CASE("col_advanced_cl", "[col]", COOT_ALL_TEST_TYPES)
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

  Col<eT> x = randi<Col<eT>>(100, distr_param(1, 10));
  cl_mem ptr = x.get_dev_mem(false).cl_mem_ptr.ptr;

  Col<eT> y(ptr, 100);

  REQUIRE( all(x == y) );
  }

#endif



#ifdef COOT_USE_CUDA

TEMPLATE_TEST_CASE("col_advanced_cuda", "[col]", COOT_ALL_TEST_TYPES)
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

  Col<eT> x = randi<Col<eT>>(100, distr_param(1, 10));
  typedef typename cuda_type<eT>::type ceT;
  ceT* ptr = x.get_dev_mem(false).cuda_mem_ptr;

  Col<eT> y(ptr, 100);

  REQUIRE( all(x == y) );
  }

#endif



TEMPLATE_TEST_CASE("col_string_constructor_operator", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x1("1 0 2");
  Col<eT> x2(5, fill::randu);
  x2 = "1 0 2";

  REQUIRE( x1.n_rows == 3 );
  REQUIRE( x1.n_cols == 1 );
  REQUIRE( eT(x1(0, 0)) == eT(1) );
  REQUIRE( eT(x1(1, 0)) == eT(0) );
  REQUIRE( eT(x1(2, 0)) == eT(2) );

  REQUIRE( x2.n_rows == 3 );
  REQUIRE( x2.n_cols == 1 );
  REQUIRE( eT(x2(0, 0)) == eT(1) );
  REQUIRE( eT(x2(1, 0)) == eT(0) );
  REQUIRE( eT(x2(2, 0)) == eT(2) );
  }



TEMPLATE_TEST_CASE("col_std_vector_constructor_operator", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  std::vector<eT> v = {1, 2, 3, 4, 5, 10};

  Col<eT> x1(v);
  Col<eT> x2(3, fill::randu);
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



TEMPLATE_TEST_CASE("col_single_initializer_list_constructor_operator", "[col]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x1({ 1, 2, 3, 4, 5, 10 });
  Col<eT> x2(3, fill::randu);
  x2 = { 1, 2, 3, 4, 5, 10 };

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



TEST_CASE("col_empty_string_constructor_operator", "[col]")
  {
  fvec x1("");
  fvec x2(5, fill::randu);
  x2 = "";

  const std::string empty_str;
  fvec x3(empty_str);
  fvec x4(5, fill::randu);
  x4 = empty_str;

  REQUIRE( x1.n_rows == 0 );
  REQUIRE( x1.n_cols == 1 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 0 );
  REQUIRE( x2.n_cols == 1 );
  REQUIRE( x2.n_elem == 0 );

  REQUIRE( x3.n_rows == 0 );
  REQUIRE( x3.n_cols == 1 );
  REQUIRE( x3.n_elem == 0 );

  REQUIRE( x4.n_rows == 0 );
  REQUIRE( x4.n_cols == 1 );
  REQUIRE( x4.n_elem == 0 );
  }



TEST_CASE("col_empty_std_vector_constructor_operator", "[col]")
  {
  std::vector<float> empty_vec;
  fvec x1(empty_vec);
  fvec x2(5, fill::randu);
  x2 = empty_vec;

  REQUIRE( x1.n_rows == 0 );
  REQUIRE( x1.n_cols == 1 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 0 );
  REQUIRE( x2.n_cols == 1 );
  REQUIRE( x2.n_elem == 0 );
  }



TEST_CASE("col_empty_single_initializer_list_constructor_operator", "[col]")
  {
  std::initializer_list<float> l;
  fvec x1(l);
  fvec x2(5, fill::randu);
  x2 = l;

  REQUIRE( x1.n_rows == 0 );
  REQUIRE( x1.n_cols == 1 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 0 );
  REQUIRE( x2.n_cols == 1 );
  REQUIRE( x2.n_elem == 0 );
  }
