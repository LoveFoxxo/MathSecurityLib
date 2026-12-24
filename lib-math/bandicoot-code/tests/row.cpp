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

TEMPLATE_TEST_CASE("create_row_1", "[row]", COOT_ALL_TEST_TYPES)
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
    Row<eT> r = Row<eT>(x.row(i));

    REQUIRE(r.n_rows == 1);
    REQUIRE(r.n_cols == x.n_cols);

    for (uword j = 0; j < 10; ++j)
      {
      REQUIRE((eT) r[j] == Approx(eT(x(i, j))) );
      }
    }
  }



TEMPLATE_TEST_CASE("create_row_2", "[row]", COOT_ALL_TEST_TYPES)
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
    Row<eT> r(x.row(i));

    REQUIRE(r.n_rows == 1);
    REQUIRE(r.n_cols == x.n_cols);

    for (uword j = 0; j < 10; ++j)
      {
      REQUIRE((eT) r[j] == Approx(eT(x(i, j))) );
      }
    }
  }



TEMPLATE_TEST_CASE("empty_row_constructors", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r1;
  Row<eT> r2(100);
  Row<eT> r3(1, 100);

  REQUIRE(r1.n_rows == 0);
  REQUIRE(r1.n_cols == 0);
  REQUIRE(r2.n_rows == 1);
  REQUIRE(r2.n_cols == 100);
  REQUIRE(r3.n_rows == 1);
  REQUIRE(r3.n_cols == 100);
  }



TEMPLATE_TEST_CASE("row_move_constructor_and_operator", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r1(100);
  r1.fill(eT(2));
  Row<eT> r2(std::move(r1));

  REQUIRE(r1.n_rows == 0);
  REQUIRE(r1.n_cols == 0);
  REQUIRE(r2.n_rows == 1);
  REQUIRE(r2.n_cols == 100);
  for (uword i = 0; i < 100; ++i)
    {
    REQUIRE( (eT) r2[i] == Approx(eT(2)) );
    }

  r1.set_size(50);
  r1.fill(eT(3));
  r2 = std::move(r1);

  REQUIRE(r1.n_rows == 0);
  REQUIRE(r1.n_cols == 0);
  REQUIRE(r2.n_rows == 1);
  REQUIRE(r2.n_cols == 50);
  for (uword i = 0; i < 50; ++i)
    {
    REQUIRE( (eT) r2[i] == Approx(eT(3)) );
    }
  }



TEMPLATE_TEST_CASE("row_arma_conversion", "[row]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r1(100);
  for (uword i = 0; i < r1.n_elem; ++i)
    {
    r1[i] = eT(i);
    }

  arma::Row<eT> r2(r1);

  REQUIRE(r2.n_rows == r1.n_rows);
  REQUIRE(r2.n_cols == r1.n_cols);
  for (uword i = 0; i < r1.n_elem; ++i)
    {
    REQUIRE(eT(r1[i]) == Approx(eT(r2[i])));
    }
  }



TEMPLATE_TEST_CASE("row_cols_1", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r(100);
  for (uword i = 0; i < r.n_elem; ++i)
    {
    r[i] = eT(i);
    }

  Row<eT> r_sub = r.cols(5, 15);

  REQUIRE(r_sub.n_rows == 1);
  REQUIRE(r_sub.n_cols == 11);
  for (uword i = 0; i < r_sub.n_elem; ++i)
    {
    REQUIRE( eT(r_sub[i]) == Approx(eT(r[i + 5])) );
    }
  }



TEMPLATE_TEST_CASE("row_cols_2", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r(100);
  for (uword i = 0; i < r.n_elem; ++i)
    {
    r[i] = eT(i);
    }
  Row<eT> r_orig(r);

  r.cols(5, 15) *= eT(2);

  for (uword i = 0; i < 5; ++i)
    {
    REQUIRE( eT(r[i]) == Approx(eT(r_orig[i])) );
    }

  for (uword i = 5; i < 16; ++i)
    {
    REQUIRE( eT(r[i]) == Approx(2 * eT(r_orig[i])) );
    }

  for (uword i = 16; i < 100; ++i)
    {
    REQUIRE( eT(r[i]) == Approx(eT(r_orig[i])) );
    }
  }



TEMPLATE_TEST_CASE("row_subvec_1", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r(100);
  for (uword i = 0; i < r.n_elem; ++i)
    {
    r[i] = eT(i);
    }

  Row<eT> r_sub = r.subvec(5, 15);

  REQUIRE(r_sub.n_rows == 1);
  REQUIRE(r_sub.n_cols == 11);
  for (uword i = 0; i < r_sub.n_elem; ++i)
    {
    REQUIRE( eT(r_sub[i]) == Approx(eT(r[i + 5])) );
    }
  }



TEMPLATE_TEST_CASE("row_subvec_2", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r(100);
  for (uword i = 0; i < r.n_elem; ++i)
    {
    r[i] = eT(i);
    }
  Row<eT> r_orig(r);

  r.subvec(5, 15) *= eT(2);

  for (uword i = 0; i < 5; ++i)
    {
    REQUIRE( eT(r[i]) == Approx(eT(r_orig[i])) );
    }

  for (uword i = 5; i < 16; ++i)
    {
    REQUIRE( eT(r[i]) == Approx(2 * eT(r_orig[i])) );
    }

  for (uword i = 16; i < 100; ++i)
    {
    REQUIRE( eT(r[i]) == Approx(eT(r_orig[i])) );
    }
  }



TEST_CASE("row_invalid_size", "[row]")
  {
  // Disable cerr output for this test.
  std::streambuf* orig_cerr_buf = std::cerr.rdbuf();
  std::cerr.rdbuf(NULL);

  frowvec x;
  REQUIRE_THROWS( x = randi<fvec>(100, distr_param(0, 10)) );
  REQUIRE_THROWS( x.set_size(2, 1) );
  REQUIRE_THROWS( x = fvec(5) );
  REQUIRE_THROWS( x = fmat(10, 5) );

  // Restore cerr output.
  std::cerr.rdbuf(orig_cerr_buf);

  // This one needs to not throw.
  x = fmat(1, 10);
  }



#ifdef COOT_USE_OPENCL

TEMPLATE_TEST_CASE("row_advanced_cl", "[row]", COOT_ALL_TEST_TYPES)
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

  Row<eT> x = randi<Row<eT>>(100, distr_param(1, 10));
  cl_mem ptr = x.get_dev_mem(false).cl_mem_ptr.ptr;

  Row<eT> y(ptr, 100);

  REQUIRE( all(x == y) );
  }

#endif



#ifdef COOT_USE_CUDA

TEMPLATE_TEST_CASE("row_advanced_cuda", "[row]", COOT_ALL_TEST_TYPES)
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

  Row<eT> x = randi<Row<eT>>(100, distr_param(1, 10));
  typedef typename cuda_type<eT>::type ceT;
  ceT* ptr = x.get_dev_mem(false).cuda_mem_ptr;

  Row<eT> y(ptr, 100);

  REQUIRE( all(x == y) );
  }

#endif



TEMPLATE_TEST_CASE("row_string_constructor_operator", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> x1("1 0 2");
  Row<eT> x2(5, fill::randu);
  x2 = "1 0 2";

  REQUIRE( x1.n_rows == 1 );
  REQUIRE( x1.n_cols == 3 );
  REQUIRE( eT(x1(0, 0)) == eT(1) );
  REQUIRE( eT(x1(0, 1)) == eT(0) );
  REQUIRE( eT(x1(0, 2)) == eT(2) );

  REQUIRE( x2.n_rows == 1 );
  REQUIRE( x2.n_cols == 3 );
  REQUIRE( eT(x2(0, 0)) == eT(1) );
  REQUIRE( eT(x2(0, 1)) == eT(0) );
  REQUIRE( eT(x2(0, 2)) == eT(2) );
  }



TEMPLATE_TEST_CASE("row_std_vector_constructor_operator", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  std::vector<eT> v = {1, 2, 3, 4, 5, 10};

  Row<eT> x1(v);
  Row<eT> x2(3, fill::randu);
  x2 = v;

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



TEMPLATE_TEST_CASE("row_single_initializer_list_constructor_operator", "[row]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> x1({ 1, 2, 3, 4, 5, 10 });
  Row<eT> x2(3, fill::randu);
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



TEST_CASE("row_empty_string_constructor_operator", "[row]")
  {
  frowvec x1("");
  frowvec x2(5, fill::randu);
  x2 = "";

  const std::string empty_str;
  frowvec x3(empty_str);
  frowvec x4(5, fill::randu);
  x4 = empty_str;

  REQUIRE( x1.n_rows == 1 );
  REQUIRE( x1.n_cols == 0 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 1 );
  REQUIRE( x2.n_cols == 0 );
  REQUIRE( x2.n_elem == 0 );

  REQUIRE( x3.n_rows == 1 );
  REQUIRE( x3.n_cols == 0 );
  REQUIRE( x3.n_elem == 0 );

  REQUIRE( x4.n_rows == 1 );
  REQUIRE( x4.n_cols == 0 );
  REQUIRE( x4.n_elem == 0 );
  }



TEST_CASE("row_empty_std_vector_constructor_operator", "[row]")
  {
  std::vector<float> empty_vec;
  frowvec x1(empty_vec);
  frowvec x2(5, fill::randu);
  x2 = empty_vec;

  REQUIRE( x1.n_rows == 1 );
  REQUIRE( x1.n_cols == 0 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 1 );
  REQUIRE( x2.n_cols == 0 );
  REQUIRE( x2.n_elem == 0 );
  }



TEST_CASE("row_empty_single_initializer_list_constructor_operator", "[row]")
  {
  std::initializer_list<float> l;
  frowvec x1(l);
  frowvec x2(5, fill::randu);
  x2 = l;

  REQUIRE( x1.n_rows == 1 );
  REQUIRE( x1.n_cols == 0 );
  REQUIRE( x1.n_elem == 0 );

  REQUIRE( x2.n_rows == 1 );
  REQUIRE( x2.n_cols == 0 );
  REQUIRE( x2.n_elem == 0 );
  }
