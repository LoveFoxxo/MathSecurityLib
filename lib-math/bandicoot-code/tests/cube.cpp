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

TEMPLATE_TEST_CASE("cube_construct_empty", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x;

  REQUIRE(x.n_rows == 0);
  REQUIRE(x.n_cols == 0);
  REQUIRE(x.n_slices == 0);
  REQUIRE(x.n_elem_slice == 0);
  REQUIRE(x.n_elem == 0);

  REQUIRE(x.is_empty());
  REQUIRE(x.empty());
  REQUIRE(x.size() == 0);
  }



TEMPLATE_TEST_CASE("cube_element_access", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x(2, 5, 7, fill::zeros);

  for (size_t i = 0; i < x.n_elem; ++i)
    {
    REQUIRE( eT(x[i])    == eT(0) );
    REQUIRE( eT(x(i))    == eT(0) );
    REQUIRE( eT(x.at(i)) == eT(0) );
    }

  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x.at(r, c, s)) == eT(0) );
        REQUIRE( eT(x(r, c, s))    == eT(0) );
        }
      }
    }

  // Now assign elements and make sure it stuck.
  for (size_t i = 0; i < x.n_elem; ++i)
    {
    x[i] = eT(i);
    }

  for (size_t i = 0; i < x.n_elem; ++i)
    {
    REQUIRE( eT(x[i])    == eT(i) );
    REQUIRE( eT(x(i))    == eT(i) );
    REQUIRE( eT(x.at(i)) == eT(i) );
    }

  size_t index = 0;
  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x.at(r, c, s)) == eT(index) );
        REQUIRE( eT(x(r, c, s))    == eT(index) );
        ++index;
        }
      }
    }

  // Assign with a different accessor...
  for (size_t i = 0; i < x.n_elem; ++i)
    {
    x(i) = eT(i + 1);
    }

  for (size_t i = 0; i < x.n_elem; ++i)
    {
    REQUIRE( eT(x[i])    == eT(i + 1) );
    REQUIRE( eT(x(i))    == eT(i + 1) );
    REQUIRE( eT(x.at(i)) == eT(i + 1) );
    }

  index = 0;
  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x.at(r, c, s)) == eT(index + 1) );
        REQUIRE( eT(x(r, c, s))    == eT(index + 1) );
        ++index;
        }
      }
    }

  // Assign with a different accessor...
  for (size_t i = 0; i < x.n_elem; ++i)
    {
    x.at(i) = eT(i + 2);
    }

  for (size_t i = 0; i < x.n_elem; ++i)
    {
    REQUIRE( eT(x[i])    == eT(i + 2) );
    REQUIRE( eT(x(i))    == eT(i + 2) );
    REQUIRE( eT(x.at(i)) == eT(i + 2) );
    }

  index = 0;
  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x.at(r, c, s)) == eT(index + 2) );
        REQUIRE( eT(x(r, c, s))    == eT(index + 2) );
        ++index;
        }
      }
    }

  // Assign with a different accessor...
  index = 0;
  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        x(r, c, s) = eT(index + 3);
        ++index;
        }
      }
    }

  for (size_t i = 0; i < x.n_elem; ++i)
    {
    REQUIRE( eT(x[i])    == eT(i + 3) );
    REQUIRE( eT(x(i))    == eT(i + 3) );
    REQUIRE( eT(x.at(i)) == eT(i + 3) );
    }

  index = 0;
  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x.at(r, c, s)) == eT(index + 3) );
        REQUIRE( eT(x(r, c, s))    == eT(index + 3) );
        ++index;
        }
      }
    }

  // Assign with a different accessor...
  index = 0;
  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        x.at(r, c, s) = eT(index + 4);
        ++index;
        }
      }
    }

  for (size_t i = 0; i < x.n_elem; ++i)
    {
    REQUIRE( eT(x[i])    == eT(i + 4) );
    REQUIRE( eT(x(i))    == eT(i + 4) );
    REQUIRE( eT(x.at(i)) == eT(i + 4) );
    }

  index = 0;
  for (size_t s = 0; s < x.n_slices; ++s)
    {
    for (size_t c = 0; c < x.n_cols; ++c)
      {
      for (size_t r = 0; r < x.n_rows; ++r)
        {
        REQUIRE( eT(x.at(r, c, s)) == eT(index + 4) );
        REQUIRE( eT(x(r, c, s))    == eT(index + 4) );
        ++index;
        }
      }
    }
  }



TEMPLATE_TEST_CASE("cube_sizecube_constructor", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  SizeCube sc(3, 4, 5);
  Cube<eT> x1(3, 4, 5);
  Cube<eT> x2(sc);

  REQUIRE( x1.n_rows == x2.n_rows );
  REQUIRE( x1.n_cols == x2.n_cols );
  REQUIRE( x1.n_slices == x2.n_slices );
  REQUIRE( x1.n_elem_slice == x2.n_elem_slice );
  REQUIRE( x1.n_elem == x2.n_elem );
  }



TEMPLATE_TEST_CASE("cube_fill_constructor", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(3, 4, 5, fill::zeros);
  Cube<eT> c2(SizeCube(3, 4, 5), fill::zeros);

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(0) );
    REQUIRE( eT(c2[i]) == eT(0) );
    }

  c1 = Cube<eT>(3, 4, 5, fill::ones);
  c2 = Cube<eT>(SizeCube(3, 4, 5), fill::ones);

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(1) );
    REQUIRE( eT(c2[i]) == eT(1) );
    }
  }



TEMPLATE_TEST_CASE("cube_fill_constructor_randu_randn", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(3, 4, 5, fill::randu);
  Cube<eT> c2(SizeCube(3, 4, 5), fill::randu);

  for (size_t i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) >= eT(0.0) );
    REQUIRE( eT(c1[i]) <= eT(1.0) );
    REQUIRE( eT(c2[i]) >= eT(0.0) );
    REQUIRE( eT(c2[i]) <= eT(1.0) );
    }

  c1 = Cube<eT>(10, 15, 20, fill::randn);
  c2 = Cube<eT>(SizeCube(10, 15, 20), fill::randn);

  // This sum should have an average close to 0.
  eT s1 = eT(0);
  eT s2 = eT(0);
  for (size_t i = 0; i < c1.n_elem; ++i)
    {
    s1 += c1[i];
    s2 += c2[i];
    }

  s1 /= eT(c1.n_elem);
  s2 /= eT(c2.n_elem);

  REQUIRE( std::abs(double(s1)) < 0.1 );
  REQUIRE( std::abs(double(s2)) < 0.1 );
  }



TEMPLATE_TEST_CASE("cube_copy_constructor_operator", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT>* c = new Cube<eT>(3, 4, 5, fill::randu);
  Cube<eT> c1(3, 4, 5, fill::zeros);
  Cube<eT> c2(*c); // copy the cube
  Cube<eT> c3 = (*c);

  // manually copy elements to ensure correctness
  for (uword i = 0; i < c1.n_elem; ++i)
    {
    c1[i] = (*c)[i];
    }

  // Delete original matrix to ensure we aren't hanging on to any memory.
  delete c;
  c = nullptr;

  REQUIRE( c2.n_rows == c1.n_rows );
  REQUIRE( c2.n_cols == c1.n_cols );
  REQUIRE( c2.n_slices == c1.n_slices );
  REQUIRE( c2.n_elem_slice == c1.n_elem_slice );
  REQUIRE( c2.n_elem == c1.n_elem );

  REQUIRE( c3.n_rows == c1.n_rows );
  REQUIRE( c3.n_cols == c1.n_cols );
  REQUIRE( c3.n_slices == c1.n_slices );
  REQUIRE( c3.n_elem_slice == c1.n_elem_slice );
  REQUIRE( c3.n_elem == c1.n_elem );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(c1[i]) );
    REQUIRE( eT(c3[i]) == eT(c1[i]) );
    }
  }



TEMPLATE_TEST_CASE("cube_move_constructor_operator", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT>* c = new Cube<eT>(3, 4, 5, fill::randu);
  Cube<eT> c_ref(*c);
  Cube<eT> c1(std::move(*c));
  delete c;

  REQUIRE( c1.n_rows == c_ref.n_rows );
  REQUIRE( c1.n_cols == c_ref.n_cols );
  REQUIRE( c1.n_slices == c_ref.n_slices );
  REQUIRE( c1.n_elem_slice == c_ref.n_elem_slice );
  REQUIRE( c1.n_elem == c_ref.n_elem );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(c_ref[i]) );
    }

  // now the move operator
  c = new Cube<eT>(3, 4, 5, fill::randu);
  c_ref = (*c);
  c1 = std::move(*c);
  delete c;

  REQUIRE( c1.n_rows == c_ref.n_rows );
  REQUIRE( c1.n_cols == c_ref.n_cols );
  REQUIRE( c1.n_slices == c_ref.n_slices );
  REQUIRE( c1.n_elem_slice == c_ref.n_elem_slice );
  REQUIRE( c1.n_elem == c_ref.n_elem );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(c_ref[i]) );
    }
  }



TEMPLATE_TEST_CASE("cube_advanced_constructor", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5, fill::zeros);
  dev_mem_t<eT> m = c.get_dev_mem(false);

  // reinterpret size
  Cube<eT> c2(m, 4, 3, 5);

  c[15] = eT(1);

  REQUIRE( c.n_elem == c2.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(c2[i]) );
    }
  }



#ifdef COOT_USE_OPENCL

TEMPLATE_TEST_CASE("cube_advanced_cl", "[cube]", COOT_ALL_TEST_TYPES)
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

  Cube<eT> c(3, 4, 5, fill::zeros);
  cl_mem m = c.get_dev_mem(false).cl_mem_ptr.ptr;

  // reinterpret size
  Cube<eT> c2(m, 4, 3, 5);

  c[15] = eT(1);

  REQUIRE( c.n_elem == c2.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(c2[i]) );
    }
  }

#endif



#ifdef COOT_USE_CUDA

TEMPLATE_TEST_CASE("cube_advanced_cuda", "[cube]", COOT_ALL_TEST_TYPES)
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

  Cube<eT> c(3, 4, 5, fill::zeros);
  typedef typename cuda_type<eT>::type ceT;
  ceT* m = c.get_dev_mem(false).cuda_mem_ptr;

  // reinterpret size
  Cube<eT> c2(m, 4, 3, 5);

  c[15] = eT(1);

  REQUIRE( c.n_elem == c2.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(c2[i]) );
    }
  }

#endif



TEMPLATE_TEST_CASE("cube_copy_to_from_dev_mem", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<eT> c_cpu(3, 4, 5, arma::fill::randu);
  Cube<eT> c(3, 4, 5, fill::zeros);

  c.copy_into_dev_mem(c_cpu.memptr(), c.n_elem);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(c_cpu[i]) );
    }

  c[10] = eT(3);
  c[11] = eT(4);
  c[12] = eT(5);

  c.copy_from_dev_mem(c_cpu.memptr(), c.n_elem);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(c_cpu[i]) );
    }
  }



TEMPLATE_TEST_CASE("cube_arma_conversion", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<eT> c_cpu(3, 4, 5, arma::fill::randu);
  Cube<eT> c(c_cpu);
  Cube<eT> c2 = c_cpu;

  REQUIRE( c.n_rows == c_cpu.n_rows );
  REQUIRE( c.n_cols == c_cpu.n_cols );
  REQUIRE( c.n_slices == c_cpu.n_slices );
  REQUIRE( c.n_elem_slice == c_cpu.n_elem_slice );
  REQUIRE( c.n_elem == c_cpu.n_elem );

  REQUIRE( c2.n_rows == c_cpu.n_rows );
  REQUIRE( c2.n_cols == c_cpu.n_cols );
  REQUIRE( c2.n_slices == c_cpu.n_slices );
  REQUIRE( c2.n_elem_slice == c_cpu.n_elem_slice );
  REQUIRE( c2.n_elem == c_cpu.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(c_cpu[i]) );
    REQUIRE( eT(c2[i]) == eT(c_cpu[i]) );
    }

  // modify a few elements and copy back
  c[10] = eT(3);
  c[11] = eT(4);

  arma::Cube<eT> c2_cpu(c);

  REQUIRE( c2_cpu.n_rows == c.n_rows );
  REQUIRE( c2_cpu.n_cols == c.n_cols );
  REQUIRE( c2_cpu.n_slices == c.n_slices );
  REQUIRE( c2_cpu.n_elem_slice == c.n_elem_slice );
  REQUIRE( c2_cpu.n_elem == c.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    if (i == 10)
      {
      REQUIRE( c2_cpu[i] == eT(3) );
      }
    else if (i == 11)
      {
      REQUIRE( c2_cpu[i] == eT(4) );
      }
    else
      {
      REQUIRE( eT(c_cpu[i]) == eT(c2_cpu[i]) );
      }
    }
  }



TEMPLATE_TEST_CASE("cube_scalar_ops", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(2, 3, 4, fill::zeros);

  c = eT(3);

  REQUIRE( c.n_rows == 1 );
  REQUIRE( c.n_cols == 1 );
  REQUIRE( c.n_slices == 1 );
  REQUIRE( c.n_elem_slice == 1);
  REQUIRE( c.n_elem == 1 );
  REQUIRE( eT(c[0]) == eT(3) );

  c = Cube<eT>(2, 3, 4, fill::zeros);

  c += eT(3);

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(3) );
    }

  c -= eT(1);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(2) );
    }

  c *= eT(10);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(20) );
    }

  c /= eT(5);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(4) );
    }
  }



TEMPLATE_TEST_CASE("cube_scalar_ops_standalone", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(2, 3, 4, fill::zeros);
  Cube<eT> c2(2, 3, 4, fill::zeros);
  Cube<eT> c3(2, 3, 4, fill::zeros);

  c1 = eT(3);

  REQUIRE( c1.n_rows == 1 );
  REQUIRE( c1.n_cols == 1 );
  REQUIRE( c1.n_slices == 1 );
  REQUIRE( eT(c1[0]) == eT(3) );

  // Reset to a cube of the correct size.
  c1 = Cube<eT>(2, 3, 4, fill::zeros);
  c1 += eT(3);

  c2 = c1 + eT(2);
  c3 = eT(2) + c1;

  REQUIRE( c2.n_rows == 2 );
  REQUIRE( c2.n_cols == 3 );
  REQUIRE( c2.n_slices == 4 );
  REQUIRE( c2.n_elem_slice == 6 );
  REQUIRE( c2.n_elem == 24 );

  REQUIRE( c3.n_rows == 2 );
  REQUIRE( c3.n_cols == 3 );
  REQUIRE( c3.n_slices == 4 );
  REQUIRE( c3.n_elem_slice == 6 );
  REQUIRE( c3.n_elem == 24 );

  for (uword i = 0; i < c2.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(5) );
    REQUIRE( eT(c3[i]) == eT(5) );
    }

  c2 = c1 - eT(1);
  c3 = eT(4) - c1;

  for (uword i = 0; i < c2.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(2) );
    REQUIRE( eT(c3[i]) == eT(1) );
    }

  c2 = c1 * eT(10);
  c3 = eT(10) * c1;

  for (uword i = 0; i < c2.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(30) );
    REQUIRE( eT(c3[i]) == eT(30) );
    }

  c2 = c1 / eT(3);
  c3 = eT(3) / c1;

  for (uword i = 0; i < c2.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == Approx(eT(1)) );
    REQUIRE( eT(c3[i]) == Approx(eT(1)) );
    }
  }



TEMPLATE_TEST_CASE("cube_cube_inplace_ops", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(2, 3, 4, fill::zeros);
  Cube<eT> c2(2, 3, 4, fill::zeros);

  c1 += eT(3);
  for (uword i = 0; i < c2.n_elem; ++i)
    {
    c2[i] = eT(i + 1);
    }

  c1 += c2;

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(i + 4) );
    }

  c1 -= c2;

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(3) );
    }

  c1 %= c2;

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == Approx(eT(3 * (i + 1))) );
    }

  c1 /= c2;
  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == Approx(eT(3)) );
    }
  }



TEMPLATE_TEST_CASE("cube_cube_standalone_ops", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(2, 3, 4, fill::zeros);
  Cube<eT> c2(2, 3, 4, fill::zeros);

  c1 += eT(3);
  for (uword i = 0; i < c2.n_elem; ++i)
    {
    c2[i] = eT(i + 5);
    }

  Cube<eT> c3 = c1 + c2;

  REQUIRE( c3.n_rows == c1.n_rows );
  REQUIRE( c3.n_cols == c1.n_cols );
  REQUIRE( c3.n_slices == c1.n_slices );
  REQUIRE( c3.n_elem_slice == c1.n_elem_slice );
  REQUIRE( c3.n_elem == c1.n_elem );

  for (uword i = 0; i < c3.n_elem; ++i)
    {
    REQUIRE( eT(c3[i]) == eT(i + 8) );
    }

  Cube<eT> c4 = c2 - c1;

  REQUIRE( c4.n_rows == c1.n_rows );
  REQUIRE( c4.n_cols == c1.n_cols );
  REQUIRE( c4.n_slices == c1.n_slices );
  REQUIRE( c4.n_elem_slice == c1.n_elem_slice );
  REQUIRE( c4.n_elem == c1.n_elem );

  for (uword i = 0; i < c4.n_elem; ++i)
    {
    REQUIRE( eT(c4[i]) == eT(i + 2) );
    }

  Cube<eT> c5 = c2 % c1;

  REQUIRE( c5.n_rows == c1.n_rows );
  REQUIRE( c5.n_cols == c1.n_cols );
  REQUIRE( c5.n_slices == c1.n_slices );
  REQUIRE( c5.n_elem_slice == c1.n_elem_slice );
  REQUIRE( c5.n_elem == c1.n_elem );

  for (uword i = 0; i < c4.n_elem; ++i)
    {
    REQUIRE( eT(c5[i]) == Approx(eT(3 * (i + 5))) );
    }

  Cube<eT> c6 = c5 / c2;

  REQUIRE( c6.n_rows == c1.n_rows );
  REQUIRE( c6.n_cols == c1.n_cols );
  REQUIRE( c6.n_slices == c1.n_slices );
  REQUIRE( c6.n_elem_slice == c1.n_elem_slice );
  REQUIRE( c6.n_elem == c1.n_elem );

  for (uword i = 0; i < c5.n_elem; ++i)
    {
    REQUIRE( eT(c6[i]) == Approx(eT(3)) );
    }
  }



TEMPLATE_TEST_CASE("cube_subview_inplace_ops", "[cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(4, 5, 6, fill::zeros);
  Cube<eT> c2(4, 6, 8, fill::zeros);

  for (size_t i = 0; i < c1.n_elem; ++i)
    {
    c1[i] = eT(3);
    }

  for (size_t i = 0; i < c2.n_elem; ++i)
    {
    c2[i] = eT(i);
    }

  c1 = c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( c1.n_rows == 2 );
  REQUIRE( c1.n_cols == 3 );
  REQUIRE( c1.n_slices == 2 );

  // It's easier to write down the values manually...
  REQUIRE( eT(c1(0, 0, 0)) == eT(29) );
  REQUIRE( eT(c1(1, 0, 0)) == eT(30) );
  REQUIRE( eT(c1(0, 1, 0)) == eT(33) );
  REQUIRE( eT(c1(1, 1, 0)) == eT(34) );
  REQUIRE( eT(c1(0, 2, 0)) == eT(37) );
  REQUIRE( eT(c1(1, 2, 0)) == eT(38) );
  REQUIRE( eT(c1(0, 0, 1)) == eT(53) );
  REQUIRE( eT(c1(1, 0, 1)) == eT(54) );
  REQUIRE( eT(c1(0, 1, 1)) == eT(57) );
  REQUIRE( eT(c1(1, 1, 1)) == eT(58) );
  REQUIRE( eT(c1(0, 2, 1)) == eT(61) );
  REQUIRE( eT(c1(1, 2, 1)) == eT(62) );

  Cube<eT> c3(c2.subcube(1, 1, 1, 2, 3, 2));

  REQUIRE( c3.n_rows == 2 );
  REQUIRE( c3.n_cols == 3 );
  REQUIRE( c3.n_slices == 2 );

  REQUIRE( eT(c3(0, 0, 0)) == eT(29) );
  REQUIRE( eT(c3(1, 0, 0)) == eT(30) );
  REQUIRE( eT(c3(0, 1, 0)) == eT(33) );
  REQUIRE( eT(c3(1, 1, 0)) == eT(34) );
  REQUIRE( eT(c3(0, 2, 0)) == eT(37) );
  REQUIRE( eT(c3(1, 2, 0)) == eT(38) );
  REQUIRE( eT(c3(0, 0, 1)) == eT(53) );
  REQUIRE( eT(c3(1, 0, 1)) == eT(54) );
  REQUIRE( eT(c3(0, 1, 1)) == eT(57) );
  REQUIRE( eT(c3(1, 1, 1)) == eT(58) );
  REQUIRE( eT(c3(0, 2, 1)) == eT(61) );
  REQUIRE( eT(c3(1, 2, 1)) == eT(62) );

  for (size_t i = 0; i < c1.n_elem; ++i)
    {
    c1[i] = eT(3);
    }

  c1 += c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( eT(c1(0, 0, 0)) == eT(32) );
  REQUIRE( eT(c1(1, 0, 0)) == eT(33) );
  REQUIRE( eT(c1(0, 1, 0)) == eT(36) );
  REQUIRE( eT(c1(1, 1, 0)) == eT(37) );
  REQUIRE( eT(c1(0, 2, 0)) == eT(40) );
  REQUIRE( eT(c1(1, 2, 0)) == eT(41) );
  REQUIRE( eT(c1(0, 0, 1)) == eT(56) );
  REQUIRE( eT(c1(1, 0, 1)) == eT(57) );
  REQUIRE( eT(c1(0, 1, 1)) == eT(60) );
  REQUIRE( eT(c1(1, 1, 1)) == eT(61) );
  REQUIRE( eT(c1(0, 2, 1)) == eT(64) );
  REQUIRE( eT(c1(1, 2, 1)) == eT(65) );

  c1 -= c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( eT(c1(0, 0, 0)) == eT(3) );
  REQUIRE( eT(c1(1, 0, 0)) == eT(3) );
  REQUIRE( eT(c1(0, 1, 0)) == eT(3) );
  REQUIRE( eT(c1(1, 1, 0)) == eT(3) );
  REQUIRE( eT(c1(0, 2, 0)) == eT(3) );
  REQUIRE( eT(c1(1, 2, 0)) == eT(3) );
  REQUIRE( eT(c1(0, 0, 1)) == eT(3) );
  REQUIRE( eT(c1(1, 0, 1)) == eT(3) );
  REQUIRE( eT(c1(0, 1, 1)) == eT(3) );
  REQUIRE( eT(c1(1, 1, 1)) == eT(3) );
  REQUIRE( eT(c1(0, 2, 1)) == eT(3) );
  REQUIRE( eT(c1(1, 2, 1)) == eT(3) );

  c1 %= c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( eT(c1(0, 0, 0)) == Approx(eT(3 * 29)) );
  REQUIRE( eT(c1(1, 0, 0)) == Approx(eT(3 * 30)) );
  REQUIRE( eT(c1(0, 1, 0)) == Approx(eT(3 * 33)) );
  REQUIRE( eT(c1(1, 1, 0)) == Approx(eT(3 * 34)) );
  REQUIRE( eT(c1(0, 2, 0)) == Approx(eT(3 * 37)) );
  REQUIRE( eT(c1(1, 2, 0)) == Approx(eT(3 * 38)) );
  REQUIRE( eT(c1(0, 0, 1)) == Approx(eT(3 * 53)) );
  REQUIRE( eT(c1(1, 0, 1)) == Approx(eT(3 * 54)) );
  REQUIRE( eT(c1(0, 1, 1)) == Approx(eT(3 * 57)) );
  REQUIRE( eT(c1(1, 1, 1)) == Approx(eT(3 * 58)) );
  REQUIRE( eT(c1(0, 2, 1)) == Approx(eT(3 * 61)) );
  REQUIRE( eT(c1(1, 2, 1)) == Approx(eT(3 * 62)) );

  c1 /= c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( eT(c1(0, 0, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c1(1, 0, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c1(0, 1, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c1(1, 1, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c1(0, 2, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c1(1, 2, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c1(0, 0, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c1(1, 0, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c1(0, 1, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c1(1, 1, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c1(0, 2, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c1(1, 2, 1)) == Approx(eT(3)) );
  }



TEMPLATE_TEST_CASE("cube_subcube_standalone_ops", "[cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(2, 3, 2, fill::zeros);
  Cube<eT> c2(4, 6, 8, fill::zeros);

  for (size_t i = 0; i < c1.n_elem; ++i)
    {
    c1[i] = eT(3);
    }

  for (size_t i = 0; i < c2.n_elem; ++i)
    {
    c2[i] = eT(i);
    }

  Cube<eT> c3 = c1 + c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( c3.n_rows == 2 );
  REQUIRE( c3.n_cols == 3 );
  REQUIRE( c3.n_slices == 2 );

  REQUIRE( eT(c3(0, 0, 0)) == eT(32) );
  REQUIRE( eT(c3(1, 0, 0)) == eT(33) );
  REQUIRE( eT(c3(0, 1, 0)) == eT(36) );
  REQUIRE( eT(c3(1, 1, 0)) == eT(37) );
  REQUIRE( eT(c3(0, 2, 0)) == eT(40) );
  REQUIRE( eT(c3(1, 2, 0)) == eT(41) );
  REQUIRE( eT(c3(0, 0, 1)) == eT(56) );
  REQUIRE( eT(c3(1, 0, 1)) == eT(57) );
  REQUIRE( eT(c3(0, 1, 1)) == eT(60) );
  REQUIRE( eT(c3(1, 1, 1)) == eT(61) );
  REQUIRE( eT(c3(0, 2, 1)) == eT(64) );
  REQUIRE( eT(c3(1, 2, 1)) == eT(65) );

  Cube<eT> c4 = c2.subcube(1, 1, 1, 2, 3, 2) + c1;

  REQUIRE( c4.n_rows == 2 );
  REQUIRE( c4.n_cols == 3 );
  REQUIRE( c4.n_slices == 2 );

  REQUIRE( eT(c4(0, 0, 0)) == eT(32) );
  REQUIRE( eT(c4(1, 0, 0)) == eT(33) );
  REQUIRE( eT(c4(0, 1, 0)) == eT(36) );
  REQUIRE( eT(c4(1, 1, 0)) == eT(37) );
  REQUIRE( eT(c4(0, 2, 0)) == eT(40) );
  REQUIRE( eT(c4(1, 2, 0)) == eT(41) );
  REQUIRE( eT(c4(0, 0, 1)) == eT(56) );
  REQUIRE( eT(c4(1, 0, 1)) == eT(57) );
  REQUIRE( eT(c4(0, 1, 1)) == eT(60) );
  REQUIRE( eT(c4(1, 1, 1)) == eT(61) );
  REQUIRE( eT(c4(0, 2, 1)) == eT(64) );
  REQUIRE( eT(c4(1, 2, 1)) == eT(65) );

  Cube<eT> c5 = c4 - c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( c5.n_rows == 2 );
  REQUIRE( c5.n_cols == 3 );
  REQUIRE( c5.n_slices == 2 );

  REQUIRE( eT(c5(0, 0, 0)) == eT(3) );
  REQUIRE( eT(c5(1, 0, 0)) == eT(3) );
  REQUIRE( eT(c5(0, 1, 0)) == eT(3) );
  REQUIRE( eT(c5(1, 1, 0)) == eT(3) );
  REQUIRE( eT(c5(0, 2, 0)) == eT(3) );
  REQUIRE( eT(c5(1, 2, 0)) == eT(3) );
  REQUIRE( eT(c5(0, 0, 1)) == eT(3) );
  REQUIRE( eT(c5(1, 0, 1)) == eT(3) );
  REQUIRE( eT(c5(0, 1, 1)) == eT(3) );
  REQUIRE( eT(c5(1, 1, 1)) == eT(3) );
  REQUIRE( eT(c5(0, 2, 1)) == eT(3) );
  REQUIRE( eT(c5(1, 2, 1)) == eT(3) );

  Cube<eT> c6 = c2.subcube(1, 1, 1, 2, 3, 2) - c1;

  REQUIRE( c6.n_rows == 2 );
  REQUIRE( c6.n_cols == 3 );
  REQUIRE( c6.n_slices == 2 );

  REQUIRE( eT(c6(0, 0, 0)) == eT(26) );
  REQUIRE( eT(c6(1, 0, 0)) == eT(27) );
  REQUIRE( eT(c6(0, 1, 0)) == eT(30) );
  REQUIRE( eT(c6(1, 1, 0)) == eT(31) );
  REQUIRE( eT(c6(0, 2, 0)) == eT(34) );
  REQUIRE( eT(c6(1, 2, 0)) == eT(35) );
  REQUIRE( eT(c6(0, 0, 1)) == eT(50) );
  REQUIRE( eT(c6(1, 0, 1)) == eT(51) );
  REQUIRE( eT(c6(0, 1, 1)) == eT(54) );
  REQUIRE( eT(c6(1, 1, 1)) == eT(55) );
  REQUIRE( eT(c6(0, 2, 1)) == eT(58) );
  REQUIRE( eT(c6(1, 2, 1)) == eT(59) );

  Cube<eT> c7 = c1 % c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( c7.n_rows == 2 );
  REQUIRE( c7.n_cols == 3 );
  REQUIRE( c7.n_slices == 2 );

  REQUIRE( eT(c7(0, 0, 0)) == Approx(eT(3 * 29)) );
  REQUIRE( eT(c7(1, 0, 0)) == Approx(eT(3 * 30)) );
  REQUIRE( eT(c7(0, 1, 0)) == Approx(eT(3 * 33)) );
  REQUIRE( eT(c7(1, 1, 0)) == Approx(eT(3 * 34)) );
  REQUIRE( eT(c7(0, 2, 0)) == Approx(eT(3 * 37)) );
  REQUIRE( eT(c7(1, 2, 0)) == Approx(eT(3 * 38)) );
  REQUIRE( eT(c7(0, 0, 1)) == Approx(eT(3 * 53)) );
  REQUIRE( eT(c7(1, 0, 1)) == Approx(eT(3 * 54)) );
  REQUIRE( eT(c7(0, 1, 1)) == Approx(eT(3 * 57)) );
  REQUIRE( eT(c7(1, 1, 1)) == Approx(eT(3 * 58)) );
  REQUIRE( eT(c7(0, 2, 1)) == Approx(eT(3 * 61)) );
  REQUIRE( eT(c7(1, 2, 1)) == Approx(eT(3 * 62)) );

  Cube<eT> c8 = c2.subcube(1, 1, 1, 2, 3, 2) % c1;

  REQUIRE( c8.n_rows == 2 );
  REQUIRE( c8.n_cols == 3 );
  REQUIRE( c8.n_slices == 2 );

  REQUIRE( eT(c8(0, 0, 0)) == Approx(eT(3 * 29)) );
  REQUIRE( eT(c8(1, 0, 0)) == Approx(eT(3 * 30)) );
  REQUIRE( eT(c8(0, 1, 0)) == Approx(eT(3 * 33)) );
  REQUIRE( eT(c8(1, 1, 0)) == Approx(eT(3 * 34)) );
  REQUIRE( eT(c8(0, 2, 0)) == Approx(eT(3 * 37)) );
  REQUIRE( eT(c8(1, 2, 0)) == Approx(eT(3 * 38)) );
  REQUIRE( eT(c8(0, 0, 1)) == Approx(eT(3 * 53)) );
  REQUIRE( eT(c8(1, 0, 1)) == Approx(eT(3 * 54)) );
  REQUIRE( eT(c8(0, 1, 1)) == Approx(eT(3 * 57)) );
  REQUIRE( eT(c8(1, 1, 1)) == Approx(eT(3 * 58)) );
  REQUIRE( eT(c8(0, 2, 1)) == Approx(eT(3 * 61)) );
  REQUIRE( eT(c8(1, 2, 1)) == Approx(eT(3 * 62)) );

  Cube<eT> c9 = c7 / c2.subcube(1, 1, 1, 2, 3, 2);

  REQUIRE( c9.n_rows == 2 );
  REQUIRE( c9.n_cols == 3 );
  REQUIRE( c9.n_slices == 2 );

  REQUIRE( eT(c9(0, 0, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c9(1, 0, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c9(0, 1, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c9(1, 1, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c9(0, 2, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c9(1, 2, 0)) == Approx(eT(3)) );
  REQUIRE( eT(c9(0, 0, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c9(1, 0, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c9(0, 1, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c9(1, 1, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c9(0, 2, 1)) == Approx(eT(3)) );
  REQUIRE( eT(c9(1, 2, 1)) == Approx(eT(3)) );

  for (size_t i = 0; i < c2.n_elem; ++i)
    {
    c2[i] = eT(3 * i);
    }

  Cube<eT> c10 = c2.subcube(1, 1, 1, 2, 3, 2) / c1;

  REQUIRE( c10.n_rows == 2 );
  REQUIRE( c10.n_cols == 3 );
  REQUIRE( c10.n_slices == 2 );

  REQUIRE( eT(c10(0, 0, 0)) == Approx(eT(29)) );
  REQUIRE( eT(c10(1, 0, 0)) == Approx(eT(30)) );
  REQUIRE( eT(c10(0, 1, 0)) == Approx(eT(33)) );
  REQUIRE( eT(c10(1, 1, 0)) == Approx(eT(34)) );
  REQUIRE( eT(c10(0, 2, 0)) == Approx(eT(37)) );
  REQUIRE( eT(c10(1, 2, 0)) == Approx(eT(38)) );
  REQUIRE( eT(c10(0, 0, 1)) == Approx(eT(53)) );
  REQUIRE( eT(c10(1, 0, 1)) == Approx(eT(54)) );
  REQUIRE( eT(c10(0, 1, 1)) == Approx(eT(57)) );
  REQUIRE( eT(c10(1, 1, 1)) == Approx(eT(58)) );
  REQUIRE( eT(c10(0, 2, 1)) == Approx(eT(61)) );
  REQUIRE( eT(c10(1, 2, 1)) == Approx(eT(62)) );
  }



TEMPLATE_TEST_CASE("cube_subview_row", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.row(3) );
  REQUIRE_THROWS( c.row(10) );

  subview_cube<eT> s1 = c.row(0);
  subview_cube<eT> s2 = c.row(1);
  subview_cube<eT> s3 = c.row(2);

  REQUIRE( s1.n_rows == 1 );
  REQUIRE( s2.n_rows == 1 );
  REQUIRE( s3.n_rows == 1 );
  REQUIRE( s1.n_cols == c.n_cols );
  REQUIRE( s2.n_cols == c.n_cols );
  REQUIRE( s3.n_cols == c.n_cols );
  REQUIRE( s1.n_slices == c.n_slices );
  REQUIRE( s2.n_slices == c.n_slices );
  REQUIRE( s3.n_slices == c.n_slices );

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      REQUIRE( eT(c(0, ci, si)) == eT(s1(0, ci, si)) );
      REQUIRE( eT(c(1, ci, si)) == eT(s2(0, ci, si)) );
      REQUIRE( eT(c(2, ci, si)) == eT(s3(0, ci, si)) );
      }
    }
  }



TEMPLATE_TEST_CASE("cube_subview_col", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.col(4) );
  REQUIRE_THROWS( c.col(10) );

  subview_cube<eT> s1 = c.col(0);
  subview_cube<eT> s2 = c.col(1);
  subview_cube<eT> s3 = c.col(2);
  subview_cube<eT> s4 = c.col(3);

  REQUIRE( s1.n_rows == c.n_rows );
  REQUIRE( s2.n_rows == c.n_rows );
  REQUIRE( s3.n_rows == c.n_rows );
  REQUIRE( s4.n_rows == c.n_rows );
  REQUIRE( s1.n_cols == 1 );
  REQUIRE( s2.n_cols == 1 );
  REQUIRE( s3.n_cols == 1 );
  REQUIRE( s4.n_cols == 1 );
  REQUIRE( s1.n_slices == c.n_slices );
  REQUIRE( s2.n_slices == c.n_slices );
  REQUIRE( s3.n_slices == c.n_slices );
  REQUIRE( s4.n_slices == c.n_slices );

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ri = 0; ri < c.n_rows; ++ri)
      {
      REQUIRE( eT(c(ri, 0, si)) == eT(s1(ri, 0, si)) );
      REQUIRE( eT(c(ri, 1, si)) == eT(s2(ri, 0, si)) );
      REQUIRE( eT(c(ri, 2, si)) == eT(s3(ri, 0, si)) );
      REQUIRE( eT(c(ri, 3, si)) == eT(s4(ri, 0, si)) );
      }
    }
  }



TEMPLATE_TEST_CASE("cube_subview_slice", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.slice(5) );
  REQUIRE_THROWS( c.slice(10) );

  Mat<eT>& s1 = c.slice(0);
  Mat<eT>& s2 = c.slice(1);
  Mat<eT>& s3 = c.slice(2);
  Mat<eT>& s4 = c.slice(3);
  Mat<eT>& s5 = c.slice(4);

  REQUIRE( s1.n_rows == c.n_rows );
  REQUIRE( s2.n_rows == c.n_rows );
  REQUIRE( s3.n_rows == c.n_rows );
  REQUIRE( s4.n_rows == c.n_rows );
  REQUIRE( s5.n_rows == c.n_rows );
  REQUIRE( s1.n_cols == c.n_cols );
  REQUIRE( s2.n_cols == c.n_cols );
  REQUIRE( s3.n_cols == c.n_cols );
  REQUIRE( s4.n_cols == c.n_cols );
  REQUIRE( s5.n_cols == c.n_cols );

  for (uword ci = 0; ci < c.n_cols; ++ci)
    {
    for (uword ri = 0; ri < c.n_rows; ++ri)
      {
      REQUIRE( eT(c(ri, ci, 0)) == eT(s1(ri, ci)) );
      REQUIRE( eT(c(ri, ci, 1)) == eT(s2(ri, ci)) );
      REQUIRE( eT(c(ri, ci, 2)) == eT(s3(ri, ci)) );
      REQUIRE( eT(c(ri, ci, 3)) == eT(s4(ri, ci)) );
      REQUIRE( eT(c(ri, ci, 4)) == eT(s5(ri, ci)) );
      }
    }
  }



TEMPLATE_TEST_CASE("cube_subview_rows", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.rows(2, 0) );
  REQUIRE_THROWS( c.rows(2, 4) );
  REQUIRE_THROWS( c.rows(3, 3) );
  REQUIRE_THROWS( c.rows(10, 12) );

  subview_cube<eT> s1 = c.rows(0, 2);
  subview_cube<eT> s2 = c.rows(0, 1);
  subview_cube<eT> s3 = c.rows(1, 2);
  subview_cube<eT> s4 = c.rows(0, 0);

  REQUIRE( s1.n_rows == 3 );
  REQUIRE( s2.n_rows == 2 );
  REQUIRE( s3.n_rows == 2 );
  REQUIRE( s4.n_rows == 1 );

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if (ri <= 2)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s1(ri, ci, si)) );
          }

        if (ri <= 1)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s2(ri, ci, si)) );
          }

        if (ri >= 1 && ri <= 2)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s3(ri - 1, ci, si)) );
          }

        if (ri == 0)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s4(ri, ci, si)) );
          }
        }
      }
    }

  // Modify an element.
  s4(0, 0, 0) = eT(10);

  REQUIRE( eT(c(0, 0, 0)) == eT(10) );
  }



TEMPLATE_TEST_CASE("cube_subview_cols", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.cols(0, 4) );
  REQUIRE_THROWS( c.cols(3, 2) );
  REQUIRE_THROWS( c.cols(4, 4) );
  REQUIRE_THROWS( c.cols(5, 10) );

  subview_cube<eT> s1 = c.cols(0, 3);
  subview_cube<eT> s2 = c.cols(0, 2);
  subview_cube<eT> s3 = c.cols(1, 3);
  subview_cube<eT> s4 = c.cols(2, 2);

  REQUIRE( s1.n_cols == 4 );
  REQUIRE( s2.n_cols == 3 );
  REQUIRE( s3.n_cols == 3 );
  REQUIRE( s4.n_cols == 1 );

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if (ci <= 3)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s1(ri, ci, si)) );
          }

        if (ci <= 2)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s2(ri, ci, si)) );
          }

        if (ci >= 1 && ci <= 3)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s3(ri, ci - 1, si)) );
          }

        if (ci == 2)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s4(ri, ci - 2, si)) );
          }
        }
      }
    }

  // Modify an element.
  s4(0, 0, 0) = eT(10);

  REQUIRE( eT(c(0, 2, 0)) == eT(10) );
  }



TEMPLATE_TEST_CASE("cube_subview_slices", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.slices(5, 5) );
  REQUIRE_THROWS( c.slices(3, 2) );
  REQUIRE_THROWS( c.slices(6, 10) );
  REQUIRE_THROWS( c.slices(0, 11) );

  subview_cube<eT> s1 = c.slices(0, 4);
  subview_cube<eT> s2 = c.slices(0, 2);
  subview_cube<eT> s3 = c.slices(1, 4);
  subview_cube<eT> s4 = c.slices(3, 3);

  REQUIRE( s1.n_slices == 5 );
  REQUIRE( s2.n_slices == 3 );
  REQUIRE( s3.n_slices == 4 );
  REQUIRE( s4.n_slices == 1 );

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if (si <= 4)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s1(ri, ci, si)) );
          }

        if (si <= 2)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s2(ri, ci, si)) );
          }

        if (si >= 1 && si <= 4)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s3(ri, ci, si - 1)) );
          }

        if (si == 3)
          {
          REQUIRE( eT(c(ri, ci, si)) == eT(s4(ri, ci, si - 3)) );
          }
        }
      }
    }

  // Modify an element.
  s4(0, 0, 0) = eT(10);

  REQUIRE( eT(c(0, 0, 3)) == eT(10) );
  }



TEMPLATE_TEST_CASE("cube_subcube", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.subcube(0, 0, 0, 3, 4, 5) );
  REQUIRE_THROWS( c.subcube(0, 0, 0, 10, 2, 3) );
  REQUIRE_THROWS( c.subcube(0, 0, 0, 2, 10, 3) );
  REQUIRE_THROWS( c.subcube(0, 0, 0, 2, 2, 10) );
  REQUIRE_THROWS( c.subcube(10, 0, 0, 2, 3, 3) );
  REQUIRE_THROWS( c.subcube(0, 10, 0, 2, 3, 3) );
  REQUIRE_THROWS( c.subcube(0, 0, 10, 2, 3, 3) );
  REQUIRE_THROWS( c.subcube(3, 4, 5, 6, 7, 8) );

  subview_cube<eT> s1 = c.subcube(0, 0, 0, 2, 3, 4);

  REQUIRE( s1.n_rows == c.n_rows );
  REQUIRE( s1.n_cols == c.n_cols );
  REQUIRE( s1.n_slices == c.n_slices );
  for (uword i = 0; i < s1.n_elem; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(c[i]) );
    }

  subview_cube<eT> s2 = c.subcube(1, 2, 1, 2, 3, 3);

  REQUIRE( s2.n_rows == 2 );
  REQUIRE( s2.n_cols == 2 );
  REQUIRE( s2.n_slices == 3 );
  for (uword si = 0; si < s2.n_slices; ++si)
    {
    for (uword ci = 0; ci < s2.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s2.n_rows; ++ri)
        {
        REQUIRE( eT(s2(ri, ci, si)) == eT(c(ri + 1, ci + 2, si + 1)) );
        }
      }
    }

  subview_cube<eT> s3 = c.subcube(2, 2, 2, 2, 2, 2);

  REQUIRE( s3.n_rows == 1 );
  REQUIRE( s3.n_cols == 1 );
  REQUIRE( s3.n_slices == 1 );
  REQUIRE( eT(s3[0]) == eT(c(2, 2, 2)) );

  s3[0] = eT(50);

  REQUIRE( eT(c(2, 2, 2)) == eT(50) );
  }



TEMPLATE_TEST_CASE("cube_subcube_sizecube", "[cube]", COOT_ALL_TEST_TYPES)
  {
  // The same as the test above, but using the subcube() version that takes a starting point and a SizeCube.
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.subcube(0, 0, 0, SizeCube(10, 2, 3)) );
  REQUIRE_THROWS( c.subcube(10, 0, 0, SizeCube(2, 3, 3)) );
  REQUIRE_THROWS( c.subcube(0, 10, 0, SizeCube(2, 3, 3)) );
  REQUIRE_THROWS( c.subcube(0, 0, 10, SizeCube(2, 3, 3)) );
  REQUIRE_THROWS( c.subcube(3, 4, 5, SizeCube(6, 7, 8)) );

  subview_cube<eT> s1 = c.subcube(0, 0, 0, SizeCube(3, 4, 5));

  REQUIRE( s1.n_rows == c.n_rows );
  REQUIRE( s1.n_cols == c.n_cols );
  REQUIRE( s1.n_slices == c.n_slices );
  for (uword i = 0; i < s1.n_elem; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(c[i]) );
    }

  subview_cube<eT> s2 = c.subcube(1, 2, 1, SizeCube(2, 2, 3));

  REQUIRE( s2.n_rows == 2 );
  REQUIRE( s2.n_cols == 2 );
  REQUIRE( s2.n_slices == 3 );
  for (uword si = 0; si < s2.n_slices; ++si)
    {
    for (uword ci = 0; ci < s2.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s2.n_rows; ++ri)
        {
        REQUIRE( eT(s2(ri, ci, si)) == eT(c(ri + 1, ci + 2, si + 1)) );
        }
      }
    }

  subview_cube<eT> s3 = c.subcube(2, 2, 2, SizeCube(1, 1, 1));

  REQUIRE( s3.n_rows == 1 );
  REQUIRE( s3.n_cols == 1 );
  REQUIRE( s3.n_slices == 1 );
  REQUIRE( eT(s3[0]) == eT(c(2, 2, 2)) );

  s3[0] = eT(50);

  REQUIRE( eT(c(2, 2, 2)) == eT(50) );
  }



TEMPLATE_TEST_CASE("cube_operator_sizecube", "[cube]", COOT_ALL_TEST_TYPES)
  {
  // The same as the test above, but using operator() instead of subcube().
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c(0, 0, 0, SizeCube(10, 2, 3)) );
  REQUIRE_THROWS( c(10, 0, 0, SizeCube(2, 3, 3)) );
  REQUIRE_THROWS( c(0, 10, 0, SizeCube(2, 3, 3)) );
  REQUIRE_THROWS( c(0, 0, 10, SizeCube(2, 3, 3)) );
  REQUIRE_THROWS( c(3, 4, 5, SizeCube(6, 7, 8)) );

  subview_cube<eT> s1 = c(0, 0, 0, SizeCube(3, 4, 5));

  REQUIRE( s1.n_rows == c.n_rows );
  REQUIRE( s1.n_cols == c.n_cols );
  REQUIRE( s1.n_slices == c.n_slices );
  for (uword i = 0; i < s1.n_elem; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(c[i]) );
    }

  subview_cube<eT> s2 = c(1, 2, 1, SizeCube(2, 2, 3));

  REQUIRE( s2.n_rows == 2 );
  REQUIRE( s2.n_cols == 2 );
  REQUIRE( s2.n_slices == 3 );
  for (uword si = 0; si < s2.n_slices; ++si)
    {
    for (uword ci = 0; ci < s2.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s2.n_rows; ++ri)
        {
        REQUIRE( eT(s2(ri, ci, si)) == eT(c(ri + 1, ci + 2, si + 1)) );
        }
      }
    }

  subview_cube<eT> s3 = c(2, 2, 2, SizeCube(1, 1, 1));

  REQUIRE( s3.n_rows == 1 );
  REQUIRE( s3.n_cols == 1 );
  REQUIRE( s3.n_slices == 1 );
  REQUIRE( eT(s3[0]) == eT(c(2, 2, 2)) );

  s3[0] = eT(50);

  REQUIRE( eT(c(2, 2, 2)) == eT(50) );
  }



TEMPLATE_TEST_CASE("cube_subcube_span", "[cube]", COOT_ALL_TEST_TYPES)
  {
  // The same as the test above, but using the subcube() version that takes spans.
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.subcube(span(3, 6), span(0, 0), span(0, 0)) );
  REQUIRE_THROWS( c.subcube(span(2, 1), span(0, 0), span(0, 0)) );
  REQUIRE_THROWS( c.subcube(span(0, 0), span(3, 6), span(0, 0)) );
  REQUIRE_THROWS( c.subcube(span(0, 0), span(3, 2), span(0, 0)) );
  REQUIRE_THROWS( c.subcube(span(0, 0), span(0, 0), span(3, 7)) );
  REQUIRE_THROWS( c.subcube(span(0, 0), span(0, 0), span(4, 2)) );

  subview_cube<eT> s1 = c.subcube(span::all, span::all, span::all);

  REQUIRE( s1.n_rows == c.n_rows );
  REQUIRE( s1.n_cols == c.n_cols );
  REQUIRE( s1.n_slices == c.n_slices );
  for (uword i = 0; i < s1.n_elem; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(c[i]) );
    }

  subview_cube<eT> s2 = c.subcube(span(1, 2), span(2, 3), span(1, 3));

  REQUIRE( s2.n_rows == 2 );
  REQUIRE( s2.n_cols == 2 );
  REQUIRE( s2.n_slices == 3 );
  for (uword si = 0; si < s2.n_slices; ++si)
    {
    for (uword ci = 0; ci < s2.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s2.n_rows; ++ri)
        {
        REQUIRE( eT(s2(ri, ci, si)) == eT(c(ri + 1, ci + 2, si + 1)) );
        }
      }
    }

  subview_cube<eT> s3 = c.subcube(span(2, 2), span(2, 2), span(2, 2));

  REQUIRE( s3.n_rows == 1 );
  REQUIRE( s3.n_cols == 1 );
  REQUIRE( s3.n_slices == 1 );
  REQUIRE( eT(s3[0]) == eT(c(2, 2, 2)) );

  s3[0] = eT(50);

  REQUIRE( eT(c(2, 2, 2)) == eT(50) );
  }



TEMPLATE_TEST_CASE("cube_operator_span", "[cube]", COOT_ALL_TEST_TYPES)
  {
  // The same as the test above, but using the operator() version instead..
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c(span(3, 6), span(0, 0), span(0, 0)) );
  REQUIRE_THROWS( c(span(2, 1), span(0, 0), span(0, 0)) );
  REQUIRE_THROWS( c(span(0, 0), span(3, 6), span(0, 0)) );
  REQUIRE_THROWS( c(span(0, 0), span(3, 2), span(0, 0)) );
  REQUIRE_THROWS( c(span(0, 0), span(0, 0), span(3, 7)) );
  REQUIRE_THROWS( c(span(0, 0), span(0, 0), span(4, 2)) );

  subview_cube<eT> s1 = c(span::all, span::all, span::all);

  REQUIRE( s1.n_rows == c.n_rows );
  REQUIRE( s1.n_cols == c.n_cols );
  REQUIRE( s1.n_slices == c.n_slices );
  for (uword i = 0; i < s1.n_elem; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(c[i]) );
    }

  subview_cube<eT> s2 = c(span(1, 2), span(2, 3), span(1, 3));

  REQUIRE( s2.n_rows == 2 );
  REQUIRE( s2.n_cols == 2 );
  REQUIRE( s2.n_slices == 3 );
  for (uword si = 0; si < s2.n_slices; ++si)
    {
    for (uword ci = 0; ci < s2.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s2.n_rows; ++ri)
        {
        REQUIRE( eT(s2(ri, ci, si)) == eT(c(ri + 1, ci + 2, si + 1)) );
        }
      }
    }

  subview_cube<eT> s3 = c(span(2, 2), span(2, 2), span(2, 2));

  REQUIRE( s3.n_rows == 1 );
  REQUIRE( s3.n_cols == 1 );
  REQUIRE( s3.n_slices == 1 );
  REQUIRE( eT(s3[0]) == eT(c(2, 2, 2)) );

  s3[0] = eT(50);

  REQUIRE( eT(c(2, 2, 2)) == eT(50) );
  }



TEMPLATE_TEST_CASE("cube_subview_tube", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.tube(10, 10) );
  REQUIRE_THROWS( c.tube(0, 0, 6, 7) );
  REQUIRE_THROWS( c.tube(2, 3, 1, 1) );

  subview_cube<eT> s1 = c.tube(0, 0);

  REQUIRE( s1.n_rows == 1 );
  REQUIRE( s1.n_cols == 1 );
  REQUIRE( s1.n_slices == c.n_slices );

  for (uword i = 0; i < c.n_slices; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(c(0, 0, i)) );
    }

  subview_cube<eT> s2 = c.tube(0, 0, 2, 3);

  REQUIRE( s2.n_rows == c.n_rows );
  REQUIRE( s2.n_cols == c.n_cols );
  REQUIRE( s2.n_slices == c.n_slices );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(s2[i]) == eT(c[i]) );
    }

  subview_cube<eT> s3 = c.tube(1, 1);

  REQUIRE( s3.n_rows == 1 );
  REQUIRE( s3.n_cols == 1 );
  REQUIRE( s3.n_slices == c.n_slices );

  for (uword si = 0; si < s3.n_slices; ++si)
    {
    REQUIRE( eT(s3(0, 0, si)) == eT(c(1, 1, si)) );
    }

  subview_cube<eT> s4 = c.tube(1, 2, 2, 3);

  REQUIRE( s4.n_rows == 2 );
  REQUIRE( s4.n_cols == 2 );
  REQUIRE( s4.n_slices == c.n_slices );

  for (uword si = 0; si < s4.n_slices; ++si)
    {
    for (uword ci = 0; ci < s4.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s4.n_rows; ++ri)
        {
        REQUIRE( eT(s4(ri, ci, si)) == eT(c(ri + 1, ci + 2, si)) );
        }
      }
    }

  subview_cube<eT> s5 = c.tube(2, 2, 2, 2);

  REQUIRE( s5.n_rows == 1 );
  REQUIRE( s5.n_cols == 1 );
  REQUIRE( s5.n_slices == c.n_slices );

  for (uword si = 0; si < s5.n_slices; ++si)
    {
    REQUIRE( eT(s5[si]) == eT(c(2, 2, si)) );
    }

  subview_cube<eT> s6 = c.tube(1, 2, SizeMat(2, 2));

  REQUIRE( s6.n_rows == 2 );
  REQUIRE( s6.n_cols == 2 );
  REQUIRE( s6.n_slices == c.n_slices );

  for (uword si = 0; si < s6.n_slices; ++si)
    {
    for (uword ci = 0; ci < s6.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s6.n_rows; ++ri)
        {
        REQUIRE( eT(s6(ri, ci, si)) == eT(c(ri + 1, ci + 2, si)) );
        }
      }
    }

  subview_cube<eT> s7 = c.tube(2, 2, SizeMat(1, 1));

  REQUIRE( s7.n_rows == 1 );
  REQUIRE( s7.n_cols == 1 );
  REQUIRE( s7.n_slices == c.n_slices );

  for (uword si = 0; si < s7.n_slices; ++si)
    {
    REQUIRE( eT(s7[si]) == eT(c(2, 2, si)) );
    }

  subview_cube<eT> s8 = c.tube(span(1, 2), span(1, 3));

  REQUIRE( s8.n_rows == 2 );
  REQUIRE( s8.n_cols == 3 );
  REQUIRE( s8.n_slices == c.n_slices );

  for (uword si = 0; si < s8.n_slices; ++si)
    {
    for (uword ci = 0; ci < s8.n_cols; ++ci)
      {
      for (uword ri = 0; ri < s8.n_rows; ++ri)
        {
        REQUIRE( eT(s8(ri, ci, si)) == eT(c(ri + 1, ci + 1, si)) );
        }
      }
    }

  subview_cube<eT> s9 = c.tube(span(2, 2), span(2, 2));

  REQUIRE( s9.n_rows == 1 );
  REQUIRE( s9.n_cols == 1 );
  REQUIRE( s9.n_slices == c.n_slices );

  for (uword si = 0; si < s9.n_slices; ++si)
    {
    REQUIRE( eT(s9[si]) == eT(c(2, 2, si)) );
    }
  }



TEMPLATE_TEST_CASE("cube_head_slices", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.head_slices(10) );

  subview_cube<eT> s1 = c.head_slices(3);
  subview_cube<eT> s2 = c.slices(0, 2);

  REQUIRE( s1.n_rows == s2.n_rows );
  REQUIRE( s1.n_cols == s2.n_cols );
  REQUIRE( s1.n_slices == s2.n_slices );
  for (uword i = 0; i < s1.n_elem; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(s2[i]) );
    }
  }



TEMPLATE_TEST_CASE("cube_tail_slices", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  REQUIRE_THROWS( c.tail_slices(10) );

  subview_cube<eT> s1 = c.tail_slices(3);
  subview_cube<eT> s2 = c.slices(2, 4);

  REQUIRE( s1.n_rows == s2.n_rows );
  REQUIRE( s1.n_cols == s2.n_cols );
  REQUIRE( s1.n_slices == s2.n_slices );
  for (uword i = 0; i < s1.n_elem; ++i)
    {
    REQUIRE( eT(s1[i]) == eT(s2[i]) );
    }
  }



TEMPLATE_TEST_CASE("mtopcube_cube", "[cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<u32> c(3, 4, 5);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i + 1);
    }

  Cube<eT> c2 = conv_to<Cube<eT>>::from(c);

  REQUIRE( c2.n_rows == c.n_rows );
  REQUIRE( c2.n_cols == c.n_cols );
  REQUIRE( c2.n_slices == c.n_slices );
  REQUIRE( c2.n_elem_slice == c.n_elem_slice );
  REQUIRE( c2.n_elem == c.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(c[i]) );
    }

  c2 += conv_to<Cube<eT>>::from(c);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == 2 * eT(c[i]) );
    }

  c2 -= conv_to<Cube<eT>>::from(c);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(c[i]) );
    }

  c2 %= conv_to<Cube<eT>>::from(c);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(c[i]) * eT(c[i]) );
    }

  c2 /= conv_to<Cube<eT>>::from(c);

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == Approx(eT(c[i])) );
    }
  }



TEMPLATE_TEST_CASE("egluecube_cube", "[cube]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(3, 4, 5);
  Cube<eT> c2(3, 4, 5);
  for (uword i = 0; i < c1.n_elem; ++i)
    {
    c1[i] = eT(i + 1);
    c2[i] = eT(i + 2);
    }

  Cube<eT> c3 = c1 + c2;

  REQUIRE( c3.n_rows == c1.n_rows );
  REQUIRE( c3.n_cols == c1.n_cols );
  REQUIRE( c3.n_slices == c1.n_slices );
  REQUIRE( c3.n_elem_slice == c1.n_elem_slice );
  REQUIRE( c3.n_elem == c1.n_elem );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c3[i]) == Approx(eT(c1[i]) + eT(c2[i])) );
    }

  c3 += (c1 + c2);

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c3[i]) == Approx(2 * (eT(c1[i]) + eT(c2[i]))) );
    }

  c3 -= (c1 + c2);

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c3[i]) == Approx(eT(c1[i]) + eT(c2[i])) );
    }

  c3 %= (c1 + c2);

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c3[i]) == Approx((eT(c1[i]) + eT(c2[i])) * (eT(c1[i]) + eT(c2[i]))) );
    }

  c3 /= (c1 + c2);
  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c3[i]) == Approx(eT(c1[i]) + eT(c2[i])) );
    }
  }



// Make sure that slice_get_dev_mem() returns the same device memory pointer for the first slice,
// and a different one for subsequent slices.
TEMPLATE_TEST_CASE("cube_slice_dev_mem_simple", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 3);

  const dev_mem_t<eT> m1 = c.get_dev_mem(false);
  const dev_mem_t<eT> m2 = c.slice_get_dev_mem(0, false);
  REQUIRE( m1 == m2 );
  REQUIRE( c.get_dev_mem(false) == c.slice_get_dev_mem(0, false) );
  REQUIRE( c.get_dev_mem(false) != c.slice_get_dev_mem(1, false) );
  REQUIRE( c.get_dev_mem(false) != c.slice_get_dev_mem(2, false) );

  REQUIRE( c.slice_get_dev_mem(1, false) != c.slice_get_dev_mem(2, false) );
  }



TEMPLATE_TEST_CASE("cube_set_size", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(4, 5, 6);

  c.set_size(3, 4, 5);

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );
  REQUIRE( c.size() == 60 );

  c.set_size(SizeCube(4, 5, 6));

  REQUIRE( c.n_rows == 4 );
  REQUIRE( c.n_cols == 5 );
  REQUIRE( c.n_slices == 6 );
  REQUIRE( c.n_elem_slice == 20 );
  REQUIRE( c.n_elem == 120 );
  REQUIRE( c.size() == 120 );
  }



TEMPLATE_TEST_CASE("cube_member_replace", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(4, 5, 6);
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



TEMPLATE_TEST_CASE("cube_member_replace_nan", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(4, 5, 6);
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



TEMPLATE_TEST_CASE("cube_member_clamp", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(4, 5, 6);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i % 10);
    }

  Cube<eT> c_old(c);
  c.clamp(eT(3), eT(6));

  for (uword i = 0; i < c.n_elem; ++i)
    {
    if (eT(c_old[i]) < eT(3))
      {
      REQUIRE( eT(c[i]) == eT(3) );
      }
    else if (eT(c_old[i]) > eT(6))
      {
      REQUIRE( eT(c[i]) == eT(6) );
      }
    else
      {
      REQUIRE( eT(c[i]) == eT(c_old[i]) );
      }
    }
  }



TEMPLATE_TEST_CASE("cube_member_fill", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(4, 5, 6);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  c.fill(eT(1));
  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(1) );
    }

  c.fill(eT(10));
  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(10) );
    }
  }



TEMPLATE_TEST_CASE("cube_member_fill_constructor", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(4, 5, 6, fill::zeros);

  REQUIRE( c1.n_rows == 4 );
  REQUIRE( c1.n_cols == 5 );
  REQUIRE( c1.n_slices == 6 );
  REQUIRE( c1.n_elem_slice == 20 );
  REQUIRE( c1.n_elem == 120 );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(0) );
    }

  Cube<eT> c2(4, 5, 6, fill::ones);

  REQUIRE( c2.n_rows == 4 );
  REQUIRE( c2.n_cols == 5 );
  REQUIRE( c2.n_slices == 6 );
  REQUIRE( c2.n_elem_slice == 20 );
  REQUIRE( c2.n_elem == 120 );

  for (uword i = 0; i < c2.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(1) );
    }

  c1 = Cube<eT>(SizeCube(3, 4, 5), fill::zeros);

  REQUIRE( c1.n_rows == 3 );
  REQUIRE( c1.n_cols == 4 );
  REQUIRE( c1.n_slices == 5 );
  REQUIRE( c1.n_elem_slice == 12 );
  REQUIRE( c1.n_elem == 60 );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) == eT(0) );
    }

  c2 = Cube<eT>(SizeCube(3, 4, 5), fill::ones);

  REQUIRE( c2.n_rows == 3 );
  REQUIRE( c2.n_cols == 4 );
  REQUIRE( c2.n_slices == 5 );
  REQUIRE( c2.n_elem_slice == 12 );
  REQUIRE( c2.n_elem == 60 );

  for (uword i = 0; i < c2.n_elem; ++i)
    {
    REQUIRE( eT(c2[i]) == eT(1) );
    }
  }



TEMPLATE_TEST_CASE("cube_member_fill_rand_constructor", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c1(4, 5, 6, fill::randu);

  REQUIRE( c1.n_rows == 4 );
  REQUIRE( c1.n_cols == 5 );
  REQUIRE( c1.n_slices == 6 );
  REQUIRE( c1.n_elem_slice == 20 );
  REQUIRE( c1.n_elem == 120 );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) >= eT(0) );
    REQUIRE( eT(c1[i]) <= eT(1) );
    }

  Cube<eT> c2(4, 5, 6, fill::randn);

  REQUIRE( c2.n_rows == 4 );
  REQUIRE( c2.n_cols == 5 );
  REQUIRE( c2.n_slices == 6 );
  REQUIRE( c2.n_elem_slice == 20 );
  REQUIRE( c2.n_elem == 120 );

  // Harder to check the values here since they could be very large.

  c1 = Cube<eT>(SizeCube(3, 4, 5), fill::randu);

  REQUIRE( c1.n_rows == 3 );
  REQUIRE( c1.n_cols == 4 );
  REQUIRE( c1.n_slices == 5 );
  REQUIRE( c1.n_elem_slice == 12 );
  REQUIRE( c1.n_elem == 60 );

  for (uword i = 0; i < c1.n_elem; ++i)
    {
    REQUIRE( eT(c1[i]) >= eT(0) );
    REQUIRE( eT(c1[i]) <= eT(1) );
    }

  c2 = Cube<eT>(SizeCube(3, 4, 5), fill::randn);

  REQUIRE( c2.n_rows == 3 );
  REQUIRE( c2.n_cols == 4 );
  REQUIRE( c2.n_slices == 5 );
  REQUIRE( c2.n_elem_slice == 12 );
  REQUIRE( c2.n_elem == 60 );
  }



TEMPLATE_TEST_CASE("cube_member_zeros", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5, fill::randu);

  c.zeros();

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(0) );
    }

  c = Cube<eT>(3, 4, 5, fill::randu);

  c.zeros(2, 3, 4);

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(0) );
    }

  c = Cube<eT>(3, 4, 5, fill::randu);

  c.zeros(SizeCube(2, 3, 4));

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(0) );
    }
  }



TEMPLATE_TEST_CASE("cube_member_ones", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5, fill::randu);

  c.ones();

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(1) );
    }

  c = Cube<eT>(3, 4, 5, fill::randu);

  c.ones(2, 3, 4);

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(1) );
    }

  c = Cube<eT>(3, 4, 5, fill::randu);

  c.ones(SizeCube(2, 3, 4));

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == eT(1) );
    }
  }



TEMPLATE_TEST_CASE("cube_member_randu", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(3, 4, 5);
  c.fill(eT(10));

  c.randu();

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) >= eT(0) );
    REQUIRE( eT(c[i]) <= eT(1) );
    }

  c = Cube<eT>(3, 4, 5);
  c.fill(eT(10));

  c.randu(2, 3, 4);

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) >= eT(0) );
    REQUIRE( eT(c[i]) <= eT(1) );
    }

  c = Cube<eT>(3, 4, 5);
  c.fill(eT(10));

  c.randu(SizeCube(2, 3, 4));

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) >= eT(0) );
    REQUIRE( eT(c[i]) <= eT(1) );
    }
  }



TEMPLATE_TEST_CASE("cube_member_randn", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(10, 60, 10);

  c.randn();

  REQUIRE( c.n_rows == 10 );
  REQUIRE( c.n_cols == 60 );
  REQUIRE( c.n_slices == 10 );
  REQUIRE( c.n_elem_slice == 600 );
  REQUIRE( c.n_elem == 6000 );

  eT sum = eT(0);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    sum += eT(c[i]);
    }
  sum /= c.n_elem;

  REQUIRE( std::abs(double(sum)) < 0.1 );

  c = Cube<eT>(3, 4, 5, fill::randu);

  c.randn(10, 60, 10);

  REQUIRE( c.n_rows == 10 );
  REQUIRE( c.n_cols == 60 );
  REQUIRE( c.n_slices == 10 );
  REQUIRE( c.n_elem_slice == 600 );
  REQUIRE( c.n_elem == 6000 );

  sum = eT(0);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    sum += eT(c[i]);
    }
  sum /= c.n_elem;

  REQUIRE( std::abs(double(sum)) < 0.1 );

  c = Cube<eT>(3, 4, 5, fill::randu);

  c.randn(SizeCube(10, 60, 10));

  REQUIRE( c.n_rows == 10 );
  REQUIRE( c.n_cols == 60 );
  REQUIRE( c.n_slices == 10 );
  REQUIRE( c.n_elem_slice == 600 );
  REQUIRE( c.n_elem == 6000 );

  sum = eT(0);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    sum += eT(c[i]);
    }
  sum /= c.n_elem;

  REQUIRE( std::abs(double(sum)) < 0.1 );
  }



TEMPLATE_TEST_CASE("cube_clear_test", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x;
  x.randu(50, 100, 50);

  x.clear();

  REQUIRE( x.n_rows == 0 );
  REQUIRE( x.n_cols == 0 );
  REQUIRE( x.n_slices == 0 );
  REQUIRE( x.n_elem_slice == 0 );
  REQUIRE( x.n_elem == 0 );
  REQUIRE( x.empty() == true );
  }



TEMPLATE_TEST_CASE("cube_to_arma_test", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c(4, 5, 6);
  for (uword i = 0; i < c.n_elem; ++i)
    {
    c[i] = eT(i);
    }

  arma::Cube<eT> c_cpu(c);

  REQUIRE( c_cpu.n_rows == c.n_rows );
  REQUIRE( c_cpu.n_cols == c.n_cols );
  REQUIRE( c_cpu.n_slices == c.n_slices );
  REQUIRE( c_cpu.n_elem_slice == c.n_elem_slice );
  REQUIRE( c_cpu.n_elem == c.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(eT(c_cpu[i])) );
    }
  }



TEMPLATE_TEST_CASE("arma_to_cube_test", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<eT> c_cpu(4, 5, 6);
  for (uword i = 0; i < c_cpu.n_elem; ++i)
    {
    c_cpu[i] = eT(i);
    }

  Cube<eT> c(c_cpu);

  REQUIRE( c.n_rows == c_cpu.n_rows );
  REQUIRE( c.n_cols == c_cpu.n_cols );
  REQUIRE( c.n_slices == c_cpu.n_slices );
  REQUIRE( c.n_elem_slice == c_cpu.n_elem_slice );
  REQUIRE( c.n_elem == c_cpu.n_elem );

  for (uword i = 0; i < c.n_elem; ++i)
    {
    REQUIRE( eT(c[i]) == Approx(eT(c_cpu[i])) );
    }
  }



TEMPLATE_TEST_CASE("cube_min_max_member_test", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<eT> c_cpu = arma::randi<arma::Cube<eT>>(2, 3, 4, arma::distr_param(1, 255));
  Cube<eT> c(c_cpu);

  REQUIRE( c.min() == Approx(c_cpu.min()) );
  REQUIRE( c.max() == Approx(c_cpu.max()) );
  }



TEMPLATE_TEST_CASE("cube_min_max_member_test_2", "[cube]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Cube<eT> c_cpu(40, 50, 60, arma::fill::randu);
  Cube<eT> c(c_cpu);

  REQUIRE( c.min() == Approx(c_cpu.min()) );
  REQUIRE( c.max() == Approx(c_cpu.max()) );
  }



TEMPLATE_TEST_CASE("cube_front_back_test", "[cube]", COOT_FP_FULLPREC_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x;
  x.randu(75, 55, 35);
  x.at(0, 0, 0) = (eT) 3;
  x.at(74, 54, 34) = (eT) 6;
  x.at(10, 10, 10) = (eT) 4;
  x.at(64, 44, 24) = (eT) 5;

  REQUIRE( x.front() == Approx((eT) 3) );
  REQUIRE( x.back()  == Approx((eT) 6) );

  REQUIRE( x.subcube(10, 10, 10, 64, 44, 24).front() == Approx((eT) 4) );
  REQUIRE( x.subcube(10, 10, 10, 64, 44, 24).back()  == Approx((eT) 5) );
  }



TEST_CASE("cube_front_back_empty_test", "[cube]")
  {
  Cube<u32> m;

  u32 x;
  REQUIRE_THROWS( x = m.front() );
  REQUIRE_THROWS( x = m.back() );
  }



TEMPLATE_TEST_CASE("cube_gen_constructors", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = zeros<Cube<eT>>(3, 4, 5);

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  REQUIRE( all( vectorise(c) == eT(0) ) );

  c = ones<Cube<eT>>(2, 3, 4);

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  REQUIRE( all( vectorise(c) == eT(1) ) );

  c = randi<Cube<eT>>(3, 4, 5, distr_param(4, 100));

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  REQUIRE( all( vectorise(c) >= eT(4) ) );
  REQUIRE( all( vectorise(c) <= eT(100) ) );

  c.set_size(2, 3, 4);
  c = zeros<Cube<eT>>(SizeCube(3, 4, 5));

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  REQUIRE( all( vectorise(c) == eT(0) ) );

  c = ones<Cube<eT>>(SizeCube(2, 3, 4));

  REQUIRE( c.n_rows == 2 );
  REQUIRE( c.n_cols == 3 );
  REQUIRE( c.n_slices == 4 );
  REQUIRE( c.n_elem_slice == 6 );
  REQUIRE( c.n_elem == 24 );

  REQUIRE( all( vectorise(c) == eT(1) ) );

  c = randi<Cube<eT>>(SizeCube(3, 4, 5), distr_param(4, 100));

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  REQUIRE( all( vectorise(c) >= eT(4) ) );
  REQUIRE( all( vectorise(c) <= eT(100) ) );
  }



TEMPLATE_TEST_CASE("cube_gen_randu_randn", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randu<Cube<eT>>(3, 4, 5);

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  REQUIRE( all( vectorise(c) >= eT(0) ) );
  REQUIRE( all( vectorise(c) <= eT(1) ) );

  c = randn<Cube<eT>>(50, 60, 7);

  REQUIRE( c.n_rows == 50 );
  REQUIRE( c.n_cols == 60 );
  REQUIRE( c.n_slices == 7 );
  REQUIRE( c.n_elem_slice == 3000 );
  REQUIRE( c.n_elem == 21000 );

  REQUIRE( std::abs(double(mean(vectorise(c)))) < 0.1 );

  c = randn<Cube<eT>>(40, 80, 7, distr_param(1.0, 0.5));

  REQUIRE( c.n_rows == 40 );
  REQUIRE( c.n_cols == 80 );
  REQUIRE( c.n_slices == 7 );
  REQUIRE( c.n_elem_slice == 3200 );
  REQUIRE( c.n_elem == 22400 );

  REQUIRE( std::abs(double(mean(vectorise(c))) - 1.0) < 0.1 );

  c = randu<Cube<eT>>(SizeCube(3, 4, 5));

  REQUIRE( c.n_rows == 3 );
  REQUIRE( c.n_cols == 4 );
  REQUIRE( c.n_slices == 5 );
  REQUIRE( c.n_elem_slice == 12 );
  REQUIRE( c.n_elem == 60 );

  REQUIRE( all( vectorise(c) >= eT(0) ) );
  REQUIRE( all( vectorise(c) <= eT(1) ) );

  c = randn<Cube<eT>>(SizeCube(50, 60, 7));

  REQUIRE( c.n_rows == 50 );
  REQUIRE( c.n_cols == 60 );
  REQUIRE( c.n_slices == 7 );
  REQUIRE( c.n_elem_slice == 3000 );
  REQUIRE( c.n_elem == 21000 );

  REQUIRE( std::abs(double(mean(vectorise(c)))) < 0.1 );

  c = randn<Cube<eT>>(SizeCube(40, 80, 7), distr_param(1.0, 0.5));

  REQUIRE( c.n_rows == 40 );
  REQUIRE( c.n_cols == 80 );
  REQUIRE( c.n_slices == 7 );
  REQUIRE( c.n_elem_slice == 3200 );
  REQUIRE( c.n_elem == 22400 );

  REQUIRE( std::abs(double(mean(vectorise(c))) - 1.0) < 0.1 );
  }



TEMPLATE_TEST_CASE("cube_subcube_to_arma", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(5, 50));

  arma::Cube<eT> c_cpu(c);
  arma::Cube<eT> sub_cpu(c.subcube(3, 4, 5, 6, 7, 6));

  REQUIRE( all( vectorise(sub_cpu) == vectorise(c_cpu.subcube(3, 4, 5, 6, 7, 6)) ) );
  }



TEMPLATE_TEST_CASE("subcube_inplace_scalar", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(5, 50));

  c.subcube(3, 4, 5, 3, 4, 5) = eT(3);

  arma::Cube<eT> c_cpu(c);

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( ri == 3 && ci == 4 && si == 5 )
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) == Approx(eT(3)) );
          }
        else
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) != Approx(eT(3)) );
          }
        }
      }
    }

  c.subcube(3, 4, 5, 3, 4, 5) += eT(1);

  c_cpu = arma::Cube<eT>(c);

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( ri == 3 && ci == 4 && si == 5 )
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) == Approx(eT(4)) );
          }
        else
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) != Approx(eT(4)) );
          }
        }
      }
    }

  c.subcube(3, 4, 5, 3, 4, 5) -= eT(2);

  c_cpu = arma::Cube<eT>(c);

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( ri == 3 && ci == 4 && si == 5 )
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) == Approx(eT(2)) );
          }
        else
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) != Approx(eT(2)) );
          }
        }
      }
    }

  c.subcube(3, 4, 5, 3, 4, 5) *= eT(2);

  c_cpu = arma::Cube<eT>(c);

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( ri == 3 && ci == 4 && si == 5 )
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) == Approx(eT(4)) );
          }
        else
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) != Approx(eT(4)) );
          }
        }
      }
    }

  c.subcube(3, 4, 5, 3, 4, 5) /= eT(2);

  c_cpu = arma::Cube<eT>(c);

  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( ri == 3 && ci == 4 && si == 5 )
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) == Approx(eT(2)) );
          }
        else
          {
          REQUIRE( eT(c_cpu(ri, ci, si)) != Approx(eT(2)) );
          }
        }
      }
    }
  }



TEMPLATE_TEST_CASE("subcube_inplace_cube_op", "[cube]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(4, 5, 6, distr_param(10, 50));
  Cube<eT> c2 = randi<Cube<eT>>(2, 3, 5, distr_param(5, 20));

  arma::Cube<eT> c_cpu(c);
  arma::Cube<eT> c2_cpu(c2);

  c.subcube(1, 2, 1, 2, 4, 5) = (2 * c2);
  c_cpu.subcube(1, 2, 1, 2, 4, 5) = (2 * c2_cpu);

  arma::Cube<eT> cpu_check(c);

  REQUIRE( arma::approx_equal(c_cpu, cpu_check, "both", (eT) 1e-5, (eT) 1e-5) );

  c.subcube(1, 2, 1, 2, 4, 5) += (2 * c2);
  c_cpu.subcube(1, 2, 1, 2, 4, 5) += (2 * c2_cpu);

  cpu_check = arma::Cube<eT>(c);

  REQUIRE( arma::approx_equal(c_cpu, cpu_check, "both", (eT) 1e-5, (eT) 1e-5) );

  c.subcube(1, 2, 1, 2, 4, 5) -= (2 * c2);
  c_cpu.subcube(1, 2, 1, 2, 4, 5) -= (2 * c2_cpu);

  cpu_check = arma::Cube<eT>(c);

  REQUIRE( arma::approx_equal(c_cpu, cpu_check, "both", (eT) 1e-5, (eT) 1e-5) );

  c.subcube(1, 2, 1, 2, 4, 5) %= (c2 / 2);
  c_cpu.subcube(1, 2, 1, 2, 4, 5) %= (c2_cpu / 2);

  cpu_check = arma::Cube<eT>(c);

  REQUIRE( arma::approx_equal(c_cpu, cpu_check, "both", (eT) 1e-5, (eT) 1e-5) );

  c.subcube(1, 2, 1, 2, 4, 5) /= (c2 / 2);
  c_cpu.subcube(1, 2, 1, 2, 4, 5) /= (c2_cpu / 2);

  cpu_check = arma::Cube<eT>(c);

  REQUIRE( arma::approx_equal(c_cpu, cpu_check, "both", (eT) 1e-5, (eT) 1e-5) );
  }



TEMPLATE_TEST_CASE("subcube_clamp", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(0, 255));
  Cube<eT> c_orig = c;

  c.subcube(3, 3, 3, 9, 9, 9).clamp(eT(10), eT(20));

  typedef typename arma_type<eT>::type aT;
  Cube<aT> c_conv = conv_to<Cube<aT>>::from(c);
  Cube<aT> c_orig_conv = conv_to<Cube<aT>>::from(c_orig);

  arma::Cube<aT> c_cpu(c_conv);
  arma::Cube<aT> c_cpu_orig(c_orig_conv);
  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( (si >= 3 && si <= 9) && (ci >= 3 && ci <= 9) && (ri >= 3 && ri <= 9) )
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) >= aT(10) );
          REQUIRE( aT(c_cpu(ri, ci, si)) <= aT(20) );
          }
        else
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) == aT(c_cpu_orig(ri, ci, si)) );
          }
        }
      }
    }
  }



TEMPLATE_TEST_CASE("subcube_fill", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));
  Cube<eT> c_orig(c);

  c.subcube(3, 3, 3, 9, 9, 9).fill(eT(5));

  typedef typename arma_type<eT>::type aT;
  Cube<aT> c_conv = conv_to<Cube<aT>>::from(c);
  Cube<aT> c_orig_conv = conv_to<Cube<aT>>::from(c_orig);

  arma::Cube<aT> c_cpu(c_conv);
  arma::Cube<aT> c_cpu_orig(c_orig_conv);
  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( (si >= 3 && si <= 9) && (ci >= 3 && ci <= 9) && (ri >= 3 && ri <= 9) )
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) == aT(5) );
          }
        else
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) == aT(c_cpu_orig(ri, ci, si)) );
          }
        }
      }
    }
  }



TEMPLATE_TEST_CASE("subcube_zeros", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));
  Cube<eT> c_orig(c);

  c.subcube(3, 3, 3, 9, 9, 9).zeros();

  typedef typename arma_type<eT>::type aT;
  Cube<aT> c_conv = conv_to<Cube<aT>>::from(c);
  Cube<aT> c_orig_conv = conv_to<Cube<aT>>::from(c_orig);

  arma::Cube<aT> c_cpu(c_conv);
  arma::Cube<aT> c_cpu_orig(c_orig_conv);
  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( (si >= 3 && si <= 9) && (ci >= 3 && ci <= 9) && (ri >= 3 && ri <= 9) )
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) == aT(0) );
          }
        else
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) == aT(c_cpu_orig(ri, ci, si)) );
          }
        }
      }
    }
  }



TEMPLATE_TEST_CASE("subcube_ones", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));
  Cube<eT> c_orig(c);

  c.subcube(3, 3, 3, 9, 9, 9).ones();

  typedef typename arma_type<eT>::type aT;
  Cube<aT> c_conv = conv_to<Cube<aT>>::from(c);
  Cube<aT> c_orig_conv = conv_to<Cube<aT>>::from(c_orig);

  arma::Cube<aT> c_cpu(c_conv);
  arma::Cube<aT> c_cpu_orig(c_orig_conv);
  for (uword si = 0; si < c.n_slices; ++si)
    {
    for (uword ci = 0; ci < c.n_cols; ++ci)
      {
      for (uword ri = 0; ri < c.n_rows; ++ri)
        {
        if ( (si >= 3 && si <= 9) && (ci >= 3 && ci <= 9) && (ri >= 3 && ri <= 9) )
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) == aT(1) );
          }
        else
          {
          REQUIRE( aT(c_cpu(ri, ci, si)) == aT(c_cpu_orig(ri, ci, si)) );
          }
        }
      }
    }
  }



//TEMPLATE_TEST_CASE("subcube_randu", "[cube]", COOT_FP_TEST_TYPES)
//  {
//  typedef TestType eT;
//
//  if (!coot_rt_t::is_supported_type<eT>())
//    {
//    return;
//    }
//
//  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));
//  Cube<eT> c_orig(c);
//
//  c.subcube(3, 3, 3, 9, 9, 9).randu();
//
//  arma::Cube<eT> c_cpu(c);
//  arma::Cube<eT> c_cpu_orig(c_orig);
//  for (uword si = 0; si < c.n_slices; ++si)
//    {
//    for (uword ci = 0; ci < c.n_cols; ++ci)
//      {
//      for (uword ri = 0; ri < c.n_rows; ++ri)
//        {
//        if ( (si >= 3 && si <= 9) && (ci >= 3 && ci <= 9) && (ri >= 3 && ri <= 9) )
//          {
//          REQUIRE( eT(c_cpu(ri, ci, si)) >= eT(0) );
//          REQUIRE( eT(c_cpu(ri, ci, si)) <= eT(1) );
//          }
//        else
//          {
//          REQUIRE( eT(c_cpu(ri, ci, si)) == eT(c_cpu_orig(ri, ci, si)) );
//          }
//        }
//      }
//    }
//  }



//TEMPLATE_TEST_CASE("subcube_randu", "[cube]", COOT_FP_TEST_TYPES)
//  {
//  typedef TestType eT;
//
//  if (!coot_rt_t::is_supported_type<eT>())
//    {
//    return;
//    }
//
//  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));
//  Cube<eT> c_orig(c);
//
//  c.subcube(3, 3, 3, 9, 9, 9).randn();
//
//  arma::Cube<eT> c_cpu(c);
//  arma::Cube<eT> c_cpu_orig(c_orig);
//  for (uword si = 0; si < c.n_slices; ++si)
//    {
//    for (uword ci = 0; ci < c.n_cols; ++ci)
//      {
//      for (uword ri = 0; ri < c.n_rows; ++ri)
//        {
//        if ( (si >= 3 && si <= 9) && (ci >= 3 && ci <= 9) && (ri >= 3 && ri <= 9) )
//          {
//          REQUIRE( eT(c_cpu(ri, ci, si)) != eT(c_cpu_orig(ri, ci, si)) );
//          }
//        else
//          {
//          REQUIRE( eT(c_cpu(ri, ci, si)) == eT(c_cpu_orig(ri, ci, si)) );
//          }
//        }
//      }
//    }
//  }



TEMPLATE_TEST_CASE("subcube_operators", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));

  for (uword si = 0; si < 7; ++si)
    {
    for (uword ci = 0; ci < 6; ++ci)
      {
      for (uword ri = 0; ri < 5; ++ri)
        {
        const uword sub_i = ri + ci * 5 + si * 5 * 6;

        REQUIRE( eT(c.subcube(5, 4, 3, 9, 9, 9)[sub_i]) == eT(c(ri + 5, ci + 4, si + 3)) );
        REQUIRE( eT(c.subcube(5, 4, 3, 9, 9, 9)(sub_i)) == eT(c(ri + 5, ci + 4, si + 3)) );
        REQUIRE( eT(c.subcube(5, 4, 3, 9, 9, 9)(ri, ci, si)) == eT(c(ri + 5, ci + 4, si + 3)) );
        REQUIRE( eT(c.subcube(5, 4, 3, 9, 9, 9).at(ri, ci, si)) == eT(c(ri + 5, ci + 4, si + 3)) );
        }
      }
    }
  }



TEMPLATE_TEST_CASE("subcube_front_back", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));

  REQUIRE( eT(c.subcube(5, 4, 3, 9, 9, 9).front()) == eT(c(5, 4, 3)) );
  REQUIRE( eT(c.subcube(5, 4, 3, 9, 9, 9).back()) == eT(c(9, 9, 9)) );
  }



TEMPLATE_TEST_CASE("subcube_slice_get_dev_mem", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> c = randi<Cube<eT>>(10, 12, 14, distr_param(10, 255));

  REQUIRE( c.subcube(3, 4, 5, 9, 9, 9).slice_get_dev_mem(0, false) != c.subcube(3, 4, 5, 9, 9, 9).slice_get_dev_mem(1, false) );
  REQUIRE( c.subcube(3, 4, 5, 9, 9, 9).slice_get_dev_mem(0, false) != c.subcube(3, 4, 5, 9, 9, 9).slice_get_dev_mem(2, false) );
  REQUIRE( c.subcube(3, 4, 5, 9, 9, 9).slice_get_dev_mem(1, false) != c.subcube(3, 4, 5, 9, 9, 9).slice_get_dev_mem(2, false) );
  }



TEMPLATE_TEST_CASE("col_as_mat", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(3, 4, 5, distr_param(5, 50));
  Mat<eT> y0(x.col_as_mat(2));
  Mat<eT> y1 = x.col_as_mat(2);
  Mat<eT> y2 = x.subcube(1, 1, 1, 2, 3, 4).col_as_mat(1);

  REQUIRE( y0.n_rows == x.n_rows );
  REQUIRE( y0.n_cols == x.n_slices );
  REQUIRE( y1.n_rows == x.n_rows );
  REQUIRE( y1.n_cols == x.n_slices );
  REQUIRE( y2.n_rows == 2 );
  REQUIRE( y2.n_cols == 4 );

  for (uword c = 0; c < y1.n_cols; ++c)
    {
    for (uword r = 0; r < y1.n_rows; ++r)
      {
      REQUIRE( eT(y0(r, c)) == eT(x(r, 2, c)) );
      REQUIRE( eT(y1(r, c)) == eT(x(r, 2, c)) );
      }
    }

  for (uword c = 0; c < y2.n_cols; ++c)
    {
    for (uword r = 0; r < y2.n_rows; ++r)
      {
      REQUIRE( eT(y2(r, c)) == eT(x.subcube(1, 1, 1, 2, 3, 4).at(r, 1, c)) );
      }
    }
  }



TEMPLATE_TEST_CASE("col_as_mat_inplace_ops", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(5, 6, 7, distr_param(5, 50));
  Mat<eT> ref = x.col_as_mat(2);

  Mat<eT> y = randi<Mat<eT>>(5, 7, distr_param(1, 10));
  Mat<eT> z = randi<Mat<eT>>(10, 10, distr_param(1, 10));

  Mat<eT> y2 = y;
  y2 += x.col_as_mat(2);
  Mat<eT> y2_ref = y + ref;

  Mat<eT> z2 = z;
  z2.submat(2, 2, 6, 8) += x.col_as_mat(2);
  Mat<eT> z2_ref = z;
  z2_ref.submat(2, 2, 6, 8) += ref;

  const eT tol = is_fp16<eT>::value ? eT(0.1) : eT(1e-5);

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 -= x.col_as_mat(2);
  y2_ref -= ref;
  z2.submat(2, 2, 6, 8) -= x.col_as_mat(2);
  z2_ref.submat(2, 2, 6, 8) -= ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 %= x.col_as_mat(2);
  y2_ref %= ref;
  z2.submat(2, 2, 6, 8) %= x.col_as_mat(2);
  z2_ref.submat(2, 2, 6, 8) %= ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 /= x.col_as_mat(2);
  y2_ref /= ref;
  z2.submat(2, 2, 6, 8) /= x.col_as_mat(2);
  z2_ref.submat(2, 2, 6, 8) /= ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );
  }



TEMPLATE_TEST_CASE("col_as_mat_standalone_ops", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(5, 6, 7, distr_param(5, 50));
  Mat<eT> ref = x.col_as_mat(2);

  Mat<eT> y = randi<Mat<eT>>(5, 7, distr_param(1, 10));
  Mat<eT> z = randi<Mat<eT>>(10, 10, distr_param(1, 10));

  Mat<eT> y2 = (y + x.col_as_mat(2));
  Mat<eT> y2_ref = y + ref;

  Mat<eT> z2 = z.submat(2, 2, 6, 8) + x.col_as_mat(2);
  Mat<eT> z2_ref = z.submat(2, 2, 6, 8) + ref;

  const eT tol = is_fp16<eT>::value ? eT(0.1) : eT(1e-5);

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 = (y - x.col_as_mat(2));
  y2_ref = (y - ref);
  z2 = z.submat(2, 2, 6, 8) - x.col_as_mat(2);
  z2_ref = z.submat(2, 2, 6, 8) - ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 = y % x.col_as_mat(2);
  y2_ref = y % ref;
  z2 = z.submat(2, 2, 6, 8) % x.col_as_mat(2);
  z2_ref = z.submat(2, 2, 6, 8) % ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 = y / x.col_as_mat(2);
  y2_ref = y / ref;
  z2 = z.submat(2, 2, 6, 8) / x.col_as_mat(2);
  z2_ref = z.submat(2, 2, 6, 8) / ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );
  }



TEMPLATE_TEST_CASE("col_as_mat_matmul", "[cube]", COOT_FP_TEST_TYPES)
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

  Cube<eT> x = randi<Cube<eT>>(5, 5, 5, distr_param(2, 6));
  Mat<eT> ref = x.col_as_mat(2);

  Mat<eT> y = randi<Mat<eT>>(5, 5, distr_param(1, 10));
  Mat<eT> z = randi<Mat<eT>>(7, 7, distr_param(1, 10));

  Mat<eT> y2 = y;
  y2 *= x.col_as_mat(2);
  Mat<eT> y2_ref = y * ref;

  const eT tol = is_fp16<eT>::value ? eT(0.1) : eT(1e-5);

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );

  Mat<eT> y3 = y * x.col_as_mat(2);
  Mat<eT> y3_ref = y * ref;

  Mat<eT> z3 = z.submat(1, 1, 5, 5) * x.col_as_mat(2);
  Mat<eT> z3_ref = z.submat(1, 1, 5, 5) * ref;

  REQUIRE( y3.n_rows == 5 );
  REQUIRE( y3.n_cols == 5 );

  REQUIRE( z3.n_rows == 5 );
  REQUIRE( z3.n_cols == 5 );

  REQUIRE( approx_equal( y3, y3_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z3, z3_ref, "absdiff", tol, tol ) );
  }



TEMPLATE_TEST_CASE("row_as_mat", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(3, 4, 5, distr_param(5, 50));
  Mat<eT> y0(x.row_as_mat(2));
  Mat<eT> y1 = x.row_as_mat(2);
  Mat<eT> y2 = x.subcube(1, 1, 1, 2, 3, 4).row_as_mat(1);

  REQUIRE( y0.n_rows == x.n_slices );
  REQUIRE( y0.n_cols == x.n_cols );
  REQUIRE( y1.n_rows == x.n_slices );
  REQUIRE( y1.n_cols == x.n_cols );
  REQUIRE( y2.n_rows == 4 );
  REQUIRE( y2.n_cols == 3 );

  for (uword c = 0; c < y1.n_cols; ++c)
    {
    for (uword r = 0; r < y1.n_rows; ++r)
      {
      REQUIRE( eT(y0(r, c)) == eT(x(2, c, r)) );
      REQUIRE( eT(y1(r, c)) == eT(x(2, c, r)) );
      }
    }

  for (uword c = 0; c < y2.n_cols; ++c)
    {
    for (uword r = 0; r < y2.n_rows; ++r)
      {
      REQUIRE( eT(y2(r, c)) == eT(x.subcube(1, 1, 1, 2, 3, 4).at(1, c, r)) );
      }
    }
  }



TEMPLATE_TEST_CASE("row_as_mat_inplace_ops", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(6, 5, 7, distr_param(5, 50));
  Mat<eT> ref = x.row_as_mat(2);

  Mat<eT> y = randi<Mat<eT>>(7, 5, distr_param(1, 10));
  Mat<eT> z = randi<Mat<eT>>(10, 10, distr_param(1, 10));

  Mat<eT> y2 = y;
  y2 += x.row_as_mat(2);
  Mat<eT> y2_ref = y + ref;

  Mat<eT> z2 = z;
  z2.submat(2, 2, 8, 6) += x.row_as_mat(2);
  Mat<eT> z2_ref = z;
  z2_ref.submat(2, 2, 8, 6) += ref;

  const eT tol = is_fp16<eT>::value ? eT(0.1) : eT(1e-5);

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 -= x.row_as_mat(2);
  y2_ref -= ref;
  z2.submat(2, 2, 8, 6) -= x.row_as_mat(2);
  z2_ref.submat(2, 2, 8, 6) -= ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 %= x.row_as_mat(2);
  y2_ref %= ref;
  z2.submat(2, 2, 8, 6) %= x.row_as_mat(2);
  z2_ref.submat(2, 2, 8, 6) %= ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 /= x.row_as_mat(2);
  y2_ref /= ref;
  z2.submat(2, 2, 8, 6) /= x.row_as_mat(2);
  z2_ref.submat(2, 2, 8, 6) /= ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );
  }



TEMPLATE_TEST_CASE("row_as_mat_standalone_ops", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(6, 5, 7, distr_param(5, 50));
  Mat<eT> ref = x.row_as_mat(2);

  Mat<eT> y = randi<Mat<eT>>(7, 5, distr_param(1, 10));
  Mat<eT> z = randi<Mat<eT>>(10, 10, distr_param(1, 10));

  Mat<eT> y2 = (y + x.row_as_mat(2));
  Mat<eT> y2_ref = y + ref;

  Mat<eT> z2 = z.submat(2, 2, 8, 6) + x.row_as_mat(2);
  Mat<eT> z2_ref = z.submat(2, 2, 8, 6) + ref;

  const eT tol = is_fp16<eT>::value ? eT(0.1) : eT(1e-5);

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 = (y - x.row_as_mat(2));
  y2_ref = (y - ref);
  z2 = z.submat(2, 2, 8, 6) - x.row_as_mat(2);
  z2_ref = z.submat(2, 2, 8, 6) - ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 = y % x.row_as_mat(2);
  y2_ref = y % ref;
  z2 = z.submat(2, 2, 8, 6) % x.row_as_mat(2);
  z2_ref = z.submat(2, 2, 8, 6) % ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );

  y2 = y / x.row_as_mat(2);
  y2_ref = y / ref;
  z2 = z.submat(2, 2, 8, 6) / x.row_as_mat(2);
  z2_ref = z.submat(2, 2, 8, 6) / ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z2, z2_ref, "absdiff", tol, tol ) );
  }



TEMPLATE_TEST_CASE("row_as_mat_matmul", "[cube]", COOT_FP_TEST_TYPES)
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

  Cube<eT> x = randi<Cube<eT>>(5, 5, 5, distr_param(2, 6));
  Mat<eT> ref = x.row_as_mat(2);

  Mat<eT> y = randi<Mat<eT>>(5, 5, distr_param(1, 10));
  Mat<eT> z = randi<Mat<eT>>(7, 7, distr_param(1, 10));

  Mat<eT> y2 = y;
  y2 *= x.row_as_mat(2);
  Mat<eT> y2_ref = y * ref;

  REQUIRE( approx_equal( y2, y2_ref, "absdiff", eT(1e-5), eT(1e-5) ) );

  Mat<eT> y3 = y * x.row_as_mat(2);
  Mat<eT> y3_ref = y * ref;

  Mat<eT> z3 = z.submat(1, 1, 5, 5) * x.row_as_mat(2);
  Mat<eT> z3_ref = z.submat(1, 1, 5, 5) * ref;

  REQUIRE( y3.n_rows == 5 );
  REQUIRE( y3.n_cols == 5 );

  REQUIRE( z3.n_rows == 5 );
  REQUIRE( z3.n_cols == 5 );

  const eT tol = is_fp16<eT>::value ? eT(0.1) : eT(1e-5);

  REQUIRE( approx_equal( y3, y3_ref, "absdiff", tol, tol ) );
  REQUIRE( approx_equal( z3, z3_ref, "absdiff", tol, tol ) );
  }



TEST_CASE("cube_print", "[cube]")
  {
  fcube q(3, 3, 3, fill::randu);

  std::ostringstream oss;
  oss << q;

  REQUIRE( oss.str().size() > 0 );
  }



TEST_CASE("cube_cx_print", "[cube]")
  {
  cx_fcube q(3, 3, 3, fill::zeros);

  std::ostringstream oss;
  oss << q;

  REQUIRE( oss.str().size() > 0 );
  }



TEMPLATE_TEST_CASE("cube_is_finite_all_finite", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(50, 40, 30, distr_param(1, 150));

  REQUIRE( x.is_finite() );
  }



TEMPLATE_TEST_CASE("cube_is_finite_float_nonfinite", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(50, 40, 30, distr_param(1, 150));
  x[10] = Datum<eT>::nan;

  REQUIRE( !x.is_finite() );

  x[10] = Datum<eT>::inf;

  REQUIRE ( !x.is_finite() );

  x[10] = -Datum<eT>::inf;

  REQUIRE( !x.is_finite() );

  x[10] = eT(0);

  REQUIRE( x.is_finite() );
  }



TEMPLATE_TEST_CASE("cube_has_inf_all_finite", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(50, 40, 30, distr_param(1, 150));

  REQUIRE( !x.has_inf() );
  }



TEMPLATE_TEST_CASE("cube_has_inf_not_all_finite", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(50, 40, 30, distr_param(1, 150));
  x[10] = Datum<eT>::inf;

  REQUIRE( x.has_inf() );

  x[10] = -Datum<eT>::inf;

  REQUIRE( x.has_inf() );

  x[10] = Datum<eT>::nan;

  REQUIRE( !x.has_inf() );
  }



TEMPLATE_TEST_CASE("cube_has_nan_all_finite", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(50, 40, 30, distr_param(1, 150));

  REQUIRE( !x.has_nan() );
  }



TEMPLATE_TEST_CASE("cube_has_nan_not_all_finite", "[cube]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(50, 40, 30, distr_param(1, 150));
  x[10] = Datum<eT>::nan;

  REQUIRE( x.has_nan() );

  x[10] = Datum<eT>::inf;

  REQUIRE( !x.has_nan() );
  }



TEST_CASE("copy_size_cube", "[cube]")
  {
  fcube x(30, 40, 50);
  fcube y(5, 6, 7);

  y.copy_size(x);

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_slices == x.n_slices );

  y.copy_size(fcube());

  REQUIRE( y.n_rows == 0 );
  REQUIRE( y.n_cols == 0 );
  REQUIRE( y.n_slices == 0 );

  y.copy_size(x.slices(0, 19));

  REQUIRE( y.n_rows == x.n_rows );
  REQUIRE( y.n_cols == x.n_cols );
  REQUIRE( y.n_slices == 20 );
  }



TEST_CASE("steal_mem_cube", "[cube]")
  {
  fcube q(10, 20, 5, fill::randu);

  // The test is really to ensure that this doesn't throw an exception.
  q.slice(3) = fmat(10, 20, fill::randu);

  REQUIRE( q.n_elem == 10 * 20 * 5 );
  }



TEST_CASE("steal_mem_alias_copy", "[cube]")
  {
  fcube q(10, 20, 5, fill::randu);
  fcube a(q.get_dev_mem(false), 10, 20, 5);

  fmat m(10, 20, fill::randu);
  a.slice(3) = m;

  REQUIRE( a.slice(3).get_dev_mem(false) != m.get_dev_mem(false) );
  REQUIRE( approx_equal(a.slice(3), m, "both", 1e-5, 1e-5) );
  }



TEMPLATE_TEST_CASE("cube_extract_subview_elem1", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> X = randi<Cube<eT>>(4, 5, 6, distr_param(1, 10));

  uvec indices = randi<uvec>(25, distr_param(0, X.n_elem - 1));

  Col<eT> Y1 = X.elem(indices);
  Col<eT> Y2 = X(indices);

  REQUIRE( Y1.n_elem == 25 );
  REQUIRE( Y2.n_elem == 25 );

  for (uword i = 0; i < indices.n_elem; ++i)
    {
    REQUIRE( eT(Y1[i]) == Approx(eT(X[indices[i]])) );
    REQUIRE( eT(Y2[i]) == Approx(eT(X[indices[i]])) );
    }
  }



TEST_CASE("cube_plus_mixed", "[cube]")
  {
  fcube X(20, 20, 3, fill::randu);
  ucube Y = randi<ucube>(20, 20, 3, distr_param(1, 10));

  fcube Yc = conv_to<fcube>::from(Y);

  fcube Z = X + Y;
  fcube Zr = X + Yc;

  REQUIRE( approx_equal( Z, Zr, "both", 1e-5, 1e-5 ) );
  }



TEST_CASE("cube_minus_mixed", "[cube]")
  {
  fcube X(20, 20, 3, fill::randu);
  ucube Y = randi<ucube>(20, 20, 3, distr_param(1, 10));

  fcube Yc = conv_to<fcube>::from(Y);

  fcube Z = X - Y;
  fcube Zr = X - Yc;

  REQUIRE( approx_equal( Z, Zr, "both", 1e-5, 1e-5 ) );
  }



TEST_CASE("cube_plus_div", "[cube]")
  {
  fcube X(20, 20, 3, fill::randu);
  ucube Y = randi<ucube>(20, 20, 3, distr_param(1, 10));

  fcube Yc = conv_to<fcube>::from(Y);

  fcube Z = X / Y;
  fcube Zr = X / Yc;

  REQUIRE( approx_equal( Z, Zr, "both", 1e-5, 1e-5 ) );
  }



TEST_CASE("cube_schur_mixed", "[cube]")
  {
  fcube X(20, 20, 3, fill::randu);
  ucube Y = randi<ucube>(20, 20, 3, distr_param(1, 10));

  fcube Yc = conv_to<fcube>::from(Y);

  fcube Z = X % Y;
  fcube Zr = X % Yc;

  REQUIRE( approx_equal( Z, Zr, "both", 1e-5, 1e-5 ) );
  }



TEST_CASE("subcube_as_mat", "[cube]")
  {
  // TODO: this is currently a smoke test; expand to check values of elements

  fcube C(5, 4, 3, fill::randu);

  fmat M1;
  fmat M2;
  fmat M3;

  M1 = C.subcube( span::all, span::all, span(0,0) );
  M2 = C.subcube( span(0,0), span::all, span::all );
  M3 = C.subcube( span::all, span(0,0), span::all );

  fmat M4;
  fmat M5;
  fmat M6;

  REQUIRE_THROWS( M4 = C.subcube( span::all, span::all, span(0,1) ) );
  REQUIRE_THROWS( M5 = C.subcube( span(0,1), span::all, span::all ) );
  REQUIRE_THROWS( M6 = C.subcube( span::all, span(0,1), span::all ) );
  }



//
// There are a few general cases we need to handle for complete coverage of broadcasting tests:
//
//  * the subcube has rows = 1 and cols = 1 and the input matrix is actually a vector.
//  * the subcube has size (n_rows, n_cols, n_slices) and the input matrix has size (n_rows, n_cols)
//  * the subcube has size (n_rows, n_cols, n_slices) and the input matrix has size (n_cols, n_slices)
//  * the subcube has size (n_rows, n_cols, n_slices) and the input matrix has size (n_rows, n_slices)
//



TEMPLATE_TEST_CASE("subcube_broadcast_scalar_set", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(5, 5, 10, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(5, 5, 10, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(10, 1, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(1, 10, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  z1.subcube(3, 3, 0, 3, 3, 9) = y1;
  z2.subcube(3, 3, 0, 3, 3, 9) = y2;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  z1_ref.subcube(3, 3, 0, 3, 3, 9) = y1_cpu;
  z2_ref.subcube(3, 3, 0, 3, 3, 9) = y2_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("subcube_broadcast_scalar_plus", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(5, 5, 50, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(5, 5, 50, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(50, 1, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(1, 50, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  z1.subcube(2, 2, 0, 2, 2, 49) += y1;
  z2.subcube(2, 2, 0, 2, 2, 49) += y2;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  z1_ref.subcube(2, 2, 0, 2, 2, 49) += y1_cpu;
  z2_ref.subcube(2, 2, 0, 2, 2, 49) += y2_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("subcube_broadcast_scalar_minus", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(5, 5, 100, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(5, 5, 100, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(100, 1, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(1, 100, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  z1.subcube(2, 2, 0, 2, 2, 99) -= y1;
  z2.subcube(2, 2, 0, 2, 2, 99) -= y2;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  z1_ref.subcube(2, 2, 0, 2, 2, 99) -= y1_cpu;
  z2_ref.subcube(2, 2, 0, 2, 2, 99) -= y2_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("subcube_broadcast_scalar_mul", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(5, 5, 100, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(5, 5, 100, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(100, 1, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(1, 100, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  z1.subcube(2, 2, 0, 2, 2, 99) %= y1;
  z2.subcube(2, 2, 0, 2, 2, 99) %= y2;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  z1_ref.subcube(2, 2, 0, 2, 2, 99) %= y1_cpu;
  z2_ref.subcube(2, 2, 0, 2, 2, 99) %= y2_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("subcube_broadcast_scalar_div", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(1, 1, 100, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(1, 1, 100, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(100, 1, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(1, 100, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  z1.subcube(0, 0, 0, 0, 0, 99) /= y1;
  z2.subcube(0, 0, 0, 0, 0, 99) /= y2;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  z1_ref.subcube(0, 0, 0, 0, 0, 99) /= y1_cpu;
  z2_ref.subcube(0, 0, 0, 0, 0, 99) /= y2_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("subcube_broadcast_mat_set", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x3 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(10, 15, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(10, 20, distr_param(2, 10));
  Mat<eT> y3 = randi<Mat<eT>>(15, 20, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  Cube<eT> z3 = x3;

  z1.subcube(1, 1, 1, 10, 15, 1) = y1;
  z2.subcube(1, 1, 1, 10, 1, 20) = y2;
  z3.subcube(1, 1, 1, 1, 15, 20) = y3;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> x3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));
  arma::Mat<aT> y3_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y3));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> z3_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  z1_ref.subcube(1, 1, 1, 10, 15, 1) = y1_cpu;
  z2_ref.subcube(1, 1, 1, 10, 1, 20) = y2_cpu;
  z3_ref.subcube(1, 1, 1, 1, 15, 20) = y3_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));
  arma::Cube<aT> z3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z3));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z3_ref, z3_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("subcube_broadcast_mat_plus", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x3 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(10, 15, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(10, 20, distr_param(2, 10));
  Mat<eT> y3 = randi<Mat<eT>>(15, 20, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  Cube<eT> z3 = x3;

  z1.subcube(1, 1, 1, 10, 15, 1) += y1;
  z2.subcube(1, 1, 1, 10, 1, 20) += y2;
  z3.subcube(1, 1, 1, 1, 15, 20) += y3;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> x3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));
  arma::Mat<aT> y3_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y3));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> z3_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  z1_ref.subcube(1, 1, 1, 10, 15, 1) += y1_cpu;
  z2_ref.subcube(1, 1, 1, 10, 1, 20) += y2_cpu;
  z3_ref.subcube(1, 1, 1, 1, 15, 20) += y3_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));
  arma::Cube<aT> z3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z3));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z3_ref, z3_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("subcube_broadcast_mat_minus", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x3 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(10, 15, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(10, 20, distr_param(2, 10));
  Mat<eT> y3 = randi<Mat<eT>>(15, 20, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  Cube<eT> z3 = x3;

  z1.subcube(1, 1, 1, 10, 15, 1) -= y1;
  z2.subcube(1, 1, 1, 10, 1, 20) -= y2;
  z3.subcube(1, 1, 1, 1, 15, 20) -= y3;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> x3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));
  arma::Mat<aT> y3_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y3));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> z3_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  z1_ref.subcube(1, 1, 1, 10, 15, 1) -= y1_cpu;
  z2_ref.subcube(1, 1, 1, 10, 1, 20) -= y2_cpu;
  z3_ref.subcube(1, 1, 1, 1, 15, 20) -= y3_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));
  arma::Cube<aT> z3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z3));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z3_ref, z3_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("cube_broadcast_mat_mul", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x3 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(10, 15, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(10, 20, distr_param(2, 10));
  Mat<eT> y3 = randi<Mat<eT>>(15, 20, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  Cube<eT> z3 = x3;

  z1.subcube(1, 1, 1, 10, 15, 1) %= y1;
  z2.subcube(1, 1, 1, 10, 1, 20) %= y2;
  z3.subcube(1, 1, 1, 1, 15, 20) %= y3;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> x3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));
  arma::Mat<aT> y3_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y3));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> z3_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  z1_ref.subcube(1, 1, 1, 10, 15, 1) %= y1_cpu;
  z2_ref.subcube(1, 1, 1, 10, 1, 20) %= y2_cpu;
  z3_ref.subcube(1, 1, 1, 1, 15, 20) %= y3_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));
  arma::Cube<aT> z3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z3));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z3_ref, z3_cpu, "both", tol, tol) );
  }



TEMPLATE_TEST_CASE("cube_broadcast_mat_div", "[cube]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x2 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Cube<eT> x3 = randi<Cube<eT>>(12, 17, 22, distr_param(10, 100));
  Mat<eT> y1 = randi<Mat<eT>>(10, 15, distr_param(2, 10));
  Mat<eT> y2 = randi<Mat<eT>>(10, 20, distr_param(2, 10));
  Mat<eT> y3 = randi<Mat<eT>>(15, 20, distr_param(2, 10));

  Cube<eT> z1 = x1;
  Cube<eT> z2 = x2;
  Cube<eT> z3 = x3;

  z1.subcube(1, 1, 1, 10, 15, 1) /= y1;
  z2.subcube(1, 1, 1, 10, 1, 20) /= y2;
  z3.subcube(1, 1, 1, 1, 15, 20) /= y3;

  typedef typename arma_type<eT>::type aT;
  arma::Cube<aT> x1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> x2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> x3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  arma::Mat<aT> y1_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y1));
  arma::Mat<aT> y2_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y2));
  arma::Mat<aT> y3_cpu = conv_to<arma::Mat<aT>>::from(conv_to<Mat<aT>>::from(y3));

  arma::Cube<aT> z1_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x1));
  arma::Cube<aT> z2_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x2));
  arma::Cube<aT> z3_ref = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(x3));
  z1_ref.subcube(1, 1, 1, 10, 15, 1) /= y1_cpu;
  z2_ref.subcube(1, 1, 1, 10, 1, 20) /= y2_cpu;
  z3_ref.subcube(1, 1, 1, 1, 15, 20) /= y3_cpu;

  arma::Cube<aT> z1_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z1));
  arma::Cube<aT> z2_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z2));
  arma::Cube<aT> z3_cpu = conv_to<arma::Cube<aT>>::from(conv_to<Cube<aT>>::from(z3));

  const aT tol = (is_fp16<eT>::value || is_bf16<eT>::value) ? aT(0.01) : aT(1e-5);
  REQUIRE( arma::approx_equal(z1_ref, z1_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z2_ref, z2_cpu, "both", tol, tol) );
  REQUIRE( arma::approx_equal(z3_ref, z3_cpu, "both", tol, tol) );
  }
