// Copyright 2019 Ryan Curtin (http://www.ratml.org/)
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

TEMPLATE_TEST_CASE("index_max_small", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(16);
  for (uword i = 0; i < 16; ++i)
    x[i] = i + 1;

  uword max_index = index_max(x);

  REQUIRE(max_index == uword(15));
  }



TEMPLATE_TEST_CASE("index_max_1", "[index_max]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(6400);
  for (uword i = 0; i < 6400; ++i)
    x[i] = i + 1;

  uword max_index = index_max(x);

  REQUIRE(max_index == uword(6399));
  }



TEMPLATE_TEST_CASE("index_max_strange_size", "[index_max]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(608);

  for(uword i = 0; i < 608; ++i)
    x[i] = i + 1;
  x[371] = eT(1000);

  uword max_index = index_max(x);

  REQUIRE(max_index == 371);
  }



TEMPLATE_TEST_CASE("index_max_large", "[index_max]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Col<eT> cpu_x = arma::conv_to<arma::Col<eT>>::from(arma::randu<arma::Col<double>>(100000) * 10.0);
  cpu_x.randu();
  Col<eT> x(cpu_x);

  uword cpu_max_index = index_max(cpu_x);
  uword max_index = index_max(x);

  REQUIRE(max_index == cpu_max_index);
  }


TEMPLATE_TEST_CASE("index_max_2", "[index_max]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(50);
  x.randu();
  x += eT(1);

  uword max_index = index_max(x);

  REQUIRE( max_index < uword(50) );
  }



TEMPLATE_TEST_CASE("index_max_3", "[index_max]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 1);
  x[0] = eT(4.7394);
  x[1] = eT(4.7299);
  x[2] = eT(6.2287);
  x[3] = eT(4.5893);
  x[4] = eT(4.4460);
  x[5] = eT(4.7376);
  x[6] = eT(4.7432);
  x[7] = eT(3.8152);
  x[8] = eT(4.1442);
  x[9] = eT(5.2339);

  uword max_index = index_max(vectorise(x));

  REQUIRE( max_index == 2 );
  }



TEMPLATE_TEST_CASE("index_max_colwise_1", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      if (r == c)
        {
        x(r, c) = 100 + c;
        }
      else
        {
        x(r, c) = c;
        }
      }
    }

  Mat<uword> s = index_max(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( uword(s[c]) == c );
    }
  }



TEMPLATE_TEST_CASE("index_max_colwise_2", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = r;
      }
    }

  Mat<uword> s = index_max(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( uword(s[c]) == 9 );
    }
  }



TEMPLATE_TEST_CASE("index_max_rowwise_1", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = c;
      }
    }

  Mat<uword> s = index_max(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( uword(s[r]) == 9 );
    }
  }



TEMPLATE_TEST_CASE("index_max_rowwise_2", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      if (r == c)
        {
        x(r, c) = 2 * r;
        }
      else
        {
        x(r, c) = r;
        }
      }
    }

  Mat<uword> s = index_max(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( uword(s[r]) == r );
    }
  }



TEMPLATE_TEST_CASE("subview_index_max_colwise_1", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      if (r == c)
        {
        x(r, c) = 100 + c;
        }
      else
        {
        x(r, c) = c;
        }
      }
    }

  Mat<uword> s = index_max(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( uword(s[c]) == c );
    }
  }



TEMPLATE_TEST_CASE("subview_index_max_colwise_2", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = r;
      }
    }

  Mat<uword> s = index_max(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( uword(s[c]) == 7 );
    }
  }



TEMPLATE_TEST_CASE("subview_index_max_colwise_full", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      if (r == c)
        {
        x(r, c) = c + 100;
        }
      else
        {
        x(r, c) = c;
        }
      }
    }

  Mat<uword> s = index_max(x.submat(0, 0, 9, 9), 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( uword(s[c]) == c );
    }
  }



TEMPLATE_TEST_CASE("subview_index_max_rowwise_1", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      x(r, c) = c;
      }
    }

  Mat<uword> s = index_max(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( uword(s[r]) == 7 );
    }
  }



TEMPLATE_TEST_CASE("subview_index_max_rowwise_2", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      if (r == c)
        {
        x(r, c) = r + 100;
        }
      else
        {
        x(r, c) = r;
        }
      }
    }

  Mat<uword> s = index_max(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( uword(s[r]) == r );
    }
  }



TEMPLATE_TEST_CASE("subview_index_max_rowwise_full", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(10, 10);
  for (uword c = 0; c < 10; ++c)
    {
    for (uword r = 0; r < 10; ++r)
      {
      if (r == c)
        {
        x(r, c) = r + 100;
        }
      else
        {
        x(r, c) = r;
        }
      }
    }

  Mat<uword> s = index_max(x.submat(0, 0, 9, 9), 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( uword(s[r]) == r );
    }
  }



TEST_CASE("alias_index_max_colwise", "[index_max]")
  {
  Mat<uword> x = randi<Mat<uword>>(100, 100, distr_param(0, 100000));
  Mat<uword> y(x);

  Mat<uword> r1 = index_max(y, 0);
  x = index_max(x, 0);

  REQUIRE( x.n_rows == r1.n_rows );
  REQUIRE( x.n_cols == r1.n_cols );

  for (uword c = 0; c < r1.n_cols; ++c)
    {
    for (uword r = 0; r < r1.n_rows; ++r)
      {
      REQUIRE( uword(x(r, c)) == uword(r1(r, c)) );
      }
    }
  }



TEST_CASE("alias_index_max_rowwise", "[index_max]")
  {
  Mat<uword> x = randi<Mat<uword>>(100, 100, distr_param(0, 100000));
  Mat<uword> y(x);

  Mat<uword> r1 = index_max(y, 1);
  x = index_max(x, 1);

  REQUIRE( x.n_rows == r1.n_rows );
  REQUIRE( x.n_cols == r1.n_cols );

  for (uword c = 0; c < r1.n_cols; ++c)
    {
    for (uword r = 0; r < r1.n_rows; ++r)
      {
      REQUIRE( uword(x(r, c)) == uword(r1(r, c)) );
      }
    }
  }



TEMPLATE_TEST_CASE("member_index_max", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 100, fill::randu);

  uword index_max1 = index_max(vectorise(x));
  uword index_max2 = x.index_max();

  REQUIRE( index_max1 == index_max2 );

  Col<eT> y(100, fill::randu);

  index_max1 = index_max(y);
  index_max2 = y.index_max();

  REQUIRE( index_max1 == index_max2 );

  Row<eT> z(100, fill::randu);

  index_max1 = index_max(z);
  index_max2 = z.index_max();

  REQUIRE( index_max1 == index_max2 );
  }



TEMPLATE_TEST_CASE("member_max_with_index", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(60, 100, fill::randu);

  uword index1;
  uword index2;
  uword row_index;
  uword col_index;

  index1 = index_max(vectorise(x));
  const eT max_val1 = x[index1];

  const eT max_val2 = x.max(index2);

  const eT max_val3 = x.max(row_index, col_index);
  const uword index3 = row_index + col_index * x.n_rows;

  REQUIRE( max_val1 == max_val2 );
  REQUIRE( max_val1 == max_val3 );
  REQUIRE( index1 == index2 );
  REQUIRE( index1 == index3 );
  }



TEMPLATE_TEST_CASE("expr_member_index_max", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 50, fill::randu);
  Mat<eT> y(50, 100, fill::randu);

  Mat<eT> z = (3 + (x % y.t()));

  uword index_max1 = (3 + (x % y.t())).index_max();
  uword index_max2 = z.index_max();

  REQUIRE( index_max1 == index_max2 );
  }



TEMPLATE_TEST_CASE("expr_member_max_with_index", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 50, fill::randu);
  Mat<eT> y(50, 100, fill::randu);

  Mat<eT> z = (3 + (x % y.t()));

  uword index1;
  uword index2;
  uword row_index;
  uword col_index;

  index1 = index_max(vectorise(z));
  const eT max_val1 = z[index1];

  const eT max_val2 = (3 + (x % y.t())).max(index2);

  const eT max_val3 = (3 + (x % y.t())).max(row_index, col_index);
  const uword index3 = row_index + col_index * x.n_rows;

  REQUIRE( max_val1 == max_val2 );
  REQUIRE( max_val1 == max_val3 );
  REQUIRE( index1 == index2 );
  REQUIRE( index1 == index3 );
  }


TEMPLATE_TEST_CASE("cube_index_max", "[index_max]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));

  Cube<uword> y1 = index_max(x, 0);
  Cube<uword> y2 = index_max(x, 1);
  Cube<uword> y3 = index_max(x, 2);

  REQUIRE( y1.n_rows == 1 );
  REQUIRE( y1.n_cols == x.n_cols );
  REQUIRE( y1.n_slices == x.n_slices );

  REQUIRE( y2.n_rows == x.n_rows );
  REQUIRE( y2.n_cols == 1 );
  REQUIRE( y2.n_slices == x.n_slices );

  REQUIRE( y3.n_rows == x.n_rows );
  REQUIRE( y3.n_cols == x.n_cols );
  REQUIRE( y3.n_slices == 1 );

  arma::Cube<eT> x_cpu(x);

  arma::Cube<arma::uword> y1_ref = index_max(x_cpu, 0);
  arma::Cube<arma::uword> y2_ref = index_max(x_cpu, 1);
  arma::Cube<arma::uword> y3_ref = index_max(x_cpu, 2);

  arma::Cube<arma::uword> y1_cpu = arma::conv_to<arma::Cube<arma::uword>>::from(conv_to<arma::Cube<uword>>::from(y1));
  arma::Cube<arma::uword> y2_cpu = arma::conv_to<arma::Cube<arma::uword>>::from(conv_to<arma::Cube<uword>>::from(y2));
  arma::Cube<arma::uword> y3_cpu = arma::conv_to<arma::Cube<arma::uword>>::from(conv_to<arma::Cube<uword>>::from(y3));

  REQUIRE( y1_cpu.n_rows == y1_ref.n_rows );
  REQUIRE( y1_cpu.n_cols == y1_ref.n_cols );
  REQUIRE( y1_cpu.n_slices == y1_ref.n_slices );
  for (size_t s = 0; s < y1_cpu.n_slices; ++s)
    {
    for (size_t c = 0; c < y1_cpu.n_cols; ++c)
      {
      for (size_t r = 0; r < y1_cpu.n_rows; ++r)
        {
        REQUIRE( x_cpu(y1_cpu(r, c, s), c, s) == x_cpu(y1_ref(r, c, s), c, s) );
        }
      }
    }

  REQUIRE( y2_cpu.n_rows == y2_ref.n_rows );
  REQUIRE( y2_cpu.n_cols == y2_ref.n_cols );
  REQUIRE( y2_cpu.n_slices == y2_ref.n_slices );
  for (size_t s = 0; s < y2_cpu.n_slices; ++s)
    {
    for (size_t c = 0; c < y2_cpu.n_cols; ++c)
      {
      for (size_t r = 0; r < y2_cpu.n_rows; ++r)
        {
        REQUIRE( x_cpu(r, y2_cpu(r, c, s), s) == x_cpu(r, y2_ref(r, c, s), s) );
        }
      }
    }

  REQUIRE( y3_cpu.n_rows == y3_ref.n_rows );
  REQUIRE( y3_cpu.n_cols == y3_ref.n_cols );
  REQUIRE( y3_cpu.n_slices == y3_ref.n_slices );
  for (size_t s = 0; s < y3_cpu.n_slices; ++s)
    {
    for (size_t c = 0; c < y3_cpu.n_cols; ++c)
      {
      for (size_t r = 0; r < y3_cpu.n_rows; ++r)
        {
        REQUIRE( x_cpu(r, c, y3_cpu(r, c, s)) == x_cpu(r, c, y3_ref(r, c, s)) );
        }
      }
    }
  }



TEST_CASE("cube_index_max_empty", "[index_max]")
  {
  fcube c;

  ucube y1 = index_max(c, 0);
  ucube y2 = index_max(c, 1);
  ucube y3 = index_max(c, 2);

  REQUIRE( y1.n_rows == 0 );
  REQUIRE( y1.n_cols == 0 );
  REQUIRE( y1.n_slices == 0 );

  REQUIRE( y2.n_rows == 0 );
  REQUIRE( y2.n_cols == 0 );
  REQUIRE( y2.n_slices == 0 );

  REQUIRE( y3.n_rows == 0 );
  REQUIRE( y3.n_cols == 0 );
  REQUIRE( y3.n_slices == 0 );
  }



TEST_CASE("cube_index_max_alias", "[index_max]")
  {
  Cube<uword> x1 = randi<Cube<uword>>(30, 40, 50, distr_param(1, 150));
  Cube<uword> x2 = x1;

  x2 = index_max(x2, 0);
  Cube<uword> x3 = index_max(x1, 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_max(x2, 1);
  x3 = index_max(x1, 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_max(x2, 2);
  x3 = index_max(x1, 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );
  }



TEMPLATE_TEST_CASE("cube_index_max_subcube", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x1_sub = x1.subcube(5, 5, 5, 19, 19, 19);

  Cube<uword> x2 = index_max(x1.subcube(5, 5, 5, 19, 19, 19), 0);
  Cube<uword> x2_ref = index_max(x1_sub, 0);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "absdiff", 0) );

  x2 = index_max(x1.subcube(5, 5, 5, 19, 19, 19), 1);
  x2_ref = index_max(x1_sub, 1);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "absdiff", 0) );

  x2 = index_max(x1.subcube(5, 5, 5, 19, 19, 19), 2);
  x2_ref = index_max(x1_sub, 2);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "absdiff", 0) );
  }



TEST_CASE("cube_index_max_subcube_alias", "[index_max]")
  {
  ucube x1 = randi<ucube>(30, 40, 50, distr_param(1, 150));
  ucube x2 = x1;

  x2 = index_max(x2.subcube(5, 6, 7, 19, 22, 24), 0);
  ucube x3 = index_max(x1.subcube(5, 6, 7, 19, 22, 24), 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_max(x2.subcube(5, 6, 7, 19, 22, 24), 1);
  x3 = index_max(x1.subcube(5, 6, 7, 19, 22, 24), 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_max(x2.subcube(5, 6, 7, 19, 22, 24), 2);
  x3 = index_max(x1.subcube(5, 6, 7, 19, 22, 24), 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );
  }



TEMPLATE_TEST_CASE("cube_expr_index_max", "[index_max]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x_expr = (2 * x + 3);

  ucube y1 = index_max((2 * x + 3), 0);
  ucube y2 = index_max((2 * x + 3), 1);
  ucube y3 = index_max((2 * x + 3), 2);

  ucube y1_ref = index_max(x_expr, 0);
  ucube y2_ref = index_max(x_expr, 1);
  ucube y3_ref = index_max(x_expr, 2);

  REQUIRE( y1.n_rows == y1_ref.n_rows );
  REQUIRE( y1.n_cols == y1_ref.n_cols );
  REQUIRE( y1.n_slices == y1_ref.n_slices );

  REQUIRE( y2.n_rows == y2_ref.n_rows );
  REQUIRE( y2.n_cols == y2_ref.n_cols );
  REQUIRE( y2.n_slices == y2_ref.n_slices );

  REQUIRE( y3.n_rows == y3_ref.n_rows );
  REQUIRE( y3.n_cols == y3_ref.n_cols );
  REQUIRE( y3.n_slices == y3_ref.n_slices );

  REQUIRE( approx_equal(y1, y1_ref, "absdiff", 0) );
  REQUIRE( approx_equal(y2, y2_ref, "absdiff", 0) );
  REQUIRE( approx_equal(y3, y3_ref, "absdiff", 0) );
  }
