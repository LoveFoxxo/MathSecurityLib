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

TEMPLATE_TEST_CASE("index_min_small", "[index_min]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(16);
  for (uword i = 0; i < 16; ++i)
    x[i] = i + 1;

  uword min_index = index_min(x);

  REQUIRE( min_index == uword(0) );
  }



TEMPLATE_TEST_CASE("index_min_1", "[index_min]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(6400);
  for (uword i = 0; i < 6400; ++i)
    x[i] = (6400 - i);

  uword min_index = index_min(x);

  REQUIRE( min_index == uword(6399) );
  }



TEMPLATE_TEST_CASE("index_min_strange_size", "[index_min]", COOT_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(608);

  for(uword i = 0; i < 608; ++i)
    x[i] = i + 1;
  x[277] = eT(0);

  uword min_index = index_min(x);

  REQUIRE( min_index == uword(277) );
  }



TEMPLATE_TEST_CASE("index_min_large", "[index_min]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  arma::Col<eT> cpu_x = arma::conv_to<arma::Col<eT>>::from(arma::randu<arma::Col<double>>(100000) * 10.0);
  cpu_x.randu();
  Col<eT> x(cpu_x);

  uword cpu_min_index = index_min(cpu_x);
  uword min_index = index_min(x);

  REQUIRE(min_index == cpu_min_index);
  }



TEMPLATE_TEST_CASE("index_min_2", "[index_min]", COOT_FP_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> x(50);
  x.randu();
  x += eT(1);

  uword min_index = index_min(x);

  REQUIRE( min_index < uword(50) );
  }



TEMPLATE_TEST_CASE("index_min_vec_expr", "[index_min]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(50, 60, fill::randu);

  const uword min_index = index_min(3 + 2 * vectorise(x));

  Col<eT> z = 3 + 2 * vectorise(x);
  const uword min_index_ref = index_min(z);

  REQUIRE( min_index == min_index_ref );
  }



TEMPLATE_TEST_CASE("index_min_colwise_1", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = c + 10;
        }
      }
    }

  Mat<uword> s = index_min(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( uword(s[c]) == c );
    }
  }



TEMPLATE_TEST_CASE("index_min_colwise_2", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = r + 100;
        }
      }
    }

  Mat<uword> s = index_min(x, 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( uword(s[c]) == c );
    }
  }



TEMPLATE_TEST_CASE("index_min_rowwise_1", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = c + 10;
        }
      }
    }

  Mat<uword> s = index_min(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( uword(s[r]) == r );
    }
  }



TEMPLATE_TEST_CASE("index_min_rowwise_2", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = r + 100;
        }
      }
    }

  Mat<uword> s = index_min(x, 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( uword(s[r]) == r );
    }
  }



TEMPLATE_TEST_CASE("subview_index_min_colwise_1", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = c + 100;
        }
      }
    }

  Mat<uword> s = index_min(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( uword(s[c]) == c );
    }
  }



TEMPLATE_TEST_CASE("subview_index_min_colwise_2", "[index_min]", COOT_ALL_TEST_TYPES)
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

  Mat<uword> s = index_min(x.submat(1, 1, 8, 8), 0);

  REQUIRE( s.n_rows == 1 );
  REQUIRE( s.n_cols == 8 );
  for (uword c = 0; c < 8; ++c)
    {
    REQUIRE( uword(s[c]) == 0 );
    }
  }



TEMPLATE_TEST_CASE("subview_index_min_colwise_full", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = c + 100;
        }
      }
    }

  Mat<uword> s = index_min(x.submat(0, 0, 9, 9), 0);

  REQUIRE( s.n_rows == 1  );
  REQUIRE( s.n_cols == 10 );
  for (uword c = 0; c < 10; ++c)
    {
    REQUIRE( uword(s[c]) == c );
    }
  }



TEMPLATE_TEST_CASE("subview_index_min_rowwise_1", "[index_min]", COOT_ALL_TEST_TYPES)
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

  Mat<uword> s = index_min(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( uword(s[r]) == 0 );
    }
  }



TEMPLATE_TEST_CASE("subview_index_min_rowwise_2", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = 100 + r;
        }
      }
    }

  Mat<uword> s = index_min(x.submat(1, 1, 8, 8), 1);

  REQUIRE( s.n_rows == 8 );
  REQUIRE( s.n_cols == 1 );
  for (uword r = 0; r < 8; ++r)
    {
    REQUIRE( uword(s[r]) == r );
    }
  }



TEMPLATE_TEST_CASE("subview_index_min_rowwise_full", "[index_min]", COOT_ALL_TEST_TYPES)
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
        x(r, c) = 0;
        }
      else
        {
        x(r, c) = r + 100;
        }
      }
    }

  Mat<uword> s = index_min(x.submat(0, 0, 9, 9), 1);

  REQUIRE( s.n_rows == 10 );
  REQUIRE( s.n_cols == 1  );
  for (uword r = 0; r < 10; ++r)
    {
    REQUIRE( uword(s[r]) == r );
    }
  }



TEST_CASE("alias_index_min_colwise", "[index_min]")
  {
  Mat<uword> x = randi<Mat<uword>>(100, 100, distr_param(0, 100000));
  Mat<uword> y(x);

  Mat<uword> r1 = index_min(y, 0);
  x = index_min(x, 0);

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



TEST_CASE("alias_index_min_rowwise", "[index_min]")
  {
  Mat<uword> x = randi<Mat<uword>>(100, 100, distr_param(0, 100000));
  Mat<uword> y(x);

  Mat<uword> r1 = index_min(y, 1);
  x = index_min(x, 1);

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



TEMPLATE_TEST_CASE("member_index_min", "[index_min]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 100, fill::randu);

  uword index_min1 = index_min(vectorise(x));
  uword index_min2 = x.index_min();

  REQUIRE( index_min1 == index_min2 );

  Col<eT> y(100, fill::randu);

  index_min1 = index_min(y);
  index_min2 = y.index_min();

  REQUIRE( index_min1 == index_min2 );

  Row<eT> z(100, fill::randu);

  index_min1 = index_min(z);
  index_min2 = z.index_min();

  REQUIRE( index_min1 == index_min2 );
  }



TEMPLATE_TEST_CASE("member_min_with_index", "[index_min]", COOT_ALL_TEST_TYPES)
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

  index1 = index_min(vectorise(x));
  const eT min_val1 = x[index1];

  const eT min_val2 = x.min(index2);

  const eT min_val3 = x.min(row_index, col_index);
  const uword index3 = row_index + col_index * x.n_rows;

  REQUIRE( min_val1 == min_val2 );
  REQUIRE( min_val1 == min_val3 );
  REQUIRE( index1 == index2 );
  REQUIRE( index1 == index3 );
  }



TEMPLATE_TEST_CASE("expr_member_index_min", "[index_min]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Mat<eT> x(100, 50, fill::randu);
  Mat<eT> y(50, 100, fill::randu);

  Mat<eT> z = (3 + (x % y.t()));

  uword index_min1 = (3 + (x % y.t())).index_min();
  uword index_min2 = z.index_min();

  REQUIRE( index_min1 == index_min2 );
  }



TEMPLATE_TEST_CASE("expr_member_min_with_index", "[index_min]", COOT_ALL_TEST_TYPES)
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

  index1 = index_min(vectorise(z));
  const eT min_val1 = z[index1];

  const eT min_val2 = (3 + (x % y.t())).min(index2);

  const eT min_val3 = (3 + (x % y.t())).min(row_index, col_index);
  const uword index3 = row_index + col_index * x.n_rows;

  REQUIRE( min_val1 == min_val2 );
  REQUIRE( min_val1 == min_val3 );
  REQUIRE( index1 == index2 );
  REQUIRE( index1 == index3 );
  }



TEMPLATE_TEST_CASE("cube_index_min", "[index_min]", COOT_ALL_ARMA_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));

  Cube<uword> y1 = index_min(x, 0);
  Cube<uword> y2 = index_min(x, 1);
  Cube<uword> y3 = index_min(x, 2);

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

  arma::Cube<arma::uword> y1_ref = index_min(x_cpu, 0);
  arma::Cube<arma::uword> y2_ref = index_min(x_cpu, 1);
  arma::Cube<arma::uword> y3_ref = index_min(x_cpu, 2);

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



TEST_CASE("cube_index_min_empty", "[index_min]")
  {
  fcube c;

  ucube y1 = index_min(c, 0);
  ucube y2 = index_min(c, 1);
  ucube y3 = index_min(c, 2);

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



TEST_CASE("cube_index_min_alias", "[index_min]")
  {
  Cube<uword> x1 = randi<Cube<uword>>(30, 40, 50, distr_param(1, 150));
  Cube<uword> x2 = x1;

  x2 = index_min(x2, 0);
  Cube<uword> x3 = index_min(x1, 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_min(x2, 1);
  x3 = index_min(x1, 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_min(x2, 2);
  x3 = index_min(x1, 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );
  }



TEMPLATE_TEST_CASE("cube_index_min_subcube", "[index_min]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x1 = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x1_sub = x1.subcube(5, 5, 5, 19, 19, 19);

  Cube<uword> x2 = index_min(x1.subcube(5, 5, 5, 19, 19, 19), 0);
  Cube<uword> x2_ref = index_min(x1_sub, 0);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "absdiff", 0) );

  x2 = index_min(x1.subcube(5, 5, 5, 19, 19, 19), 1);
  x2_ref = index_min(x1_sub, 1);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "absdiff", 0) );

  x2 = index_min(x1.subcube(5, 5, 5, 19, 19, 19), 2);
  x2_ref = index_min(x1_sub, 2);

  REQUIRE( size(x2) == size(x2_ref) );
  REQUIRE( approx_equal(x2, x2_ref, "absdiff", 0) );
  }



TEST_CASE("cube_index_min_subcube_alias", "[index_min]")
  {
  ucube x1 = randi<ucube>(30, 40, 50, distr_param(1, 150));
  ucube x2 = x1;

  x2 = index_min(x2.subcube(5, 6, 7, 19, 22, 24), 0);
  ucube x3 = index_min(x1.subcube(5, 6, 7, 19, 22, 24), 0);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_min(x2.subcube(5, 6, 7, 19, 22, 24), 1);
  x3 = index_min(x1.subcube(5, 6, 7, 19, 22, 24), 1);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );

  x2 = x1;
  x2 = index_min(x2.subcube(5, 6, 7, 19, 22, 24), 2);
  x3 = index_min(x1.subcube(5, 6, 7, 19, 22, 24), 2);

  REQUIRE( size(x2) == size(x3) );
  REQUIRE( approx_equal(x2, x3, "absdiff", 0) );
  }



TEMPLATE_TEST_CASE("cube_expr_index_min", "[index_min]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> x = randi<Cube<eT>>(30, 40, 50, distr_param(1, 150));
  Cube<eT> x_expr = (2 * x + 3);

  ucube y1 = index_min((2 * x + 3), 0);
  ucube y2 = index_min((2 * x + 3), 1);
  ucube y3 = index_min((2 * x + 3), 2);

  ucube y1_ref = index_min(x_expr, 0);
  ucube y2_ref = index_min(x_expr, 1);
  ucube y3_ref = index_min(x_expr, 2);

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
