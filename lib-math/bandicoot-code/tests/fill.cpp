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

#include <bandicoot>
#include "catch.hpp"
#include "types.hpp"

using namespace coot;

TEMPLATE_TEST_CASE("fill_large", "[fill]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  // Make sure we exceed the maximum number of threads per block for a CUDA kernel.
  Mat<eT> x(3, 100000);
  x.fill((eT) 3);

  REQUIRE(all(all(x == (eT) 3)));
  }



TEMPLATE_TEST_CASE("fill_col", "[fill]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Col<eT> c(1000);
  c.fill((eT) 7);

  REQUIRE(all(c == (eT) 7));
  }



TEMPLATE_TEST_CASE("fill_row", "[fill]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Row<eT> r(1000);
  r.fill((eT) 5);

  REQUIRE(all(r == (eT) 5));
  }



TEMPLATE_TEST_CASE("fill_cube", "[fill]", COOT_ALL_TEST_TYPES)
  {
  typedef TestType eT;

  if (!coot_rt_t::is_supported_type<eT>())
    {
    return;
    }

  Cube<eT> cb(10, 20, 30);
  cb.fill((eT) 9);

  for (uword s = 0; s < cb.n_slices; ++s)
    {
    REQUIRE(all(all(cb.slice(s) == (eT) 9)));
    }
  }
