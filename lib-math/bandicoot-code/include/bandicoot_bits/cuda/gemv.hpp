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



template<bool do_trans_A, typename eT1, typename eT2>
inline void gemv(dev_mem_t<eT2> y_mem,
                 const dev_mem_t<eT1> A_mem,
                 const uword A_n_rows,
                 const uword A_n_cols,
                 const dev_mem_t<eT1> x_mem,
                 const eT1 alpha,
                 const eT1 beta,
                 // subview arguments
                 const uword y_offset,
                 const uword y_mem_incr,
                 const uword A_row_offset,
                 const uword A_col_offset,
                 const uword A_M_n_rows,
                 const uword x_offset,
                 const uword x_mem_incr)
  {
  coot_debug_sigprint();

  static_assert( is_real<eT2>::value && is_real<eT1>::value, "coot::cuda::gemm(): type not supported" );

  // Use gemm() implementation instead, since there is no runtime advantage to cuBLAS's gemv() functions.
  //
  // However, we have to do a little bit of special handling when y_mem_incr != 1 or x_mem_incr != 1,
  // since CUDA's gemm() functions only supply ldc and ldb arguments, which are very slightly different.
  if (y_mem_incr == 1 && x_mem_incr == 1)
    {
    const size_t y_n_rows = (do_trans_A) ? A_n_cols : A_n_rows;
    const size_t x_n_rows = (do_trans_A) ? A_n_rows : A_n_cols;

    gemm<do_trans_A, false>(y_mem, y_n_rows, 1,
                            A_mem, A_n_rows, A_n_cols,
                            x_mem,
                            alpha, beta,
                            y_offset, 0, y_n_rows,
                            A_row_offset, A_col_offset, A_M_n_rows,
                            x_offset, 0, x_n_rows);
    }
  else // y_mem_incr != 1 || x_mem_incr != 1
    {
    // In this case reinterpret the operation as
    //    y' = x' * A'
    // but since y and x are vectors, this allows us to set ldb and ldc to y_mem_incr and x_mem_incr.
    const size_t y_n_cols = (do_trans_A) ? A_n_cols : A_n_rows;

    gemm<!do_trans_A, true>(y_mem, 1, y_n_cols,
                            A_mem, A_n_cols, A_n_rows,
                            x_mem,
                            alpha, beta,
                            y_offset, 0, y_mem_incr,
                            A_row_offset, A_col_offset, A_M_n_rows,
                            x_offset, 0, x_mem_incr);
    }
  }
