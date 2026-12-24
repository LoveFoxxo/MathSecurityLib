// Copyright 2026 Marcus Edel (http://www.kurg.org)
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



template<typename eT1, typename eT2, typename eT3, typename eT4, typename eT5>
inline
void
join_rows(dev_mem_t<eT5> out,
          const dev_mem_t<eT1> A,
          const uword A_n_rows,
          const uword A_n_cols,
          const dev_mem_t<eT2> B,
          const uword B_n_rows,
          const uword B_n_cols,
          const dev_mem_t<eT3> C,
          const uword C_n_rows,
          const uword C_n_cols,
          const dev_mem_t<eT4> D,
          const uword D_n_rows,
          const uword D_n_cols,
          // subview arguments
          const uword out_row_offset,
          const uword out_col_offset,
          const uword out_M_n_rows,
          const uword A_row_offset,
          const uword A_col_offset,
          const uword A_M_n_rows,
          const uword B_row_offset,
          const uword B_col_offset,
          const uword B_M_n_rows,
          const uword C_row_offset,
          const uword C_col_offset,
          const uword C_M_n_rows,
          const uword D_row_offset,
          const uword D_col_offset,
          const uword D_M_n_rows)
  {
  coot_debug_sigprint();

  if (A_n_rows > 0 && A_n_cols > 0)
    {
    const Proxy<subview<eT5>> P_out(out, out_row_offset, out_col_offset, A_n_rows, A_n_cols, out_M_n_rows);
    const Proxy<subview<eT1>> PA(A, A_row_offset, A_col_offset, A_n_rows, A_n_cols, A_M_n_rows);
    copy(P_out, PA);
    }

  if (B_n_rows > 0 && B_n_cols > 0)
    {
    const Proxy<subview<eT5>> P_out(out, out_row_offset, A_n_cols + out_col_offset, B_n_rows, B_n_cols, out_M_n_rows);
    const Proxy<subview<eT2>> PB(B, B_row_offset, B_col_offset, B_n_rows, B_n_cols, B_M_n_rows);
    copy(P_out, PB);
    }

  if (C_n_rows > 0 && C_n_cols > 0)
    {
    const Proxy<subview<eT5>> P_out(out, out_row_offset, A_n_cols + B_n_cols + out_col_offset, C_n_rows, C_n_cols, out_M_n_rows);
    const Proxy<subview<eT3>> PC(C, C_row_offset, C_col_offset, C_n_rows, C_n_cols, C_M_n_rows);
    copy(P_out, PC);
    }

  if (D_n_rows > 0 && D_n_cols > 0)
    {
    const Proxy<subview<eT5>> P_out(out, out_row_offset, A_n_cols + B_n_cols + C_n_cols + out_col_offset, D_n_rows, D_n_cols, out_M_n_rows);
    const Proxy<subview<eT4>> PD(D, D_row_offset, D_col_offset, D_n_rows, D_n_cols, D_M_n_rows);
    copy(P_out, PD);
    }
  }
