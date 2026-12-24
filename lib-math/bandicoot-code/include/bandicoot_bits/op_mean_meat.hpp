// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2023 Ryan Curtin (http://www.ratml.org)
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



template<typename out_eT, typename T1>
inline
void
op_mean::apply(Mat<out_eT>& out, const Op<T1, op_mean>& in)
  {
  coot_debug_sigprint();

  quasi_unwrap<T1> U(in.m);

  const uword dim = in.aux_uword_a;
  apply_direct(out, U.M, dim, false);
  }



template<typename eT, typename T1>
inline
void
op_mean::apply(Mat<eT>& out, const Op<mtOp<eT, T1, mtop_conv_to>, op_mean>& in)
  {
  coot_debug_sigprint();

  quasi_unwrap<T1> U(in.m.q);

  const uword dim = in.aux_uword_a;
  apply_direct(out, U.M, dim, true);
  }



template<typename out_eT, typename in_eT>
inline
void
op_mean::apply_direct(Mat<out_eT>& out, const Mat<in_eT>& in, const uword dim, const bool post_conv_apply)
  {
  coot_debug_sigprint();

  // We can't apply the kernel into an alias.
  copy_alias<in_eT> C(in, out);

  if (dim == 0)
    {
    out.set_size(in.n_rows > 0 ? 1 : 0, in.n_cols);
    }
  else
    {
    out.set_size(in.n_rows, in.n_cols > 0 ? 1 : 0);
    }

  // Shortcut: if we don't need to do anything... don't do anything.
  if (out.n_elem == 0)
    {
    return;
    }

  coot_rt_t::mean(out.get_dev_mem(false), C.M.get_dev_mem(false),
                  in.n_rows, in.n_cols,
                  dim, post_conv_apply,
                  0, 1,
                  0, 0, C.M.n_rows);
  }



template<typename out_eT, typename in_eT>
inline
void
op_mean::apply_direct(Mat<out_eT>& out, const subview<in_eT>& in, const uword dim, const bool post_conv_apply)
  {
  coot_debug_sigprint();

  // If `in` is a subview of `out`, we need to make a copy.
  if (((void*) &in.m) == ((void*) &out))
    {
    Mat<in_eT> tmp(in);
    apply_direct(out, tmp, dim, post_conv_apply);
    return;
    }

  if (dim == 0)
    {
    out.set_size(in.n_rows > 0 ? 1 : 0, in.n_cols);
    }
  else
    {
    out.set_size(in.n_rows, in.n_cols > 0 ? 1 : 0);
    }

  // Shortcut: if we don't need to do anything... don't do anything.
  if (out.n_elem == 0)
    {
    return;
    }

  coot_rt_t::mean(out.get_dev_mem(false), in.m.get_dev_mem(false),
                  in.n_rows, in.n_cols,
                  dim, post_conv_apply,
                  0, 1,
                  in.aux_row1, in.aux_col1, in.m.n_rows);
  }



template<typename T1>
inline
typename T1::elem_type
op_mean::mean_all(const T1& X)
  {
  coot_debug_sigprint();

  typedef typename T1::elem_type eT;
  quasi_unwrap<T1> U(X);

  if (U.M.n_elem == 0)
    {
    return eT(0);
    }

  return mean_all_direct(U.M);
  }



template<typename eT>
inline
eT
op_mean::mean_all_direct(const Mat<eT>& M)
  {
  coot_debug_sigprint();
  return coot_rt_t::accu(M.get_dev_mem(false), M.n_elem) / eT(M.n_elem);
  }



template<typename eT>
inline
eT
op_mean::mean_all_direct(const subview<eT>& M)
  {
  coot_debug_sigprint();
  return coot_rt_t::accu_subview(M.m.get_dev_mem(false), M.m.n_rows, M.aux_row1, M.aux_col1, M.n_rows, M.n_cols) / eT(M.n_elem);
  }



template<typename T1>
inline
uword
op_mean::compute_n_rows(const Op<T1, op_mean>& op, const uword in_n_rows, const uword in_n_cols)
  {
  coot_ignore(in_n_cols);

  const uword dim = op.aux_uword_a;
  if (dim == 0)
    {
    return std::min(in_n_rows, uword(1)); // either 0 or 1
    }
  else
    {
    return in_n_rows;
    }
  }



template<typename T1>
inline
uword
op_mean::compute_n_cols(const Op<T1, op_mean>& op, const uword in_n_rows, const uword in_n_cols)
  {
  coot_ignore(in_n_rows);

  const uword dim = op.aux_uword_b;
  if (dim == 0)
    {
    return in_n_cols;
    }
  else
    {
    return std::min(in_n_cols, uword(1)); // either 0 or 1
    }
  }



template<typename eT2, typename T1>
inline
void
op_mean::apply(Cube<eT2>& out, const OpCube<T1, op_mean>& in)
  {
  coot_debug_sigprint();

  const uword dim = in.aux_uword_a;

  coot_conform_check( (dim > 2), "mean(): parameter 'dim' must be 0 or 1 or 2" );

  if (is_same_type<eT2, typename T1::elem_type>::no)
    {
    // This is a post-mean conversion, so unwrap fully.
    // We do not have specific mean kernels for subcubes, so we also must extract any subcube.
    const plain_unwrap_cube<T1> E(in.m);

    op_mean::apply_noalias(out, E.M, dim, true);
    }
  else
    {
    // This is a pre-mean conversion (or no conversion at all), so use a no-conv unwrap, which will
    // avoid performing a type conversion.
    const no_conv_plain_unwrap_cube<T1> E(in.m);

    // However, since there may be no conversion, we now have to consider aliases too.
    // We do not have specific mean kernels for subcubes, so we also must extract any subcube.
    alias_wrapper<Cube<eT2>, Cube<typename no_conv_plain_unwrap_cube<T1>::stored_type::elem_type>> W(out, E.M);
    op_mean::apply_noalias(W.use, E.M, dim, false);
    }
  }



template<typename out_eT, typename in_eT>
inline
void
op_mean::apply_noalias(Cube<out_eT>& out, const Cube<in_eT>& A, const uword dim, const bool post_conv_apply)
  {
  coot_debug_sigprint();

  out.set_size((dim == 0 && A.n_rows > 0) ? 1 : A.n_rows,
               (dim == 1 && A.n_cols > 0) ? 1 : A.n_cols,
               (dim == 2 && A.n_slices > 0) ? 1 : A.n_slices);

  // Shortcut if we don't need to do anything.
  if (out.n_elem == 0)
    {
    return;
    }

  // When we are computing the mean along a dimension for a Cube (not a subcube!),
  // we can make two simple optimizations that allow us to reuse the matrix kernels.
  if (dim == 0)
    {
    // If we are computing the mean value in each row, we can treat the cube as
    // a matrix of size n_rows x (n_cols * n_slices).

    coot_rt_t::mean(out.get_dev_mem(false), A.get_dev_mem(false),
                    A.n_rows, (A.n_cols * A.n_slices),
                    dim, post_conv_apply,
                    0, 1,
                    0, 0, A.n_rows);
    }
  else if (dim == 2)
    {
    // If we are computing the mean value in each slice, we can treat the cube as
    // a matrix of size (n_rows * n_cols) x n_slices.

    coot_rt_t::mean(out.get_dev_mem(false), A.get_dev_mem(false),
                    (A.n_rows * A.n_cols), A.n_slices,
                    dim, post_conv_apply,
                    0, 1,
                    0, 0, A.n_rows * A.n_cols);
    }
  else
    {
    // If we are computing the mean value in each column, the situation is slightly
    // more complicated---we need a kernel specific to cubes.

    coot_rt_t::mean_cube_col(out.get_dev_mem(false), A.get_dev_mem(false),
                             A.n_rows, A.n_cols, A.n_slices,
                             post_conv_apply);
    }
  }



template<typename T1>
inline
uword
op_mean::compute_n_rows(const OpCube<T1, op_mean>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_cols);
  coot_ignore(in_n_slices);
  return (op.aux_uword_a == 0) ? 1 : in_n_rows;
  }



template<typename T1>
inline
uword
op_mean::compute_n_cols(const OpCube<T1, op_mean>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_rows);
  coot_ignore(in_n_slices);
  return (op.aux_uword_a == 1) ? 1 : in_n_cols;
  }



template<typename T1>
inline
uword
op_mean::compute_n_slices(const OpCube<T1, op_mean>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_rows);
  coot_ignore(in_n_cols);
  return (op.aux_uword_a == 2) ? 1 : in_n_slices;
  }
