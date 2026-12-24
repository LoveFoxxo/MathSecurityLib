// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2022-2025 Ryan Curtin (http://www.ratml.org/)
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
op_repcube::apply(Cube<out_eT>& out, const OpCube<T1, op_repcube>& in)
  {
  coot_debug_sigprint();

  Proxy<OpCube<T1, op_repcube>> P_in(in);

  alias_wrapper<Cube<out_eT>, Proxy<OpCube<T1, op_repcube>> > W(out, P_in);

  // Skip if there is nothing to do.
  if (W.using_aux && in.aux_uword_a == 1 && in.aux_uword_b == 1 && in.aux_uword_c == 1 && is_same_type<out_eT, typename T1::elem_type>::yes)
    {
    W.using_aux = false; // disable steal_mem() in destructor
    return;
    }

  W.use.set_size(P_in.get_n_rows(), P_in.get_n_cols(), P_in.get_n_slices());
  coot_rt_t::copy(make_proxy(W.use), P_in);
  }



template<typename out_eT, typename T1>
inline
void
op_repcube::apply(Cube<out_eT>& out, const MatToCubeOp<T1, op_repcube>& in)
  {
  coot_debug_sigprint();

  Proxy<MatToCubeOp<T1, op_repcube>> P_in(in);

  alias_wrapper<Cube<out_eT>, Proxy<MatToCubeOp<T1, op_repcube>> > W(out, P_in);

  // Don't skip if we are using an alias, since this is a Mat to Cube conversion.

  W.use.set_size(P_in.get_n_rows(), P_in.get_n_cols(), P_in.get_n_slices());
  coot_rt_t::copy(make_proxy(W.use), P_in);
  }



template<typename T1>
inline
uword
op_repcube::compute_n_rows(const OpCube<T1, op_repcube>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_cols);
  coot_ignore(in_n_slices);
  return op.aux_uword_a * in_n_rows;
  }



template<typename T1>
inline
uword
op_repcube::compute_n_cols(const OpCube<T1, op_repcube>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_rows);
  coot_ignore(in_n_slices);
  return op.aux_uword_b * in_n_cols;
  }



template<typename T1>
inline
uword
op_repcube::compute_n_slices(const OpCube<T1, op_repcube>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_rows);
  coot_ignore(in_n_cols);
  return op.aux_uword_c * in_n_slices;
  }



template<typename T1>
inline
uword
op_repcube::compute_n_rows(const MatToCubeOp<T1, op_repcube>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_cols);
  coot_ignore(in_n_slices);
  return op.aux_uword_a * in_n_rows;
  }



template<typename T1>
inline
uword
op_repcube::compute_n_cols(const MatToCubeOp<T1, op_repcube>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_rows);
  coot_ignore(in_n_slices);
  return op.aux_uword_b * in_n_cols;
  }



template<typename T1>
inline
uword
op_repcube::compute_n_slices(const MatToCubeOp<T1, op_repcube>& op, const uword in_n_rows, const uword in_n_cols, const uword in_n_slices)
  {
  coot_ignore(in_n_rows);
  coot_ignore(in_n_cols);
  return op.aux_uword_c * in_n_slices;
  }
