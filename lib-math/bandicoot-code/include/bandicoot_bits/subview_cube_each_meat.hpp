// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2008-2016 Conrad Sanderson (https://conradsanderson.id.au)
// Copyright 2008-2016 National ICT Australia (NICTA)
// Copyright 2026      Ryan Curtin (https://ratml.org)
// 
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// https://www.apache.org/licenses/LICENSE-2.0
// 
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ------------------------------------------------------------------------



//
//
// subview_cube_each_common

template<typename parent>
inline
subview_cube_each_common<parent>::subview_cube_each_common(const parent& in_p)
  : P(in_p)
  {
  coot_debug_sigprint();
  }



template<typename parent>
inline
void
subview_cube_each_common<parent>::check_size(const uword p_n_rows, const uword p_n_cols, const uword p_n_slices, const uword copies_per_slice, const uword in_n_rows, const uword in_n_cols)
  {
  if( (copies_per_slice != p_n_slices) )
    {
    coot_stop_logic_error( incompat_size_string(p_n_rows, p_n_cols, p_n_slices, in_n_rows, in_n_cols) );
    }
  }



template<typename parent>
inline
const std::string
subview_cube_each_common<parent>::incompat_size_string(const uword p_n_rows, const uword p_n_cols, const uword p_n_slices, const uword A_n_rows, const uword A_n_cols)
  {
  std::ostringstream tmp;

  tmp << "each_slice(): incompatible size; expected " << p_n_rows << 'x' << p_n_cols << "x" << p_n_slices << ", got " << A_n_rows << 'x' << A_n_cols << "x1";

  return tmp.str();
  }



//
//
// subview_cube_each1



template<typename parent>
inline
subview_cube_each1<parent>::~subview_cube_each1()
  {
  coot_debug_sigprint();
  }



template<typename parent>
inline
subview_cube_each1<parent>::subview_cube_each1(const parent& in_p)
  : subview_cube_each_common<parent>::subview_cube_each_common(in_p)
  {
  coot_debug_sigprint();
  }



template<typename parent>
template<typename T1>
inline
void
subview_cube_each1<parent>::operator= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  parent& p_ref = access::rw(subview_cube_each_common<parent>::P);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, p_ref.n_slices);
  const Proxy<MatToCubeOp<T1, op_repcube>> P_in(op);

  subview_cube_each_common<parent>::check_size(p_ref.n_rows, p_ref.n_cols, p_ref.n_slices, p_ref.n_slices, P_in.P.get_n_rows(), P_in.P.get_n_cols());
  if (P_in.is_empty())
    {
    return;
    }

  alias_wrapper<parent, Proxy<MatToCubeOp<T1, op_repcube>>> A(p_ref, P_in);
  if (A.using_aux)
    {
    coot_rt_t::copy(make_proxy(A.aux), P_in);
    }
  else
    {
    coot_rt_t::copy(make_proxy(p_ref), P_in);
    }
  }



template<typename parent>
template<typename T1>
inline
void
subview_cube_each1<parent>::operator+= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  parent& p_ref = access::rw(subview_cube_each_common<parent>::P);

  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, p_ref.n_slices);
  const eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_plus> glue(p_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_plus>> P_in(glue);

  subview_cube_each_common<parent>::check_size(p_ref.n_rows, p_ref.n_cols, p_ref.n_slices, p_ref.n_slices, P_in.P2.P.get_n_rows(), P_in.P2.P.get_n_cols());
  if (P_in.is_empty())
    {
    return;
    }

  alias_wrapper<parent, Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_plus>>> A(p_ref, P_in);
  if (A.using_aux)
    {
    coot_rt_t::copy(make_proxy(A.aux), P_in);
    }
  else
    {
    coot_rt_t::copy(make_proxy(p_ref), P_in);
    }
  }



template<typename parent>
template<typename T1>
inline
void
subview_cube_each1<parent>::operator-= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  parent& p_ref = access::rw(subview_cube_each_common<parent>::P);

  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, p_ref.n_slices);
  const eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_minus> glue(p_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_minus>> P_in(glue);

  subview_cube_each_common<parent>::check_size(p_ref.n_rows, p_ref.n_cols, p_ref.n_slices, p_ref.n_slices, P_in.P2.P.get_n_rows(), P_in.P2.P.get_n_cols());
  if (P_in.is_empty())
    {
    return;
    }

  alias_wrapper<parent, Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_minus>>> A(p_ref, P_in);
  if (A.using_aux)
    {
    coot_rt_t::copy(make_proxy(A.aux), P_in);
    }
  else
    {
    coot_rt_t::copy(make_proxy(p_ref), P_in);
    }
  }



template<typename parent>
template<typename T1>
inline
void
subview_cube_each1<parent>::operator%= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  parent& p_ref = access::rw(subview_cube_each_common<parent>::P);

  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, p_ref.n_slices);
  const eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_schur> glue(p_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_schur>> P_in(glue);

  subview_cube_each_common<parent>::check_size(p_ref.n_rows, p_ref.n_cols, p_ref.n_slices, p_ref.n_slices, P_in.P2.P.get_n_rows(), P_in.P2.P.get_n_cols());
  if (P_in.is_empty())
    {
    return;
    }

  alias_wrapper<parent, Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_schur>>> A(p_ref, P_in);
  if (A.using_aux)
    {
    coot_rt_t::copy(make_proxy(A.aux), P_in);
    }
  else
    {
    coot_rt_t::copy(make_proxy(p_ref), P_in);
    }
  }



template<typename parent>
template<typename T1>
inline
void
subview_cube_each1<parent>::operator/= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  parent& p_ref = access::rw(subview_cube_each_common<parent>::P);

  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, p_ref.n_slices);
  const eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_div> glue(p_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_div>> P_in(glue);

  subview_cube_each_common<parent>::check_size(p_ref.n_rows, p_ref.n_cols, p_ref.n_slices, p_ref.n_slices, P_in.P2.P.get_n_rows(), P_in.P2.P.get_n_cols());
  if (P_in.is_empty())
    {
    return;
    }

  alias_wrapper<parent, Proxy<eGlueCube<parent, MatToCubeOp<T1, op_repcube>, eglue_div>>> A(p_ref, P_in);
  if (A.using_aux)
    {
    coot_rt_t::copy(make_proxy(A.aux), P_in);
    }
  else
    {
    coot_rt_t::copy(make_proxy(p_ref), P_in);
    }
  }



template<typename parent>
template<typename T1>
inline
void
subview_cube_each1<parent>::operator*= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  parent& C = access::rw(subview_cube_each_common<parent>::P);

  C = C.each_slice() * in.get_ref();
  }



//
//
// subview_cube_each2



template<typename parent, typename TB>
inline
subview_cube_each2<parent,TB>::~subview_cube_each2()
  {
  coot_debug_sigprint();
  }



template<typename parent, typename TB>
inline
subview_cube_each2<parent,TB>::subview_cube_each2(const parent& in_p, const Base<uword, TB>& in_indices)
  : subview_cube_each_common<parent>::subview_cube_each_common(in_p)
  , base_indices(in_indices)
  {
  coot_debug_sigprint();
  }



template<typename parent, typename TB>
template<typename T1>
inline
void
subview_cube_each2<parent,TB>::operator= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(*this);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, copies_per_slice);
  const Proxy<MatToCubeOp<T1, op_repcube>> P_op(op);

  subview_cube_each_common<parent>::check_size(P_lhs.get_n_rows(), P_lhs.get_n_cols(), P_lhs.get_n_slices(), copies_per_slice, P_op.P.get_n_rows(), P_op.P.get_n_cols());
  if (P_op.is_empty())
    {
    return;
    }

  if (P_op.is_alias(subview_cube_each_common<parent>::P))
    {
    // alias_wrapper does not set the size correctly for a subview_cube_each2, so create the temporary matrix manually.
    Cube<typename parent::elem_type> tmp(P_op.get_n_rows(), P_op.get_n_cols(), P_op.get_n_slices());
    coot_rt_t::copy(make_proxy(tmp), P_op);
    coot_rt_t::copy(P_lhs, make_proxy(tmp));
    }
  else
    {
    coot_rt_t::copy(P_lhs, P_op);
    }
  }



template<typename parent, typename TB>
template<typename T1>
inline
void
subview_cube_each2<parent,TB>::operator+= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(*this);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, copies_per_slice);

  // We will create the eGlueCube Proxy manually so as to now make P_lhs twice...
  // but in order to do that, we need to ensure that we have the right type for the Op proxy.
  typedef typename Proxy_glue_type< MatToCubeOp<T1, op_repcube>, subview_cube_each2<parent, TB> >::result Proxy_op_type;
  const Proxy< Proxy_op_type > P_op(op);
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T1, op_repcube>, eglue_plus>> P_glue(P_lhs, P_op);

  if (P_op.is_alias(subview_cube_each_common<parent>::P))
    {
    // alias_wrapper does not set the size correctly for a subview_cube_each2, so create the temporary matrix manually.
    Cube<typename parent::elem_type> tmp(P_op.get_n_rows(), P_op.get_n_cols(), P_op.get_n_slices());
    coot_rt_t::copy(make_proxy(tmp), P_glue);
    coot_rt_t::copy(P_lhs, make_proxy(tmp));
    }
  else
    {
    coot_rt_t::copy(P_lhs, P_glue);
    }
  }



template<typename parent, typename TB>
template<typename T1>
inline
void
subview_cube_each2<parent,TB>::operator-= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(*this);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, copies_per_slice);

  // We will create the eGlueCube Proxy manually so as to now make P_lhs twice...
  // but in order to do that, we need to ensure that we have the right type for the Op proxy.
  typedef typename Proxy_glue_type< MatToCubeOp<T1, op_repcube>, subview_cube_each2<parent, TB> >::result Proxy_op_type;
  const Proxy< Proxy_op_type > P_op(op);
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T1, op_repcube>, eglue_minus>> P_glue(P_lhs, P_op);

  if (P_op.is_alias(subview_cube_each_common<parent>::P))
    {
    // alias_wrapper does not set the size correctly for a subview_cube_each2, so create the temporary matrix manually.
    Cube<typename parent::elem_type> tmp(P_op.get_n_rows(), P_op.get_n_cols(), P_op.get_n_slices());
    coot_rt_t::copy(make_proxy(tmp), P_glue);
    coot_rt_t::copy(P_lhs, make_proxy(tmp));
    }
  else
    {
    coot_rt_t::copy(P_lhs, P_glue);
    }
  }



template<typename parent, typename TB>
template<typename T1>
inline
void
subview_cube_each2<parent,TB>::operator%= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(*this);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, copies_per_slice);

  // We will create the eGlueCube Proxy manually so as to now make P_lhs twice...
  // but in order to do that, we need to ensure that we have the right type for the Op proxy.
  typedef typename Proxy_glue_type< MatToCubeOp<T1, op_repcube>, subview_cube_each2<parent, TB> >::result Proxy_op_type;
  const Proxy< Proxy_op_type > P_op(op);
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T1, op_repcube>, eglue_schur>> P_glue(P_lhs, P_op);

  if (P_op.is_alias(subview_cube_each_common<parent>::P))
    {
    // alias_wrapper does not set the size correctly for a subview_cube_each2, so create the temporary matrix manually.
    Cube<typename parent::elem_type> tmp(P_op.get_n_rows(), P_op.get_n_cols(), P_op.get_n_slices());
    coot_rt_t::copy(make_proxy(tmp), P_glue);
    coot_rt_t::copy(P_lhs, make_proxy(tmp));
    }
  else
    {
    coot_rt_t::copy(P_lhs, P_glue);
    }
  }



template<typename parent, typename TB>
template<typename T1>
inline
void
subview_cube_each2<parent,TB>::operator/= (const Base<typename parent::elem_type,T1>& in)
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(*this);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T1, op_repcube> op(in.get_ref(), 1, 1, copies_per_slice);

  // We will create the eGlueCube Proxy manually so as to now make P_lhs twice...
  // but in order to do that, we need to ensure that we have the right type for the Op proxy.
  typedef typename Proxy_glue_type< MatToCubeOp<T1, op_repcube>, subview_cube_each2<parent, TB> >::result Proxy_op_type;
  const Proxy< Proxy_op_type > P_op(op);
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T1, op_repcube>, eglue_div>> P_glue(P_lhs, P_op);

  if (P_op.is_alias(subview_cube_each_common<parent>::P))
    {
    // alias_wrapper does not set the size correctly for a subview_cube_each2, so create the temporary matrix manually.
    Cube<typename parent::elem_type> tmp(P_op.get_n_rows(), P_op.get_n_cols(), P_op.get_n_slices());
    coot_rt_t::copy(make_proxy(tmp), P_glue);
    coot_rt_t::copy(P_lhs, make_proxy(tmp));
    }
  else
    {
    coot_rt_t::copy(P_lhs, P_glue);
    }
  }



//
//
// subview_cube_each1_aux



template<typename parent, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each1_aux::operator_plus
  (
  const subview_cube_each1<parent>&          X,
  const Base<typename parent::elem_type,T2>& Y
  )
  {
  coot_debug_sigprint();

  const uword copies_per_slice = X.P.n_slices;

  parent& P_ref = access::rw(X.P);

  Cube<typename parent::elem_type> out;
  out.set_size(X.P.n_rows, X.P.n_cols, X.P.n_slices);

  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_plus> glue(P_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_plus>> P(glue);

  X.check_size(P_ref.n_rows, P_ref.n_cols, P_ref.n_slices, copies_per_slice, P.P2.P.get_n_rows(), P.P2.P.get_n_cols());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename parent, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each1_aux::operator_minus
  (
  const subview_cube_each1<parent>&          X,
  const Base<typename parent::elem_type,T2>& Y
  )
  {
  coot_debug_sigprint();

  const uword copies_per_slice = X.P.n_slices;

  parent& P_ref = access::rw(X.P);

  Cube<typename parent::elem_type> out;
  out.set_size(X.P.n_rows, X.P.n_cols, X.P.n_slices);

  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_minus> glue(P_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_minus>> P(glue);

  X.check_size(P_ref.n_rows, P_ref.n_cols, P_ref.n_slices, copies_per_slice, P.P2.P.get_n_rows(), P.P2.P.get_n_cols());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename T1, typename parent>
inline
Cube<typename parent::elem_type>
subview_cube_each1_aux::operator_minus
  (
  const Base<typename parent::elem_type,T1>& X,
  const subview_cube_each1<parent>&          Y
  )
  {
  coot_debug_sigprint();

  const uword copies_per_slice = Y.P.n_slices;

  parent& P_ref = access::rw(Y.P);

  Cube<typename parent::elem_type> out;
  out.set_size(Y.P.n_rows, Y.P.n_cols, Y.P.n_slices);

  const MatToCubeOp<T1, op_repcube> op(X.get_ref(), 1, 1, copies_per_slice);
  const eGlueCube<MatToCubeOp<T1, op_repcube>, parent, eglue_minus> glue(op, P_ref);
  const Proxy<eGlueCube<MatToCubeOp<T1, op_repcube>, parent, eglue_minus>> P(glue);

  Y.check_size(P_ref.n_rows, P_ref.n_cols, P_ref.n_slices, copies_per_slice, P.P1.P.get_n_rows(), P.P1.P.get_n_cols());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename parent, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each1_aux::operator_schur
  (
  const subview_cube_each1<parent>&          X,
  const Base<typename parent::elem_type,T2>& Y
  )
  {
  coot_debug_sigprint();

  const uword copies_per_slice = X.P.n_slices;

  parent& P_ref = access::rw(X.P);

  Cube<typename parent::elem_type> out;
  out.set_size(X.P.n_rows, X.P.n_cols, X.P.n_slices);

  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_schur> glue(P_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_schur>> P(glue);

  X.check_size(P_ref.n_rows, P_ref.n_cols, P_ref.n_slices, copies_per_slice, P.P2.P.get_n_rows(), P.P2.P.get_n_cols());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename parent, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each1_aux::operator_div
  (
  const subview_cube_each1<parent>&          X,
  const Base<typename parent::elem_type,T2>& Y
  )
  {
  coot_debug_sigprint();

  const uword copies_per_slice = X.P.n_slices;

  parent& P_ref = access::rw(X.P);

  Cube<typename parent::elem_type> out;
  out.set_size(X.P.n_rows, X.P.n_cols, X.P.n_slices);

  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_div> glue(P_ref, op);
  const Proxy<eGlueCube<parent, MatToCubeOp<T2, op_repcube>, eglue_div>> P(glue);

  X.check_size(P_ref.n_rows, P_ref.n_cols, P_ref.n_slices, copies_per_slice, P.P2.P.get_n_rows(), P.P2.P.get_n_cols());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename T1, typename parent>
inline
Cube<typename parent::elem_type>
subview_cube_each1_aux::operator_div
  (
  const Base<typename parent::elem_type, T1>& X,
  const subview_cube_each1<parent>&           Y
  )
  {
  coot_debug_sigprint();

  const uword copies_per_slice = Y.P.n_slices;

  parent& P_ref = access::rw(Y.P);

  Cube<typename parent::elem_type> out;
  out.set_size(Y.P.n_rows, Y.P.n_cols, Y.P.n_slices);

  const MatToCubeOp<T1, op_repcube> op(X.get_ref(), 1, 1, copies_per_slice);
  const eGlueCube<MatToCubeOp<T1, op_repcube>, parent, eglue_div> glue(op, P_ref);
  const Proxy<eGlueCube<MatToCubeOp<T1, op_repcube>, parent, eglue_div>> P(glue);

  Y.check_size(P_ref.n_rows, P_ref.n_cols, P_ref.n_slices, copies_per_slice, P.P1.P.get_n_rows(), P.P1.P.get_n_cols());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename eT, typename T2>
inline
Cube<eT>
subview_cube_each1_aux::operator_times
  (
  const subview_cube_each1<Cube<eT>>& X,
  const Base<eT, T2>&                         Y
  )
  {
  coot_debug_sigprint();

  const plain_unwrap<T2>   U(Y.get_ref());
  const Cube<eT>&          C(X.P);

  if (coot_config::check_conform)
    {
    if (C.n_cols != U.M.n_cols)
      {
      coot_stop_logic_error("each_slice(): incompatible sizes for matrix multiplication");
      }
    }

  Cube<eT> out;
  out.set_size(C.n_rows, U.M.n_cols, C.n_slices);
  if( (C.n_elem == 0) || (U.M.n_elem == 0) )
    {
    out.zeros();
    }
  else
    {
    for (uword i=0; i < C.n_slices; ++i)
      {
            Mat<eT> out_slice(out.slice_get_dev_mem(i), C.n_rows, U.M.n_cols);
      const Mat<eT>   C_slice(C.slice_get_dev_mem(i),   C.n_rows,   C.n_cols);

      out_slice = C_slice * U.M;
      }
    }

  return out;
  }



template<typename eT, typename T2>
inline
Cube<eT>
subview_cube_each1_aux::operator_times
  (
  const subview_cube_each1<subview_cube<eT>>& X,
  const Base<eT, T2>&                         Y
  )
  {
  coot_debug_sigprint();

  const plain_unwrap<T2>   U(Y.get_ref());
  const Cube<eT>           C(X.P); // extract the subview_cube entirely into a new cube

  if (coot_config::check_conform)
    {
    if (C.n_cols != U.M.n_cols)
      {
      coot_stop_logic_error("each_slice(): incompatible sizes for matrix multiplication");
      }
    }

  Cube<eT> out;
  out.set_size(C.n_rows, U.M.n_cols, C.n_slices);
  if( (C.n_elem == 0) || (U.M.n_elem == 0) )
    {
    out.zeros();
    }
  else
    {
    for (uword i=0; i < C.n_slices; ++i)
      {
            Mat<eT> out_slice(out.slice_get_dev_mem(i), C.n_rows, U.M.n_cols);
      const Mat<eT>   C_slice(  C.slice_get_dev_mem(i), C.n_rows,   C.n_cols);

      out_slice = C_slice * U.M;
      }
    }

  return out;
  }



template<typename T1, typename eT>
inline
Cube<eT>
subview_cube_each1_aux::operator_times
  (
  const Base<eT,T1>&                  X,
  const subview_cube_each1<Cube<eT>>& Y
  )
  {
  coot_debug_sigprint();

  const plain_unwrap<T1> U(X.get_ref());
  const Cube<eT>&        C(Y.P);

  if(coot_config::check_conform)
    {
    if(U.M.n_cols != C.n_rows)  { coot_stop_logic_error("each_slice(): incompatible sizes for matrix multiplication"); }
    }

  Cube<eT> out;
  out.set_size(U.M.n_rows, C.n_cols, C.n_slices);

  if( (U.M.n_elem == 0) || (C.n_elem == 0) )
    {
    out.zeros();
    }
  else
    {
    for(uword i=0; i < C.n_slices; ++i)
      {
            Mat<eT> out_slice(out.slice_get_dev_mem(i), U.M.n_rows, C.n_cols);
      const Mat<eT>   C_slice(  C.slice_get_dev_mem(i),   C.n_rows, C.n_cols);

      out_slice = U.M * C_slice;
      }
    }

  return out;
  }



template<typename T1, typename eT>
inline
Cube<eT>
subview_cube_each1_aux::operator_times
  (
  const Base<eT,T1>&                          X,
  const subview_cube_each1<subview_cube<eT>>& Y
  )
  {
  coot_debug_sigprint();

  const plain_unwrap<T1> U(X.get_ref());
  const Cube<eT>         C(Y.P); // extract the subview_cube into a cube

  if(coot_config::check_conform)
    {
    if(U.M.n_cols != C.n_rows)  { coot_stop_logic_error("each_slice(): incompatible sizes for matrix multiplication"); }
    }

  Cube<eT> out;
  out.set_size(U.M.n_rows, C.n_cols, C.n_slices);

  if( (U.M.n_elem == 0) || (C.n_elem == 0) )
    {
    out.zeros();
    }
  else
    {
    for(uword i=0; i < C.n_slices; ++i)
      {
            Mat<eT> out_slice(out.slice_get_dev_mem(i), U.M.n_rows, C.n_cols);
      const Mat<eT>   C_slice(  C.slice_get_dev_mem(i),   C.n_rows, C.n_cols);

      out_slice = U.M * C_slice;
      }
    }

  return out;
  }



//
//
// subview_cube_each2_aux



template<typename parent, typename TB, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each2_aux::operator_plus
  (
  const subview_cube_each2<parent, TB>&       X,
  const Base<typename parent::elem_type, T2>& Y
  )
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(X);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const Proxy<MatToCubeOp<T2, op_repcube>> P_op(op);

  // Create the eGlue Proxy manually so as to not make P_lhs twice.
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T2, op_repcube>, eglue_plus>> P(P_lhs, P_op);

  subview_cube_each_common<parent>::check_size(P_lhs.get_n_rows(), P_lhs.get_n_cols(), P_lhs.get_n_slices(), copies_per_slice, P_op.P.get_n_rows(), P_op.P.get_n_cols());

  Cube<typename parent::elem_type> out;
  out.set_size(P.get_n_rows(), P.get_n_cols(), P.get_n_slices());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename parent, typename TB, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each2_aux::operator_minus
  (
  const subview_cube_each2<parent, TB>&       X,
  const Base<typename parent::elem_type, T2>& Y
  )
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(X);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const Proxy<MatToCubeOp<T2, op_repcube>> P_op(op);

  // Create the eGlue Proxy manually so as to not make P_lhs twice.
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T2, op_repcube>, eglue_minus>> P(P_lhs, P_op);

  subview_cube_each_common<parent>::check_size(P_lhs.get_n_rows(), P_lhs.get_n_cols(), P_lhs.get_n_slices(), copies_per_slice, P_op.P.get_n_rows(), P_op.P.get_n_cols());

  Cube<typename parent::elem_type> out;
  out.set_size(P.get_n_rows(), P.get_n_cols(), P.get_n_slices());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename T1, typename parent, typename TB>
inline
Cube<typename parent::elem_type>
subview_cube_each2_aux::operator_minus
  (
  const Base<typename parent::elem_type, T1>& X,
  const subview_cube_each2<parent, TB>&       Y
  )
  {
  coot_debug_sigprint();

  // Make a proxy for the RHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_rhs(Y);

  // Convert the LHS into a repmat operation that broadcasts it to the right size.
  const uword copies_per_slice = P_rhs.get_n_slices();
  const MatToCubeOp<T1, op_repcube> op(X.get_ref(), 1, 1, copies_per_slice);
  const Proxy<MatToCubeOp<T1, op_repcube>> P_op(op);

  // Create the eGlue Proxy manually so as to not make P_lhs twice.
  const Proxy<eGlueCube<MatToCubeOp<T1, op_repcube>, subview_cube_each2<parent, TB>, eglue_minus>> P(P_op, P_rhs);

  subview_cube_each_common<parent>::check_size(P_rhs.get_n_rows(), P_rhs.get_n_cols(), P_rhs.get_n_slices(), copies_per_slice, P_op.P.get_n_rows(), P_op.P.get_n_cols());

  Cube<typename parent::elem_type> out;
  out.set_size(P.get_n_rows(), P.get_n_cols(), P.get_n_slices());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename parent, typename TB, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each2_aux::operator_schur
  (
  const subview_cube_each2<parent, TB>&       X,
  const Base<typename parent::elem_type, T2>& Y
  )
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(X);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const Proxy<MatToCubeOp<T2, op_repcube>> P_op(op);

  // Create the eGlue Proxy manually so as to not make P_lhs twice.
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T2, op_repcube>, eglue_schur>> P(P_lhs, P_op);

  subview_cube_each_common<parent>::check_size(P_lhs.get_n_rows(), P_lhs.get_n_cols(), P_lhs.get_n_slices(), copies_per_slice, P_op.P.get_n_rows(), P_op.P.get_n_cols());

  Cube<typename parent::elem_type> out;
  out.set_size(P.get_n_rows(), P.get_n_cols(), P.get_n_slices());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename parent, typename TB, typename T2>
inline
Cube<typename parent::elem_type>
subview_cube_each2_aux::operator_div
  (
  const subview_cube_each2<parent, TB>&       X,
  const Base<typename parent::elem_type, T2>& Y
  )
  {
  coot_debug_sigprint();

  // Make a proxy for the LHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_lhs(X);

  // Convert the RHS into a repcube operation that broadcasts it to the right size.
  const uword copies_per_slice = P_lhs.get_n_slices();
  const MatToCubeOp<T2, op_repcube> op(Y.get_ref(), 1, 1, copies_per_slice);
  const Proxy<MatToCubeOp<T2, op_repcube>> P_op(op);

  // Create the eGlue Proxy manually so as to not make P_lhs twice.
  const Proxy<eGlueCube<subview_cube_each2<parent, TB>, MatToCubeOp<T2, op_repcube>, eglue_div>> P(P_lhs, P_op);

  subview_cube_each_common<parent>::check_size(P_lhs.get_n_rows(), P_lhs.get_n_cols(), P_lhs.get_n_slices(), copies_per_slice, P_op.P.get_n_rows(), P_op.P.get_n_cols());

  Cube<typename parent::elem_type> out;
  out.set_size(P.get_n_rows(), P.get_n_cols(), P.get_n_slices());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }



template<typename T1, typename parent, typename TB>
inline
Cube<typename parent::elem_type>
subview_cube_each2_aux::operator_div
  (
  const Base<typename parent::elem_type, T1>& X,
  const subview_cube_each2<parent, TB>&       Y
  )
  {
  coot_debug_sigprint();

  // Make a proxy for the RHS so we can compute the necessary number of copies.
  const Proxy<subview_cube_each2<parent, TB>> P_rhs(Y);

  // Convert the LHS into a repmat operation that broadcasts it to the right size.
  const uword copies_per_slice = P_rhs.get_n_slices();
  const MatToCubeOp<T1, op_repcube> op(X.get_ref(), 1, 1, copies_per_slice);
  const Proxy<MatToCubeOp<T1, op_repcube>> P_op(op);

  // Create the eGlue Proxy manually so as to not make P_lhs twice.
  const Proxy<eGlueCube<MatToCubeOp<T1, op_repcube>, subview_cube_each2<parent, TB>, eglue_div>> P(P_op, P_rhs);

  subview_cube_each_common<parent>::check_size(P_rhs.get_n_rows(), P_rhs.get_n_cols(), P_rhs.get_n_slices(), copies_per_slice, P_op.P.get_n_rows(), P_op.P.get_n_cols());

  Cube<typename parent::elem_type> out;
  out.set_size(P.get_n_rows(), P.get_n_cols(), P.get_n_slices());
  if (P.is_empty())
    {
    return out;
    }

  coot_rt_t::copy(make_proxy(out), P);
  return out;
  }
