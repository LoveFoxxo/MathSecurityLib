// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2017-2025 Ryan Curtin (https://www.ratml.org)
// Copyright 2008-2016 Conrad Sanderson (https://conradsanderson.id.au)
// Copyright 2008-2016 National ICT Australia (NICTA)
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



// BaseCube * scalar
template<typename T1>
coot_inline
const eOpCube<T1, eop_scalar_times>
operator*
  (
  const BaseCube<typename T1::elem_type,T1>& X,
  const typename T1::elem_type               k
  )
  {
  coot_debug_sigprint();

  return eOpCube<T1, eop_scalar_times>(X.get_ref(), k);
  }



// scalar * BaseCube
template<typename T1>
coot_inline
const eOpCube<T1, eop_scalar_times>
operator*
  (
  const typename T1::elem_type               k,
  const BaseCube<typename T1::elem_type,T1>& X
  )
  {
  coot_debug_sigprint();

  return eOpCube<T1, eop_scalar_times>(X.get_ref(), k);
  }



template<typename parent, typename T2>
coot_inline
Cube<typename parent::elem_type>
operator*
  (
  const subview_cube_each1<parent>&           X,
  const Base<typename parent::elem_type, T2>& Y
  )
  {
  coot_debug_sigprint();

  return subview_cube_each1_aux::operator_times(X, Y.get_ref());
  }



template<typename T1, typename parent>
coot_inline
Cube<typename parent::elem_type>
operator*
  (
  const Base<typename parent::elem_type, T1>& X,
  const subview_cube_each1<parent>&           Y
  )
  {
  coot_debug_sigprint();

  return subview_cube_each1_aux::operator_times(X.get_ref(), Y);
  }
