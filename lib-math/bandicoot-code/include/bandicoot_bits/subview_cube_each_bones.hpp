// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2008-2016 Conrad Sanderson (https://conradsanderson.id.au)
// Copyright 2008-2016 National ICT Australia (NICTA)
// Copyright 2026      Ryan Curtin (https://www.ratml.org)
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



template<typename parent>
class subview_cube_each_common
  {
  public:

  const parent& P;

  inline static void check_size(const uword p_n_rows, const uword p_n_cols, const uword p_n_slices, const uword copies_per_slice, const uword in_n_rows, const uword in_n_cols);
  inline static const std::string incompat_size_string(const uword p_n_rows, const uword p_n_cols, const uword p_n_slices, const uword A_n_rows, const uword A_n_cols);

  protected:

  coot_inline subview_cube_each_common(const parent& in_p);
       inline subview_cube_each_common() = delete;
  };



// NOTE: deliberately not derived from BaseCube
template<typename parent>
class subview_cube_each1 : public subview_cube_each_common<parent>
  {
  protected:

  coot_inline subview_cube_each1(const parent& in_p);
       inline subview_cube_each1() = delete;


  public:

  typedef typename parent::elem_type elem_type;

  inline ~subview_cube_each1();

  // deliberately returning void
  template<typename T1> inline void operator=  (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator+= (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator-= (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator%= (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator/= (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator*= (const Base<elem_type, T1>& x);


  friend class Cube<elem_type>;
  friend class subview_cube<elem_type>;
  };



// NOTE: deliberately not derived from BaseCube
template<typename parent, typename TB>
class subview_cube_each2 : public subview_cube_each_common<parent>
  {
  protected:

  inline subview_cube_each2(const parent& in_p, const Base<uword, TB>& in_indices);
  inline subview_cube_each2() = delete;


  public:

  typedef typename parent::elem_type elem_type;

  const Base<uword, TB>& base_indices;

  inline ~subview_cube_each2();

  // deliberately returning void
  template<typename T1> inline void operator=  (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator+= (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator-= (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator%= (const Base<elem_type, T1>& x);
  template<typename T1> inline void operator/= (const Base<elem_type, T1>& x);


  friend class Cube<elem_type>;
  friend class subview_cube<elem_type>;
  };



class subview_cube_each1_aux
  {
  public:

  template<typename parent, typename T2>
  static inline Cube<typename parent::elem_type> operator_plus(const subview_cube_each1<parent>& X, const Base<typename parent::elem_type, T2>& Y);

  template<typename parent, typename T2>
  static inline Cube<typename parent::elem_type> operator_minus(const subview_cube_each1<parent>& X, const Base<typename parent::elem_type, T2>& Y);

  template<typename T1, typename parent>
  static inline Cube<typename parent::elem_type> operator_minus(const Base<typename parent::elem_type, T1>& X, const subview_cube_each1<parent>& Y);

  template<typename parent, typename T2>
  static inline Cube<typename parent::elem_type> operator_schur(const subview_cube_each1<parent>& X, const Base<typename parent::elem_type,T2>& Y);

  template<typename parent, typename T2>
  static inline Cube<typename parent::elem_type> operator_div(const subview_cube_each1<parent>& X,const Base<typename parent::elem_type,T2>& Y);

  template<typename T1, typename parent>
  static inline Cube<typename parent::elem_type> operator_div(const Base<typename parent::elem_type,T1>& X, const subview_cube_each1<parent>& Y);

  template<typename eT, typename T2>
  static inline Cube<eT> operator_times(const subview_cube_each1<Cube<eT>>& X, const Base<eT,T2>& Y);

  template<typename eT, typename T2>
  static inline Cube<eT> operator_times(const subview_cube_each1<subview_cube<eT>>& X, const Base<eT,T2>& Y);

  template<typename T1, typename eT>
  static inline Cube<eT> operator_times(const Base<eT,T1>& X, const subview_cube_each1<Cube<eT>>& Y);

  template<typename T1, typename eT>
  static inline Cube<eT> operator_times(const Base<eT,T1>& X, const subview_cube_each1<subview_cube<eT>>& Y);
  };



class subview_cube_each2_aux
  {
  public:

  template<typename parent, typename TB, typename T2>
  static inline Cube<typename parent::elem_type> operator_plus(const subview_cube_each2<parent,TB>& X, const Base<typename parent::elem_type,T2>& Y);

  template<typename parent, typename TB, typename T2>
  static inline Cube<typename parent::elem_type> operator_minus(const subview_cube_each2<parent,TB>& X, const Base<typename parent::elem_type,T2>& Y);

  template<typename T1, typename parent, typename TB>
  static inline Cube<typename parent::elem_type> operator_minus(const Base<typename parent::elem_type,T1>& X, const subview_cube_each2<parent,TB>& Y);

  template<typename parent, typename TB, typename T2>
  static inline Cube<typename parent::elem_type> operator_schur(const subview_cube_each2<parent,TB>& X, const Base<typename parent::elem_type,T2>& Y);

  template<typename parent, typename TB, typename T2>
  static inline Cube<typename parent::elem_type> operator_div(const subview_cube_each2<parent,TB>& X, const Base<typename parent::elem_type,T2>& Y);

  template<typename T1, typename parent, typename TB>
  static inline Cube<typename parent::elem_type> operator_div(const Base<typename parent::elem_type,T1>& X, const subview_cube_each2<parent,TB>& Y);

  // TODO: operator_times
  };
