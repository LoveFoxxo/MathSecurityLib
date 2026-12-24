// SPDX-License-Identifier: Apache-2.0
// 
// Copyright 2026 Conrad Sanderson (https://conradsanderson.id.au)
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


//! \addtogroup glue_cubemul
//! @{



template<typename T1, typename T2>
inline
void
glue_cubemul::apply(Cube<typename T1::elem_type>& out, const GlueCube<T1,T2,glue_cubemul>& X)
  {
  coot_debug_sigprint();
  
  typedef typename T1::elem_type eT;
  
  const strip_xtrans<T1> SA(X.A);
  const strip_xtrans<T2> SB(X.B);
  
  constexpr bool do_strans_A = strip_xtrans<T1>::do_strans;
  constexpr bool do_htrans_A = strip_xtrans<T1>::do_htrans;
  
  constexpr bool do_strans_B = strip_xtrans<T2>::do_strans;
  constexpr bool do_htrans_B = strip_xtrans<T2>::do_htrans;
  
  const plain_unwrap_cube<typename strip_xtrans<T1>::stored_type> UA(SA.M);
  const plain_unwrap_cube<typename strip_xtrans<T2>::stored_type> UB(SB.M);
  
  if(UA.is_alias(out) || UB.is_alias(out))
    {
    Cube<eT> tmp;
    
    glue_cubemul::apply_noalias<eT, do_strans_A, do_htrans_A, do_strans_B, do_htrans_B>(tmp, UA.M, UB.M);
    
    out.steal_mem(tmp);
    }
  else
    {
    glue_cubemul::apply_noalias<eT, do_strans_A, do_htrans_A, do_strans_B, do_htrans_B>(out, UA.M, UB.M);
    }
  }



// TODO: this is a better-than-nothing implementation
// TODO: refactor to avoid using .slice() directly
// TODO: look into using batched versions of xGEMM:
// TODO: cuBLAS has cublas?gemmBatched()     https://docs.nvidia.com/cuda/cublas/index.html
// TODO: ROCM   has rocblas_?gemm_batched()  https://rocm.docs.amd.com/projects/rocBLAS/en/latest/reference/level-3.html
// TODO: HIP    has hipblas?gemmBatched()    https://rocm.docs.amd.com/projects/hipBLAS/en/latest/reference/hipblas-api-functions.html#hipblas-gemm
template<typename eT, bool do_strans_A, bool do_htrans_A, bool do_strans_B, bool do_htrans_B>
inline
void
glue_cubemul::apply_noalias(Cube<eT>& out, const Cube<eT>& A, const Cube<eT>& B)
  {
  coot_debug_sigprint();
  
  const uword A_n_slices = A.n_slices;
  
  coot_conform_check( (A_n_slices != B.n_slices), "cubemul(): given cubes must have the same number of slices" );
  
  constexpr bool do_xtrans_A = (do_strans_A || do_htrans_A);
  constexpr bool do_xtrans_B = (do_strans_B || do_htrans_B);
  
  const uword final_A_n_rows = (do_xtrans_A == false) ? A.n_rows : A.n_cols;
  const uword final_A_n_cols = (do_xtrans_A == false) ? A.n_cols : A.n_rows;
  
  const uword final_B_n_rows = (do_xtrans_B == false) ? B.n_rows : B.n_cols;
  const uword final_B_n_cols = (do_xtrans_B == false) ? B.n_cols : B.n_rows;
  
  if( (coot_config::check_conform) && (final_A_n_cols != final_B_n_rows) )
    {
    std::ostringstream tmp;
    
    tmp << "cubemul(): incompatible dimensions: " << final_A_n_rows << 'x' << final_A_n_cols << 'x' << A.n_slices << " and " << final_B_n_rows << 'x' << final_B_n_cols << 'x' << B.n_slices;
    
    coot_stop_logic_error(tmp.str());
    }
  
  out.set_size(final_A_n_rows, final_B_n_cols, A_n_slices);
  
  if(out.is_empty())  { return; }
  
  if(A.is_empty() || B.is_empty())  { out.zeros(); return; }
  
  for(uword s=0; s < A_n_slices; ++s)
    {
    const Mat<eT>&   A_slice_s =   A.slice(s);
    const Mat<eT>&   B_slice_s =   B.slice(s);
          Mat<eT>& out_slice_s = out.slice(s);
    
    if( (do_xtrans_A == false) && (do_xtrans_B == false) )
      {
      out_slice_s = A_slice_s * B_slice_s;
      }
    else
    if( (do_xtrans_A == false) && (do_xtrans_B == true ) )
      {
           if(do_strans_B)  { out_slice_s = A_slice_s * strans(B_slice_s); }
      else if(do_htrans_B)  { out_slice_s = A_slice_s * htrans(B_slice_s); }
      }
    else
    if( (do_xtrans_A == true ) && (do_xtrans_B == false) )
      {
           if(do_strans_A)  { out_slice_s = strans(A_slice_s) * B_slice_s; }
      else if(do_htrans_A)  { out_slice_s = htrans(A_slice_s) * B_slice_s; }
      }
    else
    if( (do_xtrans_A == true ) && (do_xtrans_B == true ) )
      {
           if( (do_strans_A) && (do_strans_B) )  { out_slice_s = strans(A_slice_s) * strans(B_slice_s); }
      else if( (do_strans_A) && (do_htrans_B) )  { out_slice_s = strans(A_slice_s) * htrans(B_slice_s); }
      else if( (do_htrans_A) && (do_strans_B) )  { out_slice_s = htrans(A_slice_s) * strans(B_slice_s); }
      else if( (do_htrans_A) && (do_htrans_B) )  { out_slice_s = htrans(A_slice_s) * htrans(B_slice_s); }
      }
    }
  }



//



template<typename T1, typename T2>
inline
Cube<typename T1::elem_type>
glue_cubemul::apply(const BaseCube<typename T1::elem_type,T1>& expr_A, const Base<typename T1::elem_type,T2>& expr_B)
  {
  coot_debug_sigprint();
  
  typedef typename T1::elem_type eT;
  
  Cube<eT> out;
  
  const strip_xtrans<T1> SA(expr_A.get_ref());
  const strip_xtrans<T2> SB(expr_B.get_ref());
  
  constexpr bool do_strans_A = strip_xtrans<T1>::do_strans;
  constexpr bool do_htrans_A = strip_xtrans<T1>::do_htrans;
  
  constexpr bool do_strans_B = strip_xtrans<T2>::do_strans;
  constexpr bool do_htrans_B = strip_xtrans<T2>::do_htrans;
  
  const plain_unwrap_cube<typename strip_xtrans<T1>::stored_type> UA(SA.M);
  const plain_unwrap     <typename strip_xtrans<T2>::stored_type> UB(SB.M);
  
  glue_cubemul::apply_noalias<eT, do_strans_A, do_htrans_A, do_strans_B, do_htrans_B>(out, UA.M, UB.M);
  
  return out;
  }



// TODO: this is a better-than-nothing implementation
// TODO: refactor to avoid using .slice() directly
template<typename eT, bool do_strans_A, bool do_htrans_A, bool do_strans_B, bool do_htrans_B>
inline
void
glue_cubemul::apply_noalias(Cube<eT>& out, const Cube<eT>& A, const Mat<eT>& B)
  {
  coot_debug_sigprint();
  
  constexpr bool do_xtrans_A = (do_strans_A || do_htrans_A);
  constexpr bool do_xtrans_B = (do_strans_B || do_htrans_B);
  
  const uword final_A_n_rows = (do_xtrans_A == false) ? A.n_rows : A.n_cols;
  const uword final_A_n_cols = (do_xtrans_A == false) ? A.n_cols : A.n_rows;
  
  const uword final_B_n_rows = (do_xtrans_B == false) ? B.n_rows : B.n_cols;
  const uword final_B_n_cols = (do_xtrans_B == false) ? B.n_cols : B.n_rows;
  
  if( (coot_config::check_conform) && (final_A_n_cols != final_B_n_rows) )
    {
    std::ostringstream tmp;
    
    tmp << "cubemul(): incompatible dimensions: " << final_A_n_rows << 'x' << final_A_n_cols << 'x' << A.n_slices << " and " << final_B_n_rows << 'x' << final_B_n_cols;
    
    coot_stop_logic_error(tmp.str());
    }
  
  out.set_size(final_A_n_rows, final_B_n_cols, A.n_slices);
  
  if(out.is_empty())  { return; }
  
  if(A.is_empty() || B.is_empty())  { out.zeros(); return; }
  
  for(uword s=0; s < A.n_slices; ++s)
    {
    const Mat<eT>&   A_slice_s =   A.slice(s);
          Mat<eT>& out_slice_s = out.slice(s);
    
    if( (do_xtrans_A == false) && (do_xtrans_B == false) )
      {
      out_slice_s = A_slice_s * B;
      }
    else
    if( (do_xtrans_A == false) && (do_xtrans_B == true ) )
      {
           if(do_strans_B)  { out_slice_s = A_slice_s * strans(B); }
      else if(do_htrans_B)  { out_slice_s = A_slice_s * htrans(B); }
      }
    else
    if( (do_xtrans_A == true ) && (do_xtrans_B == false) )
      {
           if(do_strans_A)  { out_slice_s = strans(A_slice_s) * B; }
      else if(do_htrans_A)  { out_slice_s = htrans(A_slice_s) * B; }
      }
    else
    if( (do_xtrans_A == true ) && (do_xtrans_B == true ) )
      {
           if( (do_strans_A) && (do_strans_B) )  { out_slice_s = strans(A_slice_s) * strans(B); }
      else if( (do_strans_A) && (do_htrans_B) )  { out_slice_s = strans(A_slice_s) * htrans(B); }
      else if( (do_htrans_A) && (do_strans_B) )  { out_slice_s = htrans(A_slice_s) * strans(B); }
      else if( (do_htrans_A) && (do_htrans_B) )  { out_slice_s = htrans(A_slice_s) * htrans(B); }
      }
    }
  }



//



template<typename T1, typename T2>
inline
Cube<typename T1::elem_type>
glue_cubemul::apply(const Base<typename T1::elem_type,T1>& expr_A, const BaseCube<typename T1::elem_type,T2>& expr_B)
  {
  coot_debug_sigprint();
  
  typedef typename T1::elem_type eT;
  
  Cube<eT> out;
  
  const strip_xtrans<T1> SA(expr_A.get_ref());
  const strip_xtrans<T2> SB(expr_B.get_ref());
  
  constexpr bool do_strans_A = strip_xtrans<T1>::do_strans;
  constexpr bool do_htrans_A = strip_xtrans<T1>::do_htrans;
  
  constexpr bool do_strans_B = strip_xtrans<T2>::do_strans;
  constexpr bool do_htrans_B = strip_xtrans<T2>::do_htrans;
  
  const plain_unwrap     <typename strip_xtrans<T1>::stored_type> UA(SA.M);
  const plain_unwrap_cube<typename strip_xtrans<T2>::stored_type> UB(SB.M);
  
  glue_cubemul::apply_noalias<eT, do_strans_A, do_htrans_A, do_strans_B, do_htrans_B>(out, UA.M, UB.M);
  
  return out;
  }



// TODO: this is a better-than-nothing implementation
// TODO: refactor to avoid using .slice() directly
template<typename eT, bool do_strans_A, bool do_htrans_A, bool do_strans_B, bool do_htrans_B>
inline
void
glue_cubemul::apply_noalias(Cube<eT>& out, const Mat<eT>& A, const Cube<eT>& B)
  {
  coot_debug_sigprint();
  
  constexpr bool do_xtrans_A = (do_strans_A || do_htrans_A);
  constexpr bool do_xtrans_B = (do_strans_B || do_htrans_B);
  
  const uword final_A_n_rows = (do_xtrans_A == false) ? A.n_rows : A.n_cols;
  const uword final_A_n_cols = (do_xtrans_A == false) ? A.n_cols : A.n_rows;
  
  const uword final_B_n_rows = (do_xtrans_B == false) ? B.n_rows : B.n_cols;
  const uword final_B_n_cols = (do_xtrans_B == false) ? B.n_cols : B.n_rows;
  
  if( (coot_config::check_conform) && (final_A_n_cols != final_B_n_rows) )
    {
    std::ostringstream tmp;
    
    tmp << "cubemul(): incompatible dimensions: " << final_A_n_rows << 'x' << final_A_n_cols << " and " << final_B_n_rows << 'x' << final_B_n_cols << 'x' << B.n_slices;
    
    coot_stop_logic_error(tmp.str());
    }
  
  out.set_size(final_A_n_rows, final_B_n_cols, B.n_slices);
  
  if(out.is_empty())  { return; }
  
  if(A.is_empty() || B.is_empty())  { out.zeros(); return; }
  
  for(uword s=0; s < B.n_slices; ++s)
    {
    const Mat<eT>&   B_slice_s =   B.slice(s);
          Mat<eT>& out_slice_s = out.slice(s);
    
    if( (do_xtrans_A == false) && (do_xtrans_B == false) )
      {
      out_slice_s = A * B_slice_s;
      }
    else
    if( (do_xtrans_A == false) && (do_xtrans_B == true ) )
      {
           if(do_strans_B)  { out_slice_s = A * strans(B_slice_s); }
      else if(do_htrans_B)  { out_slice_s = A * htrans(B_slice_s); }
      }
    else
    if( (do_xtrans_A == true ) && (do_xtrans_B == false) )
      {
           if(do_strans_A)  { out_slice_s = strans(A) * B_slice_s; }
      else if(do_htrans_A)  { out_slice_s = htrans(A) * B_slice_s; }
      }
    else
    if( (do_xtrans_A == true ) && (do_xtrans_B == true ) )
      {
           if( (do_strans_A) && (do_strans_B) )  { out_slice_s = strans(A) * strans(B_slice_s); }
      else if( (do_strans_A) && (do_htrans_B) )  { out_slice_s = strans(A) * htrans(B_slice_s); }
      else if( (do_htrans_A) && (do_strans_B) )  { out_slice_s = htrans(A) * strans(B_slice_s); }
      else if( (do_htrans_A) && (do_htrans_B) )  { out_slice_s = htrans(A) * htrans(B_slice_s); }
      }
    }
  }



//! @}
