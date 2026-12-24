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


// This file contains source code adapted from
// clMAGMA 1.3 (2014-11-14) and/or MAGMA 2.2 (2016-11-20).
// clMAGMA 1.3 and MAGMA 2.2 are distributed under a
// 3-clause BSD license as follows:
//
//  -- Innovative Computing Laboratory
//  -- Electrical Engineering and Computer Science Department
//  -- University of Tennessee
//  -- (C) Copyright 2009-2015
//
//  Redistribution and use in source and binary forms, with or without
//  modification, are permitted provided that the following conditions
//  are met:
//
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of the University of Tennessee, Knoxville nor the
//    names of its contributors may be used to endorse or promote products
//    derived from this software without specific prior written permission.
//
//  This software is provided by the copyright holders and contributors
//  ``as is'' and any express or implied warranties, including, but not
//  limited to, the implied warranties of merchantability and fitness for
//  a particular purpose are disclaimed. In no event shall the copyright
//  holders or contributors be liable for any direct, indirect, incidental,
//  special, exemplary, or consequential damages (including, but not
//  limited to, procurement of substitute goods or services; loss of use,
//  data, or profits; or business interruption) however caused and on any
//  theory of liability, whether in contract, strict liability, or tort
//  (including negligence or otherwise) arising in any way out of the use
//  of this software, even if advised of the possibility of such damage.



// Device memory
template<typename eT>
inline
magma_int_t
magma_malloc(dev_mem_t<eT>* ptr, size_t n_elem)
  {
  if (n_elem == 0)  { n_elem = 1; }
  ptr->vk_mem_ptr = get_rt().vk_rt.acquire_memory<eT>(n_elem);
  return MAGMA_SUCCESS;
  }



template<typename eT>
inline
magma_int_t
magma_free(dev_mem_t<eT> ptr)
  {
  get_rt().vk_rt.release_memory(ptr.vk_mem_ptr);
  return MAGMA_SUCCESS;
  }



inline magma_int_t magma_smalloc(dev_mem_t<float>*  p, size_t n) { return magma_malloc<float>(p, n);  }
inline magma_int_t magma_dmalloc(dev_mem_t<double>* p, size_t n) { return magma_malloc<double>(p, n); }



// Queues
inline magma_queue_t magma_queue_create()                       { return magma_queue_t{}; }
inline void          magma_queue_destroy(magma_queue_t /*q*/)   { }
inline magma_int_t   magma_queue_sync   (magma_queue_t /*q*/)   { get_rt().vk_rt.synchronise(); return MAGMA_SUCCESS; }



inline void magma_sgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, float*  hB, magma_int_t ldhb, magma_queue_t q, magma_event_t* /*ev*/ = NULL) { magma_sgetmatrix(m, n, dA, ldda, hB, ldhb, q); }
inline void magma_dgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, double* hB, magma_int_t ldhb, magma_queue_t q, magma_event_t* /*ev*/ = NULL) { magma_dgetmatrix(m, n, dA, ldda, hB, ldhb, q); }
inline void magma_ssetmatrix_async(magma_int_t m, magma_int_t n, float*  hA, magma_int_t ldha, dev_mem_t<float>  dB, magma_int_t lddb, magma_queue_t q, magma_event_t* /*ev*/ = NULL) { magma_ssetmatrix(m, n, hA, ldha, dB, lddb, q); }
inline void magma_dsetmatrix_async(magma_int_t m, magma_int_t n, double* hA, magma_int_t ldha, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q, magma_event_t* /*ev*/ = NULL) { magma_dsetmatrix(m, n, hA, ldha, dB, lddb, q); }



inline void magma_ssetvector_async(magma_int_t n, float*  hx, magma_int_t incx, dev_mem_t<float>  dy, magma_int_t incy, magma_queue_t q) { magma_ssetmatrix(1, n, hx, incx, dy, incy, q); }
inline void magma_dsetvector_async(magma_int_t n, double* hx, magma_int_t incx, dev_mem_t<double> dy, magma_int_t incy, magma_queue_t q) { magma_dsetmatrix(1, n, hx, incx, dy, incy, q); }
inline void magma_sgetvector_async(magma_int_t n, dev_mem_t<float>  dx, magma_int_t incx, float*  hy, magma_int_t incy, magma_queue_t q, const char* /*func*/ = nullptr, const char* /*file*/ = nullptr, int /*line*/ = 0) { magma_sgetmatrix(1, n, dx, incx, hy, incy, q); }
inline void magma_dgetvector_async(magma_int_t n, dev_mem_t<double> dx, magma_int_t incx, double* hy, magma_int_t incy, magma_queue_t q, const char* /*func*/ = nullptr, const char* /*file*/ = nullptr, int /*line*/ = 0) { magma_dgetmatrix(1, n, dx, incx, hy, incy, q); }


inline double
magma_cblas_dnrm2(magma_int_t n, const double* x, magma_int_t incx)
  {
  if (n <= 0 || incx <= 0)  { return 0.0; }
  double scale = 0.0, ssq = 1.0;
  for (magma_int_t ix = 0; ix < 1 + (n - 1) * incx; ix += incx)
    {
    if (x[ix] != 0.0)
      {
      double t = std::fabs(x[ix]);
      if (scale < t)  { ssq = 1 + ssq * (scale / t) * (scale / t); scale = t; }
      else            { ssq += (t / scale) * (t / scale); }
      }
    }
  return scale * std::sqrt(ssq);
  }



inline void magma_ssyrk(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, float  beta, dev_mem_t<float>  dC, magma_int_t lddc, magma_queue_t q)
  { magma_syrk<float >(uplo, trans, n, k, alpha, dA, ldda, beta, dC, lddc, q); }
inline void magma_dsyrk(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, double alpha, dev_mem_t<double> dA, magma_int_t ldda, double beta, dev_mem_t<double> dC, magma_int_t lddc, magma_queue_t q)
  { magma_syrk<double>(uplo, trans, n, k, alpha, dA, ldda, beta, dC, lddc, q); }



inline void magma_strsm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dB, magma_int_t lddb, magma_queue_t q)
  { magma_trsm<float >(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q); }
inline void magma_dtrsm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q)
  { magma_trsm<double>(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q); }



inline void magma_strmm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dB, magma_int_t lddb, magma_queue_t q)
  { magma_trmm<float >(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q); }
inline void magma_dtrmm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q)
  { magma_trmm<double>(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q); }


inline void magma_strsv(magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dx, magma_int_t incx, magma_queue_t q)
  {
  if (incx != 1)  { coot_stop_runtime_error("magma_strsv(): only incx == 1 is implemented on Vulkan"); }
  magma_trsm<float >(MagmaLeft, uplo, trans, diag, n, 1, 1.0f, dA, ldda, dx, n, q);
  }
inline void magma_dtrsv(magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, magma_queue_t q)
  {
  if (incx != 1)  { coot_stop_runtime_error("magma_dtrsv(): only incx == 1 is implemented on Vulkan"); }
  magma_trsm<double>(MagmaLeft, uplo, trans, diag, n, 1, 1.0,  dA, ldda, dx, n, q);
  }



inline void magma_sgemv(magma_trans_t trans, magma_int_t m, magma_int_t n, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dx, magma_int_t incx, float  beta, dev_mem_t<float>  dy, magma_int_t incy, magma_queue_t q)
  { magma_gemv<float >(trans, m, n, alpha, dA, ldda, dx, incx, beta, dy, incy, q); }
inline void magma_dgemv(magma_trans_t trans, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, double beta, dev_mem_t<double> dy, magma_int_t incy, magma_queue_t q)
  { magma_gemv<double>(trans, m, n, alpha, dA, ldda, dx, incx, beta, dy, incy, q); }



template<typename eT>
inline
void
magma_copymatrix_dispatch(magma_int_t m, magma_int_t n, dev_mem_t<eT> dA, magma_int_t ldda, dev_mem_t<eT> dB, magma_int_t lddb)
  {
  if (m <= 0 || n <= 0)  { return; }
  magmablas_copymatrix<eT>(m, n, dA, ldda, dB, lddb);
  }

inline void magma_scopymatrix(magma_int_t m, magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dB, magma_int_t lddb, magma_queue_t /*q*/)
  { magma_copymatrix_dispatch<float >(m, n, dA, ldda, dB, lddb); }
inline void magma_dcopymatrix(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t /*q*/)
  { magma_copymatrix_dispatch<double>(m, n, dA, ldda, dB, lddb); }



inline
const char*
lapack_diag_const(magma_diag_t magma_const)
  {
  switch (magma_const)
    {
    case MagmaNonUnit: return "Non-unit";
    case MagmaUnit:    return "Unit";
    default:           return "?";
    }
  }



#define MAGMA_D_ZERO              ( 0.0)
#define MAGMA_D_ONE               ( 1.0)
#define MAGMA_D_HALF              ( 0.5)
#define MAGMA_D_NEG_ONE           (-1.0)
#define MAGMA_D_NEG_HALF          (-0.5)
#define MAGMA_S_ZERO              ( 0.0)
#define MAGMA_S_ONE               ( 1.0)
#define MAGMA_S_HALF              ( 0.5)
#define MAGMA_S_NEG_ONE           (-1.0)
#define MAGMA_S_NEG_HALF          (-0.5)
