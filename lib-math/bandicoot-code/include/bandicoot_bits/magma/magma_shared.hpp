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



inline
coot_queue_t
magma_coot_queue(magma_queue_t queue)
  {
  coot_queue_t cq{};
  #if defined(COOT_USE_OPENCL)
  cq.cl_queue = queue;
  #else
  (void) queue;
  #endif
  return cq;
  }



inline
void
magma_queue_flush(magma_queue_t queue)
  {
  #if defined(COOT_USE_OPENCL)
  if (get_rt().backend == CL_BACKEND)  { coot_wrapper(clFlush)(queue); }
  #else
  (void) queue;
  #endif
  }





// Backend-shared MAGMA host/device transfer wrappers.



template<typename eT>
inline
void
magma_getmatrix(magma_int_t m, magma_int_t n, dev_mem_t<eT> dA, magma_int_t ldda, eT* hB, magma_int_t ldhb, magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)  { return; }

  coot_rt_t::copy_from_dev_mem(hB, dA, (uword) m, (uword) n, 0, 0, (uword) ldda, (uword) ldhb, magma_coot_queue(queue));
  }



template<typename eT>
inline
void
magma_setmatrix(magma_int_t m, magma_int_t n, const eT* hA, magma_int_t ldha, dev_mem_t<eT> dB, magma_int_t lddb, magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)  { return; }

  coot_rt_t::copy_into_dev_mem(dB, hA, (uword) m, (uword) n, 0, 0, (uword) lddb, (uword) ldha, magma_coot_queue(queue));
  }



inline void magma_sgetmatrix(magma_int_t m, magma_int_t n, dev_mem_t<float>  dA, magma_int_t ldda, float*  hB, magma_int_t ldhb, magma_queue_t q) { magma_getmatrix<float >(m, n, dA, ldda, hB, ldhb, q); }
inline void magma_dgetmatrix(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, double* hB, magma_int_t ldhb, magma_queue_t q) { magma_getmatrix<double>(m, n, dA, ldda, hB, ldhb, q); }
inline void magma_ssetmatrix(magma_int_t m, magma_int_t n, float*  hA, magma_int_t ldha, dev_mem_t<float>  dB, magma_int_t lddb, magma_queue_t q) { magma_setmatrix<float >(m, n, hA, ldha, dB, lddb, q); }
inline void magma_dsetmatrix(magma_int_t m, magma_int_t n, double* hA, magma_int_t ldha, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q) { magma_setmatrix<double>(m, n, hA, ldha, dB, lddb, q); }



inline void magma_sgetvector(magma_int_t n, dev_mem_t<float>  dx, magma_int_t incx, float*  hy, magma_int_t incy, magma_queue_t q) { magma_sgetmatrix(1, n, dx, incx, hy, incy, q); }
inline void magma_dgetvector(magma_int_t n, dev_mem_t<double> dx, magma_int_t incx, double* hy, magma_int_t incy, magma_queue_t q) { magma_dgetmatrix(1, n, dx, incx, hy, incy, q); }
inline void magma_ssetvector(magma_int_t n, float*  hx, magma_int_t incx, dev_mem_t<float>  dy, magma_int_t incy, magma_queue_t q) { magma_ssetmatrix(1, n, hx, incx, dy, incy, q); }
inline void magma_dsetvector(magma_int_t n, double* hx, magma_int_t incx, dev_mem_t<double> dy, magma_int_t incy, magma_queue_t q) { magma_dsetmatrix(1, n, hx, incx, dy, incy, q); }



template<typename eT>
inline
void
magma_gemm(magma_trans_t transA, magma_trans_t transB,
           magma_int_t m, magma_int_t n, magma_int_t k,
           eT alpha,
           dev_mem_t<eT> dA, magma_int_t ldda,
           dev_mem_t<eT> dB, magma_int_t lddb,
           eT beta,
           dev_mem_t<eT> dC, magma_int_t lddc,
           magma_queue_t queue)
  {
  if (m <= 0 || n <= 0 || k <= 0)  { return; }

  const dev_mem_t<eT> A_mem = dA;
  const dev_mem_t<eT> B_mem = dB;
  const dev_mem_t<eT> C_mem = dC;

  const bool tA = (transA != MagmaNoTrans);
  const bool tB = (transB != MagmaNoTrans);

  const uword A_n_rows = tA ? (uword) k : (uword) m;
  const uword A_n_cols = tA ? (uword) m : (uword) k;

  const coot_queue_t q = magma_coot_queue(queue);

  if (!tA && !tB)
    coot_rt_t::gemm<eT, eT, false, false>(C_mem, (uword) m, (uword) n, A_mem, A_n_rows, A_n_cols, B_mem, alpha, beta, 0, 0, (uword) lddc, 0, 0, (uword) ldda, 0, 0, (uword) lddb, q);
  else if (tA && !tB)
    coot_rt_t::gemm<eT, eT, true,  false>(C_mem, (uword) m, (uword) n, A_mem, A_n_rows, A_n_cols, B_mem, alpha, beta, 0, 0, (uword) lddc, 0, 0, (uword) ldda, 0, 0, (uword) lddb, q);
  else if (!tA && tB)
    coot_rt_t::gemm<eT, eT, false, true >(C_mem, (uword) m, (uword) n, A_mem, A_n_rows, A_n_cols, B_mem, alpha, beta, 0, 0, (uword) lddc, 0, 0, (uword) ldda, 0, 0, (uword) lddb, q);
  else
    coot_rt_t::gemm<eT, eT, true,  true >(C_mem, (uword) m, (uword) n, A_mem, A_n_rows, A_n_cols, B_mem, alpha, beta, 0, 0, (uword) lddc, 0, 0, (uword) ldda, 0, 0, (uword) lddb, q);

  magma_queue_flush(queue);
  }



inline void magma_sgemm(magma_trans_t tA, magma_trans_t tB, magma_int_t m, magma_int_t n, magma_int_t k, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dB, magma_int_t lddb, float  beta, dev_mem_t<float>  dC, magma_int_t lddc, magma_queue_t q)
  {
  magma_gemm<float >(tA, tB, m, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc, q);
  }



inline void magma_dgemm(magma_trans_t tA, magma_trans_t tB, magma_int_t m, magma_int_t n, magma_int_t k, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, double beta, dev_mem_t<double> dC, magma_int_t lddc, magma_queue_t q)
  {
  magma_gemm<double>(tA, tB, m, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc, q);
  }
