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



// Backend dispatchers for the per-backend MAGMA primitives that the shared
// orchestrators call.

inline magma_queue_t magma_queue_create()
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    return opencl::magma_queue_create();
    #else
    coot_stop_runtime_error("coot::magma::magma_queue_create(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    return vulkan::magma_queue_create();
    #else
    coot_stop_runtime_error("coot::magma::magma_queue_create(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_queue_create(): unknown backend");
    }

  return magma_queue_t{};
  }

inline void magma_queue_destroy(magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_queue_destroy(queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_queue_destroy(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_queue_destroy(queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_queue_destroy(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_queue_destroy(): unknown backend");
    }
  }

inline magma_int_t magma_queue_sync(magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    return opencl::magma_queue_sync(queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_queue_sync(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    return vulkan::magma_queue_sync(queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_queue_sync(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_queue_sync(): unknown backend");
    }

  return magma_int_t(0);
  }


inline void magma_sgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, float* hB, magma_int_t ldhb, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_sgetmatrix_async(m, n, dA, ldda, hB, ldhb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_sgetmatrix_async(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_sgetmatrix_async(m, n, dA, ldda, hB, ldhb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_sgetmatrix_async(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_sgetmatrix_async(): unknown backend");
    }
  }


inline void magma_ssetmatrix_async(magma_int_t m, magma_int_t n, float* hA, magma_int_t ldha, dev_mem_t<float> dB, magma_int_t lddb, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_ssetmatrix_async(m, n, hA, ldha, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_ssetmatrix_async(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_ssetmatrix_async(m, n, hA, ldha, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_ssetmatrix_async(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_ssetmatrix_async(): unknown backend");
    }
  }


inline void magma_dgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, double* hB, magma_int_t ldhb, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dgetmatrix_async(m, n, dA, ldda, hB, ldhb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dgetmatrix_async(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dgetmatrix_async(m, n, dA, ldda, hB, ldhb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dgetmatrix_async(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dgetmatrix_async(): unknown backend");
    }
  }


inline void magma_dsetmatrix_async(magma_int_t m, magma_int_t n, double* hA, magma_int_t ldha, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dsetmatrix_async(m, n, hA, ldha, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dsetmatrix_async(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dsetmatrix_async(m, n, hA, ldha, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dsetmatrix_async(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dsetmatrix_async(): unknown backend");
    }
  }


inline void magma_ssetvector_async(magma_int_t n, float* hx, magma_int_t incx, dev_mem_t<float> dy, magma_int_t incy, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_ssetvector_async(n, hx, incx, dy, incy, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_ssetvector_async(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_ssetvector_async(n, hx, incx, dy, incy, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_ssetvector_async(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_ssetvector_async(): unknown backend");
    }
  }


inline void magma_dsetvector_async(magma_int_t n, double* hx, magma_int_t incx, dev_mem_t<double> dy, magma_int_t incy, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dsetvector_async(n, hx, incx, dy, incy, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dsetvector_async(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dsetvector_async(n, hx, incx, dy, incy, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dsetvector_async(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dsetvector_async(): unknown backend");
    }
  }

inline void magma_ssyrk(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, float alpha, dev_mem_t<float> dA, magma_int_t ldda, float beta, dev_mem_t<float> dC, magma_int_t lddc, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_ssyrk(uplo, trans, n, k, alpha, dA, ldda, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_ssyrk(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_ssyrk(uplo, trans, n, k, alpha, dA, ldda, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_ssyrk(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_ssyrk(): unknown backend");
    }
  }

inline void magma_dsyrk(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, double alpha, dev_mem_t<double> dA, magma_int_t ldda, double beta, dev_mem_t<double> dC, magma_int_t lddc, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dsyrk(uplo, trans, n, k, alpha, dA, ldda, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dsyrk(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dsyrk(uplo, trans, n, k, alpha, dA, ldda, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dsyrk(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dsyrk(): unknown backend");
    }
  }

inline void magma_strsm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_strsm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_strsm(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_strsm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_strsm(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_strsm(): unknown backend");
    }
  }

inline void magma_dtrsm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dtrsm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dtrsm(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dtrsm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, queue);
    #else
    coot_stop_runtime_error("coot::magma::magma_dtrsm(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dtrsm(): unknown backend");
    }
  }

inline magma_int_t magma_smalloc(dev_mem_t<float>*  p, size_t n)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    return opencl::magma_smalloc(p, n);
    #else
    coot_stop_runtime_error("coot::magma::magma_smalloc(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    return vulkan::magma_smalloc(p, n);
    #else
    coot_stop_runtime_error("coot::magma::magma_smalloc(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_smalloc(): unknown backend");
    }

  return magma_int_t(0);
  }

inline magma_int_t magma_dmalloc(dev_mem_t<double>* p, size_t n)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    return opencl::magma_dmalloc(p, n);
    #else
    coot_stop_runtime_error("coot::magma::magma_dmalloc(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    return vulkan::magma_dmalloc(p, n);
    #else
    coot_stop_runtime_error("coot::magma::magma_dmalloc(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dmalloc(): unknown backend");
    }

  return magma_int_t(0);
  }

template<typename eT>
inline magma_int_t magma_free(dev_mem_t<eT> ptr)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    return opencl::magma_free(ptr);
    #else
    coot_stop_runtime_error("coot::magma::magma_free(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    return vulkan::magma_free(ptr);
    #else
    coot_stop_runtime_error("coot::magma::magma_free(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_free(): unknown backend");
    }

  return magma_int_t(0);
  }

inline void magmablas_stranspose(magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dAT, magma_int_t lddat, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_stranspose(m, n, dA, ldda, dAT, lddat, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_stranspose(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_stranspose(m, n, dA, ldda, dAT, lddat, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_stranspose(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_stranspose(): unknown backend");
    }
  }

inline void magmablas_dtranspose(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dAT, magma_int_t lddat, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dtranspose(m, n, dA, ldda, dAT, lddat, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dtranspose(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dtranspose(m, n, dA, ldda, dAT, lddat, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dtranspose(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dtranspose(): unknown backend");
    }
  }

inline void magmablas_stranspose_inplace(magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_stranspose_inplace(n, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_stranspose_inplace(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_stranspose_inplace(n, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_stranspose_inplace(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_stranspose_inplace(): unknown backend");
    }
  }

inline void magmablas_dtranspose_inplace(magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dtranspose_inplace(n, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dtranspose_inplace(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dtranspose_inplace(n, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dtranspose_inplace(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dtranspose_inplace(): unknown backend");
    }
  }

inline void magmablas_slaswp(magma_int_t n, dev_mem_t<float> dAT, magma_int_t ldda, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_slaswp(n, dAT, ldda, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaswp(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_slaswp(n, dAT, ldda, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaswp(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_slaswp(): unknown backend");
    }
  }

inline void magmablas_dlaswp(magma_int_t n, dev_mem_t<double> dAT, magma_int_t ldda, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dlaswp(n, dAT, ldda, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaswp(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dlaswp(n, dAT, ldda, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaswp(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dlaswp(): unknown backend");
    }
  }

inline void magmablas_slaswpx(magma_int_t n, dev_mem_t<float> dA, magma_int_t ldx, magma_int_t ldy, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_slaswpx(n, dA, ldx, ldy, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaswpx(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_slaswpx(n, dA, ldx, ldy, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaswpx(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_slaswpx(): unknown backend");
    }
  }

inline void magmablas_dlaswpx(magma_int_t n, dev_mem_t<double> dA, magma_int_t ldx, magma_int_t ldy, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dlaswpx(n, dA, ldx, ldy, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaswpx(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dlaswpx(n, dA, ldx, ldy, k1, k2, ipiv, inci, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaswpx(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dlaswpx(): unknown backend");
    }
  }

inline void magmablas_slaset(magma_uplo_t uplo, magma_int_t m, magma_int_t n, float offdiag, float diag, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_slaset(uplo, m, n, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaset(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_slaset(uplo, m, n, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaset(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_slaset(): unknown backend");
    }
  }

inline void magmablas_dlaset(magma_uplo_t uplo, magma_int_t m, magma_int_t n, double offdiag, double diag, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dlaset(uplo, m, n, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaset(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dlaset(uplo, m, n, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaset(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dlaset(): unknown backend");
    }
  }

inline void magma_strmm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_strmm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_strmm(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_strmm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_strmm(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_strmm(): unknown backend");
    }
  }

inline void magma_dtrmm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dtrmm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dtrmm(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dtrmm(side, uplo, trans, diag, m, n, alpha, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dtrmm(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dtrmm(): unknown backend");
    }
  }

inline void magma_sgemv(magma_trans_t trans, magma_int_t m, magma_int_t n, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dx, magma_int_t incx, float beta, dev_mem_t<float> dy, magma_int_t incy, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_sgemv(trans, m, n, alpha, dA, ldda, dx, incx, beta, dy, incy, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_sgemv(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_sgemv(trans, m, n, alpha, dA, ldda, dx, incx, beta, dy, incy, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_sgemv(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_sgemv(): unknown backend");
    }
  }

inline void magma_dgemv(magma_trans_t trans, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, double beta, dev_mem_t<double> dy, magma_int_t incy, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dgemv(trans, m, n, alpha, dA, ldda, dx, incx, beta, dy, incy, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dgemv(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dgemv(trans, m, n, alpha, dA, ldda, dx, incx, beta, dy, incy, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dgemv(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dgemv(): unknown backend");
    }
  }

inline void magma_strsv(magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dx, magma_int_t incx, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_strsv(uplo, trans, diag, n, dA, ldda, dx, incx, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_strsv(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_strsv(uplo, trans, diag, n, dA, ldda, dx, incx, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_strsv(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_strsv(): unknown backend");
    }
  }

inline void magma_dtrsv(magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dtrsv(uplo, trans, diag, n, dA, ldda, dx, incx, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dtrsv(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dtrsv(uplo, trans, diag, n, dA, ldda, dx, incx, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dtrsv(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dtrsv(): unknown backend");
    }
  }

inline void magma_scopymatrix(magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_scopymatrix(m, n, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_scopymatrix(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_scopymatrix(m, n, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_scopymatrix(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_scopymatrix(): unknown backend");
    }
  }

inline void magma_dcopymatrix(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magma_dcopymatrix(m, n, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dcopymatrix(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magma_dcopymatrix(m, n, dA, ldda, dB, lddb, q);
    #else
    coot_stop_runtime_error("coot::magma::magma_dcopymatrix(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magma_dcopymatrix(): unknown backend");
    }
  }

inline void magmablas_slaset_band(magma_uplo_t uplo, magma_int_t m, magma_int_t n, magma_int_t k, float offdiag, float diag, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_slaset_band(uplo, m, n, k, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaset_band(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_slaset_band(uplo, m, n, k, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slaset_band(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_slaset_band(): unknown backend");
    }
  }

inline void magmablas_dlaset_band(magma_uplo_t uplo, magma_int_t m, magma_int_t n, magma_int_t k, double offdiag, double diag, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dlaset_band(uplo, m, n, k, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaset_band(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dlaset_band(uplo, m, n, k, offdiag, diag, dA, ldda, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlaset_band(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dlaset_band(): unknown backend");
    }
  }

inline void magmablas_slascl(magma_type_t type, magma_int_t kl, magma_int_t ku, float cfrom, float cto, magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue, magma_int_t *info)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_slascl(type, kl, ku, cfrom, cto, m, n, dA, ldda, queue, info);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slascl(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_slascl(type, kl, ku, cfrom, cto, m, n, dA, ldda, queue, info);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slascl(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_slascl(): unknown backend");
    }
  }

inline void magmablas_dlascl(magma_type_t type, magma_int_t kl, magma_int_t ku, double cfrom, double cto, magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue, magma_int_t *info)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dlascl(type, kl, ku, cfrom, cto, m, n, dA, ldda, queue, info);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlascl(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dlascl(type, kl, ku, cfrom, cto, m, n, dA, ldda, queue, info);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlascl(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dlascl(): unknown backend");
    }
  }

inline float magmablas_slansy(magma_norm_t norm, magma_uplo_t uplo, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dwork, magma_int_t lddwork, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    return opencl::magmablas_slansy(norm, uplo, n, dA, ldda, dwork, lddwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slansy(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    return vulkan::magmablas_slansy(norm, uplo, n, dA, ldda, dwork, lddwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_slansy(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_slansy(): unknown backend");
    }

  return 0.0f;
  }

inline double magmablas_dlansy(magma_norm_t norm, magma_uplo_t uplo, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dwork, magma_int_t lddwork, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    return opencl::magmablas_dlansy(norm, uplo, n, dA, ldda, dwork, lddwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlansy(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    return vulkan::magmablas_dlansy(norm, uplo, n, dA, ldda, dwork, lddwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dlansy(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dlansy(): unknown backend");
    }

  return 0.0;
  }

inline void magmablas_ssyr2k(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, float beta, dev_mem_t<float> dC, magma_int_t lddc, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_ssyr2k(uplo, trans, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_ssyr2k(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_ssyr2k(uplo, trans, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_ssyr2k(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_ssyr2k(): unknown backend");
    }
  }

inline void magmablas_dsyr2k(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, double beta, dev_mem_t<double> dC, magma_int_t lddc, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dsyr2k(uplo, trans, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dsyr2k(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dsyr2k(uplo, trans, n, k, alpha, dA, ldda, dB, lddb, beta, dC, lddc, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dsyr2k(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dsyr2k(): unknown backend");
    }
  }

inline void magmablas_ssymv_work(magma_uplo_t uplo, magma_int_t n, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dx, magma_int_t incx, float beta, dev_mem_t<float> dy, magma_int_t incy, dev_mem_t<float> dwork, magma_int_t lwork, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_ssymv_work(uplo, n, alpha, dA, ldda, dx, incx, beta, dy, incy, dwork, lwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_ssymv_work(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_ssymv_work(uplo, n, alpha, dA, ldda, dx, incx, beta, dy, incy, dwork, lwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_ssymv_work(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_ssymv_work(): unknown backend");
    }
  }

inline void magmablas_dsymv_work(magma_uplo_t uplo, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, double beta, dev_mem_t<double> dy, magma_int_t incy, dev_mem_t<double> dwork, magma_int_t lwork, magma_queue_t queue)
  {
  if (get_rt().backend == CL_BACKEND)
    {
    #if defined(COOT_USE_OPENCL)
    opencl::magmablas_dsymv_work(uplo, n, alpha, dA, ldda, dx, incx, beta, dy, incy, dwork, lwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dsymv_work(): OpenCL backend not enabled");
    #endif
    }
  else if (get_rt().backend == VULKAN_BACKEND)
    {
    #if defined(COOT_USE_VULKAN)
    vulkan::magmablas_dsymv_work(uplo, n, alpha, dA, ldda, dx, incx, beta, dy, incy, dwork, lwork, queue);
    #else
    coot_stop_runtime_error("coot::magma::magmablas_dsymv_work(): Vulkan backend not enabled");
    #endif
    }
  else
    {
    coot_stop_runtime_error("coot::magma::magmablas_dsymv_work(): unknown backend");
    }
  }
