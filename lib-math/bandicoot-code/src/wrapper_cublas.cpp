// Copyright 2023 Ryan Curtin (http://ratml.org)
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


#include <complex>

#include "bandicoot_bits/config.hpp"

#undef COOT_USE_WRAPPER

#include "bandicoot_bits/compiler_setup.hpp"
#include "bandicoot_bits/include_opencl.hpp"
#include "bandicoot_bits/include_cuda.hpp"
struct fp16_shim { }; // unused in these bindings
#include "bandicoot_bits/typedef_elem.hpp"

#ifdef COOT_USE_CUDA

namespace coot
  {
  #include "bandicoot_bits/cuda/def_cublas.hpp"

  extern "C"
    {



    //
    // setup/teardown functions
    //



    cublasStatus_t wrapper_cublasCreate(cublasHandle_t* handle)
      {
      return cublasCreate(handle);
      }



    cublasStatus_t wrapper_cublasDestroy(cublasHandle_t handle)
      {
      return cublasDestroy(handle);
      }



    //
    // matrix-matrix multiplications
    //



    cublasStatus_t wrapper_cublasGemmEx(cublasHandle_t handle,
                                        cublasOperation_t transa,
                                        cublasOperation_t transb,
                                        int m,
                                        int n,
                                        int k,
                                        const void* alpha,
                                        const void* A,
                                        cudaDataType_t Atype,
                                        int lda,
                                        const void* B,
                                        cudaDataType_t Btype,
                                        int ldb,
                                        const void* beta,
                                        void* C,
                                        cudaDataType_t Ctype,
                                        int ldc,
                                        cublasComputeType_t computeType,
                                        cublasGemmAlgo_t algo)
      {
      return cublasGemmEx(handle,
                          transa,
                          transb,
                          m,
                          n,
                          k,
                          alpha,
                          A,
                          Atype,
                          lda,
                          B,
                          Btype,
                          ldb,
                          beta,
                          C,
                          Ctype,
                          ldc,
                          computeType,
                          algo);
      }



    //
    // matrix addition and transposition
    //



    cublasStatus_t wrapper_cublasSgeam(cublasHandle_t handle,
                                       cublasOperation_t transa,
                                       cublasOperation_t transb,
                                       int m,
                                       int n,
                                       const float* alpha,
                                       const float* A,
                                       int lda,
                                       const float* beta,
                                       const float* B,
                                       int ldb,
                                       float* C,
                                       int ldc)
      {
      return cublasSgeam(handle,
                         transa,
                         transb,
                         m,
                         n,
                         alpha,
                         A,
                         lda,
                         beta,
                         B,
                         ldb,
                         C,
                         ldc);
      }



    cublasStatus_t wrapper_cublasDgeam(cublasHandle_t handle,
                                       cublasOperation_t transa,
                                       cublasOperation_t transb,
                                       int m,
                                       int n,
                                       const double* alpha,
                                       const double* A,
                                       int lda,
                                       const double* beta,
                                       const double* B,
                                       int ldb,
                                       double* C,
                                       int ldc)
      {
      return cublasDgeam(handle,
                         transa,
                         transb,
                         m,
                         n,
                         alpha,
                         A,
                         lda,
                         beta,
                         B,
                         ldb,
                         C,
                         ldc);
      }



    cublasStatus_t wrapper_cublasCgeam(cublasHandle_t handle,
                                       cublasOperation_t transa,
                                       cublasOperation_t transb,
                                       int m,
                                       int n,
                                       const cuComplex* alpha,
                                       const cuComplex* A,
                                       int lda,
                                       const cuComplex* beta,
                                       const cuComplex* B,
                                       int ldb,
                                       cuComplex* C,
                                       int ldc)
      {
      return cublasCgeam(handle,
                         transa,
                         transb,
                         m,
                         n,
                         alpha,
                         A,
                         lda,
                         beta,
                         B,
                         ldb,
                         C,
                         ldc);
      }



    cublasStatus_t wrapper_cublasZgeam(cublasHandle_t handle,
                                       cublasOperation_t transa,
                                       cublasOperation_t transb,
                                       int m,
                                       int n,
                                       const cuDoubleComplex* alpha,
                                       const cuDoubleComplex* A,
                                       int lda,
                                       const cuDoubleComplex* beta,
                                       const cuDoubleComplex* B,
                                       int ldb,
                                       cuDoubleComplex* C,
                                       int ldc)
      {
      return cublasZgeam(handle,
                         transa,
                         transb,
                         m,
                         n,
                         alpha,
                         A,
                         lda,
                         beta,
                         B,
                         ldb,
                         C,
                         ldc);
      }



    //
    // compute Euclidean norm
    //



    cublasStatus_t wrapper_cublasSnrm2(cublasHandle_t handle,
                                       int n,
                                       const float* x,
                                       int incx,
                                       float* result)
      {
      return cublasSnrm2(handle, n, x, incx, result);
      }



    cublasStatus_t wrapper_cublasDnrm2(cublasHandle_t handle,
                                       int n,
                                       const double* x,
                                       int incx,
                                       double* result)
      {
      return cublasDnrm2(handle, n, x, incx, result);
      }



    //
    // dot product
    //



    cublasStatus_t wrapper_cublasSdot(cublasHandle_t handle,
                                      int n,
                                      const float* x,
                                      int incx,
                                      const float* y,
                                      int incy,
                                      float* result)
      {
      return cublasSdot(handle, n, x, incx, y, incy, result);
      }



    cublasStatus_t wrapper_cublasDdot(cublasHandle_t handle,
                                      int n,
                                      const double* x,
                                      int incx,
                                      const double* y,
                                      int incy,
                                      double* result)
      {
      return cublasDdot(handle, n, x, incx, y, incy, result);
      }



    } // extern "C"
  } // namespace coot

#endif
