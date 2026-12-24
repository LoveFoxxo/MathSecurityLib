// Copyright 2019 Ryan Curtin (http://www.ratml.org/)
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



template<typename eT>
struct gemm_scalar_type
  {
  typedef eT result;
  };

template<>
struct gemm_scalar_type<bf16>
  {
  typedef float result;
  };



template<bool do_trans_A, bool do_trans_B, typename eT1, typename eT2>
inline void gemm(dev_mem_t<eT2> C_mem,
                 const uword C_n_rows,
                 const uword C_n_cols,
                 const dev_mem_t<eT1> A_mem,
                 const uword A_n_rows,
                 const uword A_n_cols,
                 const dev_mem_t<eT1> B_mem,
                 const eT1 alpha,
                 const eT1 beta,
                 // subview arguments
                 const uword C_row_offset,
                 const uword C_col_offset,
                 const uword C_M_n_rows,
                 const uword A_row_offset,
                 const uword A_col_offset,
                 const uword A_M_n_rows,
                 const uword B_row_offset,
                 const uword B_col_offset,
                 const uword B_M_n_rows)
  {
  coot_debug_sigprint();

  static_assert( is_real<eT2>::value && is_real<eT1>::value, "coot::cuda::gemm(): type not supported" );

  // TODO: handle complex transposes
  cublasOperation_t trans_a = (do_trans_A) ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t trans_b = (do_trans_B) ? CUBLAS_OP_T : CUBLAS_OP_N;

  const int M = int(C_n_rows);
  const int N = int(C_n_cols);
  const int K = (do_trans_A) ? int(A_n_rows) : int(A_n_cols);

  const int lda = int(A_M_n_rows);
  const int ldb = int(B_M_n_rows);
  const int ldc = int(C_M_n_rows);

  if (is_fp16<eT1>::value || is_fp16<eT2>::value)
    {
    coot_check_runtime_error( !get_rt().cuda_rt.is_supported_type<__half>(), "coot::cuda::gemm(): half-precision not supported by device" );
    }

  if (is_bf16<eT1>::value || is_bf16<eT2>::value)
    {
    coot_check_runtime_error( !get_rt().cuda_rt.is_supported_type<__nv_bfloat16>(), "coot::cuda::gemm(): BF16 not supported by device" );
    }

  // Valid types into cublasGemmEx():
  //
  //    bf16*bf16     -> bf16:   CUBLAS_COMPUTE_32F
  //    bf16*bf16     -> float:  CUBLAS_COMPUTE_32F
  //    fp16*fp16     -> fp16:   CUBLAS_COMPUTE_16F
  //    fp16*fp16     -> float:  CUBLAS_COMPUTE_32F
  //    fp16*fp16     -> double: not supported
  //    float*float   -> fp16:   not supported
  //    float*float   -> float:  CUBLAS_COMPUTE_32F
  //    float*float   -> double: not supported
  //    double*double -> fp16:   not supported
  //    double*double -> float:  not supported
  //    double*double -> double: CUBLAS_COMPUTE_64F
  //
  // If the type isn't supported, we'll have to create a temporary result and convert it.

  if (is_fp16<eT1>::value && (is_double<eT2>::value || is_bf16<eT2>::value)) // fp16*fp16 -> double
                                                                             // fp16*fp16 -> bf16
    {
    // Up-multiply into FP32, then convert.
    dev_mem_t<float> tmp_mem;
    tmp_mem.cuda_mem_ptr = get_rt().cuda_rt.acquire_memory<float>(C_n_rows * C_n_cols);
    gemm<do_trans_A, do_trans_B>(tmp_mem, C_n_rows, C_n_cols,
                                 A_mem, A_n_rows, A_n_cols,
                                 B_mem,
                                 alpha, beta,
                                 0, 0, C_n_rows,
                                 A_row_offset, A_col_offset, A_M_n_rows,
                                 B_row_offset, B_col_offset, B_M_n_rows);

    // Copy the elements over by manually making a proxy.
    Proxy<subview<eT2>> out_proxy(C_mem, C_row_offset, C_col_offset, C_n_rows, C_n_cols, C_M_n_rows);
    Proxy<subview<float>> tmp_proxy(tmp_mem, 0, 0, C_n_rows, C_n_cols, C_n_rows);
    copy(out_proxy, tmp_proxy);

    get_rt().cuda_rt.release_memory(tmp_mem.cuda_mem_ptr);

    return;
    }
  else if (is_bf16<eT1>::value && (!is_bf16<eT2>::value && !is_float<eT2>::value)) // bf16*bf16 -> fp16/double
    {
    // Do the multiplication into FP32, and then convert to the result.
    dev_mem_t<float> tmp_mem;
    tmp_mem.cuda_mem_ptr = get_rt().cuda_rt.acquire_memory<float>(C_n_rows * C_n_cols);
    gemm<do_trans_A, do_trans_B>(tmp_mem, C_n_rows, C_n_cols,
                                 A_mem, A_n_rows, A_n_cols,
                                 B_mem,
                                 alpha, beta,
                                 0, 0, C_n_rows,
                                 A_row_offset, A_col_offset, A_M_n_rows,
                                 B_row_offset, B_col_offset, B_M_n_rows);

    // Copy the elements over by manually making a proxy.
    Proxy<subview<eT2>> out_proxy(C_mem, C_row_offset, C_col_offset, C_n_rows, C_n_cols, C_M_n_rows);
    Proxy<subview<float>> tmp_proxy(tmp_mem, 0, 0, C_n_rows, C_n_cols, C_n_rows);
    copy(out_proxy, tmp_proxy);

    get_rt().cuda_rt.release_memory(tmp_mem.cuda_mem_ptr);

    return;
    }
  else if ((is_float<eT1>::value && !is_float<eT2>::value) || // float*float -> bf16/fp16/double
           (is_double<eT1>::value && !is_double<eT2>::value)) // double*double -> bf16/fp16/float
    {
    // Do the multiplication with the original type, then convert.
    dev_mem_t<eT1> tmp_mem;
    tmp_mem.cuda_mem_ptr = get_rt().cuda_rt.acquire_memory<eT1>(C_n_rows * C_n_cols);
    gemm<do_trans_A, do_trans_B>(tmp_mem, C_n_rows, C_n_cols,
                                 A_mem, A_n_rows, A_n_cols,
                                 B_mem,
                                 alpha, beta,
                                 0, 0, C_n_rows,
                                 A_row_offset, A_col_offset, A_M_n_rows,
                                 B_row_offset, B_col_offset, B_M_n_rows);

    // Copy the elements over by manually making a proxy.
    Proxy<subview<eT2>> out_proxy(C_mem, C_row_offset, C_col_offset, C_n_rows, C_n_cols, C_M_n_rows);
    Proxy<subview<eT1>> tmp_proxy(tmp_mem, 0, 0, C_n_rows, C_n_cols, C_n_rows);
    copy(out_proxy, tmp_proxy);

    get_rt().cuda_rt.release_memory(tmp_mem.cuda_mem_ptr);

    return;
    }

  cudaDataType_t type_in;
  if (is_fp16<eT1>::value)        { type_in = CUDA_R_16F;  }
  else if (is_bf16<eT1>::value)   { type_in = CUDA_R_16BF; }
  else if (is_float<eT1>::value)  { type_in = CUDA_R_32F;  }
  else if (is_double<eT1>::value) { type_in = CUDA_R_64F;  }
  // TODO: complex types
  else
    {
    throw std::runtime_error("cuda::gemm(): input type not supported");
    }

  cudaDataType_t type_out;
  if (is_fp16<eT2>::value)        { type_out = CUDA_R_16F;  }
  else if (is_bf16<eT2>::value)   { type_out = CUDA_R_16BF; }
  else if (is_float<eT2>::value)  { type_out = CUDA_R_32F;  }
  else if (is_double<eT2>::value) { type_out = CUDA_R_64F;  }
  // TODO: complex types
  else
    {
    throw std::runtime_error("cuda::gemm(): output type not supported");
    }

  cublasComputeType_t compute_type;
  if (is_same_type<eT1, eT2>::yes)
    {
    if (is_fp16<eT1>::value)                            { compute_type = CUBLAS_COMPUTE_16F; }
    else if (is_bf16<eT1>::value)                       { compute_type = CUBLAS_COMPUTE_32F; }
    else if (is_float<eT1>::value)                      { compute_type = CUBLAS_COMPUTE_32F; }
    else if (is_double<eT1>::value)                     { compute_type = CUBLAS_COMPUTE_64F; }
    }
  else if (is_fp16<eT1>::value && is_float<eT2>::value) { compute_type = CUBLAS_COMPUTE_32F; }
  else if (is_bf16<eT1>::value)                         { compute_type = CUBLAS_COMPUTE_32F; }

  cublasGemmAlgo_t algorithm = CUBLAS_GEMM_DEFAULT;

  const typename gemm_scalar_type<eT2>::result devAlpha = alpha;
  const typename gemm_scalar_type<eT2>::result devBeta = beta;

  cublasStatus_t result = coot_wrapper(cublasGemmEx)(
      get_rt().cuda_rt.cublas_handle,
      trans_a, trans_b,
      M, N, K,
      (const void*) &devAlpha,
      (const void*) (A_mem.cuda_mem_ptr + A_row_offset + A_col_offset * A_M_n_rows),
      type_in,
      lda,
      (const void*) (B_mem.cuda_mem_ptr + B_row_offset + B_col_offset * B_M_n_rows),
      type_in,
      ldb,
      (const void*) &devBeta,
      (void*) (C_mem.cuda_mem_ptr + C_row_offset + C_col_offset * C_M_n_rows),
      type_out,
      ldc,
      compute_type,
      algorithm);

  coot_check_cublas_error( result, "coot::cuda::gemm(): call to cublasGemmEx() failed" );
  }
