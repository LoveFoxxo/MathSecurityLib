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



template<bool do_trans_A, bool do_trans_B>
inline
void
gemm(dev_mem_t<float> C_mem,
     const uword C_n_rows,
     const uword C_n_cols,
     const dev_mem_t<float> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<float> B_mem,
     const float alpha,
     const float beta,
     // subview arguments
     const uword C_row_offset,
     const uword C_col_offset,
     const uword C_M_n_rows,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword B_row_offset,
     const uword B_col_offset,
     const uword B_M_n_rows,
     const cl_command_queue queue_in = NULL)
  {
  coot_debug_sigprint();

  // coot_conform_assert_blas_size(A,B);  // TODO: adapt this assert for size_t

  const size_t M = size_t(C_n_rows);
  const size_t N = size_t(C_n_cols);
  const size_t K = (do_trans_A) ? size_t(A_n_rows) : size_t(A_n_cols);

  const size_t lda = size_t(A_M_n_rows);
  const size_t ldb = size_t(B_M_n_rows);
  const size_t ldc = size_t(C_M_n_rows);

  const size_t A_mem_offset = A_mem.cl_mem_ptr.offset + A_row_offset + A_col_offset * A_M_n_rows;
  const size_t B_mem_offset = B_mem.cl_mem_ptr.offset + B_row_offset + B_col_offset * B_M_n_rows;
  const size_t C_mem_offset = C_mem.cl_mem_ptr.offset + C_row_offset + C_col_offset * C_M_n_rows;

  cl_command_queue queue = (queue_in != NULL) ? queue_in : get_rt().cl_rt.get_cq();

  #if defined(COOT_USE_CLBLAST)
    {

    // Paranoia: CLBlast doesn't seem to like it when C is not initialized to 0.
    // Only needed when beta == 0 (where C might be uninitialized).
    if (beta == float(0))
      {
      Proxy<subview<float>> P(C_mem, C_row_offset, C_col_offset, M, N, C_M_n_rows);
      fill(P, 0.0f, &queue);
      }

    const CLBlastTranspose transA = (do_trans_A) ? CLBlastTransposeYes : CLBlastTransposeNo;
    const CLBlastTranspose transB = (do_trans_B) ? CLBlastTransposeYes : CLBlastTransposeNo;

    CLBlastStatusCode status = coot_wrapper(CLBlastSgemm)(CLBlastLayoutColMajor,
                                                          transA,
                                                          transB,
                                                          M,
                                                          N,
                                                          K,
                                                          alpha,
                                                          A_mem.cl_mem_ptr.ptr,
                                                          A_mem_offset,
                                                          lda,
                                                          B_mem.cl_mem_ptr.ptr,
                                                          B_mem_offset,
                                                          ldb,
                                                          beta,
                                                          C_mem.cl_mem_ptr.ptr,
                                                          C_mem_offset,
                                                          ldc,
                                                          &queue,
                                                          NULL);

    coot_check_clblast_error(status, "coot::opencl::gemm(): eT = float");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    const clblasTranspose transA = (do_trans_A) ? clblasTrans : clblasNoTrans;
    const clblasTranspose transB = (do_trans_B) ? clblasTrans : clblasNoTrans;

    cl_int status = coot_wrapper(clblasSgemm)(clblasColumnMajor,
                                              transA,
                                              transB,
                                              M,
                                              N,
                                              K,
                                              alpha,
                                              A_mem.cl_mem_ptr.ptr,
                                              A_mem_offset,
                                              lda,
                                              B_mem.cl_mem_ptr.ptr,
                                              B_mem_offset,
                                              ldb,
                                              beta,
                                              C_mem.cl_mem_ptr.ptr,
                                              C_mem_offset,
                                              ldc,
                                              1,
                                              &queue,
                                              0,
                                              NULL,
                                              NULL);

    coot_check_cl_error(status, "coot::opencl::gemm(): eT = float");
    }
  #else
    {
    coot_stop_runtime_error("coot::opencl::gemm(): must enable clBlast or clBLAS support");
    }
  #endif
  }



template<bool do_trans_A, bool do_trans_B>
inline
void
gemm(dev_mem_t<double> C_mem,
     const uword C_n_rows,
     const uword C_n_cols,
     const dev_mem_t<double> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<double> B_mem,
     const double alpha,
     const double beta,
     // subview arguments
     const uword C_row_offset,
     const uword C_col_offset,
     const uword C_M_n_rows,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword B_row_offset,
     const uword B_col_offset,
     const uword B_M_n_rows,
     const cl_command_queue queue_in = NULL)
  {
  coot_debug_sigprint();

  // coot_conform_assert_blas_size(A,B);  // TODO: adapt this assert for size_t

  const size_t M = size_t(C_n_rows);
  const size_t N = size_t(C_n_cols);
  const size_t K = (do_trans_A) ? size_t(A_n_rows) : size_t(A_n_cols);

  const size_t lda = size_t(A_M_n_rows);
  const size_t ldb = size_t(B_M_n_rows);
  const size_t ldc = size_t(C_M_n_rows);

  const size_t A_mem_offset = A_mem.cl_mem_ptr.offset + A_row_offset + A_col_offset * A_M_n_rows;
  const size_t B_mem_offset = B_mem.cl_mem_ptr.offset + B_row_offset + B_col_offset * B_M_n_rows;
  const size_t C_mem_offset = C_mem.cl_mem_ptr.offset + C_row_offset + C_col_offset * C_M_n_rows;

  cl_command_queue queue = (queue_in != NULL) ? queue_in : get_rt().cl_rt.get_cq();

  #if defined(COOT_USE_CLBLAST)
    {
    // Paranoia: CLBlast doesn't seem to like it when C is not initialized to 0.
    // Only needed when beta == 0 (where C might be uninitialized).
    if (beta == double(0))
      {
      Proxy<subview<double>> P(C_mem, C_row_offset, C_col_offset, M, N, C_M_n_rows);
      fill(P, 0.0, &queue);
      }

    const CLBlastTranspose transA = (do_trans_A) ? CLBlastTransposeYes : CLBlastTransposeNo;
    const CLBlastTranspose transB = (do_trans_B) ? CLBlastTransposeYes : CLBlastTransposeNo;

    CLBlastStatusCode status = coot_wrapper(CLBlastDgemm)(CLBlastLayoutColMajor,
                                                          transA,
                                                          transB,
                                                          M,
                                                          N,
                                                          K,
                                                          alpha,
                                                          A_mem.cl_mem_ptr.ptr,
                                                          A_mem_offset,
                                                          lda,
                                                          B_mem.cl_mem_ptr.ptr,
                                                          B_mem_offset,
                                                          ldb,
                                                          beta,
                                                          C_mem.cl_mem_ptr.ptr,
                                                          C_mem_offset,
                                                          ldc,
                                                          &queue,
                                                          NULL);

    coot_check_clblast_error(status, "coot::opencl::gemm(): eT = float");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    const clblasTranspose transA = (do_trans_A) ? clblasTrans : clblasNoTrans;
    const clblasTranspose transB = (do_trans_B) ? clblasTrans : clblasNoTrans;

    cl_int status = coot_wrapper(clblasDgemm)(clblasColumnMajor,
                                              transA,
                                              transB,
                                              M,
                                              N,
                                              K,
                                              alpha,
                                              A_mem.cl_mem_ptr.ptr,
                                              A_mem_offset,
                                              lda,
                                              B_mem.cl_mem_ptr.ptr,
                                              B_mem_offset,
                                              ldb,
                                              beta,
                                              C_mem.cl_mem_ptr.ptr,
                                              C_mem_offset,
                                              ldc,
                                              1,
                                              &queue,
                                              0,
                                              NULL,
                                              NULL);


    coot_check_cl_error(status, "coot::opencl::gemm(): eT = double");
    }
  #else
    {
    coot_stop_runtime_error("coot::opencl::gemm(): must enable clBlast or clBLAS support");
    }
  #endif
  }



template<bool do_trans_A, bool do_trans_B>
inline
void
gemm(dev_mem_t<fp16> C_mem,
     const uword C_n_rows,
     const uword C_n_cols,
     const dev_mem_t<fp16> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<fp16> B_mem,
     const fp16& alpha,
     const fp16& beta,
     // subview arguments
     const uword C_row_offset,
     const uword C_col_offset,
     const uword C_M_n_rows,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword B_row_offset,
     const uword B_col_offset,
     const uword B_M_n_rows,
     const cl_command_queue queue_in = NULL)
  {
  coot_debug_sigprint();

  // Only CLBlast has support for half-precision GEMM.

  #if defined(COOT_USE_CLBLAST)
    {
    const size_t M = size_t(C_n_rows);
    const size_t N = size_t(C_n_cols);
    const size_t K = (do_trans_A) ? size_t(A_n_rows) : size_t(A_n_cols);

    const size_t lda = size_t(A_M_n_rows);
    const size_t ldb = size_t(B_M_n_rows);
    const size_t ldc = size_t(C_M_n_rows);

    const size_t A_mem_offset = A_mem.cl_mem_ptr.offset + A_row_offset + A_col_offset * A_M_n_rows;
    const size_t B_mem_offset = B_mem.cl_mem_ptr.offset + B_row_offset + B_col_offset * B_M_n_rows;
    const size_t C_mem_offset = C_mem.cl_mem_ptr.offset + C_row_offset + C_col_offset * C_M_n_rows;

    cl_command_queue queue = (queue_in != NULL) ? queue_in : get_rt().cl_rt.get_cq();

    // Paranoia: CLBlast doesn't seem to like it when C is not initialized to 0.
    // Only needed when beta == 0 (where C might be uninitialized).
    if (beta == fp16(0))
      {
      Proxy<subview<fp16>> P(C_mem, C_row_offset, C_col_offset, M, N, C_M_n_rows);
      fill(P, (fp16) 0, &queue);
      }

    const CLBlastTranspose transA = (do_trans_A) ? CLBlastTransposeYes : CLBlastTransposeNo;
    const CLBlastTranspose transB = (do_trans_B) ? CLBlastTransposeYes : CLBlastTransposeNo;

    CLBlastStatusCode status = coot_wrapper(CLBlastHgemm)(CLBlastLayoutColMajor,
                                                          transA,
                                                          transB,
                                                          M,
                                                          N,
                                                          K,
                                                          (cl_half) alpha,
                                                          A_mem.cl_mem_ptr.ptr,
                                                          A_mem_offset,
                                                          lda,
                                                          B_mem.cl_mem_ptr.ptr,
                                                          B_mem_offset,
                                                          ldb,
                                                          (cl_half) beta,
                                                          C_mem.cl_mem_ptr.ptr,
                                                          C_mem_offset,
                                                          ldc,
                                                          &queue,
                                                          NULL);

    coot_check_clblast_error(status, "coot::opencl::gemm(): eT = float");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    coot_stop_runtime_error("coot::opencl::gemm(): half-precision not supported with clBLAS; switch to CLBlast instead");
    }
  #else
    {
    coot_stop_runtime_error("coot::opencl::gemm(): must enable CLBlast for half-precision support");
    }
  #endif
  }



template<bool do_trans_A, bool do_trans_B, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  !is_real<eT1>::value || !is_real<eT2>::value || is_bf16<eT1>::value || is_bf16<eT2>::value,
  void
  >::result
gemm(dev_mem_t<eT2> C_mem,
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
     const uword B_M_n_rows,
     const cl_command_queue queue_in = NULL)
  {
  coot_debug_sigprint();
  coot_ignore(C_mem);
  coot_ignore(C_n_rows);
  coot_ignore(C_n_cols);
  coot_ignore(A_mem);
  coot_ignore(A_n_rows);
  coot_ignore(A_n_cols);
  coot_ignore(B_mem);
  coot_ignore(alpha);
  coot_ignore(beta);
  coot_ignore(C_row_offset);
  coot_ignore(C_col_offset);
  coot_ignore(C_M_n_rows);
  coot_ignore(A_row_offset);
  coot_ignore(A_col_offset);
  coot_ignore(A_M_n_rows);
  coot_ignore(B_row_offset);
  coot_ignore(B_col_offset);
  coot_ignore(B_M_n_rows);
  coot_ignore(queue_in);

  coot_stop_runtime_error("coot::opencl::gemm(): unsupported type");
  }



template<bool do_trans_A, bool do_trans_B, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  is_real<eT1>::value && is_real<eT2>::value && !is_bf16<eT1>::value && !is_bf16<eT2>::value && is_same_type<eT1, eT2>::no,
  void
  >::result
gemm(dev_mem_t<eT2> C_mem,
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
     const uword B_M_n_rows,
     const cl_command_queue queue_in = NULL)
  {
  coot_debug_sigprint();

  // In this case, we have a different output type than the input type.
  // But neither clBLAS nor CLBlast support mixed-type multiplication,
  // so we have to always create a temporary matrix and then perform a conversion.

  dev_mem_t<eT1> tmp_mem;
  tmp_mem.cl_mem_ptr = get_rt().cl_rt.acquire_memory<eT1>(C_n_rows * C_n_cols);
  gemm<do_trans_A, do_trans_B>(tmp_mem, C_n_rows, C_n_cols,
                               A_mem, A_n_rows, A_n_cols,
                               B_mem,
                               alpha, beta,
                               (uword) 0, (uword) 0, C_n_rows,
                               A_row_offset, A_col_offset, A_M_n_rows,
                               B_row_offset, B_col_offset, B_M_n_rows,
                               queue_in);

  // Copy the elements over by manually making a proxy.
  Proxy<subview<eT2>> out_proxy(C_mem, C_row_offset, C_col_offset, C_n_rows, C_n_cols, C_M_n_rows);
  Proxy<subview<eT1>> tmp_proxy(tmp_mem, 0, 0, C_n_rows, C_n_cols, C_n_rows);
  copy(out_proxy, tmp_proxy);

  get_rt().cl_rt.release_memory(tmp_mem.cl_mem_ptr);
  }
