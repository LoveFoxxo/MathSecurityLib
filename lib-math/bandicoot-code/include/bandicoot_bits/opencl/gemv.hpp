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



template<bool do_trans_A, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  !is_real<eT1>::value || !is_real<eT2>::value || is_bf16<eT1>::value || is_bf16<eT2>::value,
  void
  >::result
gemv(dev_mem_t<eT2> y_mem,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> x_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();
  coot_ignore(y_mem);
  coot_ignore(A_mem);
  coot_ignore(A_n_rows);
  coot_ignore(A_n_cols);
  coot_ignore(x_mem);
  coot_ignore(alpha);
  coot_ignore(beta);
  coot_ignore(y_offset);
  coot_ignore(y_mem_incr);
  coot_ignore(A_row_offset);
  coot_ignore(A_col_offset);
  coot_ignore(A_M_n_rows);
  coot_ignore(x_offset);
  coot_ignore(x_mem_incr);

  coot_stop_runtime_error("coot::opencl::gemv(): unsupported type");
  }



template<bool do_trans_A>
inline
void
gemv(dev_mem_t<float> y_mem,
     const dev_mem_t<float> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<float> x_mem,
     const float alpha,
     const float beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();

  // coot_conform_assert_blas_size(A);  // TODO: adapt this assert for size_t

  // clBLAS and clBlast take parameters as `size_t`s

  const size_t M = size_t(A_n_rows);
  const size_t N = size_t(A_n_cols);

  const size_t cl_lda = size_t(A_M_n_rows);
  const size_t cl_incx = size_t(x_mem_incr);
  const size_t cl_incy = size_t(y_mem_incr);

  const size_t cl_y_offset = y_mem.cl_mem_ptr.offset + size_t(y_offset);
  const size_t cl_A_offset = A_mem.cl_mem_ptr.offset + size_t(A_row_offset + A_col_offset * A_M_n_rows);
  const size_t cl_x_offset = x_mem.cl_mem_ptr.offset + size_t(x_offset);

  cl_command_queue queue = get_rt().cl_rt.get_cq();

  #if defined(COOT_USE_CLBLAST)
    {
    // Paranoia: make sure y is all zeros before.
    Proxy<subview<float>> P(y_mem, y_offset, 0, 1, (do_trans_A) ? N : M, y_mem_incr);
    fill(P, 0.0f);

    const CLBlastTranspose transA = (do_trans_A) ? CLBlastTransposeYes : CLBlastTransposeNo;
    CLBlastStatusCode status = coot_wrapper(CLBlastSgemv)(CLBlastLayoutColMajor,
                                                          transA,
                                                          M,
                                                          N,
                                                          alpha,
                                                          A_mem.cl_mem_ptr.ptr,
                                                          cl_A_offset,
                                                          cl_lda,
                                                          x_mem.cl_mem_ptr.ptr,
                                                          cl_x_offset,
                                                          cl_incx,
                                                          beta,
                                                          y_mem.cl_mem_ptr.ptr,
                                                          cl_y_offset,
                                                          cl_incy,
                                                          &queue,
                                                          NULL);

    coot_check_clblast_error(status, "coot::opencl::gemv(): eT = float");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    const clblasTranspose transA = (do_trans_A) ? clblasTrans : clblasNoTrans;
    cl_int status = coot_wrapper(clblasSgemv)(clblasColumnMajor,
                                              transA,
                                              M,
                                              N,
                                              alpha,
                                              A_mem.cl_mem_ptr.ptr,
                                              cl_A_offset,
                                              cl_lda,
                                              x_mem.cl_mem_ptr.ptr,
                                              cl_x_offset,
                                              cl_incx,
                                              beta,
                                              y_mem.cl_mem_ptr.ptr,
                                              cl_y_offset,
                                              cl_incy,
                                              1,
                                              &queue,
                                              0,
                                              NULL,
                                              NULL);

    coot_check_cl_error(status, "coot::opencl::gemv(): eT = float");
    }
  #else
    {
    coot_stop_runtime_error("coot::opencl::gemv(): must enable clBlast or clBLAS support");
    }
  #endif
  }



template<bool do_trans_A>
inline
void
gemv(dev_mem_t<double> y_mem,
     const dev_mem_t<double> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<double> x_mem,
     const double alpha,
     const double beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();

  // coot_conform_assert_blas_size(A); // TODO: adapt this assert for size_t

  // clBLAS and CLBlast takes parameters as `size_t`s

  const size_t M = size_t(A_n_rows);
  const size_t N = size_t(A_n_cols);

  const size_t cl_lda = size_t(A_M_n_rows);
  const size_t cl_incx = size_t(x_mem_incr);
  const size_t cl_incy = size_t(y_mem_incr);

  const size_t cl_y_offset = y_mem.cl_mem_ptr.offset + size_t(y_offset);
  const size_t cl_A_offset = A_mem.cl_mem_ptr.offset + size_t(A_row_offset + A_col_offset * A_M_n_rows);
  const size_t cl_x_offset = x_mem.cl_mem_ptr.offset + size_t(x_offset);

  cl_command_queue queue = get_rt().cl_rt.get_cq();

  #if defined(COOT_USE_CLBLAST)
    {
    // Paranoia: make sure y is all zeros before.
    Proxy<subview<double>> P(y_mem, y_offset, 0, 1, (do_trans_A) ? N : M, y_mem_incr);
    fill(P, 0.0);

    const CLBlastTranspose transA = (do_trans_A) ? CLBlastTransposeYes : CLBlastTransposeNo;
    CLBlastStatusCode status = coot_wrapper(CLBlastDgemv)(CLBlastLayoutColMajor,
                                                          transA,
                                                          M,
                                                          N,
                                                          alpha,
                                                          A_mem.cl_mem_ptr.ptr,
                                                          cl_A_offset,
                                                          cl_lda,
                                                          x_mem.cl_mem_ptr.ptr,
                                                          cl_x_offset,
                                                          cl_incx,
                                                          beta,
                                                          y_mem.cl_mem_ptr.ptr,
                                                          cl_y_offset,
                                                          cl_incy,
                                                          &queue,
                                                          NULL);

    coot_check_clblast_error(status, "coot::opencl::gemv(): eT = double");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    const clblasTranspose transA = (do_trans_A) ? clblasTrans : clblasNoTrans;
    cl_int status = coot_wrapper(clblasDgemv)(clblasColumnMajor,
                                              transA,
                                              M,
                                              N,
                                              alpha,
                                              A_mem.cl_mem_ptr.ptr,
                                              cl_A_offset,
                                              cl_lda,
                                              x_mem.cl_mem_ptr.ptr,
                                              cl_x_offset,
                                              cl_incx,
                                              beta,
                                              y_mem.cl_mem_ptr.ptr,
                                              cl_y_offset,
                                              cl_incy,
                                              1,
                                              &queue,
                                              0,
                                              NULL,
                                              NULL);

    coot_check_cl_error(status, "coot::opencl::gemv(): eT = double");
    }
  #else
    {
    coot_check_cl_error(status, "coot::opencl::gemv(): must enable clBlast or clBLAS support");
    }
  #endif
  }



template<bool do_trans_A>
inline
void
gemv(dev_mem_t<fp16> y_mem,
     const dev_mem_t<fp16> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<fp16> x_mem,
     const fp16 alpha,
     const fp16 beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();

  // coot_conform_assert_blas_size(A);  // TODO: adapt this assert for size_t

  // only CLBlast has support for fp16 multiplication
  #if defined(COOT_USE_CLBLAST)
    {
    const size_t M = size_t(A_n_rows);
    const size_t N = size_t(A_n_cols);

    // Paranoia: make sure y is all zeros before.
    Proxy<subview<fp16>> P(y_mem, y_offset, 0, 1, (do_trans_A) ? N : M, y_mem_incr);
    fill(P, (fp16) 0);

    const size_t cl_lda = size_t(A_M_n_rows);
    const size_t cl_incx = size_t(x_mem_incr);
    const size_t cl_incy = size_t(y_mem_incr);

    const size_t cl_y_offset = y_mem.cl_mem_ptr.offset + size_t(y_offset);
    const size_t cl_A_offset = A_mem.cl_mem_ptr.offset + size_t(A_row_offset + A_col_offset * A_M_n_rows);
    const size_t cl_x_offset = x_mem.cl_mem_ptr.offset + size_t(x_offset);

    cl_command_queue queue = get_rt().cl_rt.get_cq();

    const CLBlastTranspose transA = (do_trans_A) ? CLBlastTransposeYes : CLBlastTransposeNo;
    CLBlastStatusCode status = coot_wrapper(CLBlastHgemv)(CLBlastLayoutColMajor,
                                                          transA,
                                                          M,
                                                          N,
                                                          (cl_half) alpha,
                                                          A_mem.cl_mem_ptr.ptr,
                                                          cl_A_offset,
                                                          cl_lda,
                                                          x_mem.cl_mem_ptr.ptr,
                                                          cl_x_offset,
                                                          cl_incx,
                                                          (cl_half) beta,
                                                          y_mem.cl_mem_ptr.ptr,
                                                          cl_y_offset,
                                                          cl_incy,
                                                          &queue,
                                                          NULL);

    coot_check_clblast_error(status, "coot::opencl::gemv(): eT = half");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    coot_stop_runtime_error("coot::opencl::gemv(): half-precision not supported with clBLAS; switch to CLBlast instead");
    }
  #else
    {
    coot_stop_runtime_error("coot::opencl::gemv(): must enable CLBlast for half-precision support");
    }
  #endif
  }



template<bool do_trans_A, typename eT1, typename eT2>
inline
typename
enable_if2
  <
  is_real<eT1>::value && is_real<eT2>::value && !is_bf16<eT1>::value && !is_bf16<eT2>::value && is_same_type<eT1, eT2>::no,
  void
  >::result
gemv(dev_mem_t<eT2> y_mem,
     const dev_mem_t<eT1> A_mem,
     const uword A_n_rows,
     const uword A_n_cols,
     const dev_mem_t<eT1> x_mem,
     const eT1 alpha,
     const eT1 beta,
     // subview arguments
     const uword y_offset,
     const uword y_mem_incr,
     const uword A_row_offset,
     const uword A_col_offset,
     const uword A_M_n_rows,
     const uword x_offset,
     const uword x_mem_incr)
  {
  coot_debug_sigprint();

  // In this case, we have a different output type than the input type.
  // But neither clBLAS nor CLBlast support mixed-type multiplication,
  // so we have to always create a temporary matrix and then perform a conversion.

  const size_t y_n_elem = do_trans_A ? A_n_cols : A_n_rows;

  dev_mem_t<eT1> tmp_mem;
  tmp_mem.cl_mem_ptr = get_rt().cl_rt.acquire_memory<eT1>(y_n_elem);
  gemv<do_trans_A>(tmp_mem,
                   A_mem, A_n_rows, A_n_cols,
                   x_mem,
                   alpha, beta,
                   (uword) 0, (uword) 1,
                   A_row_offset, A_col_offset, A_M_n_rows,
                   x_offset, x_mem_incr);

  // Copy the elements over by manually making a proxy.
  Proxy<subview<eT2>> out_proxy(y_mem, y_offset, 0, 1, y_n_elem, y_mem_incr);
  Proxy<subview<eT1>> tmp_proxy(tmp_mem, 0, 0, 1, y_n_elem, 1);
  copy(out_proxy, tmp_proxy);

  get_rt().cl_rt.release_memory(tmp_mem.cl_mem_ptr);
  }
