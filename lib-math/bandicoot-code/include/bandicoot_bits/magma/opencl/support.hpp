// Copyright 2017 Conrad Sanderson (http://conradsanderson.id.au)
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



inline
void
check_error(const cl_int error_code)
  {
  opencl::coot_check_cl_error(error_code, "magma_function");
  }



#if defined(COOT_USE_CLBLAST)
inline
void
check_clblast_error(const CLBlastStatusCode error_code)
  {
  opencl::coot_check_clblast_error(error_code, "magma_function");
  }
#endif



#if defined(COOT_USE_CLBLAS)
inline
void
check_clblas_error(const cl_int error_code)
  {
  opencl::coot_check_clblas_error(error_code, "magma_function");
  }
#endif



// TODO: refactor code to avoid using the following global variable
// TODO: the code below seems to only write to get_g_event(); it's never read, meaning it's not used for waiting
// This is stuffed into a singleton for now to avoid linking issues.
inline magma_event_t* get_g_event()
  {
  static magma_event_t* g_event;
  return g_event;
  }



inline cl_command_queue* magma_cl_queue_ptr(magma_queue_t& queue)
  {
  return &queue.cl;
  }



/////////////////////
// CS: adaptations for OpenCL



template<typename eT>
inline
magma_int_t
magma_malloc( dev_mem_t<eT>* ptr_ptr, size_t n_elem )
  {
  // malloc and free sometimes don't work for size=0, so allocate some minimal size
  size_t size = n_elem * sizeof(eT);
  if ( size == 0 ) { size = 16; }

  cl_int err;
  ptr_ptr->cl_mem_ptr.ptr    = coot_wrapper(clCreateBuffer)( get_rt().cl_rt.get_context(), CL_MEM_READ_WRITE, size, NULL, &err );
  ptr_ptr->cl_mem_ptr.offset = 0;

  if ( err != CL_SUCCESS )
    {
    return MAGMA_ERR_DEVICE_ALLOC;
    }
  return MAGMA_SUCCESS;
  }



template<typename eT>
inline
magma_int_t
magma_free( dev_mem_t<eT> ptr )
  {
  cl_int err = coot_wrapper(clReleaseMemObject)( ptr.cl_mem_ptr.ptr );
  if ( err != CL_SUCCESS )
    {
    return MAGMA_ERR_INVALID_PTR;
    }
  return MAGMA_SUCCESS;
  }



inline magma_int_t magma_dmalloc( dev_mem_t<double>* ptr_ptr, size_t n ) { return magma_malloc<double>( ptr_ptr, n ); }
inline magma_int_t magma_smalloc( dev_mem_t<float>*  ptr_ptr, size_t n ) { return magma_malloc<float>( ptr_ptr, n ); }



inline
magma_queue_t
magma_queue_create()
  {
  magma_queue_t result;
  get_rt().cl_rt.create_extra_cq(result);
  return result;
  }



inline
void
magma_queue_destroy(magma_queue_t queue)
  {
  get_rt().cl_rt.delete_extra_cq(queue);
  }



//
// double
//



inline
void
magma_dgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<double> dA_src, magma_int_t ldda, double* hB_dst, magma_int_t ldhb, magma_queue_t queue, magma_event_t *event)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dA_offset = dA_src.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dA_offset*sizeof(double), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(double), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueReadBufferRect)(
      queue, dA_src.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      ldda*sizeof(double), 0,
      ldhb*sizeof(double), 0,
      hB_dst, 0, NULL, event );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }



inline
void
magma_dgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<double> dA_src, magma_int_t ldda, double* hB_dst, magma_int_t ldhb, magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dA_offset = dA_src.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dA_offset*sizeof(double), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(double), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueReadBufferRect)(
      queue, dA_src.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      ldda*sizeof(double), 0,
      ldhb*sizeof(double), 0,
      hB_dst, 0, NULL, NULL );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }



inline
void
magma_dsetmatrix_async(magma_int_t m, magma_int_t n, double* hA_src, magma_int_t ldha, dev_mem_t<double> dB_dst, magma_int_t lddb, magma_queue_t queue, magma_event_t *event)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dB_offset = dB_dst.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dB_offset*sizeof(double), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(double), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueWriteBufferRect)(
      queue, dB_dst.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      lddb*sizeof(double), 0,
      ldha*sizeof(double), 0,
      hA_src, 0, NULL, event );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }



inline
void
magma_dsetmatrix_async(magma_int_t m, magma_int_t n, double* hA_src, magma_int_t ldha, dev_mem_t<double> dB_dst, magma_int_t lddb, magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dB_offset = dB_dst.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dB_offset*sizeof(double), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(double), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueWriteBufferRect)(
      queue, dB_dst.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      lddb*sizeof(double), 0,
      ldha*sizeof(double), 0,
      hA_src, 0, NULL, NULL );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }



inline
void
magma_dsetvector_async
  (
  magma_int_t n,
  double          *hx_src,                   magma_int_t incx,
  dev_mem_t<double> dy_dst, magma_int_t incy,
  magma_queue_t queue
  )
  {
  opencl::magma_dsetmatrix_async(1, n, hx_src, incx, dy_dst, incy, queue);
  }



inline
void
magma_dgetvector_async
  (
  magma_int_t n,
  dev_mem_t<double> dx_src, magma_int_t incx,
  double                *hy_dst,                   magma_int_t incy,
  magma_queue_t queue,
  const char* /* func */, const char* /* file */, int /* line */
  )
  {
  opencl::magma_dgetmatrix_async(1, n, dx_src, incx, hy_dst, incy, queue);
  }



inline
void
magma_dcopymatrix
  (
  magma_int_t m, magma_int_t n,
  dev_mem_t<double> dA_src, magma_int_t ldda,
  dev_mem_t<double> dB_dst, magma_int_t lddb,
  magma_queue_t queue
  )
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  size_t dA_offset = dA_src.cl_mem_ptr.offset;
  size_t dB_offset = dB_dst.cl_mem_ptr.offset;

  size_t src_origin[3] = { dA_offset*sizeof(double), 0, 0 };
  size_t dst_orig[3]   = { dB_offset*sizeof(double), 0, 0 };
  size_t region[3]     = { m*sizeof(double), size_t(n), 1 };
  cl_int err = coot_wrapper(clEnqueueCopyBufferRect)(
      queue, dA_src.cl_mem_ptr.ptr, dB_dst.cl_mem_ptr.ptr,
      src_origin, dst_orig, region,
      ldda*sizeof(double), 0,
      lddb*sizeof(double), 0,
      0, NULL, NULL );
  check_error( err );
  }



//
// float
//



inline
void
magma_sgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<float> dA_src, magma_int_t ldda, float* hB_dst, magma_int_t ldhb, magma_queue_t queue, magma_event_t *event)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dA_offset = dA_src.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dA_offset*sizeof(float), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(float), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueReadBufferRect)(
      queue, dA_src.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      ldda*sizeof(float), 0,
      ldhb*sizeof(float), 0,
      hB_dst, 0, NULL, event );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }



inline
void
magma_sgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<float> dA_src, magma_int_t ldda, float* hB_dst, magma_int_t ldhb, magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dA_offset = dA_src.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dA_offset*sizeof(float), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(float), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueReadBufferRect)(
      queue, dA_src.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      ldda*sizeof(float), 0,
      ldhb*sizeof(float), 0,
      hB_dst, 0, NULL, NULL );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }



inline
void
magma_ssetmatrix_async(magma_int_t m, magma_int_t n, float* hA_src, magma_int_t ldha, dev_mem_t<float> dB_dst, magma_int_t lddb, magma_queue_t queue, magma_event_t *event)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dB_offset = dB_dst.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dB_offset*sizeof(float), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(float), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueWriteBufferRect)(
      queue, dB_dst.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      lddb*sizeof(float), 0,
      ldha*sizeof(float), 0,
      hA_src, 0, NULL, event );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }


inline
void
magma_ssetmatrix_async(magma_int_t m, magma_int_t n, float* hA_src, magma_int_t ldha, dev_mem_t<float> dB_dst, magma_int_t lddb, magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dB_offset = dB_dst.cl_mem_ptr.offset;

  size_t buffer_origin[3] = { dB_offset*sizeof(float), 0, 0 };
  size_t host_orig[3]     = { 0, 0, 0 };
  size_t region[3]        = { m*sizeof(float), size_t(n), 1 };

  cl_int err = coot_wrapper(clEnqueueWriteBufferRect)(
      queue, dB_dst.cl_mem_ptr.ptr, CL_FALSE,  // non-blocking
      buffer_origin, host_orig, region,
      lddb*sizeof(float), 0,
      ldha*sizeof(float), 0,
      hA_src, 0, NULL, NULL );

  coot_wrapper(clFlush)(queue);
  check_error( err );
  }



inline
void
magma_ssetvector_async
  (
  magma_int_t n,
  float          *hx_src,                   magma_int_t incx,
  dev_mem_t<float> dy_dst, magma_int_t incy,
  magma_queue_t queue
  )
  {
  opencl::magma_ssetmatrix_async(1, n, hx_src, incx, dy_dst, incy, queue);
  }



inline
void
magma_sgetvector_async
  (
  magma_int_t n,
  dev_mem_t<float> dx_src, magma_int_t incx,
  float                *hy_dst,                   magma_int_t incy,
  magma_queue_t queue,
  const char* /* func */, const char* /* file */, int /* line */
  )
  {
  opencl::magma_sgetmatrix_async(1, n, dx_src, incx, hy_dst, incy, queue);
  }



inline
void
magma_scopymatrix
  (
  magma_int_t m, magma_int_t n,
  dev_mem_t<float> dA_src, magma_int_t ldda,
  dev_mem_t<float> dB_dst, magma_int_t lddb,
  magma_queue_t queue
  )
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  size_t dA_offset = dA_src.cl_mem_ptr.offset;
  size_t dB_offset = dB_dst.cl_mem_ptr.offset;

  size_t src_origin[3] = { dA_offset*sizeof(float), 0, 0 };
  size_t dst_orig[3]   = { dB_offset*sizeof(float), 0, 0 };
  size_t region[3]     = { m*sizeof(float), size_t(n), 1 };
  cl_int err = coot_wrapper(clEnqueueCopyBufferRect)(
      queue, dA_src.cl_mem_ptr.ptr, dB_dst.cl_mem_ptr.ptr,
      src_origin, dst_orig, region,
      ldda*sizeof(float), 0,
      lddb*sizeof(float), 0,
      0, NULL, NULL );
  check_error( err );
  }



////////////////////////////////////////////////////////////////////


inline
magma_int_t
magma_queue_sync( magma_queue_t queue )
  {
  cl_int err = coot_wrapper(clFinish)( queue );
  coot_wrapper(clFlush)( queue );
  check_error( err );
  return err;
  }


//////////////////////////////
// clBLAS and CLBlast wrappers
//////////////////////////////



#if defined(COOT_USE_CLBLAST)
inline
CLBlastTriangle
clblast_uplo_const( magma_uplo_t magma_const )
  {
  assert( magma_const >= MagmaUpper );
  assert( magma_const <= MagmaLower );

  switch (magma_const)
    {
    case MagmaUpper:  return CLBlastTriangleUpper;
    case MagmaLower:  return CLBlastTriangleLower;
    default:          return CLBlastTriangleUpper;
    }
  }


inline
CLBlastTranspose
clblast_trans_const( magma_trans_t magma_const )
  {
  assert( magma_const >= MagmaNoTrans   );
  assert( magma_const <= MagmaConjTrans );

  switch (magma_const)
    {
    case MagmaNoTrans:    return CLBlastTransposeNo;
    case MagmaTrans:      return CLBlastTransposeYes;
    case MagmaConjTrans:  return CLBlastTransposeConjugate;
    default:              return CLBlastTransposeNo;
    }
  }



inline
CLBlastSide
clblast_side_const( magma_side_t magma_const )
  {
  assert( magma_const >= MagmaLeft  );
  assert( magma_const <= MagmaRight );

  switch (magma_const)
    {
    case MagmaLeft:   return CLBlastSideLeft;
    case MagmaRight:  return CLBlastSideRight;
    default:          return CLBlastSideLeft;
    }
  }



inline
CLBlastDiagonal
clblast_diag_const( magma_diag_t magma_const )
  {
  assert( magma_const >= MagmaNonUnit );
  assert( magma_const <= MagmaUnit    );

  switch (magma_const)
    {
    case MagmaNonUnit:  return CLBlastDiagonalNonUnit;
    case MagmaUnit:     return CLBlastDiagonalUnit;
    default:            return CLBlastDiagonalNonUnit;
    }
  }
#endif



#if defined(COOT_USE_CLBLAS)
inline
clblasUplo
clblas_uplo_const ( magma_uplo_t magma_const )
  {
  assert( magma_const >= MagmaUpper );
  assert( magma_const <= MagmaLower );

  switch (magma_const)
    {
    case MagmaUpper:  return clblasUpper;
    case MagmaLower:  return clblasLower;
    default:          return clblasUpper;
    }
  }



inline
clblasTranspose
clblas_trans_const( magma_trans_t magma_const )
  {
  assert( magma_const >= MagmaNoTrans   );
  assert( magma_const <= MagmaConjTrans );

  switch (magma_const)
    {
    case MagmaNoTrans:    return clblasNoTrans;
    case MagmaTrans:      return clblasTrans;
    case MagmaConjTrans:  return clblasConjTrans;
    default:              return clblasNoTrans;
    }
  }



inline
clblasSide
clblas_side_const ( magma_side_t magma_const )
  {
  assert( magma_const >= MagmaLeft  );
  assert( magma_const <= MagmaRight );

  switch (magma_const)
    {
    case MagmaLeft:   return clblasLeft;
    case MagmaRight:  return clblasRight;
    default:          return clblasLeft;
    }
  }



inline
clblasDiag
clblas_diag_const ( magma_diag_t magma_const )
  {
  assert( magma_const >= MagmaNonUnit );
  assert( magma_const <= MagmaUnit    );

  switch (magma_const)
    {
    case MagmaNonUnit:  return clblasNonUnit;
    case MagmaUnit:     return clblasUnit;
    default:            return clblasNonUnit;
    }
  }
#endif



//
// gemv

inline
void
magma_dgemv
  (
  magma_trans_t trans, magma_int_t m, magma_int_t n,
  double alpha,
  dev_mem_t<double> dA, magma_int_t ldda,
  dev_mem_t<double> dx, magma_int_t incx,
  double beta,
  dev_mem_t<double> dy, magma_int_t incy,
  magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dx_offset = dx.cl_mem_ptr.offset;
  size_t dy_offset = dy.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    if (beta == 0.0)
      {
      // Paranoia: CLBlast doesn't seem to like it when y is not initialized to 0
      dev_mem_t<double> dy_mem;
      dy_mem.cl_mem_ptr = coot_cl_mem({ dy.cl_mem_ptr.ptr, dy_offset });
      Proxy<subview<double>> P(dy_mem, 0, 0, 1, (trans == MagmaNoTrans) ? m : n, incy);
      opencl::fill(P, 0.0, &queue.cl);
      }

    CLBlastStatusCode err = coot_wrapper(CLBlastDgemv)(
        CLBlastLayoutColMajor,
        clblast_trans_const( trans ),
        size_t(m), size_t(n),
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        magma_cl_queue_ptr(queue), get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_dgemv()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasDgemv)(
        clblasColumnMajor,
        clblas_trans_const( trans ),
        size_t(m), size_t(n),
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magma_dgemv()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



inline
void
magma_sgemv
  (
  magma_trans_t trans, magma_int_t m, magma_int_t n,
  float alpha,
  dev_mem_t<float> dA, magma_int_t ldda,
  dev_mem_t<float> dx, magma_int_t incx,
  float beta,
  dev_mem_t<float> dy, magma_int_t incy,
  magma_queue_t queue)
  {
  if (m <= 0 || n <= 0)
    return;

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dx_offset = dx.cl_mem_ptr.offset;
  size_t dy_offset = dy.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    // Paranoia: CLBlast doesn't seem to like it when y is not initialized to 0
    if (beta == 0.0)
      {
      dev_mem_t<float> dy_mem;
      dy_mem.cl_mem_ptr = coot_cl_mem({ dy.cl_mem_ptr.ptr, dy_offset });
      Proxy<subview<float>> P(dy_mem, 0, 0, 1, (trans == MagmaNoTrans) ? m : n, incy);
      opencl::fill(P, 0.0f, &queue.cl);
      }

    CLBlastStatusCode err = coot_wrapper(CLBlastSgemv)(
        CLBlastLayoutColMajor,
        clblast_trans_const( trans ),
        size_t(m), size_t(n),
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        magma_cl_queue_ptr(queue), get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_sgemv()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasSgemv)(
        clblasColumnMajor,
        clblas_trans_const( trans ),
        size_t(m), size_t(n),
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magma_sgemv()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



//
// syrk

inline
void
magma_dsyrk
  (
  magma_uplo_t uplo, magma_trans_t trans,
  magma_int_t n, magma_int_t k,
  double alpha,
  dev_mem_t<double> dA, magma_int_t ldda,
  double beta,
  dev_mem_t<double> dC, magma_int_t lddc,
  magma_queue_t queue
  )
  {
  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dC_offset = dC.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastDsyrk)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        n, k,
        alpha,
        dA.cl_mem_ptr.ptr, dA_offset, ldda,
        beta,
        dC.cl_mem_ptr.ptr, dC_offset, lddc,
        magma_cl_queue_ptr(queue), get_g_event());
    opencl::coot_check_clblast_error(err, "magma_dsyrk()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasDsyrk)(
        clblasColumnMajor,
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        n, k,
        alpha,
        dA.cl_mem_ptr.ptr, dA_offset, ldda,
        beta,
        dC.cl_mem_ptr.ptr, dC_offset, lddc,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    opencl::coot_check_clblas_error(err, "magma_dsyrk()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }


inline
void
magma_ssyrk(
    magma_uplo_t uplo, magma_trans_t trans,
    magma_int_t n, magma_int_t k,
    float alpha,
    dev_mem_t<float> dA, magma_int_t ldda,
    float beta,
    dev_mem_t<float> dC, magma_int_t lddc,
    magma_queue_t queue )
  {
  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dC_offset = dC.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastSsyrk)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        n, k,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
        beta,  dC.cl_mem_ptr.ptr, dC_offset, lddc,
        magma_cl_queue_ptr(queue), get_g_event());
    opencl::coot_check_clblast_error(err, "magma_ssyrk()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasSsyrk)(
        clblasColumnMajor,
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        n, k,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
        beta,  dC.cl_mem_ptr.ptr, dC_offset, lddc,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    opencl::coot_check_clblas_error(err, "magma_ssyrk()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



//
// trsm


inline
void
magma_dtrsm
  (
  magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag,
  magma_int_t m, magma_int_t n,
  double alpha,
  dev_mem_t<double> dA, magma_int_t ldda,
  dev_mem_t<double> dB, magma_int_t lddb,
  magma_queue_t queue
  )
  {
  if (m <= 0 || n <= 0)  { return; }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dB_offset = dB.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastDtrsm)(
        CLBlastLayoutColMajor,
        clblast_side_const( side ),
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        clblast_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_dtrsm()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasDtrsm)(
        clblasColumnMajor,
        clblas_side_const( side ),
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        clblas_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magma_dtrsm()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }


inline
void
magma_strsm(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag,
    magma_int_t m, magma_int_t n,
    float alpha,
    dev_mem_t<float> dA, magma_int_t ldda,
    dev_mem_t<float> dB, magma_int_t lddb,
    magma_queue_t queue )
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dB_offset = dB.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastStrsm)(
        CLBlastLayoutColMajor,
        clblast_side_const( side ),
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        clblast_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_strsm()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasStrsm)(
        clblasColumnMajor,
        clblas_side_const( side ),
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        clblas_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_cl_error(err, "magma_strsm()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



//
// trmm

inline
void
magma_dtrmm(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag,
    magma_int_t m, magma_int_t n,
    double alpha,
    dev_mem_t<double> dA, magma_int_t ldda,
    dev_mem_t<double> dB, magma_int_t lddb,
    magma_queue_t queue )
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dB_offset = dB.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastDtrmm)(
        CLBlastLayoutColMajor,
        clblast_side_const( side ),
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        clblast_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_dtrmm()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasDtrmm)(
        clblasColumnMajor,
        clblas_side_const( side ),
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        clblas_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magma_dtrmm()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



inline
void
magma_strmm(
    magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag,
    magma_int_t m, magma_int_t n,
    float alpha,
    dev_mem_t<float> dA, magma_int_t ldda,
    dev_mem_t<float> dB, magma_int_t lddb,
    magma_queue_t queue )
  {
  if (m <= 0 || n <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dB_offset = dB.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastStrmm)(
        CLBlastLayoutColMajor,
        clblast_side_const( side ),
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        clblast_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_strmm()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasStrmm)(
        clblasColumnMajor,
        clblas_side_const( side ),
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        clblas_diag_const( diag ),
        m, n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magma_strmm()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



// trsv
// triangular matrix vector solve



inline
void
magma_dtrsv
  (
  magma_uplo_t uplo,
  magma_trans_t transA,
  magma_diag_t diag,
  magma_int_t n,
  dev_mem_t<double> dA,
  magma_int_t ldda,
  dev_mem_t<double> dx,
  magma_int_t incx,
  magma_queue_t queue
  )
  {
  if (n <= 0)
    return;

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dx_offset = dx.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastDtrsv)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        clblast_trans_const( transA ),
        clblast_diag_const( diag ),
        n,
        dA.cl_mem_ptr.ptr, dA_offset, ldda,
        dx.cl_mem_ptr.ptr, dx_offset, incx,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_dtrsv()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    if (incx != 1)
      {
      throw std::runtime_error("magma_dtrsv() with clBLAS cannot accept incx != 1");
      }

    // clBLAS's TRSV implementation generates invalid kernels that violate the OpenCL standard!
    // See https://github.com/clMathLibraries/clBLAS/issues/341
    // So, instead, we use TRSM...
    cl_int err = coot_wrapper(clblasDtrsm)(
        clblasColumnMajor,
        clblasLeft,
        clblas_uplo_const( uplo ),
        clblas_trans_const( transA ),
        clblas_diag_const( diag ),
        n, 1, (double) 1.0,
        dA.cl_mem_ptr.ptr, dA_offset, ldda,
        dx.cl_mem_ptr.ptr, dx_offset, n,
        1,
        magma_cl_queue_ptr(queue), 0, NULL, get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magma_dtrsv()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



inline
void
magma_strsv
  (
  magma_uplo_t uplo,
  magma_trans_t transA,
  magma_diag_t diag,
  magma_int_t n,
  dev_mem_t<float> dA,
  magma_int_t ldda,
  dev_mem_t<float> dx,
  magma_int_t incx,
  magma_queue_t queue
  )
  {
  if (n <= 0)
    return;

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dx_offset = dx.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastStrsv)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        clblast_trans_const( transA ),
        clblast_diag_const( diag ),
        n,
        dA.cl_mem_ptr.ptr, dA_offset, ldda,
        dx.cl_mem_ptr.ptr, dx_offset, incx,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magma_strsv()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    if (incx != 1)
      {
      throw std::runtime_error("magma_strsv() cannot accept incx != 1");
      }

    // clBLAS's TRSV implementation generates invalid kernels that violate the OpenCL standard!
    // See https://github.com/clMathLibraries/clBLAS/issues/341
    // So, instead, we use TRSM...
    cl_int err = coot_wrapper(clblasStrsm)(
        clblasColumnMajor,
        clblasLeft,
        clblas_uplo_const( uplo ),
        clblas_trans_const( transA ),
        clblas_diag_const( diag ),
        n, 1, (float) 1.0,
        dA.cl_mem_ptr.ptr, dA_offset, ldda,
        dx.cl_mem_ptr.ptr, dx_offset, n, 1,
        magma_cl_queue_ptr(queue), 0, NULL, get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magma_strsv()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



// symv



inline
void
magmablas_ssymv_work
  (
  magma_uplo_t uplo, magma_int_t n,
  float alpha,
  dev_mem_t<float> dA, magma_int_t ldda,
  dev_mem_t<float> dx, magma_int_t incx,
  float beta,
  dev_mem_t<float> dy, magma_int_t incy,
  dev_mem_t<float> dwork, magma_int_t lwork, // unused!
  magma_queue_t queue
  )
  {
  coot_ignore(dwork);
  coot_ignore(lwork);

  if (n <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dx_offset = dx.cl_mem_ptr.offset;
  size_t dy_offset = dy.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastSsymv)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magmablas_ssymv_work()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasSsymv)(
        clblasColumnMajor,
        clblas_uplo_const( uplo ),
        n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magmablas_ssymv_work()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



inline
void
magmablas_dsymv_work
  (
  magma_uplo_t uplo, magma_int_t n,
  double alpha,
  dev_mem_t<double> dA, magma_int_t ldda,
  dev_mem_t<double> dx, magma_int_t incx,
  double beta,
  dev_mem_t<double> dy, magma_int_t incy,
  dev_mem_t<double> dwork, magma_int_t lwork,
  magma_queue_t queue
  )
  {
  coot_ignore(dwork);
  coot_ignore(lwork);

  if (n <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dx_offset = dx.cl_mem_ptr.offset;
  size_t dy_offset = dy.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastDsymv)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magmablas_dsymv_work()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasDsymv)(
        clblasColumnMajor,
        clblas_uplo_const( uplo ),
        n,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dx.cl_mem_ptr.ptr, dx_offset, incx,
        beta,  dy.cl_mem_ptr.ptr, dy_offset, incy,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magmablas_dsymv_work()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



// symmetric rank-2 update (syr2k)



inline
void
magmablas_ssyr2k
  (
  magma_uplo_t uplo, magma_trans_t trans,
  magma_int_t n, magma_int_t k,
  float alpha,
  dev_mem_t<float> dA, magma_int_t ldda,
  dev_mem_t<float> dB, magma_int_t lddb,
  float beta,
  dev_mem_t<float> dC, magma_int_t lddc,
  magma_queue_t queue
  )
  {
  if (n <= 0 || k <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dB_offset = dB.cl_mem_ptr.offset;
  size_t dC_offset = dC.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastSsyr2k)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        n, k,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        beta,  dC.cl_mem_ptr.ptr, dC_offset, lddc,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magmablas_ssyr2k()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasSsyr2k)(
        clblasColumnMajor,
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        n, k,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        beta,  dC.cl_mem_ptr.ptr, dC_offset, lddc,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magmablas_ssyr2k()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



inline
void
magmablas_dsyr2k
  (
  magma_uplo_t uplo, magma_trans_t trans,
  magma_int_t n, magma_int_t k,
  double alpha,
  dev_mem_t<double> dA, magma_int_t ldda,
  dev_mem_t<double> dB, magma_int_t lddb,
  double beta,
  dev_mem_t<double> dC, magma_int_t lddc,
  magma_queue_t queue
  )
  {
  if (n <= 0 || k <= 0)
    {
    return;
    }

  size_t dA_offset = dA.cl_mem_ptr.offset;
  size_t dB_offset = dB.cl_mem_ptr.offset;
  size_t dC_offset = dC.cl_mem_ptr.offset;

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode err = coot_wrapper(CLBlastDsyr2k)(
        CLBlastLayoutColMajor,
        clblast_uplo_const( uplo ),
        clblast_trans_const( trans ),
        n, k,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        beta,  dC.cl_mem_ptr.ptr, dC_offset, lddc,
        magma_cl_queue_ptr(queue), get_g_event());
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblast_error(err, "magmablas_dsyr2k()");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    cl_int err = coot_wrapper(clblasDsyr2k)(
        clblasColumnMajor,
        clblas_uplo_const( uplo ),
        clblas_trans_const( trans ),
        n, k,
        alpha, dA.cl_mem_ptr.ptr, dA_offset, ldda,
               dB.cl_mem_ptr.ptr, dB_offset, lddb,
        beta,  dC.cl_mem_ptr.ptr, dC_offset, lddc,
        1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    coot_wrapper(clFlush)(queue);
    opencl::coot_check_clblas_error(err, "magmablas_ssyr2k()");
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif
  }



// amax



inline
magma_int_t
magma_isamax(magma_int_t n, dev_mem_t<float> dx, magma_int_t incx, magma_queue_t queue)
  {
  if (n <= 0)
    {
    return 0;
    }

  size_t dx_offset = dx.cl_mem_ptr.offset;

  // need to initialize one GPU unsigned int to store the result...
  // TODO: refactor to allocate via runtime_t::mem_array
  coot_cl_mem out = get_rt().cl_rt.acquire_memory<unsigned int>(1);

  // runtime_t::mem_array<unsigned int> out_array(1);
  // coot_cl_mem out = out_array.memptr();

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode status = coot_wrapper(CLBlastiSamax)(n, out.ptr, 0, dx.cl_mem_ptr.ptr, dx_offset, incx, magma_cl_queue_ptr(queue), get_g_event() );
    opencl::coot_check_clblast_error(status, "coot::opencl::magma_isamax(): call to CLBlastiSamax() failed");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    // TODO: refactor to allocate via runtime_t::mem_array
    coot_cl_mem dwork = get_rt().cl_rt.acquire_memory<float>(2 * n);

    // runtime_t::mem_array<float> dwork_array(2 * n);
    // coot_cl_mem dwork = dwork_array.memptr();

    cl_int status = coot_wrapper(clblasiSamax)(n, out.ptr, 0, dx.cl_mem_ptr.ptr, dx_offset, incx, dwork.ptr, 1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    opencl::coot_check_clblas_error(status, "coot::opencl::magma_isamax(): call to clblasiSamax() failed");
    get_rt().cl_rt.release_memory(dwork);
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif

  int result = 0;
  cl_int status = coot_wrapper(clEnqueueReadBuffer)(queue, out.ptr, CL_TRUE, 0, sizeof(unsigned int), &result, 0, NULL, NULL);
  opencl::coot_check_cl_error(status, "coot::opencl::magma_isamax(): getting result from device memory failed");

  get_rt().cl_rt.release_memory(out);

  #if defined(COOT_USE_CLBLAST)
    // CLBlast returns a 0-based index, but we expect a 1-based index to return.
    result += 1;
  #endif

  return result;
  }



inline
magma_int_t
magma_idamax(magma_int_t n, dev_mem_t<double> dx, magma_int_t incx, magma_queue_t queue)
  {
  if (n <= 0)
    {
    return 0;
    }

  size_t dx_offset = dx.cl_mem_ptr.offset;

  // need to initialize one GPU unsigned int to store the result...
  // TODO: refactor to allocate via runtime_t::mem_array
  coot_cl_mem out = get_rt().cl_rt.acquire_memory<unsigned int>(1);

  // runtime_t::mem_array<unsigned int> out_array(1);
  // coot_cl_mem out = out_array.memptr();

  #if defined(COOT_USE_CLBLAST)
    {
    CLBlastStatusCode status = coot_wrapper(CLBlastiDamax)(n, out.ptr, 0, dx.cl_mem_ptr.ptr, dx_offset, incx, magma_cl_queue_ptr(queue), get_g_event() );
    opencl::coot_check_clblast_error(status, "coot::opencl::magma_idamax(): call to CLBlastiDamax() failed");
    }
  #elif defined(COOT_USE_CLBLAS)
    {
    // TODO: refactor to allocate via runtime_t::mem_array
    coot_cl_mem dwork = get_rt().cl_rt.acquire_memory<double>(2 * n);

    // runtime_t::mem_array<double> dwork_array(2 * n);
    // coot_cl_mem dwork = dwork_array.memptr();

    cl_int status = coot_wrapper(clblasiDamax)(n, out.ptr, 0, dx.cl_mem_ptr.ptr, dx_offset, incx, dwork.ptr, 1, magma_cl_queue_ptr(queue), 0, NULL, get_g_event() );
    opencl::coot_check_clblas_error(status, "coot::opencl::magma_isamax(): call to clblasiSamax() failed");
    get_rt().cl_rt.release_memory(dwork);
    }
  #else
    {
    coot_stop_runtime_error("OpenCL MAGMA decompositions require CLBlast or clBLAS support to be enabled");
    }
  #endif

  int result = 0;
  cl_int status = coot_wrapper(clEnqueueReadBuffer)(queue, out.ptr, CL_TRUE, 0, sizeof(unsigned int), &result, 0, NULL, NULL);
  opencl::coot_check_cl_error(status, "coot::opencl::magma_isamax(): getting result from device memory failed");

  get_rt().cl_rt.release_memory(out);

  #if defined(COOT_USE_CLBLAST)
    // CLBlast returns a 0-based index, but we expect a 1-based index to return.
    result += 1;
  #endif

  return result;
  }



////////////////////////////////////////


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
