// Copyright 2024 Ryan Curtin (http://ratml.org)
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

#ifdef COOT_USE_OPENCL
#ifdef COOT_USE_CLBLAST

namespace coot
  {
  #include "bandicoot_bits/opencl/def_clblast.hpp"

  // at this stage we have prototypes for CLBlast functions; so, now make the wrapper function

  extern "C"
    {
    //
    // matrix-vector multiplication
    //



    CLBlastStatusCode wrapper_CLBlastHgemv(const CLBlastLayout layout,
                                           const CLBlastTranspose a_transpose,
                                           const size_t m,
                                           const size_t n,
                                           const cl_half alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           const cl_half beta,
                                           cl_mem y_buffer,
                                           const size_t y_offset,
                                           const size_t y_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastHgemv(layout,
                          a_transpose,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          beta,
                          y_buffer,
                          y_offset,
                          y_inc,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastSgemv(const CLBlastLayout layout,
                                           const CLBlastTranspose a_transpose,
                                           const size_t m,
                                           const size_t n,
                                           const float alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           const float beta,
                                           cl_mem y_buffer,
                                           const size_t y_offset,
                                           const size_t y_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastSgemv(layout,
                          a_transpose,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          beta,
                          y_buffer,
                          y_offset,
                          y_inc,
                          queue,
                          event);
      }




    CLBlastStatusCode wrapper_CLBlastDgemv(const CLBlastLayout layout,
                                           const CLBlastTranspose a_transpose,
                                           const size_t m,
                                           const size_t n,
                                           const double alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           const double beta,
                                           cl_mem y_buffer,
                                           const size_t y_offset,
                                           const size_t y_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastDgemv(layout,
                          a_transpose,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          beta,
                          y_buffer,
                          y_offset,
                          y_inc,
                          queue,
                          event);
      }



    //
    // matrix-matrix multiplication
    //



    CLBlastStatusCode wrapper_CLBlastHgemm(const CLBlastLayout layout,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastTranspose b_transpose,
                                           const size_t m,
                                           const size_t n,
                                           const size_t k,
                                           const cl_half alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           const cl_half beta,
                                           cl_mem c_buffer,
                                           const size_t c_offset,
                                           const size_t c_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastHgemm(layout,
                          a_transpose,
                          b_transpose,
                          m,
                          n,
                          k,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          beta,
                          c_buffer,
                          c_offset,
                          c_ld,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastSgemm(const CLBlastLayout layout,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastTranspose b_transpose,
                                           const size_t m,
                                           const size_t n,
                                           const size_t k,
                                           const float alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           const float beta,
                                           cl_mem c_buffer,
                                           const size_t c_offset,
                                           const size_t c_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastSgemm(layout,
                          a_transpose,
                          b_transpose,
                          m,
                          n,
                          k,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          beta,
                          c_buffer,
                          c_offset,
                          c_ld,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastDgemm(const CLBlastLayout layout,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastTranspose b_transpose,
                                           const size_t m,
                                           const size_t n,
                                           const size_t k,
                                           const double alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           const double beta,
                                           cl_mem c_buffer,
                                           const size_t c_offset,
                                           const size_t c_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastDgemm(layout,
                          a_transpose,
                          b_transpose,
                          m,
                          n,
                          k,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          beta,
                          c_buffer,
                          c_offset,
                          c_ld,
                          queue,
                          event);
      }



    //
    // rank-k update of symmetric matrix
    //



    CLBlastStatusCode wrapper_CLBlastHsyrk(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const size_t n,
                                           const size_t k,
                                           const cl_half alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_half beta,
                                           cl_mem c_buffer,
                                           const size_t c_offset,
                                           const size_t c_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastHsyrk(layout,
                          triangle,
                          a_transpose,
                          n,
                          k,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          beta,
                          c_buffer,
                          c_offset,
                          c_ld,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastSsyrk(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const size_t n,
                                           const size_t k,
                                           const float alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const float beta,
                                           cl_mem c_buffer,
                                           const size_t c_offset,
                                           const size_t c_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastSsyrk(layout,
                          triangle,
                          a_transpose,
                          n,
                          k,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          beta,
                          c_buffer,
                          c_offset,
                          c_ld,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastDsyrk(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const size_t n,
                                           const size_t k,
                                           const double alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const double beta,
                                           cl_mem c_buffer,
                                           const size_t c_offset,
                                           const size_t c_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastDsyrk(layout,
                          triangle,
                          a_transpose,
                          n,
                          k,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          beta,
                          c_buffer,
                          c_offset,
                          c_ld,
                          queue,
                          event);
      }



    //
    // solve a triangular system of equations
    //



    CLBlastStatusCode wrapper_CLBlastStrsm(const CLBlastLayout layout,
                                           const CLBlastSide side,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastDiagonal diagonal,
                                           const size_t m,
                                           const size_t n,
                                           const float alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastStrsm(layout,
                          side,
                          triangle,
                          a_transpose,
                          diagonal,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastDtrsm(const CLBlastLayout layout,
                                           const CLBlastSide side,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastDiagonal diagonal,
                                           const size_t m,
                                           const size_t n,
                                           const double alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastDtrsm(layout,
                          side,
                          triangle,
                          a_transpose,
                          diagonal,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          queue,
                          event);
      }



    //
    // triangular matrix-matrix multiplication
    //



    CLBlastStatusCode wrapper_CLBlastHtrmm(const CLBlastLayout layout,
                                           const CLBlastSide side,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastDiagonal diagonal,
                                           const size_t m,
                                           const size_t n,
                                           const cl_half alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastHtrmm(layout,
                          side,
                          triangle,
                          a_transpose,
                          diagonal,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastStrmm(const CLBlastLayout layout,
                                           const CLBlastSide side,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastDiagonal diagonal,
                                           const size_t m,
                                           const size_t n,
                                           const float alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastStrmm(layout,
                          side,
                          triangle,
                          a_transpose,
                          diagonal,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastDtrmm(const CLBlastLayout layout,
                                           const CLBlastSide side,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastDiagonal diagonal,
                                           const size_t m,
                                           const size_t n,
                                           const double alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           cl_mem b_buffer,
                                           const size_t b_offset,
                                           const size_t b_ld,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastDtrmm(layout,
                          side,
                          triangle,
                          a_transpose,
                          diagonal,
                          m,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          b_buffer,
                          b_offset,
                          b_ld,
                          queue,
                          event);
      }



    //
    // solve a triangular system of equations
    //



    CLBlastStatusCode wrapper_CLBlastStrsv(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastDiagonal diagonal,
                                           const size_t n,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastStrsv(layout,
                          triangle,
                          a_transpose,
                          diagonal,
                          n,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastDtrsv(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const CLBlastTranspose a_transpose,
                                           const CLBlastDiagonal diagonal,
                                           const size_t n,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastDtrsv(layout,
                          triangle,
                          a_transpose,
                          diagonal,
                          n,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          queue,
                          event);
      }



    //
    // symmetric matrix-vector multiplication
    //



    CLBlastStatusCode wrapper_CLBlastHsymv(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const size_t n,
                                           const cl_half alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           const cl_half beta,
                                           cl_mem y_buffer,
                                           const size_t y_offset,
                                           const size_t y_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastHsymv(layout,
                          triangle,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          beta,
                          y_buffer,
                          y_offset,
                          y_inc,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastSsymv(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const size_t n,
                                           const float alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           const float beta,
                                           cl_mem y_buffer,
                                           const size_t y_offset,
                                           const size_t y_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastSsymv(layout,
                          triangle,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          beta,
                          y_buffer,
                          y_offset,
                          y_inc,
                          queue,
                          event);
      }



    CLBlastStatusCode wrapper_CLBlastDsymv(const CLBlastLayout layout,
                                           const CLBlastTriangle triangle,
                                           const size_t n,
                                           const double alpha,
                                           const cl_mem a_buffer,
                                           const size_t a_offset,
                                           const size_t a_ld,
                                           const cl_mem x_buffer,
                                           const size_t x_offset,
                                           const size_t x_inc,
                                           const double beta,
                                           cl_mem y_buffer,
                                           const size_t y_offset,
                                           const size_t y_inc,
                                           cl_command_queue* queue,
                                           cl_event* event)
      {
      return CLBlastDsymv(layout,
                          triangle,
                          n,
                          alpha,
                          a_buffer,
                          a_offset,
                          a_ld,
                          x_buffer,
                          x_offset,
                          x_inc,
                          beta,
                          y_buffer,
                          y_offset,
                          y_inc,
                          queue,
                          event);
      }



    //
    // rank 2K-update of symmetric matrix
    //



    CLBlastStatusCode wrapper_CLBlastHsyr2k(const CLBlastLayout layout,
                                            const CLBlastTriangle triangle,
                                            const CLBlastTranspose ab_transpose,
                                            const size_t n,
                                            const size_t k,
                                            const cl_half alpha,
                                            const cl_mem a_buffer,
                                            const size_t a_offset,
                                            const size_t a_ld,
                                            const cl_mem b_buffer,
                                            const size_t b_offset,
                                            const size_t b_ld,
                                            const cl_half beta,
                                            cl_mem c_buffer,
                                            const size_t c_offset,
                                            const size_t c_ld,
                                            cl_command_queue* queue,
                                            cl_event* event)
      {
      return CLBlastHsyr2k(layout,
                           triangle,
                           ab_transpose,
                           n,
                           k,
                           alpha,
                           a_buffer,
                           a_offset,
                           a_ld,
                           b_buffer,
                           b_offset,
                           b_ld,
                           beta,
                           c_buffer,
                           c_offset,
                           c_ld,
                           queue,
                           event);
      }



    CLBlastStatusCode wrapper_CLBlastSsyr2k(const CLBlastLayout layout,
                                            const CLBlastTriangle triangle,
                                            const CLBlastTranspose ab_transpose,
                                            const size_t n,
                                            const size_t k,
                                            const float alpha,
                                            const cl_mem a_buffer,
                                            const size_t a_offset,
                                            const size_t a_ld,
                                            const cl_mem b_buffer,
                                            const size_t b_offset,
                                            const size_t b_ld,
                                            const float beta,
                                            cl_mem c_buffer,
                                            const size_t c_offset,
                                            const size_t c_ld,
                                            cl_command_queue* queue,
                                            cl_event* event)
      {
      return CLBlastSsyr2k(layout,
                           triangle,
                           ab_transpose,
                           n,
                           k,
                           alpha,
                           a_buffer,
                           a_offset,
                           a_ld,
                           b_buffer,
                           b_offset,
                           b_ld,
                           beta,
                           c_buffer,
                           c_offset,
                           c_ld,
                           queue,
                           event);
      }



    CLBlastStatusCode wrapper_CLBlastDsyr2k(const CLBlastLayout layout,
                                            const CLBlastTriangle triangle,
                                            const CLBlastTranspose ab_transpose,
                                            const size_t n,
                                            const size_t k,
                                            const double alpha,
                                            const cl_mem a_buffer,
                                            const size_t a_offset,
                                            const size_t a_ld,
                                            const cl_mem b_buffer,
                                            const size_t b_offset,
                                            const size_t b_ld,
                                            const double beta,
                                            cl_mem c_buffer,
                                            const size_t c_offset,
                                            const size_t c_ld,
                                            cl_command_queue* queue,
                                            cl_event* event)
      {
      return CLBlastDsyr2k(layout,
                           triangle,
                           ab_transpose,
                           n,
                           k,
                           alpha,
                           a_buffer,
                           a_offset,
                           a_ld,
                           b_buffer,
                           b_offset,
                           b_ld,
                           beta,
                           c_buffer,
                           c_offset,
                           c_ld,
                           queue,
                           event);
      }



    //
    // index of maximum absolute value in vector
    //



    CLBlastStatusCode wrapper_CLBlastiHamax(const size_t n,
                                            cl_mem imax_buffer,
                                            const size_t imax_offset,
                                            const cl_mem x_buffer,
                                            const size_t x_offset,
                                            const size_t x_inc,
                                            cl_command_queue* queue,
                                            cl_event* event)
      {
      return CLBlastiHamax(n,
                           imax_buffer,
                           imax_offset,
                           x_buffer,
                           x_offset,
                           x_inc,
                           queue,
                           event);
      }



    CLBlastStatusCode wrapper_CLBlastiSamax(const size_t n,
                                            cl_mem imax_buffer,
                                            const size_t imax_offset,
                                            const cl_mem x_buffer,
                                            const size_t x_offset,
                                            const size_t x_inc,
                                            cl_command_queue* queue,
                                            cl_event* event)
      {
      return CLBlastiSamax(n,
                           imax_buffer,
                           imax_offset,
                           x_buffer,
                           x_offset,
                           x_inc,
                           queue,
                           event);
      }



    CLBlastStatusCode wrapper_CLBlastiDamax(const size_t n,
                                            cl_mem imax_buffer,
                                            const size_t imax_offset,
                                            const cl_mem x_buffer,
                                            const size_t x_offset,
                                            const size_t x_inc,
                                            cl_command_queue* queue,
                                            cl_event* event)
      {
      return CLBlastiDamax(n,
                           imax_buffer,
                           imax_offset,
                           x_buffer,
                           x_offset,
                           x_inc,
                           queue,
                           event);
      }
    } // extern C
  } // namespace coot

#endif
#endif
