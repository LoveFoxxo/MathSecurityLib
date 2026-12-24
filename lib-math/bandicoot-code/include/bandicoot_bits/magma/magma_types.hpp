// Copyright 2017 Conrad Sanderson (http://conradsanderson.id.au)
//~
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//~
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
//~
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


// -----------------------------------------------------------------------------
// Return codes
// LAPACK argument errors are < 0 but > MAGMA_ERR.
// MAGMA errors are < MAGMA_ERR.

#define MAGMA_SUCCESS               0       ///< operation was successful
#define MAGMA_ERR                  -100     ///< unspecified error
#define MAGMA_ERR_NOT_INITIALIZED  -101     ///< magma_init() was not called
#define MAGMA_ERR_REINITIALIZED    -102     // unused
#define MAGMA_ERR_NOT_SUPPORTED    -103     ///< not supported on this GPU
#define MAGMA_ERR_ILLEGAL_VALUE    -104     // unused
#define MAGMA_ERR_NOT_FOUND        -105     ///< file not found
#define MAGMA_ERR_ALLOCATION       -106     // unused
#define MAGMA_ERR_INTERNAL_LIMIT   -107     // unused
#define MAGMA_ERR_UNALLOCATED      -108     // unused
#define MAGMA_ERR_FILESYSTEM       -109     // unused
#define MAGMA_ERR_UNEXPECTED       -110     // unused
#define MAGMA_ERR_SEQUENCE_FLUSHED -111     // unused
#define MAGMA_ERR_HOST_ALLOC       -112     ///< could not malloc CPU host memory
#define MAGMA_ERR_DEVICE_ALLOC     -113     ///< could not malloc GPU device memory
#define MAGMA_ERR_CUDASTREAM       -114     // unused
#define MAGMA_ERR_INVALID_PTR      -115     ///< can't free invalid pointer
#define MAGMA_ERR_UNKNOWN          -116     ///< unspecified error
#define MAGMA_ERR_NOT_IMPLEMENTED  -117     ///< not implemented yet
#define MAGMA_ERR_NAN              -118     ///< NaN (not-a-number) detected


#define MagmaUpperStr         "Upper"
#define MagmaLowerStr         "Lower"
#define MagmaFullStr          "Full"

#define MagmaNonUnitStr       "NonUnit"
#define MagmaUnitStr          "Unit"

#define MagmaForwardStr       "Forward"
#define MagmaBackwardStr      "Backward"

#define MagmaColumnwiseStr    "Columnwise"
#define MagmaRowwiseStr       "Rowwise"

typedef enum {
    MagmaUpper         = 121,
    MagmaLower         = 122,
    MagmaFull          = 123,  /* lascl, laset */
    MagmaHessenberg    = 124   /* lascl */
} magma_uplo_t;

typedef magma_uplo_t magma_type_t;  /* lascl */

typedef enum {
    MagmaLeft          = 141,
    MagmaRight         = 142,
    MagmaBothSides     = 143   /* trevc */
} magma_side_t;

typedef enum {
    MagmaNoTrans       = 111,
    MagmaTrans         = 112,
    MagmaConjTrans     = 113,
    Magma_ConjTrans    = MagmaConjTrans
} magma_trans_t;

typedef enum {
    MagmaNonUnit       = 131,
    MagmaUnit          = 132
} magma_diag_t;

typedef enum {
    MagmaOneNorm       = 171,  /* lange, lanhe */
    MagmaRealOneNorm   = 172,
    MagmaTwoNorm       = 173,
    MagmaFrobeniusNorm = 174,
    MagmaInfNorm       = 175,
    MagmaRealInfNorm   = 176,
    MagmaMaxNorm       = 177,
    MagmaRealMaxNorm   = 178
} magma_norm_t;

typedef enum {
    MagmaNoVec         = 301,  /* geev, syev, gesvd */
    MagmaVec           = 302,  /* geev, syev */
    MagmaIVec          = 303,  /* stedc */
    MagmaAllVec        = 304,  /* gesvd, trevc */
    MagmaSomeVec       = 305,  /* gesvd, trevc */
    MagmaOverwriteVec  = 306,  /* gesvd */
    MagmaBacktransVec  = 307   /* trevc */
} magma_vec_t;

typedef enum {
    MagmaForward       = 391,  /* larfb */
    MagmaBackward      = 392
} magma_direct_t;

typedef enum {
    MagmaRangeAll      = 311,  /* syevx, etc. */
    MagmaRangeV        = 312,
    MagmaRangeI        = 313
} magma_range_t;

typedef enum {
    MagmaQ             = 322,  /* unmbr, ungbr */
    MagmaP             = 323
} magma_vect_t;

typedef enum {
    MagmaColumnwise    = 401,  /* larfb */
    MagmaRowwise       = 402
} magma_storev_t;

// NOTE: this is not the same as how MAGMA defines things!
// However, this makes it a million times easier to support BLAS libraries with integers of different widths.
typedef blas_int magma_int_t;



#if defined(COOT_USE_OPENCL)
  typedef cl_event     magma_event_t;
  typedef cl_device_id magma_device_t;
#else
  typedef void*        magma_event_t;
  typedef void*        magma_device_t;
#endif



struct magma_queue_t
  {
  #if defined(COOT_USE_OPENCL)
  cl_command_queue cl;

  inline operator cl_command_queue() const { return cl; }
  inline operator cl_command_queue&()      { return cl; }
  #endif
  };



/// For integers x >= 0, y > 0, returns ceil( x/y ).
/// For x == 0, this is 0.
inline magma_int_t magma_ceildiv(magma_int_t x, magma_int_t y)
  {
  return (x + y - 1) / y;
  }



/// For integers x >= 0, y > 0, returns x rounded up to multiple of y.
/// That is, ceil(x/y)*y.
/// For x == 0, this is 0.
/// This implementation does not assume y is a power of 2.
inline magma_int_t magma_roundup(magma_int_t x, magma_int_t y)
  {
  return magma_ceildiv(x, y) * y;
  }



// Forward declarations of the backend dispatchers.

inline magma_queue_t magma_queue_create();
inline void          magma_queue_destroy(magma_queue_t queue);
inline magma_int_t   magma_queue_sync(magma_queue_t queue);

inline magma_int_t magma_smalloc(dev_mem_t<float>*  p, size_t n);
inline magma_int_t magma_dmalloc(dev_mem_t<double>* p, size_t n);
template<typename eT> inline magma_int_t magma_free(dev_mem_t<eT> ptr);

inline void magma_ssyrk(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, float  beta, dev_mem_t<float>  dC, magma_int_t lddc, magma_queue_t queue);
inline void magma_dsyrk(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, double alpha, dev_mem_t<double> dA, magma_int_t ldda, double beta, dev_mem_t<double> dC, magma_int_t lddc, magma_queue_t queue);
inline void magma_strsm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, float  alpha, dev_mem_t<float>  dA, magma_int_t ldda, dev_mem_t<float>  dB, magma_int_t lddb, magma_queue_t queue);
inline void magma_dtrsm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t queue);
inline void magma_strmm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, magma_queue_t q);
inline void magma_dtrmm(magma_side_t side, magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q);
inline void magma_sgemv(magma_trans_t trans, magma_int_t m, magma_int_t n, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dx, magma_int_t incx, float beta, dev_mem_t<float> dy, magma_int_t incy, magma_queue_t q);
inline void magma_dgemv(magma_trans_t trans, magma_int_t m, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, double beta, dev_mem_t<double> dy, magma_int_t incy, magma_queue_t q);
inline void magma_strsv(magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dx, magma_int_t incx, magma_queue_t q);
inline void magma_dtrsv(magma_uplo_t uplo, magma_trans_t trans, magma_diag_t diag, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, magma_queue_t q);
inline void magma_scopymatrix(magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, magma_queue_t q);
inline void magma_dcopymatrix(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t q);
inline void magma_sgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, float* hB, magma_int_t ldhb, magma_queue_t queue);
inline void magma_dgetmatrix_async(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, double* hB, magma_int_t ldhb, magma_queue_t queue);
inline void magma_ssetmatrix_async(magma_int_t m, magma_int_t n, float* hA, magma_int_t ldha, dev_mem_t<float> dB, magma_int_t lddb, magma_queue_t queue);
inline void magma_dsetmatrix_async(magma_int_t m, magma_int_t n, double* hA, magma_int_t ldha, dev_mem_t<double> dB, magma_int_t lddb, magma_queue_t queue);
inline void magma_ssetvector_async(magma_int_t n, float* hx, magma_int_t incx, dev_mem_t<float> dy, magma_int_t incy, magma_queue_t queue);
inline void magma_dsetvector_async(magma_int_t n, double* hx, magma_int_t incx, dev_mem_t<double> dy, magma_int_t incy, magma_queue_t queue);

inline void magmablas_stranspose(magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dAT, magma_int_t lddat, magma_queue_t queue);
inline void magmablas_dtranspose(magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dAT, magma_int_t lddat, magma_queue_t queue);
inline void magmablas_stranspose_inplace(magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue);
inline void magmablas_dtranspose_inplace(magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue);
inline void magmablas_slaswp(magma_int_t n, dev_mem_t<float> dAT, magma_int_t ldda, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue);
inline void magmablas_dlaswp(magma_int_t n, dev_mem_t<double> dAT, magma_int_t ldda, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue);
inline void magmablas_slaswpx(magma_int_t n, dev_mem_t<float> dA, magma_int_t ldx, magma_int_t ldy, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue);
inline void magmablas_dlaswpx(magma_int_t n, dev_mem_t<double> dA, magma_int_t ldx, magma_int_t ldy, magma_int_t k1, magma_int_t k2, const magma_int_t* ipiv, magma_int_t inci, magma_queue_t queue);
inline void magmablas_slaset(magma_uplo_t uplo, magma_int_t m, magma_int_t n, float offdiag, float diag, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue);
inline void magmablas_dlaset(magma_uplo_t uplo, magma_int_t m, magma_int_t n, double offdiag, double diag, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue);
inline void magmablas_slaset_band(magma_uplo_t uplo, magma_int_t m, magma_int_t n, magma_int_t k, float offdiag, float diag, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue);
inline void magmablas_dlaset_band(magma_uplo_t uplo, magma_int_t m, magma_int_t n, magma_int_t k, double offdiag, double diag, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue);
inline void magmablas_slascl(magma_type_t type, magma_int_t kl, magma_int_t ku, float cfrom, float cto, magma_int_t m, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, magma_queue_t queue, magma_int_t *info);
inline void magmablas_dlascl(magma_type_t type, magma_int_t kl, magma_int_t ku, double cfrom, double cto, magma_int_t m, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, magma_queue_t queue, magma_int_t *info);
inline float magmablas_slansy(magma_norm_t norm, magma_uplo_t uplo, magma_int_t n, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dwork, magma_int_t lddwork, magma_queue_t queue);
inline double magmablas_dlansy(magma_norm_t norm, magma_uplo_t uplo, magma_int_t n, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dwork, magma_int_t lddwork, magma_queue_t queue);
inline void magmablas_ssyr2k(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dB, magma_int_t lddb, float beta, dev_mem_t<float> dC, magma_int_t lddc, magma_queue_t queue);
inline void magmablas_dsyr2k(magma_uplo_t uplo, magma_trans_t trans, magma_int_t n, magma_int_t k, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dB, magma_int_t lddb, double beta, dev_mem_t<double> dC, magma_int_t lddc, magma_queue_t queue);
inline void magmablas_ssymv_work(magma_uplo_t uplo, magma_int_t n, float alpha, dev_mem_t<float> dA, magma_int_t ldda, dev_mem_t<float> dx, magma_int_t incx, float beta, dev_mem_t<float> dy, magma_int_t incy, dev_mem_t<float> dwork, magma_int_t lwork, magma_queue_t queue);
inline void magmablas_dsymv_work(magma_uplo_t uplo, magma_int_t n, double alpha, dev_mem_t<double> dA, magma_int_t ldda, dev_mem_t<double> dx, magma_int_t incx, double beta, dev_mem_t<double> dy, magma_int_t incy, dev_mem_t<double> dwork, magma_int_t lwork, magma_queue_t queue);
