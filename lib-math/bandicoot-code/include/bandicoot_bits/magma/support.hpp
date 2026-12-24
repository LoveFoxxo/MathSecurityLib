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



// Forward declaration required for some functionality.


inline
magma_int_t
magma_malloc_cpu( void** ptrPtr, size_t size )
{
    if ( size == 0 )  { size = 16; }

    *ptrPtr = malloc( size );
    if ( *ptrPtr == NULL ) {
        return MAGMA_ERR_HOST_ALLOC;
    }
    return MAGMA_SUCCESS;
}


//inline magma_int_t magma_dmalloc_pinned( double **ptr_ptr, size_t n ) { return magma_malloc_pinned( (void**) ptr_ptr, n*sizeof(double)             ); }
inline magma_int_t magma_dmalloc_pinned( double **ptr_ptr, size_t n ) { return magma_malloc_cpu( (void**) ptr_ptr, n*sizeof(double) ); }
inline magma_int_t magma_smalloc_pinned( float  **ptr_ptr, size_t n ) { return magma_malloc_cpu( (void**) ptr_ptr, n*sizeof(float)  ); }
inline magma_int_t magma_imalloc_pinned( int    **ptr_ptr, size_t n ) { return magma_malloc_cpu( (void**) ptr_ptr, n*sizeof(int)  ); }

inline magma_int_t magma_free_pinned( void* ptr )  { free( ptr ); return MAGMA_SUCCESS; }

inline magma_int_t magma_dmalloc_cpu( double** ptr_ptr, size_t n ) { return magma_malloc_cpu( (void**) ptr_ptr, n*sizeof(double) ); }
inline magma_int_t magma_smalloc_cpu( float**  ptr_ptr, size_t n ) { return magma_malloc_cpu( (void**) ptr_ptr, n*sizeof(float)  ); }
inline magma_int_t magma_imalloc_cpu( int**    ptr_ptr, size_t n ) { return magma_malloc_cpu( (void**) ptr_ptr, n*sizeof(int)    ); }

inline magma_int_t magma_free_cpu( void* ptr ) { free( ptr ); return MAGMA_SUCCESS; }



// This deals with a subtle bug with returning lwork as a float.
// If lwork > 2**24, then it will get rounded as a float;
// we need to ensure it is rounded up instead of down,
// by multiplying by 1.+eps in Double precision:
inline
double
magma_dmake_lwork( magma_int_t lwork )
  {
  return double(lwork);
  }



inline
float
magma_smake_lwork( magma_int_t lwork )
  {
  double one_eps = 1. + Datum<double>::eps;
  return float(lwork * one_eps);
  }




///////////////////////////
// LAPACK interface related

inline
const char*
lapack_trans_const(magma_trans_t magma_const)
  {
  switch (magma_const)
    {
    case MagmaNoTrans:   return "No transpose";
    case MagmaTrans:     return "Transpose";
    case MagmaConjTrans: return "Conjugate transpose";
    default:             return "?";
    }
  }



inline
const char*
lapack_uplo_const(magma_uplo_t magma_const)
  {
  switch (magma_const)
    {
    case MagmaUpper: return "Upper";
    case MagmaLower: return "Lower";
    case MagmaFull:  return "General";
    default:         return "?";
    }
  }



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



inline
const char*
lapack_side_const(magma_side_t magma_const)
  {
  switch (magma_const)
    {
    case MagmaLeft:      return "Left";
    case MagmaRight:     return "Right";
    case MagmaBothSides: return "Both";
    default:             return "?";
    }
  }



inline
const char*
lapack_vec_const(magma_vec_t magma_const)
  {
  switch (magma_const)
    {
    case MagmaNoVec:        return "No vectors";
    case MagmaVec:          return "Vectors";
    case MagmaIVec:         return "I";
    case MagmaAllVec:       return "All";
    case MagmaSomeVec:      return "Some";
    case MagmaOverwriteVec: return "Overwrite";
    default:                return "?";
    }
  }



// dot products



inline
float
magma_cblas_sdot
  (
  magma_int_t n,
  const float *x, magma_int_t incx,
  const float *y, magma_int_t incy
  )
  {
  // after too many issues with MKL and other BLAS, just write our own dot product!
  float value = 0.0;
  magma_int_t i;
  if ( incx == 1 && incy == 1 )
    {
    for( i=0; i < n; ++i )
      {
      value = value + x[i] * y[i];
      }
    }
  else
    {
    magma_int_t ix=0, iy=0;
    if ( incx < 0 ) { ix = (-n + 1)*incx; }
    if ( incy < 0 ) { iy = (-n + 1)*incy; }
    for( i=0; i < n; ++i )
      {
      value = value + x[ix] * y[iy];
      ix += incx;
      iy += incy;
      }
    }

  return value;
  }



inline
double
magma_cblas_ddot
  (
  magma_int_t n,
  const double *x, magma_int_t incx,
  const double *y, magma_int_t incy
  )
  {
  // after too many issues with MKL and other BLAS, just write our own dot product!
  double value = 0.0;
  magma_int_t i;
  if ( incx == 1 && incy == 1 )
    {
    for( i=0; i < n; ++i )
      {
      value = value + x[i] * y[i];
      }
    }
  else
    {
    magma_int_t ix=0, iy=0;
    if ( incx < 0 ) { ix = (-n + 1)*incx; }
    if ( incy < 0 ) { iy = (-n + 1)*incy; }
    for( i=0; i < n; ++i )
      {
      value = value + x[ix] * y[iy];
      ix += incx;
      iy += incy;
      }
    }

  return value;
  }



// nrm2



inline
float
magma_cblas_snrm2
  (
  magma_int_t n,
  const float *x,
  magma_int_t incx
  )
  {
  if (n <= 0 || incx <= 0)
    {
    return 0;
    }
  else
    {
    float scale = 0;
    float ssq   = 1;
    // the following loop is equivalent to this call to the lapack
    // auxiliary routine:
    // call zlassq( n, x, incx, scale, ssq )
    for( magma_int_t ix=0; ix < 1 + (n-1)*incx; ix += incx )
      {
      if ( x[ix] != 0 )
        {
        float temp = fabs( x[ix] );
        if (scale < temp)
          {
          ssq = 1 + ssq * (scale/temp) * (scale/temp);
          scale = temp;
          }
        else
          {
          ssq += (temp/scale) * (temp/scale);
          }
        }
      }

    return scale * std::sqrt(ssq);
    }
  }



inline
double
magma_cblas_dnrm2
  (
  magma_int_t n,
  const double *x,
  magma_int_t incx
  )
  {
  if (n <= 0 || incx <= 0)
    {
    return 0;
    }
  else
    {
    double scale = 0;
    double ssq   = 1;
    // the following loop is equivalent to this call to the lapack
    // auxiliary routine:
    // call zlassq( n, x, incx, scale, ssq )
    for( magma_int_t ix=0; ix < 1 + (n-1)*incx; ix += incx )
      {
      if ( x[ix] != 0 )
        {
        double temp = fabs( x[ix] );
        if (scale < temp)
          {
          ssq = 1 + ssq * (scale/temp) * (scale/temp);
          scale = temp;
          }
        else
          {
          ssq += (temp/scale) * (temp/scale);
          }
        }
      }

    return scale * std::sqrt(ssq);
    }
  }



inline
magma_int_t
magma_get_smlsize_divideconquer()
  {
  return 128;
  }
