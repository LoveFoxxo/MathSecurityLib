// Copyright 2023 Ryan Curtin (http://www.ratml.org)
// Copyright 2026 Marcus Edel (http://www.kurg.org/)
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
// clMAGMA 1.3 (2014-11-14).
// clMAGMA 1.3 is distributed under a 3-clause BSD license as follows:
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



// tile M-by-N matrix with ceil(M/NB) by ceil(N/NB) tiles sized NB-by-NB.
// uses NX-by-NY threads, where NB/NX, NB/NY, NX/NY evenly.
// subtile each NB-by-NB tile with (NB/NX) subtiles sized NX-by-NB
// for each subtile
//     load NX-by-NB subtile transposed from A into sA, as (NB/NY) blocks sized NX-by-NY
//     save NB-by-NX subtile from sA into AT,   as (NB/NX)*(NX/NY) blocks sized NX-by-NY
//     A  += NX
//     AT += NX*ldat

R"(

layout(local_size_x = MAGMABLAS_TRANS_NX, local_size_y = MAGMABLAS_TRANS_NY, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 1, std430) buffer ATBuf { ET data[]; } at_buf;

layout(push_constant) uniform PushConsts {
  UWORD m;
  UWORD n;
  UWORD lda;
  UWORD ldat;
  UWORD dA_offset;
  UWORD AT_offset;
} pc;

shared ET sA[MAGMABLAS_TRANS_NB][MAGMABLAS_TRANS_NX + 1];

void main()
  {
  uint m    = uint(pc.m);
  uint n    = uint(pc.n);
  uint lda  = uint(pc.lda);
  uint ldat = uint(pc.ldat);

  uint tx  = gl_LocalInvocationID.x;
  uint ty  = gl_LocalInvocationID.y;
  uint ibx = gl_WorkGroupID.x * uint(MAGMABLAS_TRANS_NB);
  uint iby = gl_WorkGroupID.y * uint(MAGMABLAS_TRANS_NB);
  uint i, j;

  uint A_base  = uint(pc.dA_offset) + ibx + tx + (iby + ty) * lda;
  uint AT_base = uint(pc.AT_offset) + iby + tx + (ibx + ty) * ldat;

  for (uint tile = 0u; tile < uint(MAGMABLAS_TRANS_NB / MAGMABLAS_TRANS_NX); ++tile)
    {
    // load NX-by-NB subtile transposed from A into sA
    i = ibx + tx + tile * uint(MAGMABLAS_TRANS_NX);
    j = iby + ty;
    if (i < m)
      {
      for (uint j2 = 0u; j2 < uint(MAGMABLAS_TRANS_NB); j2 += uint(MAGMABLAS_TRANS_NY))
        {
        if (j + j2 < n)
          {
          sA[ty + j2][tx] = a_buf.data[A_base + j2 * lda];
          }
        }
      }

    barrier();

    // save NB-by-NX subtile from sA into AT
    i = iby + tx;
    j = ibx + ty + tile * uint(MAGMABLAS_TRANS_NX);
    for (uint i2 = 0u; i2 < uint(MAGMABLAS_TRANS_NB); i2 += uint(MAGMABLAS_TRANS_NX))
      {
      if (i + i2 < n)
        {
        for (uint j2 = 0u; j2 < uint(MAGMABLAS_TRANS_NX); j2 += uint(MAGMABLAS_TRANS_NY))
          {
          if (j + j2 < m)
            {
            at_buf.data[AT_base + i2 + j2 * ldat] = sA[tx + i2][ty + j2];
            }
          }
        }
      }

    barrier();

    // move to next subtile
    A_base  += uint(MAGMABLAS_TRANS_NX);
    AT_base += uint(MAGMABLAS_TRANS_NX) * ldat;
    }
  }

)"
