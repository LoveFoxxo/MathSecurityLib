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



// Divides matrix into ceil( m/BLK_X ) x ceil( n/BLK_Y ) blocks.
// Each block has BLK_X threads.
// Each thread loops across one row, updating BLK_Y entries.
//
// Code similar to lacpy, lag2s, lag2z, geadd.

R"(

layout(local_size_x = MAGMABLAS_BLK_X, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer Buf0 { ET data[]; } a_buf;

layout(push_constant) uniform PushConsts {
  UWORD m;
  UWORD n;
  UWORD lda;
  UWORD A_offset;
  ET    offdiag;
  ET    diag;
} pc;

void main()
  {
  uint m   = uint(pc.m);
  uint n   = uint(pc.n);
  uint lda = uint(pc.lda);

  uint ind = gl_WorkGroupID.x * uint(MAGMABLAS_BLK_X) + gl_LocalInvocationID.x;
  uint iby = gl_WorkGroupID.y * uint(MAGMABLAS_BLK_Y);
  /* check if full block-column && (below diag || above diag || offdiag == diag) */
  bool full = (iby + uint(MAGMABLAS_BLK_Y) <= n && (ind >= iby + uint(MAGMABLAS_BLK_Y) || ind + uint(MAGMABLAS_BLK_X) <= iby || (pc.offdiag == pc.diag)));
  /* do only rows inside matrix */
  if (ind < m)
    {
    uint base = uint(pc.A_offset) + ind + iby * lda;
    if (full)
      {
      // full block-column, off-diagonal block or offdiag == diag
      for (uint j = 0u; j < uint(MAGMABLAS_BLK_Y); ++j)
        {
        a_buf.data[base + j * lda] = pc.offdiag;
        }
      }
    else
      {
      // either partial block-column or diagonal block
      for (uint j = 0u; j < uint(MAGMABLAS_BLK_Y) && iby + j < n; ++j)
        {
        if (iby + j == ind)
          a_buf.data[base + j * lda] = pc.diag;
        else
          a_buf.data[base + j * lda] = pc.offdiag;
        }
      }
    }
  }

)"
