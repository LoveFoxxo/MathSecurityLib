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



// Computes dwork[i] = max( abs( A(i,0:i) )), i=0:n-1, for ||A||_max, where A is stored upper

R"(

layout(local_size_x = MAGMABLAS_LANSY_MAX_BS, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 1, std430) buffer WBuf { ET data[]; } w_buf;

layout(push_constant) uniform PushConsts {
  UWORD n;
  UWORD lda;
  UWORD A_offset;
  UWORD dwork_offset;
} pc;

void main()
  {
  uint n   = uint(pc.n);
  uint lda = uint(pc.lda);

  uint ind = gl_WorkGroupID.x * uint(MAGMABLAS_LANSY_MAX_BS) + gl_LocalInvocationID.x;
  ET res = ET(0);

  if (ind < n)
    {
    uint base = uint(pc.A_offset) + ind;
    for (uint j = n - 1u; j > ind; --j)
      {
      res = max(res, abs(a_buf.data[base + j * lda]));
      }
    // diagonal element (ignoring imaginary part)
    res = max(res, abs(a_buf.data[base + ind * lda]));
    w_buf.data[uint(pc.dwork_offset) + ind] = res;
    }
  }

)"
