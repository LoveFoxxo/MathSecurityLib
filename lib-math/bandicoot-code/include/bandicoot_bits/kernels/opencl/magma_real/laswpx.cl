// Copyright 2023 Ryan Curtin (http://www.ratml.org)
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



// Generalised laswp:
// A row-stored matrix uses ldx = ldda, ldy = 1;
// a column-major matrix uses ldx = 1, ldy = lddb.
// Each thread handles one lane, swapping rows according to pivots stored in
// params.
__kernel
void
COOT_FN(PREFIX,coot_laswpx)(int n,
                            __global eT1* dA,
                            unsigned long dA_offset,
                            int ldx,
                            int ldy,
                            magmablas_laswp_params_t params)
  {
  dA += dA_offset;

  int tid = get_local_id(0) + get_local_size(0) * get_group_id(0);
  if ( tid < n )
    {
    dA += tid * ldy;
    __global eT1* A1 = dA;

    for( int i1 = 0; i1 < params.npivots; ++i1 )
      {
      int i2 = params.ipiv[i1];
      __global eT1* A2 = dA + i2 * ldx;
      eT1 temp = *A1;
      *A1 = *A2;
      *A2 = temp;
      A1 += ldx;  // A1 = dA + i1 * ldx
      }
    }
  }
