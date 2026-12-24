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



R"(

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 1, std430) readonly buffer BBuf { ET data[]; } b_buf;
layout(set = 0, binding = 2, std430) buffer TBuf { ET data[]; } t_buf;

layout(push_constant) uniform PushConsts {
  UWORD m;
  UWORD n;
  UWORD ldda;
  UWORD lddb;
  UWORD lddt;
  UWORD dA_offset;
  UWORD dB_offset;
  UWORD dT_offset;
  ET    alpha;
} pc;

void main()
  {
  uint row = gl_GlobalInvocationID.x;
  uint col = gl_GlobalInvocationID.y;

  if (row >= uint(pc.m) || col >= uint(pc.n))
    {
    return;
    }

  ET sum = ET(0);

#if defined(SIDE_RIGHT)
  uint kmin;
  uint kmax;

  #if defined(UPLO_UPPER)
    #if defined(TRANS_TRANS)
      kmin = col;
      kmax = uint(pc.n);
    #else
      kmin = 0u;
      kmax = col + 1u;
    #endif
  #else
    #if defined(TRANS_TRANS)
      kmin = 0u;
      kmax = col + 1u;
    #else
      kmin = col;
      kmax = uint(pc.n);
    #endif
  #endif

  for (uint k = kmin; k < kmax; ++k)
    {
    ET a_val;

  #if defined(DIAG_UNIT)
    if (k == col)
      {
      a_val = ET(1);
      }
    else
      {
  #endif

  #if defined(TRANS_TRANS)
      a_val = a_buf.data[uint(pc.dA_offset) + col + k * uint(pc.ldda)];
  #else
      a_val = a_buf.data[uint(pc.dA_offset) + k + col * uint(pc.ldda)];
  #endif

  #if defined(DIAG_UNIT)
      }
  #endif

    sum += b_buf.data[uint(pc.dB_offset) + row + k * uint(pc.lddb)] * a_val;
    }
#else
  uint kmin;
  uint kmax;

  #if defined(UPLO_UPPER)
    #if defined(TRANS_TRANS)
      kmin = 0u;
      kmax = row + 1u;
    #else
      kmin = row;
      kmax = uint(pc.m);
    #endif
  #else
    #if defined(TRANS_TRANS)
      kmin = row;
      kmax = uint(pc.m);
    #else
      kmin = 0u;
      kmax = row + 1u;
    #endif
  #endif

  for (uint k = kmin; k < kmax; ++k)
    {
    ET a_val;

  #if defined(DIAG_UNIT)
    if (k == row)
      {
      a_val = ET(1);
      }
    else
      {
  #endif

  #if defined(TRANS_TRANS)
      a_val = a_buf.data[uint(pc.dA_offset) + k + row * uint(pc.ldda)];
  #else
      a_val = a_buf.data[uint(pc.dA_offset) + row + k * uint(pc.ldda)];
  #endif

  #if defined(DIAG_UNIT)
      }
  #endif

    sum += a_val * b_buf.data[uint(pc.dB_offset) + k + col * uint(pc.lddb)];
    }
#endif

  t_buf.data[uint(pc.dT_offset) + row + col * uint(pc.lddt)] = pc.alpha * sum;
  }

)"
