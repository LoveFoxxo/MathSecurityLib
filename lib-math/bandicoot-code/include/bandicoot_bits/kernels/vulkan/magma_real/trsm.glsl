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

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 1, std430) buffer BBuf { ET data[]; } b_buf;

layout(push_constant) uniform PushConsts {
  UWORD m;
  UWORD n;
  UWORD ldda;
  UWORD lddb;
  UWORD dA_offset;
  UWORD dB_offset;
  ET    alpha;
} pc;

#if (defined(SIDE_RIGHT) && !defined(UPLO_LOWER) && !defined(TRANS_TRANS)) \
 || (defined(SIDE_RIGHT) &&  defined(UPLO_LOWER) &&  defined(TRANS_TRANS)) \
 || (!defined(SIDE_RIGHT) &&  defined(UPLO_LOWER) && !defined(TRANS_TRANS)) \
 || (!defined(SIDE_RIGHT) && !defined(UPLO_LOWER) &&  defined(TRANS_TRANS))
  #define MAGMA_TRSM_FORWARD
#endif

void main()
  {
  uint tid = gl_GlobalInvocationID.x;

#if defined(SIDE_RIGHT)
  if (tid >= uint(pc.m))
    {
    return;
    }
  uint M = uint(pc.n);
#else
  if (tid >= uint(pc.n))
    {
    return;
    }
  uint M = uint(pc.m);
#endif

#ifdef MAGMA_TRSM_FORWARD
  for (uint i = 0u; i < M; ++i)
#else
  for (int i = int(M) - 1; i >= 0; --i)
#endif
    {
#if defined(SIDE_RIGHT)
    uint b_idx = uint(pc.dB_offset) + tid + uint(i) * uint(pc.lddb);
#else
    uint b_idx = uint(pc.dB_offset) + uint(i) + tid * uint(pc.lddb);
#endif

    ET acc = pc.alpha * b_buf.data[b_idx];

#ifdef MAGMA_TRSM_FORWARD
    for (uint k = 0u; k < uint(i); ++k)
#else
    for (int k = int(M) - 1; k > i; --k)
#endif
      {
#if defined(TRANS_TRANS)
      uint a_idx = uint(pc.dA_offset) + uint(k) + uint(i) * uint(pc.ldda);
#else
      uint a_idx = uint(pc.dA_offset) + uint(i) + uint(k) * uint(pc.ldda);
#endif

#if defined(SIDE_RIGHT)
  #if defined(TRANS_TRANS)
      a_idx = uint(pc.dA_offset) + uint(i) + uint(k) * uint(pc.ldda);
  #else
      a_idx = uint(pc.dA_offset) + uint(k) + uint(i) * uint(pc.ldda);
  #endif
      uint x_idx = uint(pc.dB_offset) + tid + uint(k) * uint(pc.lddb);
#else
      uint x_idx = uint(pc.dB_offset) + uint(k) + tid * uint(pc.lddb);
#endif

      acc -= a_buf.data[a_idx] * b_buf.data[x_idx];
      }

#if defined(DIAG_UNIT)
    b_buf.data[b_idx] = acc;
#else
    uint diag_idx = uint(pc.dA_offset) + uint(i) + uint(i) * uint(pc.ldda);

    b_buf.data[b_idx] = acc / a_buf.data[diag_idx];
#endif
    }
  }

)"
