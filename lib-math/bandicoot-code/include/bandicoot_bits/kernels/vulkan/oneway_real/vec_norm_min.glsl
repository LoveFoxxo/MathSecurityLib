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



R"(

#define NORM_WG 256

#if IS_DOUBLE
  #define POS_INF uint64BitsToDouble(0x7FF0000000000000ul)
#else
  #define POS_INF uintBitsToFloat(0x7F800000u)
#endif

layout(local_size_x = NORM_WG, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { eT1 data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { eT1 data[]; } in_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in_offset;
  UWORD n_elem;
} pc;

shared eT1 partial[NORM_WG];

void main()
  {
  const uint tid = gl_LocalInvocationID.x;

  eT1 m = POS_INF;
  for (uint i = gl_WorkGroupID.x * uint(NORM_WG) + tid; i < uint(pc.n_elem); i += uint(NORM_WG) * gl_NumWorkGroups.x)
    {
    m = min(m, abs(in_buf.data[uint(pc.in_offset) + i]));
    }
  partial[tid] = m;
  barrier();

  for (uint s = uint(NORM_WG) / 2u; s > 0u; s >>= 1u)
    {
    if (tid < s)
      {
      partial[tid] = min(partial[tid], partial[tid + s]);
      }
    barrier();
    }

  if (tid == 0u)
    {
    out_buf.data[uint(pc.out_offset) + gl_WorkGroupID.x] = partial[0];
    }
  }

)"
