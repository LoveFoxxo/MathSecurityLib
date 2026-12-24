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

layout(local_size_x = NORM_WG, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { eT1 data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { eT1 data[]; } in_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in_offset;
  UWORD n_elem;
  UWORD k;
} pc;

shared eT1 partial[NORM_WG];

eT1 int_pow(const eT1 v, const uint k)
  {
  eT1 p = eT1(1);
  for (uint j = 0u; j < k; ++j)
    {
    p *= v;
    }
  return p;
  }

void main()
  {
  const uint tid = gl_LocalInvocationID.x;
  const uint k   = uint(pc.k);

  eT1 sum = eT1(0);
  for (uint i = gl_WorkGroupID.x * uint(NORM_WG) + tid; i < uint(pc.n_elem); i += uint(NORM_WG) * gl_NumWorkGroups.x)
    {
    sum += int_pow(in_buf.data[uint(pc.in_offset) + i], k);
    }
  partial[tid] = sum;
  barrier();

  for (uint s = uint(NORM_WG) / 2u; s > 0u; s >>= 1u)
    {
    if (tid < s)
      {
      partial[tid] += partial[tid + s];
      }
    barrier();
    }

  if (tid == 0u)
    {
    out_buf.data[uint(pc.out_offset) + gl_WorkGroupID.x] = partial[0];
    }
  }

)"
