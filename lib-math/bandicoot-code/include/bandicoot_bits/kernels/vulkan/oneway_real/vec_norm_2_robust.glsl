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
layout(set = 0, binding = 2, std430) readonly buffer ValBuf { eT1 data[]; } val_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in_offset;
  UWORD n_elem;
  UWORD val_offset;
} pc;

shared eT1 partial[NORM_WG];

void main()
  {
  const uint tid = gl_LocalInvocationID.x;
  const eT1 scale = val_buf.data[uint(pc.val_offset)];

  eT1 sum = eT1(0);
  for (uint i = tid; i < uint(pc.n_elem); i += uint(NORM_WG))
    {
    const eT1 v = in_buf.data[uint(pc.in_offset) + i] / scale;
    sum += v * v;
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
    out_buf.data[uint(pc.out_offset)] = partial[0];
    }
  }

)"
