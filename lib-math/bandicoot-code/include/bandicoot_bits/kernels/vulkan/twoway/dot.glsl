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

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { TWOWAY_PROMOTED_ET data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer In1Buf { ET_IN data[]; } in1_buf;
layout(set = 0, binding = 2, std430) readonly buffer In2Buf { ET_OUT data[]; } in2_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in1_offset;
  UWORD n_elem;
  UWORD in2_offset;
} pc;

shared TWOWAY_PROMOTED_ET partial[256];

void main()
  {
  uint tid = gl_LocalInvocationID.x;

  TWOWAY_PROMOTED_ET sum = TWOWAY_PROMOTED_ET(0);
  for (uint i = gl_WorkGroupID.x * 256u + tid; i < uint(pc.n_elem); i += 256u * gl_NumWorkGroups.x)
    {
    sum += TWOWAY_PROMOTED_ET(in1_buf.data[uint(pc.in1_offset) + i]) * TWOWAY_PROMOTED_ET(in2_buf.data[uint(pc.in2_offset) + i]);
    }
  partial[tid] = sum;
  barrier();

  for (uint s = 128u; s > 0u; s >>= 1)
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
