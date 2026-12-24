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

#define VAR_WG 256

layout(local_size_x = VAR_WG, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { eT1 data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { eT1 data[]; } in_buf;
layout(set = 0, binding = 2, std430) readonly buffer MeanBuf { eT1 data[]; } mean_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in_offset;
  UWORD n_elem;
  UWORD mean_offset;
  UWORD in_n_rows;
  UWORD start_row;
  UWORD start_col;
  UWORD sub_n_rows;
} pc;

shared eT1 partial[VAR_WG];

void main()
  {
  const uint tid      = gl_LocalInvocationID.x;
  const eT1  mean_val = mean_buf.data[uint(pc.mean_offset)];

  eT1 sum = eT1(0);
  for (uint i = gl_WorkGroupID.x * uint(VAR_WG) + tid; i < uint(pc.n_elem); i += uint(VAR_WG) * gl_NumWorkGroups.x)
    {
    const uint col   = i / uint(pc.sub_n_rows);
    const uint row   = i % uint(pc.sub_n_rows);
    const uint index = (col + uint(pc.start_col)) * uint(pc.in_n_rows) + (row + uint(pc.start_row));

    const eT1 val = in_buf.data[uint(pc.in_offset) + index] - mean_val;
    sum += (val * val);
    }
  partial[tid] = sum;
  barrier();

  for (uint s = uint(VAR_WG) / 2u; s > 0u; s >>= 1u)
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
