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

layout(local_size_x = REDUCE_WG, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { uint data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { ET data[]; } in_buf;
layout(set = 0, binding = 2, std430) readonly buffer ValBuf { ET data[]; } val_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in_offset;
  UWORD n_elem;
  UWORD val_offset;
} pc;

shared uint partial[REDUCE_WG];

void main()
  {
  uint tid    = gl_LocalInvocationID.x;
  uint n_elem = uint(pc.n_elem);
  uint base   = uint(pc.in_offset);

  ET val = val_buf.data[uint(pc.val_offset)];

  uint result = ~uint(0);
  for (uint i = gl_WorkGroupID.x * uint(REDUCE_WG) + tid;
       i < n_elem;
       i += uint(REDUCE_WG) * gl_NumWorkGroups.x)
    {
    result &= uint(in_buf.data[base + i] != val);
    }
  partial[tid] = result;
  barrier();

  for (uint s = uint(REDUCE_WG) / 2u; s > 0u; s >>= 1)
    {
    if (tid < s)
      {
      partial[tid] &= partial[tid + s];
      }
    barrier();
    }

  if (tid == 0u)
    {
    out_buf.data[uint(pc.out_offset) + gl_WorkGroupID.x] = partial[0];
    }
  }

)"
