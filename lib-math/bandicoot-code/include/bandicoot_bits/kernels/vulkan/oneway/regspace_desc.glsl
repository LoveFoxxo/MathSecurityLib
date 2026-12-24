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
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer          OutBuf    { eT1 data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer ScalarBuf { eT1 data[]; } scalar_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD scalar_offset;
  UWORD mem_incr;
  UWORD num;
} pc;

void main()
  {
  const uint idx = gl_GlobalInvocationID.x;
  if (idx >= uint(pc.num))  { return; }

  const eT1 start = scalar_buf.data[uint(pc.scalar_offset) + 0u];
  const eT1 delta = scalar_buf.data[uint(pc.scalar_offset) + 1u];

  out_buf.data[uint(pc.out_offset) + idx * uint(pc.mem_incr)] = TO_ET1(start - delta * TO_ET1(idx));
  }
)"
