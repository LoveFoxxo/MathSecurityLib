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

layout(set = 0, binding = 0, std430) buffer OutBuf { ET_OUT data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer ABuf { ET_IN  data[]; } a_buf;
layout(set = 0, binding = 2, std430) readonly buffer BBuf { ET_IN  data[]; } b_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD a_offset;
  UWORD b_offset;
} pc;

void main()
  {
  const uint idx = gl_GlobalInvocationID.x;
  if (idx >= 3u) { return; }

  const uint a1 = (idx + 1u) % 3u;
  const uint a2 = (idx + 2u) % 3u;
  const uint b1 = (idx + 2u) % 3u;
  const uint b2 = (idx + 1u) % 3u;

  const ET_IN val = a_buf.data[uint(pc.a_offset) + a1] * b_buf.data[uint(pc.b_offset) + b1]
                  - a_buf.data[uint(pc.a_offset) + a2] * b_buf.data[uint(pc.b_offset) + b2];

  out_buf.data[uint(pc.out_offset) + idx] = ET_OUT(val);
  }

)"
