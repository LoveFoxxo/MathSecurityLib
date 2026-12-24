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

layout(set = 0, binding = 0, std430) buffer OutBuf { UWORD data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { ET data[]; } in_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in_offset;
  UWORD n_elem;
} pc;

void main()
  {
  uint idx = gl_GlobalInvocationID.x;
  if (idx < pc.n_elem)
    {
    ET v = in_buf.data[uint(pc.in_offset) + idx];
    out_buf.data[uint(pc.out_offset) + idx] = (!isinf(v) && !isnan(v)) ? UWORD(1) : UWORD(0);
    }
  }

)"
