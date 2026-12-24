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

layout(set = 0, binding = 0, std430) buffer PBuf { ET data[]; } p_buf;
layout(set = 0, binding = 1, std430) readonly buffer PivBuf { UWORD data[]; } piv_buf;

layout(push_constant) uniform PushConsts {
  UWORD P_offset;
  UWORD piv_offset;
  UWORD n_rows;
} pc;

void main()
  {
  UWORD row = UWORD(gl_GlobalInvocationID.x);
  if (row >= pc.n_rows) return;

  UWORD col   = piv_buf.data[uint(pc.piv_offset + row)];
  UWORD index = row + col * pc.n_rows;

  p_buf.data[uint(pc.P_offset + index)] = ET(1);
  }

)"
