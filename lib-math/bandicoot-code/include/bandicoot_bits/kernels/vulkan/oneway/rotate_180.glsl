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

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { eT1 data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { eT1 data[]; } in_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD in_offset;
  UWORD n_rows;
  UWORD n_cols;
} pc;

void main()
  {
  const uint row = gl_GlobalInvocationID.x;
  const uint col = gl_GlobalInvocationID.y;

  if (row >= uint(pc.n_rows) || col >= uint(pc.n_cols)) { return; }

  const uint in_index = uint(pc.in_offset) + col * uint(pc.n_rows) + row;

  const uint out_row   = uint(pc.n_rows) - row - 1u;
  const uint out_col   = uint(pc.n_cols) - col - 1u;
  const uint out_index = uint(pc.out_offset) + out_col * uint(pc.n_rows) + out_row;

  out_buf.data[out_index] = in_buf.data[in_index];
  }

)"
