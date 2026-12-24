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

layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer Buf0 { ET data[]; } out_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD n_rows;
  UWORD n_cols;
} pc;

void main()
  {
  uint row = gl_GlobalInvocationID.x;
  uint col = gl_GlobalInvocationID.y;

  if (row < pc.n_rows && col < pc.n_cols)
    {
    uint idx = uint(pc.out_offset) + row + col * uint(pc.n_rows);

    if (row == col)
      {
      out_buf.data[idx] = ET(1);
      }
    else
      {
      out_buf.data[idx] = ET(0);
      }
    }
  }

)"
