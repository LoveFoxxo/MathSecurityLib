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

layout(set = 0, binding = 0, std430) buffer LBuf { ET data[]; } l_buf;
layout(set = 0, binding = 1, std430) buffer UBuf { ET data[]; } u_buf;
layout(set = 0, binding = 2, std430) readonly buffer InBuf { ET data[]; } in_buf;
layout(set = 0, binding = 3, std430) readonly buffer PivBuf { UWORD data[]; } piv_buf;

layout(push_constant) uniform PushConsts {
  UWORD L_offset;
  UWORD U_offset;
  UWORD in_offset;
  UWORD piv_offset;
  UWORD n_rows;
  UWORD n_cols;
} pc;

void main()
  {
  UWORD row = UWORD(gl_GlobalInvocationID.x);
  UWORD col = UWORD(gl_GlobalInvocationID.y);

  UWORD min_rows_cols = pc.n_rows < pc.n_cols ? pc.n_rows : pc.n_cols;
  UWORD in_index      = row + pc.n_rows * col;
  UWORD U_out_index   = row + min_rows_cols * col;
  UWORD L_out_index   = piv_buf.data[uint(pc.piv_offset + row)] + pc.n_rows * col;

  if (row < pc.n_rows && col < min_rows_cols)
    {
    ET v;
    if (row > col)
      {
      v = in_buf.data[uint(pc.in_offset + in_index)];
      }
    else if (row == col)
      {
      v = ET(1);
      }
    else
      {
      v = ET(0);
      }
    l_buf.data[uint(pc.L_offset + L_out_index)] = v;
    }

  if (row < min_rows_cols && col < pc.n_cols)
    {
    ET v;
    if (row > col)
      {
      v = ET(0);
      }
    else
      {
      v = in_buf.data[uint(pc.in_offset + in_index)];
      }
    u_buf.data[uint(pc.U_offset + U_out_index)] = v;
    }
  }

)"
