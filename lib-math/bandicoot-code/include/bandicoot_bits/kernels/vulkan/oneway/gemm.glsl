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

layout(set = 0, binding = 0, std430) buffer CBuf { ET data[]; } c_buf;
layout(set = 0, binding = 1, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 2, std430) readonly buffer BBuf { ET data[]; } b_buf;
layout(set = 0, binding = 3, std430) readonly buffer ScalarsBuf { ET data[]; } sc_buf;

layout(push_constant) uniform PushConsts {
  UWORD c_offset;
  UWORD c_row_offset;
  UWORD c_col_offset;
  UWORD c_M_n_rows;
  UWORD a_offset;
  UWORD a_row_offset;
  UWORD a_col_offset;
  UWORD a_M_n_rows;
  UWORD b_offset;
  UWORD b_row_offset;
  UWORD b_col_offset;
  UWORD b_M_n_rows;
  UWORD c_n_rows;
  UWORD c_n_cols;
  UWORD K;
  UWORD scalars_offset;
} pc;

void main()
  {
  uint row = gl_GlobalInvocationID.x;
  uint col = gl_GlobalInvocationID.y;

  if (row >= uint(pc.c_n_rows) || col >= uint(pc.c_n_cols))
    {
    return;
    }

  ET alpha = sc_buf.data[uint(pc.scalars_offset)];
  ET beta  = sc_buf.data[uint(pc.scalars_offset) + 1u];

  ET sum = ET(0);

  for (uint k = 0u; k < uint(pc.K); ++k)
    {
#ifdef TRANS_A
    ET a_val = a_buf.data[uint(pc.a_offset) + uint(pc.a_row_offset) + k + (uint(pc.a_col_offset) + row) * uint(pc.a_M_n_rows)];
#else
    ET a_val = a_buf.data[uint(pc.a_offset) + uint(pc.a_row_offset) + row + (uint(pc.a_col_offset) + k) * uint(pc.a_M_n_rows)];
#endif
#ifdef TRANS_B
    ET b_val = b_buf.data[uint(pc.b_offset) + uint(pc.b_row_offset) + col + (uint(pc.b_col_offset) + k) * uint(pc.b_M_n_rows)];
#else
    ET b_val = b_buf.data[uint(pc.b_offset) + uint(pc.b_row_offset) + k + (uint(pc.b_col_offset) + col) * uint(pc.b_M_n_rows)];
#endif

    sum += a_val * b_val;
    }

  uint c_idx = uint(pc.c_offset) + uint(pc.c_row_offset) + row + (uint(pc.c_col_offset) + col) * uint(pc.c_M_n_rows);

  ET out_val = alpha * sum;

  if (beta != ET(0))
    {
    out_val += beta * c_buf.data[c_idx];
    }

  c_buf.data[c_idx] = out_val;
  }

)"
