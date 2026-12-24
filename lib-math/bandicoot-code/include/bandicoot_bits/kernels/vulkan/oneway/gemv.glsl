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

layout(set = 0, binding = 0, std430) buffer YBuf { ET data[]; } y_buf;
layout(set = 0, binding = 1, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 2, std430) readonly buffer XBuf { ET data[]; } x_buf;
layout(set = 0, binding = 3, std430) readonly buffer ScalarsBuf { ET data[]; } sc_buf;

layout(push_constant) uniform PushConsts {
  UWORD y_offset;
  UWORD y_mem_incr;
  UWORD a_offset;
  UWORD a_row_offset;
  UWORD a_col_offset;
  UWORD a_M_n_rows;
  UWORD x_offset;
  UWORD x_mem_incr;
  UWORD M_out;
  UWORD K;
  UWORD scalars_offset;
} pc;

void main()
  {
  const uint row = gl_GlobalInvocationID.x;
  if (row >= uint(pc.M_out)) { return; }

  const ET alpha = sc_buf.data[uint(pc.scalars_offset)];
  const ET beta  = sc_buf.data[uint(pc.scalars_offset) + 1u];

  ET sum = ET(0);
  for (uint k = 0u; k < uint(pc.K); ++k)
    {
#ifdef TRANS_A
    const ET a_val = a_buf.data[uint(pc.a_offset) + uint(pc.a_row_offset) + k + (uint(pc.a_col_offset) + row) * uint(pc.a_M_n_rows)];
#else
    const ET a_val = a_buf.data[uint(pc.a_offset) + uint(pc.a_row_offset) + row + (uint(pc.a_col_offset) + k) * uint(pc.a_M_n_rows)];
#endif
    const ET x_val = x_buf.data[uint(pc.x_offset) + k * uint(pc.x_mem_incr)];
    sum += a_val * x_val;
    }

  const uint y_idx = uint(pc.y_offset) + row * uint(pc.y_mem_incr);
  ET out_val = alpha * sum;
  if (beta != ET(0))
    {
    out_val += beta * y_buf.data[y_idx];
    }
  y_buf.data[y_idx] = out_val;
  }

)"
