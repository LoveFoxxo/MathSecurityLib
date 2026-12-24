// Copyright 2026 Marcus Edel (http://www.kurg.org/)
// Copyright 2026 Ryan Curtin (http://www.ratml.org/)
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

layout(set = 0, binding = 0, std430) buffer OutBuf { ET_OUT data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { ET_IN data[]; } in_buf;

layout(push_constant) uniform PushConsts {
  UWORD dest_offset;
  UWORD src_offset;
  UWORD n_rows;
  UWORD n_cols;
  UWORD n_slices;
} pc;

void main()
  {
  uint row   = gl_GlobalInvocationID.x;
  uint slice = gl_GlobalInvocationID.y;

  if (row < pc.n_rows && slice < pc.n_slices)
    {
    uint slice_offset = slice * uint(pc.n_rows) * uint(pc.n_cols);

    ET_OUT sum_val = ET_OUT(in_buf.data[uint(pc.src_offset) + row + slice_offset]);

    for (uint col = 1; col < pc.n_cols; ++col)
      {
      sum_val += ET_OUT(in_buf.data[uint(pc.src_offset) + row + col * uint(pc.n_rows) + slice_offset]);
      }

    out_buf.data[uint(pc.dest_offset) + row + slice * uint(pc.n_rows)] = (sum_val / ET_OUT(pc.n_cols));
    }
  }

)"
