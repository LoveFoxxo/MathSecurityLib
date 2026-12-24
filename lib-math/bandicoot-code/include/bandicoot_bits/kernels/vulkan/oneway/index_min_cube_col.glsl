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

layout(set = 0, binding = 0, std430) buffer OutBuf { UWORD data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { ET data[]; } in_buf;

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

    ET best        = in_buf.data[uint(pc.src_offset) + row + slice_offset];
    UWORD best_idx = UWORD(0);

    for (uint col = 1; col < uint(pc.n_cols); ++col)
      {
      ET v = in_buf.data[uint(pc.src_offset) + row + col * uint(pc.n_rows) + slice_offset];

      if (v < best)
        {
        best     = v;
        best_idx = UWORD(col);
        }
      }

    out_buf.data[uint(pc.dest_offset) + row + slice * uint(pc.n_rows)] = best_idx;
    }
  }

)"
