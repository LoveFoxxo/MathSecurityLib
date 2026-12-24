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

layout(set = 0, binding = 0, std430) buffer OutBuf { ET_OUT data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { ET_IN data[]; } in_buf;

layout(push_constant) uniform PushConsts {
  UWORD dest_offset;
  UWORD src_offset;
  UWORD n_rows;
  UWORD n_cols;
  UWORD dest_mem_incr;
  UWORD src_M_n_rows;
} pc;

void main()
  {
  uint row = gl_GlobalInvocationID.x;

  if (row < pc.n_rows)
    {
    ET_OUT acc = ET_OUT(in_buf.data[uint(pc.src_offset + row)]);
    for (uint col = 1; col < pc.n_cols; ++col)
      {
      acc = min(acc, ET_OUT(in_buf.data[uint(pc.src_offset + row + col * pc.src_M_n_rows)]));
      }

    out_buf.data[uint(pc.dest_offset + row * pc.dest_mem_incr)] = acc;
    }
  }

)"
