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

layout(set = 0, binding = 0, std430) buffer OutBuf { UWORD data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer ABuf { ET_IN  data[]; } a_buf;
layout(set = 0, binding = 2, std430) readonly buffer ValBuf { ET_OUT data[]; } val_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD a_offset;
  UWORD val_offset;
  UWORD n_rows;
  UWORD n_cols;
} pc;

void main()
  {
  const uint col = gl_GlobalInvocationID.x;
  if (col >= uint(pc.n_cols)) { return; }

  const ET_OUT val  = val_buf.data[uint(pc.val_offset)];
  const uint colptr = uint(pc.a_offset) + col * uint(pc.n_rows);

  UWORD result = UWORD(1);
  for (uint i = 0u; i < uint(pc.n_rows); ++i)
    {
    if (ET_OUT(a_buf.data[colptr + i]) == val)
      {
      result = UWORD(0);
      break;
      }
    }

  out_buf.data[uint(pc.out_offset) + col] = result;
  }

)"
