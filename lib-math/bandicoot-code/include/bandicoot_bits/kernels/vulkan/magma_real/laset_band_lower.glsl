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

layout(set = 0, binding = 0, std430) buffer Buf0 { ET data[]; } a_buf;

layout(push_constant) uniform PushConsts {
  UWORD m;
  UWORD n;
  UWORD k;
  UWORD lda;
  UWORD A_offset;
  ET    offdiag;
  ET    diag;
} pc;

void main()
  {
  uint i = gl_GlobalInvocationID.x;
  uint j = gl_GlobalInvocationID.y;

  if (i >= uint(pc.m) || j >= uint(pc.n))
    {
    return;
    }

  if (!(i >= j && (i - j) < uint(pc.k)))
    {
    return;
    }

  uint idx = uint(pc.A_offset) + i + j * uint(pc.lda);

  if (i == j)
    {
    a_buf.data[idx] = pc.diag;
    }
  else
    {
    a_buf.data[idx] = pc.offdiag;
    }
  }

)"
