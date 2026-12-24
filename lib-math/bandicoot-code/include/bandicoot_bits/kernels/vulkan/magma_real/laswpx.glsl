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

layout(set = 0, binding = 0, std430) buffer ATBuf { ET data[]; } at_buf;
layout(set = 0, binding = 1, std430) readonly buffer PBuf { int data[]; } piv_buf;

layout(push_constant) uniform PushConsts {
  UWORD n;
  UWORD ldx;
  UWORD ldy;
  UWORD dA_offset;
  UWORD piv_offset;
  UWORD npivots;
} pc;

// Generalised laswp:
// A row-stored matrix uses ldx = ldda, ldy = 1;
// a column-major matrix uses ldx = 1, ldy = lddb.
// Each thread handles one lane, swapping rows according to pivots stored in
// params.
void main()
  {
  uint tid = gl_GlobalInvocationID.x;

  if (tid >= uint(pc.n))
    {
    return;
    }

  for (uint i1 = 0u; i1 < uint(pc.npivots); ++i1)
    {
    int i2    = piv_buf.data[uint(pc.piv_offset) + i1];
    uint idx1 = uint(pc.dA_offset) + i1 * uint(pc.ldx) + tid * uint(pc.ldy);
    uint idx2 = uint(pc.dA_offset) + uint(i2) * uint(pc.ldx) + tid * uint(pc.ldy);

    ET tmp = at_buf.data[idx1];

    at_buf.data[idx1] = at_buf.data[idx2];
    at_buf.data[idx2] = tmp;
    }
  }

)"
