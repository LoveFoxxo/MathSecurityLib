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

layout(set = 0, binding = 0, std430) buffer DestBuf { eT1 data[]; } dest_buf;
layout(set = 0, binding = 1, std430) readonly buffer SrcBuf { eT1 data[]; } src_buf;
layout(set = 0, binding = 2, std430) readonly buffer MeansBuf { eT1 data[]; } means_buf;

layout(push_constant) uniform PushConsts {
  UWORD dest_offset;
  UWORD src_offset;
  UWORD means_offset;
  UWORD n_rows;
  UWORD n_cols;
  UWORD norm_correction;
  UWORD dest_mem_incr;
  UWORD src_M_n_rows;
  UWORD src_means_mem_incr;
} pc;

void main()
  {
  const uint row = gl_GlobalInvocationID.x;
  if (row >= uint(pc.n_rows)) { return; }

  const uint rowptr   = uint(pc.src_offset) + row;
  const eT1  mean_val = means_buf.data[uint(pc.means_offset) + row * uint(pc.src_means_mem_incr)];

  eT1 acc = eT1(0);
  for (uint i = 0u; i < uint(pc.n_cols); ++i)
    {
    const eT1 val = src_buf.data[rowptr + i * uint(pc.src_M_n_rows)] - mean_val;
    acc += (val * val);
    }

  dest_buf.data[uint(pc.dest_offset) + row * uint(pc.dest_mem_incr)] = acc / eT1(uint(pc.n_cols) - uint(pc.norm_correction));
  }

)"
