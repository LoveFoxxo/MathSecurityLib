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

// Fill `out` with the last (total - m) indices of nonzero values of A (ported from the CUDA
// find_last kernel): nonzeros number m and later (zero-indexed) are written to out[idx - m].

#define FIND_WG 1024

layout(local_size_x = FIND_WG, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { eT1 data[]; } a_buf;
layout(set = 0, binding = 1, std430) readonly buffer CountsBuf { UWORD data[]; } counts_buf;
layout(set = 0, binding = 2, std430) buffer OutBuf { UWORD data[]; } out_buf;

layout(push_constant) uniform PushConsts {
  UWORD a_offset;
  UWORD counts_offset;
  UWORD out_offset;
  UWORD m;
  UWORD n_elem;
} pc;

void main()
  {
  const uint tid = gl_LocalInvocationID.x;
  const uint num_threads = FIND_WG;
  const uint n_elem = uint(pc.n_elem);
  const UWORD m = pc.m;

  const uint elems_per_thread = (n_elem + num_threads - 1u) / num_threads;
  const uint start_elem       = tid * elems_per_thread;
  const uint end_elem         = min((tid + 1u) * elems_per_thread, n_elem);

  UWORD out_index      = counts_buf.data[uint(pc.counts_offset) + tid];
  UWORD last_out_index = counts_buf.data[uint(pc.counts_offset) + tid + 1u];

  // Skip this chunk entirely if all of its nonzeros come before the m-th.
  if (last_out_index >= m)
    {
    for (uint i = start_elem; i < end_elem; ++i)
      {
      if (a_buf.data[uint(pc.a_offset) + i] != TO_ET1(0))
        {
        if (out_index >= m)
          {
          out_buf.data[uint(pc.out_offset) + uint(out_index - m)] = UWORD(i);
          }
        ++out_index;
        }
      }
    }
  }

)"
