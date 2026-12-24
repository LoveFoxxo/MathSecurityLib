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

#define FIND_WG 1024

layout(local_size_x = FIND_WG, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer ABuf { eT1 data[]; } a_buf;
layout(set = 0, binding = 1, std430) buffer CountsBuf { UWORD data[]; } counts_buf;

layout(push_constant) uniform PushConsts {
  UWORD a_offset;
  UWORD counts_offset;
  UWORD n_elem;
} pc;

shared UWORD aux_mem[FIND_WG];

void main()
  {
  const uint tid = gl_LocalInvocationID.x;
  const uint num_threads = FIND_WG;
  const uint n_elem = uint(pc.n_elem);

  const uint elems_per_thread = (n_elem + num_threads - 1u) / num_threads;
  const uint start_elem       = tid * elems_per_thread;
  const uint end_elem         = min((tid + 1u) * elems_per_thread, n_elem);

  UWORD local_count = UWORD(0);
  for (uint i = start_elem; i < end_elem; ++i)
    {
    if (a_buf.data[uint(pc.a_offset) + i] != TO_ET1(0))
      {
      ++local_count;
      }
    }

  // Aggregate the counts for all threads.
  aux_mem[tid] = local_count;
  barrier();

  // Up-sweep total sum into final element.
  uint offset = 1u;
  for (uint s = num_threads / 2u; s > 0u; s >>= 1u)
    {
    if (tid < s)
      {
      const uint ai = offset * (2u * tid + 1u) - 1u;
      const uint bi = offset * (2u * tid + 2u) - 1u;
      aux_mem[bi]   += aux_mem[ai];
      }
    offset *= 2u;
    barrier();
    }

  if (tid == 0u)
    {
    // Set the last element correctly.
    counts_buf.data[uint(pc.counts_offset) + num_threads] = aux_mem[num_threads - 1u];
    aux_mem[num_threads - 1u] = UWORD(0);
    }
  barrier();

  // Down-sweep to build prefix sum.
  for (uint s = 1u; s <= num_threads / 2u; s *= 2u)
    {
    offset >>= 1u;
    if (tid < s)
      {
      const uint ai   = offset * (2u * tid + 1u) - 1u;
      const uint bi   = offset * (2u * tid + 2u) - 1u;
      const UWORD tmp = aux_mem[ai];
      aux_mem[ai]     = aux_mem[bi];
      aux_mem[bi]     += tmp;
      }
    barrier();
    }

  counts_buf.data[uint(pc.counts_offset) + tid] = aux_mem[tid];
  }

)"
