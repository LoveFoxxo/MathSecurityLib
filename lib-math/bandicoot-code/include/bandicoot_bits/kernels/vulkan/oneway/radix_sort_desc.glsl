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
#define NUM_THREADS 256
#if IS_SIGNED
  #define MAX_BIT (eT1_BITS - 1u)
#else
  #define MAX_BIT eT1_BITS
#endif
#define LAST_BIT (eT1_BITS - 1u)

layout(local_size_x = NUM_THREADS, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) coherent buffer ABuf   { eT1 data[]; } a_buf;
layout(set = 0, binding = 1, std430) coherent buffer TmpBuf { eT1 data[]; } tmp_buf;

layout(push_constant) uniform PushConsts {
  UWORD a_offset;
  UWORD tmp_offset;
  UWORD n_elem;
} pc;

shared UWORD aux_mem[2u * NUM_THREADS];

eT1 rd(bool from_a, uint i) { return from_a ? a_buf.data[uint(pc.a_offset) + i] : tmp_buf.data[uint(pc.tmp_offset) + i]; }
void wr(bool to_a,  uint i, eT1 v) { if (to_a) { a_buf.data[uint(pc.a_offset) + i] = v; } else { tmp_buf.data[uint(pc.tmp_offset) + i] = v; } }

uint bit_of(eT1 v, uint b) { return uint((reinterpret_bits(v) >> uint_eT1(b)) & uint_eT1(1)); }

void scan_aux(uint tid)
  {
  uint offset = 1u;
  for (uint s = NUM_THREADS; s > 0u; s >>= 1u)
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
  if (tid == 0u) { aux_mem[2u * NUM_THREADS - 1u] = UWORD(0); }
  barrier();
  for (uint s = 1u; s <= NUM_THREADS; s *= 2u)
    {
    offset >>= 1u;
    if (tid < s)
      {
      const uint ai = offset * (2u * tid + 1u) - 1u;
      const uint bi = offset * (2u * tid + 2u) - 1u;
      const UWORD t = aux_mem[ai];
      aux_mem[ai]   = aux_mem[bi];
      aux_mem[bi]   += t;
      }
    barrier();
    }
  }

void main()
  {
  const uint tid              = gl_LocalInvocationID.x;
  const uint num_threads      = NUM_THREADS;
  const uint n                = uint(pc.n_elem);
  const uint elems_per_thread = (n + num_threads - 1u) / num_threads;
  const uint start_elem       = tid * elems_per_thread;
  const uint end_elem         = min((tid + 1u) * elems_per_thread, n);

  bool a_src = true;
  UWORD local_counts[2];

  for (uint b = 0u; b < MAX_BIT; ++b)
    {
    local_counts[0] = UWORD(0);
    local_counts[1] = UWORD(0);
    for (uint i = start_elem; i < end_elem; ++i)
      {
      local_counts[bit_of(rd(a_src, i), b)] += UWORD(1);
      }

    aux_mem[tid]               = local_counts[1];
    aux_mem[tid + num_threads] = local_counts[0];
    memoryBarrierBuffer();
    barrier();
    scan_aux(tid);

    local_counts[0] = aux_mem[tid + num_threads];
    local_counts[1] = aux_mem[tid];

    for (uint i = start_elem; i < end_elem; ++i)
      {
      const eT1 val                = rd(a_src, i);
      const uint out_index         = uint(local_counts[bit_of(val, b)]);
      local_counts[bit_of(val, b)] += UWORD(1);
      wr(!a_src, out_index, val);
      }

    a_src = !a_src;
    memoryBarrierBuffer();
    barrier();
    }

#if IS_SIGNED
  local_counts[0] = UWORD(0);
  local_counts[1] = UWORD(0);
  for (uint i = start_elem; i < end_elem; ++i)
    {
    local_counts[bit_of(rd(a_src, i), LAST_BIT)] += UWORD(1);
    }
  aux_mem[tid]               = local_counts[0];
  aux_mem[tid + num_threads] = local_counts[1];
  memoryBarrierBuffer();
  barrier();
  scan_aux(tid);

#if IS_FP
  local_counts[0] = aux_mem[tid];
  local_counts[1] = UWORD(n) - UWORD(1) - (aux_mem[num_threads + tid] - aux_mem[num_threads]);
  for (uint i = start_elem; i < end_elem; ++i)
    {
    const eT1 val        = rd(a_src, i);
    const uint bit_val   = bit_of(val, LAST_BIT);
    const uint out_index = uint(local_counts[bit_val]);
    if (bit_val == 1u) { local_counts[1] -= UWORD(1); } else { local_counts[0] += UWORD(1); }
    wr(!a_src, out_index, val);
    }
#else
  local_counts[0] = aux_mem[tid];
  local_counts[1] = aux_mem[tid + num_threads];
  for (uint i = start_elem; i < end_elem; ++i)
    {
    const eT1 val         = rd(a_src, i);
    const uint bit_val    = bit_of(val, LAST_BIT);
    const uint out_index  = uint(local_counts[bit_val]);
    local_counts[bit_val] += UWORD(1);
    wr(!a_src, out_index, val);
    }
#endif
  a_src = !a_src;
#endif
  }

)"
