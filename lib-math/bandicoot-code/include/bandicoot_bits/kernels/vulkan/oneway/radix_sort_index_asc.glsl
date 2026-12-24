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
#define KEY_BITS eT1_BITS

layout(local_size_x = NUM_THREADS, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) coherent buffer ABuf    { eT1   data[]; } a_buf;
layout(set = 0, binding = 1, std430) coherent buffer IdxBuf  { UWORD data[]; } idx_buf;
layout(set = 0, binding = 2, std430) coherent buffer TmpBuf  { eT1   data[]; } tmp_buf;
layout(set = 0, binding = 3, std430) coherent buffer TIdxBuf { UWORD data[]; } tidx_buf;

layout(push_constant) uniform PushConsts {
  UWORD a_offset;
  UWORD idx_offset;
  UWORD tmp_offset;
  UWORD tidx_offset;
  UWORD n_elem;
} pc;

shared UWORD aux_mem[2u * NUM_THREADS];

eT1 rdv(bool a, uint i) { return a ? a_buf.data[uint(pc.a_offset) + i] : tmp_buf.data[uint(pc.tmp_offset) + i]; }
UWORD rdi(bool a, uint i) { return a ? idx_buf.data[uint(pc.idx_offset) + i] : tidx_buf.data[uint(pc.tidx_offset) + i]; }
void wrv(bool a, uint i, eT1 v) { if (a) { a_buf.data[uint(pc.a_offset) + i] = v; } else { tmp_buf.data[uint(pc.tmp_offset) + i] = v; } }
void wri(bool a, uint i, UWORD x) { if (a) { idx_buf.data[uint(pc.idx_offset) + i] = x; } else { tidx_buf.data[uint(pc.tidx_offset) + i] = x; } }

uint bit_of(eT1 v, uint b) { return uint((encode(v) >> uint_eT1(b)) & uint_eT1(1)); }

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

  for (uint i = start_elem; i < end_elem; ++i) { idx_buf.data[uint(pc.idx_offset) + i] = UWORD(i); }
  memoryBarrierBuffer();
  barrier();

  bool a_src = true;
  UWORD local_counts[2];

  for (uint b = 0u; b < KEY_BITS; ++b)
    {
    local_counts[0] = UWORD(0);
    local_counts[1] = UWORD(0);
    for (uint i = start_elem; i < end_elem; ++i) { local_counts[bit_of(rdv(a_src, i), b)] += UWORD(1); }

    aux_mem[tid]               = local_counts[0];
    aux_mem[tid + num_threads] = local_counts[1];
    memoryBarrierBuffer();
    barrier();
    scan_aux(tid);
    local_counts[0] = aux_mem[tid];
    local_counts[1] = aux_mem[tid + num_threads];

    for (uint i = start_elem; i < end_elem; ++i)
      {
      const eT1 val    = rdv(a_src, i);
      const UWORD idx  = rdi(a_src, i);
      const uint bv    = bit_of(val, b);
      const uint oi    = uint(local_counts[bv]);
      local_counts[bv] += UWORD(1);
      wrv(!a_src, oi, val);
      wri(!a_src, oi, idx);
      }
    a_src = !a_src;
    memoryBarrierBuffer();
    barrier();
    }
  }

)"
