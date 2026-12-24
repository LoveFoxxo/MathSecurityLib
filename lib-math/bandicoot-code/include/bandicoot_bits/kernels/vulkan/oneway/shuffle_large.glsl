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
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define SHUFFLE_WG 1024

layout(local_size_x = SHUFFLE_WG, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { eT1 data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer InBuf { eT1 data[]; } in_buf;
layout(set = 0, binding = 2, std430) readonly buffer BlockBuf { UWORD data[]; } block_buf;
layout(set = 0, binding = 3, std430) readonly buffer KeysBuf { UWORD data[]; } keys_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD out_incr;
  UWORD out_elem_stride;
  UWORD in_offset;
  UWORD in_incr;
  UWORD in_elem_stride;
  UWORD block_offset;
  UWORD n_elem;
  UWORD elems_per_elem;
  UWORD num_bits;
  UWORD keys_offset;
} pc;

shared uint aux_mem[SHUFFLE_WG];

uint var_philox(const uint val, const uint num_bits)
  {
  const uint64_t M0 = 0xD2B74407B1CE6E93ul;

  const uint right_side_bits = (num_bits + 1u) / 2u;
  const uint left_side_bits  = num_bits / 2u;
  const uint left_mask       = (1u << left_side_bits) - 1u;
  const uint right_mask      = (1u << right_side_bits) - 1u;

  uint state0 = val >> right_side_bits;
  uint state1 = val & right_mask;

  for (uint i = 0u; i < 24u; ++i)
    {
    const uint64_t hilo = M0 * uint64_t(state0);
    const uint hi = uint(hilo >> 32);
    uint lo = uint(hilo);
    lo = (lo << (right_side_bits - left_side_bits)) | (state1 >> left_side_bits);

    const uint key_i = uint(keys_buf.data[uint(pc.keys_offset) + i]);
    state0 = ((hi ^ key_i) ^ state1) & left_mask;
    state1 = lo & right_mask;
    }

  return (state0 << right_side_bits) | state1;
  }

void main()
  {
  const uint local_tid = gl_LocalInvocationID.x;
  const uint tid       = gl_GlobalInvocationID.x;

  const uint in_loc = var_philox(tid, uint(pc.num_bits));
  aux_mem[local_tid] = (in_loc < uint(pc.n_elem)) ? 1u : 0u;
  barrier();

  uint offset = 1u;
  for (uint s = SHUFFLE_WG >> 1u; s > 0u; s >>= 1u)
    {
    if (local_tid < s)
      {
      const uint ai = offset * (2u * local_tid + 1u) - 1u;
      const uint bi = offset * (2u * local_tid + 2u) - 1u;
      aux_mem[bi] += aux_mem[ai];
      }
    offset *= 2u;
    barrier();
    }
  if (local_tid == 0u) { aux_mem[SHUFFLE_WG - 1u] = 0u; }
  barrier();
  for (uint s = 1u; s <= (SHUFFLE_WG >> 1u); s *= 2u)
    {
    offset >>= 1u;
    if (local_tid < s)
      {
      const uint ai = offset * (2u * local_tid + 1u) - 1u;
      const uint bi = offset * (2u * local_tid + 2u) - 1u;
      const uint t  = aux_mem[ai];
      aux_mem[ai]   = aux_mem[bi];
      aux_mem[bi]   += t;
      }
    barrier();
    }

  if (in_loc < uint(pc.n_elem))
    {
    const uint in_addr  = uint(pc.in_offset) + in_loc * uint(pc.in_incr);
    const uint out_pos  = aux_mem[local_tid] + uint(block_buf.data[uint(pc.block_offset) + gl_WorkGroupID.x]);
    const uint out_addr = uint(pc.out_offset) + out_pos * uint(pc.out_incr);
    for (uint i = 0u; i < uint(pc.elems_per_elem); ++i)
      {
      out_buf.data[out_addr + i * uint(pc.out_elem_stride)] = in_buf.data[in_addr + i * uint(pc.in_elem_stride)];
      }
    }
  }

)"
