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
#if IS_SIGNED
  #define MAX_BIT (eT1_BITS - 1u)
#else
  #define MAX_BIT eT1_BITS
#endif
#define LAST_BIT (eT1_BITS - 1u)

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer ABuf { eT1 data[]; } a_buf;
layout(set = 0, binding = 1, std430) buffer TmpBuf { eT1 data[]; } tmp_buf;

layout(push_constant) uniform PushConsts {
  UWORD a_offset;
  UWORD tmp_offset;
  UWORD base0;
  UWORD line_step;
  UWORD stride;
  UWORD line_len;
  UWORD num_lines;
} pc;

uint bit_of(eT1 v, uint b) { return uint((reinterpret_bits(v) >> uint_eT1(b)) & uint_eT1(1)); }

void main()
  {
  const uint line = gl_GlobalInvocationID.x;
  if (line >= uint(pc.num_lines))  { return; }

  const uint L      = uint(pc.line_len);
  const uint stride = uint(pc.stride);
  const uint a_off  = uint(pc.a_offset) + uint(pc.base0) + line * uint(pc.line_step);
  const uint t_off  = uint(pc.tmp_offset) + uint(pc.base0) + line * uint(pc.line_step);

  bool a_src = true;
  uint counts[2];

  for (uint b = 0u; b < MAX_BIT; ++b)
    {
    counts[0] = 0u; counts[1] = 0u;
    for (uint i = 0u; i < L; ++i)
      {
      const eT1 v          = a_src ? a_buf.data[a_off + i * stride] : tmp_buf.data[t_off + i * stride];
      counts[bit_of(v, b)] += 1u;
      }

    const uint c0 = counts[0], c1 = counts[1];
    counts[0] = 0u;
    counts[1] = c0;

    for (uint i = 0u; i < L; ++i)
      {
      const eT1 v = a_src ? a_buf.data[a_off + i * stride] : tmp_buf.data[t_off + i * stride];
      const uint out_index = counts[bit_of(v, b)]++;
      if (a_src) { tmp_buf.data[t_off + out_index * stride] = v; } else { a_buf.data[a_off + out_index * stride] = v; }
      }

    a_src = !a_src;
    }

#if IS_SIGNED
  counts[0] = 0u; counts[1] = 0u;
  for (uint i = 0u; i < L; ++i)
    {
    const eT1 v = a_src ? a_buf.data[a_off + i * stride] : tmp_buf.data[t_off + i * stride];
    counts[bit_of(v, LAST_BIT)] += 1u;
    }
  const uint npos = counts[0], nneg = counts[1];

#if IS_FP
  counts[0] = nneg;
  counts[1] = (nneg == 0u) ? 0u : nneg - 1u;
#else
  counts[0] = nneg;
  counts[1] = 0u;
#endif

  for (uint i = 0u; i < L; ++i)
    {
    const eT1 v          = a_src ? a_buf.data[a_off + i * stride] : tmp_buf.data[t_off + i * stride];
    const uint bit_val   = bit_of(v, LAST_BIT);
    const uint out_index = counts[bit_val];
#if IS_FP
    counts[bit_val] += (bit_val == 1u) ? uint(-1) : 1u;
#else
    counts[bit_val] += 1u;
#endif
    if (a_src) { tmp_buf.data[t_off + out_index * stride] = v; } else { a_buf.data[a_off + out_index * stride] = v; }
    }

  a_src = !a_src;
#endif
  }

)"
