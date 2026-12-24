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

layout(set = 0, binding = 0, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 1, std430) readonly buffer BBuf { ET data[]; } b_buf;
layout(set = 0, binding = 2, std430) readonly buffer CInBuf { ET data[]; } c_in_buf;
layout(set = 0, binding = 3, std430) buffer COutBuf { ET data[]; } c_out_buf;

layout(push_constant) uniform PushConsts {
  UWORD n;
  UWORD K;
  UWORD ldda;
  UWORD lddb;
  UWORD lddc;
  UWORD lddc_out;
  UWORD dA_offset;
  UWORD dB_offset;
  UWORD dC_offset;
  UWORD dC_out_offset;
  UWORD uplo;
  UWORD trans;
  ET    alpha;
  ET    beta;
} pc;

void main()
  {
  uint i = gl_GlobalInvocationID.x;
  uint j = gl_GlobalInvocationID.y;

  if (i >= uint(pc.n) || j >= uint(pc.n))
    {
    return;
    }

  if ((pc.uplo == 1u && i > j) || (pc.uplo == 2u && i < j))
    {
    return;
    }

  uint a_i_stride = (pc.trans != 0u) ? uint(pc.ldda) : 1u;
  uint a_k_stride = (pc.trans != 0u) ? 1u : uint(pc.ldda);
  uint b_i_stride = (pc.trans != 0u) ? uint(pc.lddb) : 1u;
  uint b_k_stride = (pc.trans != 0u) ? 1u : uint(pc.lddb);

  ET s1 = ET(0);
  ET s2 = ET(0);

  for (uint kk = 0u; kk < uint(pc.K); ++kk)
    {
    ET a_ik = a_buf.data[uint(pc.dA_offset) + i * a_i_stride + kk * a_k_stride];
    ET a_jk = a_buf.data[uint(pc.dA_offset) + j * a_i_stride + kk * a_k_stride];
    ET b_ik = b_buf.data[uint(pc.dB_offset) + i * b_i_stride + kk * b_k_stride];
    ET b_jk = b_buf.data[uint(pc.dB_offset) + j * b_i_stride + kk * b_k_stride];

    s1 += a_ik * b_jk;
    s2 += b_ik * a_jk;
    }

  uint c_in_idx  = uint(pc.dC_offset) + i + j * uint(pc.lddc);
  uint c_out_idx = uint(pc.dC_out_offset) + i + j * uint(pc.lddc_out);

  c_out_buf.data[c_out_idx] = pc.alpha * (s1 + s2) + pc.beta * c_in_buf.data[c_in_idx];
  }

)"
