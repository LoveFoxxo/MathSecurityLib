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

layout(set = 0, binding = 0, std430) readonly buffer ABuf { ET data[]; } a_buf;
layout(set = 0, binding = 1, std430) readonly buffer XBuf { ET data[]; } x_buf;
layout(set = 0, binding = 2, std430) buffer YBuf { ET data[]; } y_buf;

layout(push_constant) uniform PushConsts {
  UWORD n;
  UWORD ldda;
  UWORD dA_offset;
  UWORD dx_offset;
  UWORD incx;
  UWORD dy_offset;
  UWORD incy;
  ET    alpha;
  ET    beta;
} pc;

void main()
  {
  uint i = gl_GlobalInvocationID.x;

  if (i >= uint(pc.n))
    {
    return;
    }

  ET sum = ET(0);

  for (uint j = 0u; j < uint(pc.n); ++j)
    {
    ET a_val;
#if defined(UPLO_UPPER)
    if (i <= j)
      {
      a_val = a_buf.data[uint(pc.dA_offset) + i + j * uint(pc.ldda)];
      }
    else
      {
      a_val = a_buf.data[uint(pc.dA_offset) + j + i * uint(pc.ldda)];
      }
#else
    if (i >= j)
      {
      a_val = a_buf.data[uint(pc.dA_offset) + i + j * uint(pc.ldda)];
      }
    else
      {
      a_val = a_buf.data[uint(pc.dA_offset) + j + i * uint(pc.ldda)];
      }
#endif

    sum += a_val * x_buf.data[uint(pc.dx_offset) + j * uint(pc.incx)];
    }

  uint y_idx = uint(pc.dy_offset) + i * uint(pc.incy);

  y_buf.data[y_idx] = pc.alpha * sum + pc.beta * y_buf.data[y_idx];
  }

)"
