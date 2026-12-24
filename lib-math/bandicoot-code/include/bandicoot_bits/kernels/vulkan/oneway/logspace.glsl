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
#if IS_DOUBLE

// GLSL has no double-precision pow(), so for double we evaluate 10^x ourselves
// to full precision.
double coot_pow10(const double x)
  {
  const double LOG2_10 = 3.3219280948873623lf;
  const double LN2     = 0.6931471805599453lf;

  const double t = x * LOG2_10;
  const double n = floor(t + 0.5lf);
  const double z = (t - n) * LN2;

  double term = 1.0lf;
  double sum  = 1.0lf;
  for (int k = 1; k <= 18; ++k) { term *= z / double(k); sum += term; }

  int64_t e = int64_t(n) + int64_t(1023);
  if (e < int64_t(0))    { e = int64_t(0); }
  if (e > int64_t(2047)) { e = int64_t(2047); }
  const double p2n = uint64BitsToDouble(uint64_t(e) << 52);

  return sum * p2n;
  }

#define COOT_POW10(x) coot_pow10(x)
#else
#define COOT_POW10(x) pow(float(10.0), float(x))
#endif

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) buffer OutBuf { eT1 data[]; } out_buf;
layout(set = 0, binding = 1, std430) readonly buffer ScalarBuf { eT1 data[]; } scalar_buf;

layout(push_constant) uniform PushConsts {
  UWORD out_offset;
  UWORD scalar_offset;
  UWORD mem_incr;
  UWORD num;
} pc;

void main()
  {
  const uint idx = gl_GlobalInvocationID.x;
  if (idx >= uint(pc.num))  { return; }

  const eT1 start = scalar_buf.data[uint(pc.scalar_offset) + 0u];
  const eT1 step  = scalar_buf.data[uint(pc.scalar_offset) + 1u];

  const fp_eT1 expo = TO_FP_ET1(start) + TO_FP_ET1(step) * TO_FP_ET1(idx);
  out_buf.data[uint(pc.out_offset) + idx * uint(pc.mem_incr)] = TO_ET1(COOT_POW10(expo));
  }
)"
