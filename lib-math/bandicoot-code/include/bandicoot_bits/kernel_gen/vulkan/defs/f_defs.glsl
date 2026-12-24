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

#ifndef COOT_HAS_F_DEFS
#define COOT_HAS_F_DEFS

bool coot_is_fp(const float x)                   { return true; }
bool coot_is_signed(const float x)               { return true; }
bool coot_isnan(const float x)                   { return isnan(x); }
bool coot_isinf(const float x)                   { return isinf(x); }
bool coot_isfinite(const float x)                { return !isnan(x) && !isinf(x); }

// Conversion functions for float elements.
float coot_to_float(const bool x)                { return float(x); }
#ifdef COOT_USE_INT8
float coot_to_float(const uint8_t x)             { return float(x); }
float coot_to_float(const int8_t x)              { return float(x); }
#endif
#ifdef COOT_USE_INT16
float coot_to_float(const uint16_t x)            { return float(x); }
float coot_to_float(const int16_t x)             { return float(x); }
#endif
float coot_to_float(const uint x)                { return float(x); }
float coot_to_float(const int x)                 { return float(x); }
#ifdef COOT_USE_INT64
float coot_to_float(const uint64_t x)            { return float(x); }
float coot_to_float(const int64_t x)             { return float(x); }
#endif
// float coot_to_float(const long x)             { return float(x); }
// #if defined(COOT_HAVE_FP16)
// float coot_to_float(const __half x)           { return float(x); }
// #endif
float coot_to_float(const float x)               { return x; }
float coot_to_float(const double x)              { return float(x); }
float coot_to_float(const cx_float x)            { return x.x; }
float coot_to_float(const cx_double x)           { return float(x.x); }

float coot_absdiff(const float x, const float y) { return abs(x - y); }
float coot_min(const float x, const float y)     { return min(x, y); }
float coot_max(const float x, const float y)     { return max(x, y); }
float coot_conj(const float x)                   { return x; }
float coot_abs(const float x)                    { return abs(x); }
float coot_sign(const float x)                   { return (x > 0.0f) ? 1.0f : ( (x < 0.0f) ? -1.0f : ( (x == 0.0f) ? 0.0f : x ) ); }

float coot_plus(const float x, const float y)    { return x + y; }
float coot_minus(const float x, const float y)   { return x - y; }
float coot_times(const float x, const float y)   { return x * y; }
float coot_div(const float x, const float y)     { return x / y; }

// GLSL has no lgamma().
float coot_flt_lgamma_pos(const float x)
  {
  const float c0 = 0.99999999999980993;
  const float c1 = 676.5203681218851;
  const float c2 = -1259.1392167224028;
  const float c3 = 771.32342877765313;
  const float c4 = -176.61502916214059;
  const float c5 = 12.507343278686905;
  const float c6 = -0.13857109526572012;
  const float c7 = 9.9843695780195716e-6;
  const float c8 = 1.5056327351493116e-7;

  const float z = x - 1.0;
  const float a = c0 + c1 / (z + 1.0) + c2 / (z + 2.0) + c3 / (z + 3.0) + c4 / (z + 4.0)
                     + c5 / (z + 5.0) + c6 / (z + 6.0) + c7 / (z + 7.0) + c8 / (z + 8.0);
  const float t = z + 7.5;

  const float HALF_LOG_TWO_PI = 0.91893853320467274178;
  return HALF_LOG_TWO_PI + (z + 0.5) * log(t) - t + log(a);
  }

float lgamma(const float x)
  {
  if (isnan(x)) { return x; }
  if (abs(x - 1.0) < 0.15 || abs(x - 2.0) < 0.15)
    {
    const float GAMMA_E = 0.57721566490153286;
    const float C2      = 0.82246703342411321;
    const float C3      = -0.40068563438653143;
    const float C4      = 0.27058080842778455;
    const float C5      = -0.20738555102867399;
    const float C6      = 0.16955717699740818;
    const float C7      = -0.14404989675324430;
    const float e = (x < 1.5) ? (x - 1.0) : (x - 2.0);
    float r = (((((C7 * e + C6) * e + C5) * e + C4) * e + C3) * e + C2) * e * e - GAMMA_E * e;
    if (x >= 1.5) { r += log(1.0 + e); }
    return r;
    }
  if (x < 0.5)
    {
    const float PI = 3.14159265358979323846;
    const float s = abs(sin(PI * x));
    if (s == 0.0) { return uintBitsToFloat(0x7F800000u); }
    return log(PI / s) - coot_flt_lgamma_pos(1.0 - x);
    }
  return coot_flt_lgamma_pos(x);
  }

float coot_type_min(const float x)               { return -3.402823466e38; }
float coot_type_minpos(const float x)            { return 1.175494351e-38; }
float coot_type_max(const float x)               { return 3.402823466e38; }

// GLSL has no log10(), exp10(), erf(), erfc().
float log10(const float x)                       { return log(x) * 0.43429448190325182765; }
float exp10(const float x)
  {
  if (x == floor(x) && abs(x) <= 38.0)
    {
    float r = 1.0;
    for (int k = 0; k < int(abs(x)); ++k) { r *= 10.0; }
    return (x < 0.0) ? (1.0 / r) : r;
    }
  return exp2(x * 3.32192809488736234787);
  }

float erfc(const float x)
  {
  const float t = 1.0 / (1.0 + 0.5 * abs(x));
  const float tau = t * exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
                    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                    t * (-0.82215223 + t * 0.17087277)))))))));
  return (x >= 0.0) ? tau : (2.0 - tau);
  }

float erf(const float x)
  {
  const float ax = abs(x);
  if (ax < 1.0)
    {
    const float x2 = x * x;
    float term = x;
    float sum  = x;
    for (int k = 1; k <= 10; ++k) { term *= -x2 / float(k); sum += term / float(2 * k + 1); }
    return 1.1283791670955126 * sum;
    }
  return (x >= 0.0) ? (1.0 - erfc(ax)) : (erfc(ax) - 1.0);
  }

float pow(const float x, const float y)
  {
  if (y == 0.0)             { return 1.0; }
  if (isnan(x) || isnan(y)) { return x + y; }
  if (x == 1.0)             { return 1.0; }
  if (x == 0.0)             { return (y > 0.0) ? 0.0 : uintBitsToFloat(0x7F800000u); }

  float ax = abs(x);
  bool negate = false;
  if (x < 0.0)
    {
    if (!isinf(y) && y != floor(y)) { return uintBitsToFloat(0x7FC00000u); }
    negate = (!isinf(y)) && (floor(y * 0.5) * 2.0 != floor(y));
    }
  if (ax == 1.0) { return negate ? -1.0 : 1.0; }

  const float r = exp2(y * log2(ax));
  return negate ? -r : r;
  }

float atan2(const float y, const float x)        { return atan(y, x); }

float hypot(const float x, const float y)
  {
  const float ax = abs(x);
  const float ay = abs(y);
  const float m = max(ax, ay);
  if (m == 0.0) { return 0.0; }
  const float p = min(ax, ay) / m;
  return m * sqrt(1.0 + p * p);
  }

#endif

)"
