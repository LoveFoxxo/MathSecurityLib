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

#ifndef COOT_HAS_D_DEFS
#define COOT_HAS_D_DEFS

bool coot_is_fp(const double x)                     { return true; }
bool coot_is_signed(const double x)                 { return true; }
bool coot_isnan(const double x)                     { return isnan(x); }
bool coot_isinf(const double x)                     { return isinf(x); }
bool coot_isfinite(const double x)                  { return !isnan(x) && !isinf(x); }

// Conversion functions for double elements.
double coot_to_double(const bool x)                 { return double(x); }
#ifdef COOT_USE_INT8
double coot_to_double(const uint8_t x)              { return double(x); }
double coot_to_double(const int8_t x)               { return double(x); }
#endif
#ifdef COOT_USE_INT16
double coot_to_double(const uint16_t x)             { return double(x); }
double coot_to_double(const int16_t x)              { return double(x); }
#endif
double coot_to_double(const uint x)                 { return double(x); }
double coot_to_double(const int x)                  { return double(x); }
#ifdef COOT_USE_INT64
double coot_to_double(const uint64_t x)             { return double(x); }
double coot_to_double(const int64_t x)              { return double(x); }
#endif
// double coot_to_double(const long x)              { return double(x); }
// double coot_to_double(const __half x)            { return double(x); }
double coot_to_double(const float x)                { return double(x); }
double coot_to_double(const double x)               { return x; }
double coot_to_double(const cx_float x)             { return double(x.x); }
double coot_to_double(const cx_double x)            { return x.x; }

double coot_absdiff(const double x, const double y) { return abs(x - y); }
double coot_min(const double x, const double y)     { return min(x, y); }
double coot_max(const double x, const double y)     { return max(x, y); }
double coot_conj(const double x)                    { return x; }
double coot_abs(const double x)                     { return abs(x); }
double coot_sign(const double x)                    { return (x > 0.0lf) ? 1.0lf : ( (x < 0.0lf) ? -1.0lf : ( (x == 0.0lf) ? 0.0lf : x ) ); }

double coot_plus(const double x, const double y)    { return x + y; }
double coot_minus(const double x, const double y)   { return x - y; }
double coot_times(const double x, const double y)   { return x * y; }
double coot_div(const double x, const double y)     { return x / y; }

// Vulkan doesn't support double-precision math operations, so we have to
// define our own.

double coot_dbl_scale2(const double x, const int n)
  {
  int e = n;
  double r = x;
  if (e > 1023)  { r *= uint64BitsToDouble(uint64_t(1023 + 1023) << 52); e -= 1023; if (e > 1023) { e = 1023; } }
  if (e < -1022) { r *= uint64BitsToDouble(uint64_t(-1000 + 1023) << 52); e += 1000; if (e < -1022) { e = -1022; } }
  return r * uint64BitsToDouble(uint64_t(e + 1023) << 52);
  }

double exp(const double x)
  {
  if (isnan(x)) { return x; }
  if (x >  709.782712893384lf) { return uint64BitsToDouble(uint64_t(0x7FF00000u) << 32); }
  if (x < -745.133219101941lf) { return 0.0lf; }

  const double INV_LN2 = 1.44269504088896340736lf;
  const double LN2_HI  = 0.693147180369123816490lf;
  const double LN2_LO  = 1.90821492927058770002e-10lf;

  const double n = floor(x * INV_LN2 + 0.5lf);
  const double r = (x - n * LN2_HI) - n * LN2_LO;

  double term = 1.0lf;
  double sum  = 1.0lf;
  for (int k = 1; k <= 17; ++k) { term *= r / double(k); sum += term; }

  return coot_dbl_scale2(sum, int(n));
  }

double exp2(const double x)
  {
  if (isnan(x)) { return x; }
  if (x >  1024.0lf) { return uint64BitsToDouble(uint64_t(0x7FF00000u) << 32); }
  if (x < -1075.0lf) { return 0.0lf; }

  const double LN2_HI = 0.693147180369123816490lf;
  const double LN2_LO = 1.90821492927058770002e-10lf;

  const double n = floor(x + 0.5lf);
  const double f = x - n;
  const double r = f * LN2_HI + f * LN2_LO;

  double term = 1.0lf;
  double sum  = 1.0lf;
  for (int k = 1; k <= 17; ++k) { term *= r / double(k); sum += term; }

  return coot_dbl_scale2(sum, int(n));
  }

double exp10(const double x)
  {
  if (x == floor(x) && abs(x) <= 308.0lf)
    {
    double r = 1.0lf;
    for (int k = 0; k < int(abs(x)); ++k) { r *= 10.0lf; }
    return (x < 0.0lf) ? (1.0lf / r) : r;
    }
  const double LOG2_10 = 3.32192809488736234787lf;
  return exp2(x * LOG2_10);
  }

double log(const double x)
  {
  if (isnan(x))     { return x; }
  if (x < 0.0lf)    { return uint64BitsToDouble(uint64_t(0x7FF80000u) << 32); }
  if (x == 0.0lf)   { return uint64BitsToDouble(uint64_t(0xFFF00000u) << 32); }
  if (isinf(x))     { return x; }

  uint64_t bits = doubleBitsToUint64(x);
  int e = int((bits >> 52) & uint64_t(0x7FF)) - 1023;
  double xn = x;
  if (e == -1023)
    {
    xn = x * 18014398509481984.0lf;
    bits = doubleBitsToUint64(xn);
    e = int((bits >> 52) & uint64_t(0x7FF)) - 1023 - 54;
    }
  double m = uint64BitsToDouble((bits & uint64_t(0x000FFFFFFFFFFFFFul)) | (uint64_t(1023) << 52));
  if (m > 1.41421356237309504880lf) { m *= 0.5lf; e += 1; }

  const double s  = (m - 1.0lf) / (m + 1.0lf);
  const double s2 = s * s;

  double term = s;
  double sum  = s;
  for (int k = 1; k <= 13; ++k) { term *= s2; sum += term / double(2 * k + 1); }

  const double LN2_HI = 0.693147180369123816490lf;
  const double LN2_LO = 1.90821492927058770002e-10lf;

  return double(e) * LN2_HI + (2.0lf * sum + double(e) * LN2_LO);
  }

double log2(const double x)
  {
  const double INV_LN2 = 1.44269504088896340736lf;
  return log(x) * INV_LN2;
  }

double log10(const double x)
  {
  const double INV_LN10 = 0.434294481903251827651lf;
  return log(x) * INV_LN10;
  }

double pow(const double x, const double y)
  {
  if (y == 0.0lf)           { return 1.0lf; }
  if (isnan(x) || isnan(y)) { return x + y; }
  if (x == 1.0lf)           { return 1.0lf; }
  if (x == 0.0lf)           { return (y > 0.0lf) ? 0.0lf : uint64BitsToDouble(uint64_t(0x7FF00000u) << 32); }

  double ax = abs(x);
  bool negate = false;
  if (x < 0.0lf)
    {
    if (!isinf(y) && y != floor(y)) { return uint64BitsToDouble(uint64_t(0x7FF80000u) << 32); }
    negate = (!isinf(y)) && (floor(y * 0.5lf) * 2.0lf != floor(y));
    }
  if (ax == 1.0lf) { return negate ? -1.0lf : 1.0lf; }

  const double r = exp2(y * log2(ax));
  return negate ? -r : r;
  }

int coot_dbl_rempio2(const double x, out double r)
  {
  const double INV_PIO2 = 0.636619772367581343076lf;
  const double PIO2_HI  = 1.57079632673412561417lf;
  const double PIO2_LO  = 6.07710050650619224932e-11lf;
  const double PIO2_LO2 = 2.02226624879595063154e-21lf;

  const double n = floor(x * INV_PIO2 + 0.5lf);
  r = ((x - n * PIO2_HI) - n * PIO2_LO) - n * PIO2_LO2;

  const double m4 = n - 4.0lf * floor(n * 0.25lf);
  return int(m4);
  }

double coot_dbl_sinpoly(const double r)
  {
  const double r2 = r * r;
  double term = r;
  double sum  = r;
  for (int k = 1; k <= 10; ++k) { term *= -r2 / double((2 * k) * (2 * k + 1)); sum += term; }
  return sum;
  }

double coot_dbl_cospoly(const double r)
  {
  const double r2 = r * r;
  double term = 1.0lf;
  double sum  = 1.0lf;
  for (int k = 1; k <= 10; ++k) { term *= -r2 / double((2 * k - 1) * (2 * k)); sum += term; }
  return sum;
  }

double sin(const double x)
  {
  if (isnan(x) || isinf(x)) { return uint64BitsToDouble(uint64_t(0x7FF80000u) << 32); }
  double r;
  const int k = coot_dbl_rempio2(x, r);
  if (k == 0) { return  coot_dbl_sinpoly(r); }
  if (k == 1) { return  coot_dbl_cospoly(r); }
  if (k == 2) { return -coot_dbl_sinpoly(r); }
  return -coot_dbl_cospoly(r);
  }

double cos(const double x)
  {
  if (isnan(x) || isinf(x)) { return uint64BitsToDouble(uint64_t(0x7FF80000u) << 32); }
  double r;
  const int k = coot_dbl_rempio2(x, r);
  if (k == 0) { return  coot_dbl_cospoly(r); }
  if (k == 1) { return -coot_dbl_sinpoly(r); }
  if (k == 2) { return -coot_dbl_cospoly(r); }
  return coot_dbl_sinpoly(r);
  }

double tan(const double x)
  {
  return sin(x) / cos(x);
  }

double coot_dbl_lgamma_pos(const double x)
  {
  const double c0 = 0.99999999999980993lf;
  const double c1 = 676.5203681218851lf;
  const double c2 = -1259.1392167224028lf;
  const double c3 = 771.32342877765313lf;
  const double c4 = -176.61502916214059lf;
  const double c5 = 12.507343278686905lf;
  const double c6 = -0.13857109526572012lf;
  const double c7 = 9.9843695780195716e-6lf;
  const double c8 = 1.5056327351493116e-7lf;

  const double z = x - 1.0lf;
  const double a = c0 + c1 / (z + 1.0lf) + c2 / (z + 2.0lf) + c3 / (z + 3.0lf) + c4 / (z + 4.0lf)
                      + c5 / (z + 5.0lf) + c6 / (z + 6.0lf) + c7 / (z + 7.0lf) + c8 / (z + 8.0lf);
  const double t = z + 7.5lf;

  const double HALF_LOG_TWO_PI = 0.91893853320467274178lf;
  return HALF_LOG_TWO_PI + (z + 0.5lf) * log(t) - t + log(a);
  }

double lgamma(const double x)
  {
  if (isnan(x)) { return x; }
  if (x < 0.5lf)
    {
    const double PI = 3.14159265358979323846lf;
    const double s = abs(sin(PI * x));
    if (s == 0.0lf) { return uint64BitsToDouble(uint64_t(0x7FF00000u) << 32); }
    return log(PI / s) - coot_dbl_lgamma_pos(1.0lf - x);
    }
  return coot_dbl_lgamma_pos(x);
  }

double coot_type_min(const double x)    { return -1.7976931348623157e308lf; }
double coot_type_minpos(const double x) { return 2.2250738585072014e-308lf; }
double coot_type_max(const double x)    { return 1.7976931348623157e308lf; }

double erfc(const double x)
  {
  const double t = 1.0lf / (1.0lf + 0.5lf * abs(x));
  const double tau = t * exp(-x * x - 1.26551223lf + t * (1.00002368lf + t * (0.37409196lf + t * (0.09678418lf +
                     t * (-0.18628806lf + t * (0.27886807lf + t * (-1.13520398lf + t * (1.48851587lf +
                     t * (-0.82215223lf + t * 0.17087277lf)))))))));
  return (x >= 0.0lf) ? tau : (2.0lf - tau);
  }

double erf(const double x)
  {
  const double ax = abs(x);
  if (ax < 1.0lf)
    {
    // Taylor series: erf(x) = 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1))
    const double x2 = x * x;
    double term = x;
    double sum  = x;
    for (int k = 1; k <= 16; ++k) { term *= -x2 / double(k); sum += term / double(2 * k + 1); }
    return 1.12837916709551257390lf * sum;
    }
  return (x >= 0.0lf) ? (1.0lf - erfc(ax)) : (erfc(ax) - 1.0lf);
  }

double sinh(const double x)
  {
  const double ax = abs(x);
  if (ax < 1.0lf)
    {
    // Taylor series: x + x^3/3! + x^5/5! + ...
    const double x2 = x * x;
    double term = x;
    double sum  = x;
    for (int k = 1; k <= 12; ++k) { term *= x2 / double((2 * k) * (2 * k + 1)); sum += term; }
    return sum;
    }
  const double e = exp(ax);
  const double r = 0.5lf * (e - 1.0lf / e);
  return (x < 0.0lf) ? -r : r;
  }

double cosh(const double x)
  {
  const double e = exp(abs(x));
  return 0.5lf * (e + 1.0lf / e);
  }

double tanh(const double x)
  {
  const double ax = abs(x);
  if (ax > 20.0lf) { return (x < 0.0lf) ? -1.0lf : 1.0lf; }
  const double t = exp(2.0lf * ax);
  const double r = (t - 1.0lf) / (t + 1.0lf);
  return (x < 0.0lf) ? -r : r;
  }

double atan(const double x)
  {
  if (isnan(x)) { return x; }
  const double PIO2 = 1.57079632679489661923lf;
  const double PIO4 = 0.785398163397448309616lf;

  const double ax = abs(x);
  double t;
  double base;
  bool inverted = (ax > 1.0lf);
  t = inverted ? (1.0lf / ax) : ax;

  bool shifted = (t > 0.414213562373095048802lf);
  base = shifted ? PIO4 : 0.0lf;
  t = shifted ? ((t - 1.0lf) / (t + 1.0lf)) : t;

  const double t2 = t * t;
  double term = t;
  double sum  = t;
  for (int k = 1; k <= 24; ++k) { term *= -t2; sum += term / double(2 * k + 1); }

  double r = base + sum;
  if (inverted) { r = PIO2 - r; }
  return (x < 0.0lf) ? -r : r;
  }

double asin(const double x)
  {
  if (isnan(x)) { return x; }
  if (abs(x) > 1.0lf) { return uint64BitsToDouble(uint64_t(0x7FF80000u) << 32); }
  const double PIO2 = 1.57079632679489661923lf;
  if (abs(x) == 1.0lf) { return (x < 0.0lf) ? -PIO2 : PIO2; }
  return atan(x / sqrt(1.0lf - x * x));
  }

double acos(const double x)
  {
  const double PIO2 = 1.57079632679489661923lf;
  return PIO2 - asin(x);
  }

double asinh(const double x)
  {
  const double ax = abs(x);
  const double r = log(ax + sqrt(ax * ax + 1.0lf));
  return (x < 0.0lf) ? -r : r;
  }

double acosh(const double x)
  {
  if (x < 1.0lf) { return uint64BitsToDouble(uint64_t(0x7FF80000u) << 32); }
  return log(x + sqrt(x * x - 1.0lf));
  }

double atanh(const double x)
  {
  if (abs(x) > 1.0lf) { return uint64BitsToDouble(uint64_t(0x7FF80000u) << 32); }
  return 0.5lf * log((1.0lf + x) / (1.0lf - x));
  }

double atan2(const double y, const double x)
  {
  const double PI   = 3.14159265358979323846lf;
  const double PIO2 = 1.57079632679489661923lf;
  if (isnan(y) || isnan(x)) { return y + x; }
  if (x > 0.0lf) { return atan(y / x); }
  if (x < 0.0lf) { return (y >= 0.0lf) ? (atan(y / x) + PI) : (atan(y / x) - PI); }
  if (y > 0.0lf) { return PIO2; }
  if (y < 0.0lf) { return -PIO2; }
  return 0.0lf;
  }

double hypot(const double x, const double y)
  {
  const double ax = abs(x);
  const double ay = abs(y);
  const double m = max(ax, ay);
  if (m == 0.0lf) { return 0.0lf; }
  const double p = min(ax, ay) / m;
  return m * sqrt(1.0lf + p * p);
  }

#endif

)"
