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
bool coot_is_fp(const int x)                        { return false; }
bool coot_is_signed(const int x)                    { return true; }
bool coot_isnan(const int x)                        { return false; }
bool coot_isinf(const int x)                        { return false; }
bool coot_isfinite(const int x)                     { return true; }

// Conversion functions for int elements.
int coot_to_int(const bool x)                       { return int(x); }
#ifdef COOT_USE_INT8
int coot_to_int(const uint8_t x)                    { return int(x); }
int coot_to_int(const int8_t x)                     { return int(x); }
#endif
#ifdef COOT_USE_INT16
int coot_to_int(const uint16_t x)                   { return int(x); }
int coot_to_int(const int16_t x)                    { return int(x); }
#endif
int coot_to_int(const uint x)                       { return int(x); }
int coot_to_int(const int x)                        { return x; }
#ifdef COOT_USE_INT64
int coot_to_int(const uint64_t x)                   { return int(x); }
int coot_to_int(const int64_t x)                    { return int(x); }
#endif
// int coot_to_int(const long x)                    { return int(x); }
// #if defined(COOT_HAVE_FP16)
// int coot_to_int(const __half x)                  { return int(x); }
// #endif
int coot_to_int(const float x)                      { return int(x); }
int coot_to_int(const double x)                     { return int(x); }
int coot_to_int(const cx_float x)                   { return int(x.x); }
int coot_to_int(const cx_double x)                  { return int(x.x); }

int coot_absdiff(const int x, const int y)          { return abs(x - y); }
int coot_min(const int x, const int y)              { return min(x, y); }
int coot_max(const int x, const int y)              { return max(x, y); }
int coot_conj(const int x)                          { return x; }
int coot_abs(const int x)                           { return abs(x); }
int coot_sign(const int x)                          { return (x > 0) ? 1 : ( (x == 0) ? 0 : -1 ); }

int coot_plus(const int x, const int y)             { return x + y; }
int coot_minus(const int x, const int y)            { return x - y; }
int coot_times(const int x, const int y)            { return x * y; }
int coot_div(const int x, const int y)              { return x / y; }

)"
