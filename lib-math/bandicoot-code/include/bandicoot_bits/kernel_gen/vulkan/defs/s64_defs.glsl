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
#ifdef COOT_USE_INT64
bool coot_is_fp(const int64_t x)                       { return false; }
bool coot_is_signed(const int64_t x)                   { return true; }
bool coot_isnan(const int64_t x)                       { return false; }
bool coot_isinf(const int64_t x)                       { return false; }
bool coot_isfinite(const int64_t x)                    { return true; }

// Conversion functions for int64_t elements.
int64_t coot_to_int64_t(const bool x)                  { return int64_t(x); }
#ifdef COOT_USE_INT8
int64_t coot_to_int64_t(const uint8_t x)               { return int64_t(x); }
int64_t coot_to_int64_t(const int8_t x)                { return int64_t(x); }
#endif
#ifdef COOT_USE_INT16
int64_t coot_to_int64_t(const uint16_t x)              { return int64_t(x); }
int64_t coot_to_int64_t(const int16_t x)               { return int64_t(x); }
#endif
int64_t coot_to_int64_t(const uint x)                  { return int64_t(x); }
int64_t coot_to_int64_t(const int x)                   { return int64_t(x); }
int64_t coot_to_int64_t(const uint64_t x)              { return int64_t(x); }
int64_t coot_to_int64_t(const int64_t x)               { return x; }
// #if defined(COOT_HAVE_FP16)
// int64_t coot_to_int64_t(const __half x)             { return int64_t(x); }
// #endif
int64_t coot_to_int64_t(const float x)                 { return int64_t(x); }
int64_t coot_to_int64_t(const double x)                { return int64_t(x); }
int64_t coot_to_int64_t(const cx_float x)              { return int64_t(x.x); }
int64_t coot_to_int64_t(const cx_double x)             { return int64_t(x.x); }

int64_t coot_absdiff(const int64_t x, const int64_t y) { return abs(x - y); }
int64_t coot_min(const int64_t x, const int64_t y)     { return min(x, y); }
int64_t coot_max(const int64_t x, const int64_t y)     { return max(x, y); }
int64_t coot_conj(const int64_t x)                     { return x; }
int64_t coot_abs(const int64_t x)                      { return abs(x); }
int64_t coot_sign(const int64_t x)                     { return (x > int64_t(0)) ? int64_t(1) : ( (x == int64_t(0)) ? int64_t(0) : int64_t(-1) ); }

int64_t coot_plus(const int64_t x, const int64_t y)    { return x + y; }
int64_t coot_minus(const int64_t x, const int64_t y)   { return x - y; }
int64_t coot_times(const int64_t x, const int64_t y)   { return x * y; }
int64_t coot_div(const int64_t x, const int64_t y)     { return x / y; }

#endif
)"
