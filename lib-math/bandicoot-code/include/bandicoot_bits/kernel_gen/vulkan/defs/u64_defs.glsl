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
bool coot_is_fp(const uint64_t x)                         { return false; }
bool coot_is_signed(const uint64_t x)                     { return false; }
bool coot_isnan(const uint64_t x)                         { return false; }
bool coot_isinf(const uint64_t x)                         { return false; }
bool coot_isfinite(const uint64_t x)                      { return true; }

// Conversion functions for uint64_t elements.
uint64_t coot_to_uint64_t(const bool x)                   { return uint64_t(x); }
#ifdef COOT_USE_INT8
uint64_t coot_to_uint64_t(const uint8_t x)                { return uint64_t(x); }
uint64_t coot_to_uint64_t(const int8_t x)                 { return uint64_t(x); }
#endif
#ifdef COOT_USE_INT16
uint64_t coot_to_uint64_t(const uint16_t x)               { return uint64_t(x); }
uint64_t coot_to_uint64_t(const int16_t x)                { return uint64_t(x); }
#endif
uint64_t coot_to_uint64_t(const uint x)                   { return uint64_t(x); }
uint64_t coot_to_uint64_t(const int x)                    { return uint64_t(x); }
uint64_t coot_to_uint64_t(const uint64_t x)               { return x; }
uint64_t coot_to_uint64_t(const int64_t x)                { return uint64_t(x); }
// uint64_t coot_to_uint64_t(const long x)                { return uint64_t(x); }
// #if defined(COOT_HAVE_FP16)
// uint64_t coot_to_uint64_t(const __half x)              { return uint64_t(x); }
// #endif
uint64_t coot_to_uint64_t(const float x)                  { return uint64_t(x); }
uint64_t coot_to_uint64_t(const double x)                 { return uint64_t(x); }
uint64_t coot_to_uint64_t(const cx_float x)               { return uint64_t(x.x); }
uint64_t coot_to_uint64_t(const cx_double x)              { return uint64_t(x.x); }

uint64_t coot_absdiff(const uint64_t x, const uint64_t y) { return (x > y) ? (x - y) : (y - x); }
uint64_t coot_min(const uint64_t x, const uint64_t y)     { return min(x, y); }
uint64_t coot_max(const uint64_t x, const uint64_t y)     { return max(x, y); }
uint64_t coot_conj(const uint64_t x)                      { return x; }
uint64_t coot_abs(const uint64_t x)                       { return x; }
uint64_t coot_sign(const uint64_t x)                      { return (x > uint64_t(0)) ? uint64_t(1) : uint64_t(0); }

uint64_t coot_plus(const uint64_t x, const uint64_t y)    { return x + y; }
uint64_t coot_minus(const uint64_t x, const uint64_t y)   { return x - y; }
uint64_t coot_times(const uint64_t x, const uint64_t y)   { return x * y; }
uint64_t coot_div(const uint64_t x, const uint64_t y)     { return x / y; }

#endif
)"
