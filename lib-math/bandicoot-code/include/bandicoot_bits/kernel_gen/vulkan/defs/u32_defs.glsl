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
bool coot_is_fp(const uint x)                    { return false; }
bool coot_is_signed(const uint x)                { return false; }
bool coot_isnan(const uint x)                    { return false; }
bool coot_isinf(const uint x)                    { return false; }
bool coot_isfinite(const uint x)                 { return true; }

// Conversion functions for uint elements.
uint coot_to_uint(const bool x)                  { return uint(x); }
#ifdef COOT_USE_INT8
uint coot_to_uint(const uint8_t x)               { return uint(x); }
uint coot_to_uint(const int8_t x)                { return uint(x); }
#endif
#ifdef COOT_USE_INT16
uint coot_to_uint(const uint16_t x)              { return uint(x); }
uint coot_to_uint(const int16_t x)               { return uint(x); }
#endif
uint coot_to_uint(const uint x)                  { return x; }
uint coot_to_uint(const int x)                   { return uint(x); }
#ifdef COOT_USE_INT64
uint coot_to_uint(const uint64_t x)              { return uint(x); }
uint coot_to_uint(const int64_t x)               { return uint(x); }
#endif
// uint coot_to_uint(const long x)               { return uint(x); }
// #if defined(COOT_HAVE_FP16)
// uint coot_to_uint(const __half x)             { return uint(x); }
// #endif
uint coot_to_uint(const float x)                 { return uint(x); }
uint coot_to_uint(const double x)                { return uint(x); }
uint coot_to_uint(const cx_float x)              { return uint(x.x); }
uint coot_to_uint(const cx_double x)             { return uint(x.x); }

uint coot_absdiff(const uint x, const uint y)    { return (x > y) ? (x - y) : (y - x); }
uint coot_min(const uint x, const uint y)        { return min(x, y); }
uint coot_max(const uint x, const uint y)        { return max(x, y); }
uint coot_conj(const uint x)                     { return x; }
uint coot_abs(const uint x)                      { return x; }
uint coot_sign(const uint x)                     { return (x > 0u) ? 1u : 0u; }

uint coot_plus(const uint x, const uint y)       { return x + y; }
uint coot_minus(const uint x, const uint y)      { return x - y; }
uint coot_times(const uint x, const uint y)      { return x * y; }
uint coot_div(const uint x, const uint y)        { return x / y; }

)"
