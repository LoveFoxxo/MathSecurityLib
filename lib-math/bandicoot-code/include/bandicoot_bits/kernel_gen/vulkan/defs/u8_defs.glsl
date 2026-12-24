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
#ifdef COOT_USE_INT8
bool coot_is_fp(const uint8_t x)                       { return false; }
bool coot_is_signed(const uint8_t x)                   { return false; }
bool coot_isnan(const uint8_t x)                       { return false; }
bool coot_isinf(const uint8_t x)                       { return false; }
bool coot_isfinite(const uint8_t x)                    { return true; }

// Conversion functions for uint8_t elements.
uint8_t coot_to_uint8_t(const bool x)                  { return uint8_t(x); }
uint8_t coot_to_uint8_t(const uint x)                  { return uint8_t(x); }
uint8_t coot_to_uint8_t(const int x)                   { return uint8_t(x); }
#ifdef COOT_USE_INT64
uint8_t coot_to_uint8_t(const uint64_t x)              { return uint8_t(x); }
uint8_t coot_to_uint8_t(const int64_t x)               { return uint8_t(x); }
#endif
uint8_t coot_to_uint8_t(const float x)                 { return uint8_t(int(x)); }
uint8_t coot_to_uint8_t(const double x)                { return uint8_t(int64_t(x)); }
uint8_t coot_to_uint8_t(const uint8_t x)               { return x; }
uint8_t coot_to_uint8_t(const int8_t x)                { return uint8_t(x); }
#ifdef COOT_USE_INT16
uint8_t coot_to_uint8_t(const uint16_t x)              { return uint8_t(x); }
uint8_t coot_to_uint8_t(const int16_t x)               { return uint8_t(x); }
#endif

uint8_t coot_absdiff(const uint8_t x, const uint8_t y) { return (x > y) ? (x - y) : (y - x); }
uint8_t coot_min(const uint8_t x, const uint8_t y)     { return min(x, y); }
uint8_t coot_max(const uint8_t x, const uint8_t y)     { return max(x, y); }
uint8_t coot_conj(const uint8_t x)                     { return x; }
uint8_t coot_abs(const uint8_t x)                      { return x; }
uint8_t coot_sign(const uint8_t x)                     { return (x > uint8_t(0)) ? uint8_t(1) : uint8_t(0); }

uint8_t coot_plus(const uint8_t x, const uint8_t y)    { return x + y; }
uint8_t coot_minus(const uint8_t x, const uint8_t y)   { return x - y; }
uint8_t coot_times(const uint8_t x, const uint8_t y)   { return x * y; }
uint8_t coot_div(const uint8_t x, const uint8_t y)     { return x / y; }

#endif
)"
