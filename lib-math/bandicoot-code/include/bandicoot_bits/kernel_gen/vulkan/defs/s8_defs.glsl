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
bool coot_is_fp(const int8_t x)                     { return false; }
bool coot_is_signed(const int8_t x)                 { return true; }
bool coot_isnan(const int8_t x)                     { return false; }
bool coot_isinf(const int8_t x)                     { return false; }
bool coot_isfinite(const int8_t x)                  { return true; }

// Conversion functions for int8_t elements.
int8_t coot_to_int8_t(const bool x)                 { return int8_t(x); }
int8_t coot_to_int8_t(const uint x)                 { return int8_t(x); }
int8_t coot_to_int8_t(const int x)                  { return int8_t(x); }
#ifdef COOT_USE_INT64
int8_t coot_to_int8_t(const uint64_t x)             { return int8_t(x); }
int8_t coot_to_int8_t(const int64_t x)              { return int8_t(x); }
#endif
int8_t coot_to_int8_t(const float x)                { return int8_t(int(x)); }
int8_t coot_to_int8_t(const double x)               { return int8_t(int64_t(x)); }
int8_t coot_to_int8_t(const uint8_t x)              { return int8_t(x); }
int8_t coot_to_int8_t(const int8_t x)               { return x; }
#ifdef COOT_USE_INT16
int8_t coot_to_int8_t(const uint16_t x)             { return int8_t(x); }
int8_t coot_to_int8_t(const int16_t x)              { return int8_t(x); }
#endif

int8_t coot_absdiff(const int8_t x, const int8_t y) { return abs(x - y); }
int8_t coot_min(const int8_t x, const int8_t y)     { return min(x, y); }
int8_t coot_max(const int8_t x, const int8_t y)     { return max(x, y); }
int8_t coot_conj(const int8_t x)                    { return x; }
int8_t coot_abs(const int8_t x)                     { return abs(x); }
int8_t coot_sign(const int8_t x)                    { return (x > int8_t(0)) ? int8_t(1) : ( (x == int8_t(0)) ? int8_t(0) : int8_t(-1) ); }

int8_t coot_plus(const int8_t x, const int8_t y)    { return x + y; }
int8_t coot_minus(const int8_t x, const int8_t y)   { return x - y; }
int8_t coot_times(const int8_t x, const int8_t y)   { return x * y; }
int8_t coot_div(const int8_t x, const int8_t y)     { return x / y; }

#endif
)"
