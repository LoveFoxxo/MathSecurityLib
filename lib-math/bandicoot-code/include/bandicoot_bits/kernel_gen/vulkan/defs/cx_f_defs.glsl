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
bool coot_is_fp(const cx_float x)                         { return true; }
bool coot_is_signed(const cx_float x)                     { return true; }
bool coot_isnan(const cx_float x)                         { return isnan(x.x) || isnan(x.y); }
bool coot_isinf(const cx_float x)                         { return isinf(x.x) || isinf(x.y); }
bool coot_isfinite(const cx_float x)                      { return !(isnan(x.x) || isnan(x.y)) && !(isinf(x.x) || isinf(x.y)); }

// Conversion functions for cx_float elements.
cx_float coot_to_cx_float(const bool x)                   { return cx_float(float(x), 0.0); }
#ifdef COOT_USE_INT8
cx_float coot_to_cx_float(const uint8_t x)                { return cx_float(float(x), 0.0); }
cx_float coot_to_cx_float(const int8_t x)                 { return cx_float(float(x), 0.0); }
#endif
#ifdef COOT_USE_INT16
cx_float coot_to_cx_float(const uint16_t x)               { return cx_float(float(x), 0.0); }
cx_float coot_to_cx_float(const int16_t x)                { return cx_float(float(x), 0.0); }
#endif
cx_float coot_to_cx_float(const uint x)                   { return cx_float(float(x), 0.0); }
cx_float coot_to_cx_float(const int x)                    { return cx_float(float(x), 0.0); }
#ifdef COOT_USE_INT64
cx_float coot_to_cx_float(const uint64_t x)               { return cx_float(float(x), 0.0); }
cx_float coot_to_cx_float(const int64_t x)                { return cx_float(float(x), 0.0); }
#endif
cx_float coot_to_cx_float(const float x)                  { return cx_float(x, 0.0); }
cx_float coot_to_cx_float(const double x)                 { return cx_float(float(x), 0.0); }
cx_float coot_to_cx_float(const cx_float x)               { return x; }
cx_float coot_to_cx_float(const cx_double x)              { return cx_float(float(x.x), float(x.y)); }

cx_float coot_absdiff(const cx_float x, const cx_float y) { return cx_float(abs(x.x - y.x), abs(x.y - y.y)); }
cx_float coot_min(const cx_float x, const cx_float y)     { return ((x.x * x.x + x.y * x.y) < (y.x * y.x + y.y * y.y)) ? x : y; }
cx_float coot_max(const cx_float x, const cx_float y)     { return ((x.x * x.x + x.y * x.y) > (y.x * y.x + y.y * y.y)) ? x : y; }
cx_float coot_conj(const cx_float x)                      { return cx_float(x.x, -x.y); }
cx_float coot_neg(const cx_float x)                       { return cx_float(-x.x, -x.y); }
cx_float coot_abs(const cx_float x)                       { return cx_float(abs(x.x), abs(x.y)); }

cx_float coot_plus(const cx_float x, const cx_float y)    { return cx_float(x.x + y.x, x.y + y.y); }
cx_float coot_minus(const cx_float x, const cx_float y)   { return cx_float(x.x - y.x, x.y - y.y); }
cx_float coot_times(const cx_float x, const cx_float y)   { return cx_float(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x); }
cx_float coot_div(const cx_float x, const cx_float y)     { return cx_float((x.x * y.x + x.y * y.y) / (y.x * y.x + y.y * y.y), (x.y * y.x - x.x * y.y) / (y.x * y.x + y.y * y.y)); }
float coot_hypot(const cx_float x)                        { return length(x); }
cx_float coot_cx_create(const float re, const float im)   { return cx_float(re, im); }

)"
