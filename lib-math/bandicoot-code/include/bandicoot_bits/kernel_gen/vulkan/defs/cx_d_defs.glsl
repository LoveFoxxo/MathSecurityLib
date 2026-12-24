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
bool coot_is_fp(const cx_double x)                           { return true; }
bool coot_is_signed(const cx_double x)                       { return true; }
bool coot_isnan(const cx_double x)                           { return isnan(x.x) || isnan(x.y); }
bool coot_isinf(const cx_double x)                           { return isinf(x.x) || isinf(x.y); }
bool coot_isfinite(const cx_double x)                        { return !(isnan(x.x) || isnan(x.y)) && !(isinf(x.x) || isinf(x.y)); }

// Conversion functions for cx_double elements.
cx_double coot_to_cx_double(const bool x)                    { return cx_double(double(x), 0.0lf); }
#ifdef COOT_USE_INT8
cx_double coot_to_cx_double(const uint8_t x)                 { return cx_double(double(x), 0.0lf); }
cx_double coot_to_cx_double(const int8_t x)                  { return cx_double(double(x), 0.0lf); }
#endif
#ifdef COOT_USE_INT16
cx_double coot_to_cx_double(const uint16_t x)                { return cx_double(double(x), 0.0lf); }
cx_double coot_to_cx_double(const int16_t x)                 { return cx_double(double(x), 0.0lf); }
#endif
cx_double coot_to_cx_double(const uint x)                    { return cx_double(double(x), 0.0lf); }
cx_double coot_to_cx_double(const int x)                     { return cx_double(double(x), 0.0lf); }
#ifdef COOT_USE_INT64
cx_double coot_to_cx_double(const uint64_t x)                { return cx_double(double(x), 0.0lf); }
cx_double coot_to_cx_double(const int64_t x)                 { return cx_double(double(x), 0.0lf); }
#endif
cx_double coot_to_cx_double(const float x)                   { return cx_double(double(x), 0.0lf); }
cx_double coot_to_cx_double(const double x)                  { return cx_double(x, 0.0lf); }
cx_double coot_to_cx_double(const cx_float x)                { return cx_double(double(x.x), double(x.y)); }
cx_double coot_to_cx_double(const cx_double x)               { return x; }

cx_double coot_absdiff(const cx_double x, const cx_double y) { return cx_double(abs(x.x - y.x), abs(x.y - y.y)); }
cx_double coot_min(const cx_double x, const cx_double y)     { return ((x.x * x.x + x.y * x.y) < (y.x * y.x + y.y * y.y)) ? x : y; }
cx_double coot_max(const cx_double x, const cx_double y)     { return ((x.x * x.x + x.y * x.y) > (y.x * y.x + y.y * y.y)) ? x : y; }
cx_double coot_conj(const cx_double x)                       { return cx_double(x.x, -x.y); }
cx_double coot_neg(const cx_double x)                        { return cx_double(-x.x, -x.y); }
cx_double coot_abs(const cx_double x)                        { return cx_double(abs(x.x), abs(x.y)); }

cx_double coot_plus(const cx_double x, const cx_double y)    { return cx_double(x.x + y.x, x.y + y.y); }
cx_double coot_minus(const cx_double x, const cx_double y)   { return cx_double(x.x - y.x, x.y - y.y); }
cx_double coot_times(const cx_double x, const cx_double y)   { return cx_double(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x); }
cx_double coot_div(const cx_double x, const cx_double y)     { return cx_double((x.x * y.x + x.y * y.y) / (y.x * y.x + y.y * y.y), (x.y * y.x - x.x * y.y) / (y.x * y.x + y.y * y.y)); }
double coot_hypot(const cx_double x)                         { return length(x); }
cx_double coot_cx_create(const double re, const double im)   { return cx_double(re, im); }

)"
