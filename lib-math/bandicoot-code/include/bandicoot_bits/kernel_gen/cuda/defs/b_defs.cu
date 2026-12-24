// Copyright 2026 Ryan Curtin (http://www.ratml.org/)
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

// Utility functions for bf16 elements.
__device__ inline bool   coot_is_fp(const __nv_bfloat16)              { return true; }
__device__ inline bool   coot_is_signed(const __nv_bfloat16)          { return true; }
__device__ inline __nv_bfloat16 coot_type_min(const __nv_bfloat16)    { return -BF16_MAX; }
__device__ inline __nv_bfloat16 coot_type_minpos(const __nv_bfloat16) { return BF16_MIN; }
__device__ inline __nv_bfloat16 coot_type_max(const __nv_bfloat16)    { return BF16_MAX; }
__device__ inline bool   coot_isnan(const __nv_bfloat16 x)            { return __hisnan(x); }
__device__ inline bool   coot_isinf(const __nv_bfloat16 x)            { return __hisinf(x); }
__device__ inline bool   coot_isfinite(const __nv_bfloat16 x)         { return !__hisnan(x) && !__hisinf(x); }

// Conversion functions for bf16 elements.
#if CUDA_VERSION < 12020
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const         uchar& x) { return (__nv_bfloat16) ((ushort) x); }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const          char& x) { return (__nv_bfloat16) ((short) x); }
#else
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const         uchar& x) { return (__nv_bfloat16) x; }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const          char& x) { return (__nv_bfloat16) x; }
#endif
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const        ushort& x) { return (__nv_bfloat16) x; }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const         short& x) { return (__nv_bfloat16) x; }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const          uint& x) { return (__nv_bfloat16) x; }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const           int& x) { return (__nv_bfloat16) x; }
#if CUDA_VERSION < 12020
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const        size_t& x) { return (__nv_bfloat16) ((unsigned long long) x); }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const          long& x) { return (__nv_bfloat16) ((long long) x); }
#else
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const        size_t& x) { return (__nv_bfloat16) x; }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const          long& x) { return (__nv_bfloat16) x; }
#endif
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const __nv_bfloat16& x) { return (__nv_bfloat16) x; }
#if defined(COOT_HAVE_FP16)
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const        __half& x) { return __nv_bfloat16(x); }
#endif
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const         float& x) { return __float2bfloat16(x); }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const        double& x) { return __float2bfloat16((float) x); }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const      cx_float& x) { return __float2bfloat16(x.x); }
__device__ inline __nv_bfloat16 coot_to___nv_bfloat16(const     cx_double& x) { return __float2bfloat16((float) x.x); }

// CUDA BF16 support does not include some arithmetic operators that we need for volatile elements so we add them ourselves...
#if CUDA_VERSION < 12040
__device__ inline volatile __nv_bfloat16& operator+=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hadd((__nv_bfloat16) a, (__nv_bfloat16) b); return a; }
__device__ inline volatile __nv_bfloat16& operator-=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hsub((__nv_bfloat16) a, (__nv_bfloat16) b); return a; }
__device__ inline volatile __nv_bfloat16& operator*=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hmul((__nv_bfloat16) a, (__nv_bfloat16) b); return a; }
__device__ inline volatile __nv_bfloat16& operator/=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hdiv((__nv_bfloat16) a, (__nv_bfloat16) b); return a; }
#else
__device__ inline volatile __nv_bfloat16& operator+=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hadd(a, b); return a; }
__device__ inline volatile __nv_bfloat16& operator-=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hsub(a, b); return a; }
__device__ inline volatile __nv_bfloat16& operator*=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hmul(a, b); return a; }
__device__ inline volatile __nv_bfloat16& operator/=(volatile __nv_bfloat16& a, const volatile __nv_bfloat16& b) { a = __hdiv(a, b); return a; }
#endif
__device__ inline __nv_bfloat16 abs(const __nv_bfloat16 a) { return __habs(a); }
__device__ inline __nv_bfloat16 pow(const __nv_bfloat16 a, const __nv_bfloat16 b) { return hexp2(b * hlog2(a)); }
__device__ inline __nv_bfloat16 min(const __nv_bfloat16 a, const __nv_bfloat16 b) { return __hmin_nan(a, b); }
__device__ inline __nv_bfloat16 max(const __nv_bfloat16 a, const __nv_bfloat16 b) { return __hmax_nan(a, b); }

// Utility mathematical functions.
__device__ inline __nv_bfloat16 coot_absdiff(const __nv_bfloat16 x, const __nv_bfloat16 y) { return fabs(x - y); }
__device__ inline __nv_bfloat16 coot_min(const __nv_bfloat16 x, const __nv_bfloat16 y) { return __hmin(x, y); }
__device__ inline __nv_bfloat16 coot_max(const __nv_bfloat16 x, const __nv_bfloat16 y) { return __hmax(x, y); }
__device__ inline __nv_bfloat16 coot_conj(const __nv_bfloat16 x) { return x; }
__device__ inline __nv_bfloat16 coot_abs(const __nv_bfloat16 x) { return __habs(x); }
__device__ inline __nv_bfloat16 coot_sign(const __nv_bfloat16 x) { return (x > (__nv_bfloat16) 0) ? (__nv_bfloat16) 1 : ( (x < (__nv_bfloat16) 0) ? (__nv_bfloat16) -1 : ( (x == (__nv_bfloat16) 0) ? (__nv_bfloat16) 0 : x ) ); }

// Basic mathematical operators.
__device__ inline __nv_bfloat16 coot_plus(const __nv_bfloat16 x, const __nv_bfloat16 y)  { return x + y; }
__device__ inline __nv_bfloat16 coot_minus(const __nv_bfloat16 x, const __nv_bfloat16 y) { return x - y; }
__device__ inline __nv_bfloat16 coot_times(const __nv_bfloat16 x, const __nv_bfloat16 y) { return x * y; }
__device__ inline __nv_bfloat16 coot_div(const __nv_bfloat16 x, const __nv_bfloat16 y)   { return x / y; }

)"
