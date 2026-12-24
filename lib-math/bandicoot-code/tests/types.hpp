// Copyright 2025 Ryan Curtin (http://www.ratml.org/)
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
#ifndef BANDICOOT_TESTS_TYPES_HPP
#define BANDICOOT_TESTS_TYPES_HPP

// Convenience definitions for different types used in testing.

// "normal" test types
#define COOT_TEST_TYPES float, double, u32, s32, u64, s64

// floating point only; avoid FP16 for older CUDA toolkits which don't have a good __half implementation
#if defined(COOT_USE_CUDA) && !defined(COOT_HAVE_CXX23) && CUDA_VERSION >= 12040
#define COOT_FP_TEST_TYPES bf16, fp16, float, double
#else
#define COOT_FP_TEST_TYPES float, double
#endif
#define COOT_FP_FULLPREC_TEST_TYPES float, double

// smaller integral types
#define COOT_SMALL_INTEGRAL_TEST_TYPES u8, s8, u16, s16
#define COOT_INTEGRAL_TEST_TYPES u8, s8, u16, s16, u32, s32, u64, s64
#define COOT_LARGE_INTEGRAL_TEST_TYPES u32, s32, u64, s64

#define COOT_UNSIGNED_TEST_TYPES u8, u16, u32, u64
#define COOT_SIGNED_ARMA_TEST_TYPES float, double, s8, s16, s32, s64
#define COOT_SIGNED_INTEGRAL_TEST_TYPES s8, s16, s32, s64

#if defined(COOT_USE_CUDA) && !defined(COOT_HAVE_CXX23) && CUDA_VERSION >= 12040
#define COOT_SIGNED_TEST_TYPES fp16, bf16, float, double, s8, s16, s32, s64
#define COOT_SIGNED_LARGE_TEST_TYPES fp16, bf16, float, double, s32, s64
#else
#define COOT_SIGNED_TEST_TYPES float, double, s8, s16, s32, s64
#define COOT_SIGNED_LARGE_TEST_TYPES float, double, s32, s64
#endif


// all possible test types
#if defined(COOT_USE_CUDA) && !defined(COOT_HAVE_CXX23) && CUDA_VERSION >= 12040
#define COOT_ALL_TEST_TYPES bf16, fp16, float, double, u8, s8, u16, s16, u32, s32, u64, s64
#else
#define COOT_ALL_TEST_TYPES float, double, u8, s8, u16, s16, u32, s32, u64, s64
#endif

// avoid low-precision types that Armadillo may not have
#if defined(ARMA_HAVE_FP16)
#define COOT_ALL_ARMA_TEST_TYPES COOT_ALL_TEST_TYPES
#else
#define COOT_ALL_ARMA_TEST_TYPES float, double, u8, s8, u16, s16, u32, s32, u64, s64
#endif

// complex types (only used in certain situations, support is not stable yet)
#define COOT_CX_TEST_TYPES std::complex<float>, std::complex<double>

// simple set of two-way conversions
#define COOT_TWOWAY_TEST_TYPES \
  (std::pair<double, double>), (std::pair<double, float>), (std::pair<double, u32>), (std::pair<double, s32>), (std::pair<double, u64>), (std::pair<double, s64>), \
  (std::pair<float, float>), (std::pair<float, double>), (std::pair<float, u32>), (std::pair<float, s32>), (std::pair<float, u64>), (std::pair<float, s64>), \
  (std::pair<u32, u32>), (std::pair<u32, double>), (std::pair<u32, float>), (std::pair<u32, s32>), (std::pair<u32, u64>), (std::pair<u32, s64>), \
  (std::pair<s32, s32>), (std::pair<s32, double>), (std::pair<s32, float>), (std::pair<s32, u32>), (std::pair<s32, u64>), (std::pair<s32, s64>), \
  (std::pair<u64, u64>), (std::pair<u64, double>), (std::pair<u64, float>), (std::pair<u64, u32>), (std::pair<u64, s32>), (std::pair<u64, s64>), \
  (std::pair<s64, s64>), (std::pair<s64, double>), (std::pair<s64, float>), (std::pair<s64, u32>), (std::pair<s64, s32>), (std::pair<s64, u64>)

// twoway conversions between FP types
#define COOT_FP_TWOWAY_TEST_TYPES (std::pair<float, float>), (std::pair<float, double>), (std::pair<double, float>), (std::pair<double, double>)

// all possible two-way conversions
#if defined(COOT_USE_CUDA) && !defined(COOT_HAVE_CXX23) && CUDA_VERSION >= 12040
#define COOT_ALL_TWOWAY_TEST_TYPES \
  (std::pair<u8, u8>), (std::pair<u8, s8>), (std::pair<u8, u16>), (std::pair<u8, s16>), (std::pair<u8, u32>), (std::pair<u8, s32>), (std::pair<u8, u64>), (std::pair<u8, s64>), (std::pair<u8, float>), (std::pair<u8, double>), (std::pair<u8, fp16>), (std::pair<u8, bf16>), \
  (std::pair<s8, u8>), (std::pair<s8, s8>), (std::pair<s8, u16>), (std::pair<s8, s16>), (std::pair<s8, u32>), (std::pair<s8, s32>), (std::pair<s8, u64>), (std::pair<s8, s64>), (std::pair<s8, float>), (std::pair<s8, double>), (std::pair<s8, fp16>), (std::pair<s8, bf16>), \
  (std::pair<u16, u8>), (std::pair<u16, s8>), (std::pair<u16, u16>), (std::pair<u16, s16>), (std::pair<u16, u32>), (std::pair<u16, s32>), (std::pair<u16, u64>), (std::pair<u16, s64>), (std::pair<u16, float>), (std::pair<u16, double>), (std::pair<u16, fp16>), (std::pair<u16, bf16>), \
  (std::pair<s16, u8>), (std::pair<s16, s8>), (std::pair<s16, u16>), (std::pair<s16, s16>), (std::pair<s16, u32>), (std::pair<s16, s32>), (std::pair<s16, u64>), (std::pair<s16, s64>), (std::pair<s16, float>), (std::pair<s16, double>), (std::pair<s16, fp16>), (std::pair<s16, bf16>), \
  (std::pair<u32, u8>), (std::pair<u32, s8>), (std::pair<u32, u16>), (std::pair<u32, s16>), (std::pair<u32, u32>), (std::pair<u32, s32>), (std::pair<u32, u64>), (std::pair<u32, s64>), (std::pair<u32, float>), (std::pair<u32, double>), (std::pair<u32, fp16>), (std::pair<u32, bf16>), \
  (std::pair<s32, u8>), (std::pair<s32, s8>), (std::pair<s32, u16>), (std::pair<s32, s16>), (std::pair<s32, u32>), (std::pair<s32, s32>), (std::pair<s32, u64>), (std::pair<s32, s64>), (std::pair<s32, float>), (std::pair<s32, double>), (std::pair<s32, fp16>), (std::pair<s32, bf16>), \
  (std::pair<u64, u8>), (std::pair<u64, s8>), (std::pair<u64, u16>), (std::pair<u64, s16>), (std::pair<u64, u32>), (std::pair<u64, s32>), (std::pair<u64, u64>), (std::pair<u64, s64>), (std::pair<u64, float>), (std::pair<u64, double>), (std::pair<u64, fp16>), (std::pair<u64, bf16>), \
  (std::pair<s64, u8>), (std::pair<s64, s8>), (std::pair<s64, u16>), (std::pair<s64, s16>), (std::pair<s64, u32>), (std::pair<s64, s32>), (std::pair<s64, u64>), (std::pair<s64, s64>), (std::pair<s64, float>), (std::pair<s64, double>), (std::pair<s64, fp16>), (std::pair<s64, bf16>), \
  (std::pair<fp16, u8>), (std::pair<fp16, s8>), (std::pair<fp16, u16>), (std::pair<fp16, s16>), (std::pair<fp16, u32>), (std::pair<fp16, s32>), (std::pair<fp16, u64>), (std::pair<fp16, s64>), (std::pair<fp16, fp16>), (std::pair<fp16, float>), (std::pair<fp16, double>), (std::pair<fp16, bf16>), \
  (std::pair<bf16, u8>), (std::pair<bf16, s8>), (std::pair<bf16, u16>), (std::pair<bf16, s16>), (std::pair<bf16, u32>), (std::pair<bf16, s32>), (std::pair<bf16, u64>), (std::pair<bf16, s64>), (std::pair<bf16, bf16>), (std::pair<bf16, float>), (std::pair<bf16, double>), (std::pair<bf16, fp16>), \
  (std::pair<float, u8>), (std::pair<float, s8>), (std::pair<float, u16>), (std::pair<float, s16>), (std::pair<float, u32>), (std::pair<float, s32>), (std::pair<float, u64>), (std::pair<float, s64>), (std::pair<float, fp16>), (std::pair<float, float>), (std::pair<float, double>), (std::pair<float, bf16>), \
  (std::pair<double, u8>), (std::pair<double, s8>), (std::pair<double, u16>), (std::pair<double, s16>), (std::pair<double, u32>), (std::pair<double, s32>), (std::pair<double, u64>), (std::pair<double, s64>), (std::pair<double, fp16>), (std::pair<double, float>), (std::pair<double, double>), (std::pair<double, bf16>)
#else
#define COOT_ALL_TWOWAY_TEST_TYPES \
  (std::pair<u8, u8>), (std::pair<u8, s8>), (std::pair<u8, u16>), (std::pair<u8, s16>), (std::pair<u8, u32>), (std::pair<u8, s32>), (std::pair<u8, u64>), (std::pair<u8, s64>), (std::pair<u8, float>), (std::pair<u8, double>), \
  (std::pair<s8, u8>), (std::pair<s8, s8>), (std::pair<s8, u16>), (std::pair<s8, s16>), (std::pair<s8, u32>), (std::pair<s8, s32>), (std::pair<s8, u64>), (std::pair<s8, s64>), (std::pair<s8, float>), (std::pair<s8, double>), \
  (std::pair<u16, u8>), (std::pair<u16, s8>), (std::pair<u16, u16>), (std::pair<u16, s16>), (std::pair<u16, u32>), (std::pair<u16, s32>), (std::pair<u16, u64>), (std::pair<u16, s64>), (std::pair<u16, float>), (std::pair<u16, double>), \
  (std::pair<s16, u8>), (std::pair<s16, s8>), (std::pair<s16, u16>), (std::pair<s16, s16>), (std::pair<s16, u32>), (std::pair<s16, s32>), (std::pair<s16, u64>), (std::pair<s16, s64>), (std::pair<s16, float>), (std::pair<s16, double>), \
  (std::pair<u32, u8>), (std::pair<u32, s8>), (std::pair<u32, u16>), (std::pair<u32, s16>), (std::pair<u32, u32>), (std::pair<u32, s32>), (std::pair<u32, u64>), (std::pair<u32, s64>), (std::pair<u32, float>), (std::pair<u32, double>), \
  (std::pair<s32, u8>), (std::pair<s32, s8>), (std::pair<s32, u16>), (std::pair<s32, s16>), (std::pair<s32, u32>), (std::pair<s32, s32>), (std::pair<s32, u64>), (std::pair<s32, s64>), (std::pair<s32, float>), (std::pair<s32, double>), \
  (std::pair<u64, u8>), (std::pair<u64, s8>), (std::pair<u64, u16>), (std::pair<u64, s16>), (std::pair<u64, u32>), (std::pair<u64, s32>), (std::pair<u64, u64>), (std::pair<u64, s64>), (std::pair<u64, float>), (std::pair<u64, double>), \
  (std::pair<s64, u8>), (std::pair<s64, s8>), (std::pair<s64, u16>), (std::pair<s64, s16>), (std::pair<s64, u32>), (std::pair<s64, s32>), (std::pair<s64, u64>), (std::pair<s64, s64>), (std::pair<s64, float>), (std::pair<s64, double>), \
  (std::pair<float, u8>), (std::pair<float, s8>), (std::pair<float, u16>), (std::pair<float, s16>), (std::pair<float, u32>), (std::pair<float, s32>), (std::pair<float, u64>), (std::pair<float, s64>), (std::pair<float, float>), (std::pair<float, double>), \
  (std::pair<double, u8>), (std::pair<double, s8>), (std::pair<double, u16>), (std::pair<double, s16>), (std::pair<double, u32>), (std::pair<double, s32>), (std::pair<double, u64>), (std::pair<double, s64>), (std::pair<double, float>), (std::pair<double, double>)
#endif



// Armadillo may or may not have FP16 support, so we may need to convert types
// if we are using FP16.

template<typename eT>
struct arma_type
  {
  typedef eT type;
  };



#if defined(ARMA_HAVE_FP16)
template<>
struct arma_type<coot::fp16>
  {
  typedef arma::fp16 type;
  };
#else
template<>
struct arma_type<coot::fp16>
  {
  // promote to float...
  typedef float type;
  };
#endif

#if defined(COOT_HAVE_BF16)
template<>
struct arma_type<coot::bf16>
  {
  // always promote to float because Armadillo BF16 may not be supported (and you couldn't really do anything with it anyway)
  typedef float type;
  };
#endif

#endif
