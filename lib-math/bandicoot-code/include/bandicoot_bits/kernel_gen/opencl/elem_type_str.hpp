// Copyright 2025 Ryan Curtin (http://www.ratml.org)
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



//
// `elem_type_str` specializations for OpenCL-specific types
//

template<>
struct elem_type_str< u64, CL_BACKEND >
  {
  static inline constexpr size_t len() { return 5; }
  static inline constexpr char_array<6> str() { return char_array<6>{ "ulong" }; }
  };



template<>
struct elem_type_str< fp16, CL_BACKEND >
  {
  static inline constexpr size_t len() { return 4; }
  static inline constexpr char_array<5> str() { return char_array<5>{ "half" }; }
  };



template<>
struct elem_type_str< floatmax, CL_BACKEND >
  {
  static inline constexpr size_t len() { return 8; }
  static inline constexpr char_array<9> str() { return char_array<9>{ "floatmax" }; }
  };



// OpenCL does not have support for BF16, but we still need to provide the type so that programs with
// both OpenCL and CUDA backends enabled can compile.
#if defined(COOT_HAVE_BF16)
template<>
struct elem_type_str< bf16, CL_BACKEND >
  {
  static inline constexpr size_t len() { return 7; }
  static inline constexpr char_array<8> str() { return char_array<8>{ "unknown" }; }
  };
#endif
