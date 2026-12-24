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
// type_prefix converts a given type into a single-character prefix value
// (unsigned types are capitalized)
//

template<typename eT>
struct type_prefix { };

template<> struct type_prefix< u8 >        { static inline constexpr char prefix_char() { return 'B'; } }; // byte
template<> struct type_prefix< s8 >        { static inline constexpr char prefix_char() { return 'b'; } };
template<> struct type_prefix< u16 >       { static inline constexpr char prefix_char() { return 'S'; } }; // short
template<> struct type_prefix< s16 >       { static inline constexpr char prefix_char() { return 's'; } };
template<> struct type_prefix< u32 >       { static inline constexpr char prefix_char() { return 'I'; } }; // int
template<> struct type_prefix< s32 >       { static inline constexpr char prefix_char() { return 'i'; } };
template<> struct type_prefix< u64 >       { static inline constexpr char prefix_char() { return 'L'; } }; // long
template<> struct type_prefix< s64 >       { static inline constexpr char prefix_char() { return 'l'; } };
template<> struct type_prefix< fp16 >      { static inline constexpr char prefix_char() { return 'h'; } };
#if defined(COOT_HAVE_BF16)
template<> struct type_prefix< bf16 >      { static inline constexpr char prefix_char() { return 'H'; } }; // "b" is already in use
#endif
template<> struct type_prefix< float >     { static inline constexpr char prefix_char() { return 'f'; } };
template<> struct type_prefix< double >    { static inline constexpr char prefix_char() { return 'd'; } };
template<> struct type_prefix< cx_float >  { static inline constexpr char prefix_char() { return 'c'; } }; // complex single
template<> struct type_prefix< cx_double > { static inline constexpr char prefix_char() { return 'z'; } }; // complex double
