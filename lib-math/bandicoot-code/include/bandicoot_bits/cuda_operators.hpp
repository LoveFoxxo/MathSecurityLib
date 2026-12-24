// Copyright 2025-2026 Ryan Curtin (http://www.ratml.org/)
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
// CUDA provides implicit conversion to/from any integer type from __half
// and __nv_bfloat16, so the compiler will have all kinds of ambiguous
// overload problems for mixed-type arithmetic operations.  We provide these
// overloads because they will preferentially be chosen, fixing the ambiguous
// overload issue.
//



#if defined(COOT_USE_CUDA)

//
// fp16
//

template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator+(const eT& a, const __half& b)
  {
  return __half(a) + b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator+(const __half& a, const eT& b)
  {
  return a + __half(b);
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator-(const eT& a, const __half& b)
  {
  return __half(a) - b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator-(const __half& a, const eT& b)
  {
  return a - __half(b);
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator*(const eT& a, const __half& b)
  {
  return __half(a) * b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator*(const __half& a, const eT& b)
  {
  return a * __half(b);
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator/(const eT& a, const __half& b)
  {
  return __half(a) / b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __half
  >::result
operator/(const __half& a, const eT& b)
  {
  return a / __half(b);
  }



//
// We also need logical and/or operations for __half since CUDA does not provide them.
//



inline
bool
operator&&(const __half& a, const __half& b)
  {
  return float(a) && float(b);
  }



inline
bool
operator||(const __half& a, const __half& b)
  {
  return float(a) || float(b);
  }



//
// bf16
//

template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator+(const eT& a, const __nv_bfloat16& b)
  {
  return __nv_bfloat16(a) + b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator+(const __nv_bfloat16& a, const eT& b)
  {
  return a + __nv_bfloat16(b);
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator-(const eT& a, const __nv_bfloat16& b)
  {
  return __nv_bfloat16(a) - b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator-(const __nv_bfloat16& a, const eT& b)
  {
  return a - __nv_bfloat16(b);
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator*(const eT& a, const __nv_bfloat16& b)
  {
  return __nv_bfloat16(a) * b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator*(const __nv_bfloat16& a, const eT& b)
  {
  return a * __nv_bfloat16(b);
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator/(const eT& a, const __nv_bfloat16& b)
  {
  return __nv_bfloat16(a) / b;
  }



template<typename eT>
inline
typename
enable_if2
  <
  std::is_arithmetic<eT>::value,
  __nv_bfloat16
  >::result
operator/(const __nv_bfloat16& a, const eT& b)
  {
  return a / __nv_bfloat16(b);
  }



//
// We also need logical and/or operations for __nv_bfloat16 since CUDA does not provide them.
//



inline
bool
operator&&(const __nv_bfloat16& a, const __nv_bfloat16& b)
  {
  return float(a) && float(b);
  }



inline
bool
operator||(const __nv_bfloat16& a, const __nv_bfloat16& b)
  {
  return float(a) || float(b);
  }

#endif
