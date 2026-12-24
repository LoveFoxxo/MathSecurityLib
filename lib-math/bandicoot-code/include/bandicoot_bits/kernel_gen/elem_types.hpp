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
// this shim will add the source type for a complex type
//

template<typename T>
struct expand_cx_type { typedef std::tuple<T> result; };

template<typename T>
struct expand_cx_type<std::complex<T>> { typedef std::tuple<T, std::complex<T>> result; };

template<typename T>
struct expand_cx_types { typedef T result; };

template<typename T>
struct expand_cx_types< std::tuple<T> >
  {
  typedef typename expand_cx_type<T>::result result;
  };

template<typename T, typename... Ts>
struct expand_cx_types< std::tuple<T, Ts...> >
  {
  typedef typename concat_types< typename expand_cx_type<T>::result, typename expand_cx_types< std::tuple<Ts...> >::result >::result result;
  };



//
// `elem_types::result` is a `std::tuple<>` containing a unique list of types necessary to represent a `T`;
// so e.g. if `T` is `Mat<eT>` then this is just `std::tuple<eT>`; if `T` is `subview_elem1<eT, Col<u32>>`
// then this is `std::tuple<eT, u32>`.
//

template<typename... Ts>
struct elem_types
  {
  typedef typename remove_duplicates< typename expand_cx_types< typename concat_types< typename kernel_operations< Ts, empty_str, CL_BACKEND >::elem_types... >::result >::result >::result result;
  };
