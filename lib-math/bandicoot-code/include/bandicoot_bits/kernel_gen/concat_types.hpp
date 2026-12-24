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
// template metaprogramming utilities to get a unique list of types in an expression
//



//
// concatenate types
//
template<typename T1, typename... Ts>
struct concat_types { };

template<typename T>
struct concat_types< T >
  {
  typedef T result;
  };

template<typename T1, typename... T2>
struct concat_types< T1, std::tuple<T2...> >
  {
  typedef typename std::tuple<T1, T2...> result;
  };

template<typename... T1, typename T2>
struct concat_types< std::tuple<T1...>, T2 >
  {
  typedef typename std::tuple<T1..., T2> result;
  };

template<typename... T1, typename... T2>
struct concat_types< std::tuple<T1...>, std::tuple<T2...> >
  {
  typedef typename std::tuple<T1..., T2...> result;
  };

template<typename T1, typename T2, typename... Ts>
struct concat_types< T1, T2, Ts... >
  {
  typedef typename concat_types< typename concat_types<T1, T2>::result, Ts... >::result result;
  };



//
// remove a type from a list
//

template<typename X, typename T>
struct strip_type { };

template<typename X, typename T, typename... Ts>
struct strip_type<X, std::tuple<T, Ts...> >
  {
  typedef typename concat_types<T, typename strip_type<X, std::tuple<Ts...> >::result>::result result;
  };

template<typename T, typename... Ts>
struct strip_type<T, std::tuple<T, Ts...> >
  {
  typedef typename strip_type<T, std::tuple<Ts...> >::result result;
  };

template<typename X, typename T>
struct strip_type<X, std::tuple<T> >
  {
  typedef typename std::tuple<T> result;
  };

template<typename T>
struct strip_type<T, std::tuple<T> >
  {
  typedef typename std::tuple<> result;
  };

template<typename T>
struct strip_type<T, std::tuple<> >
  {
  typedef typename std::tuple<> result;
  };


//
// remove duplicates from a list of types
//

template<typename T>
struct remove_duplicates { };

template<typename T, typename... Ts>
struct remove_duplicates< std::tuple<T, Ts...> >
  {
  typedef typename concat_types<T, typename strip_type<T, typename remove_duplicates< std::tuple<Ts...> >::result>::result>::result result;
  };

template<>
struct remove_duplicates< std::tuple<> >
  {
  typedef typename std::tuple<> result;
  };
