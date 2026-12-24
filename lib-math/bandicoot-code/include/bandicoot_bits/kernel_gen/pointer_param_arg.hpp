// Copyright 2026 Marcus Edel (http://www.kurg.org)
// Copyright 2026 Ryan Curtin (http://www.ratml.org)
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



// coot_ptr_param_arg is only used by the Vulkan backend.  It is an empty string for all other backends.
template<typename eT, typename prefix, size_t index, coot_backend_t backend>
struct coot_ptr_param_arg : public empty_str { };



struct buf_decl_open { static inline constexpr auto& str() { return " { "; } };
struct buf_decl_data_decl { static inline constexpr auto& str() { return " data[]; } COOT_CONCAT(name,"; } };
struct buf_decl_close { static inline constexpr auto& str() { return "_buf)"; } };



template<typename eT, typename prefix, size_t index>
struct coot_ptr_param_arg<eT, prefix, index, VULKAN_BACKEND> : public concat_str
  <
  vk_buf_prefix,                     // layout(set=0, binding=
  index_to_str<index>,               // <index>
  vk_buf_std430,                     // , std430) buffer Buf
  index_to_str<index>,               // <index>
  buf_decl_open,                     // " { "
  elem_type_str<eT, VULKAN_BACKEND>, // <eT>
  buf_decl_data_decl,                // " data[]; } COOT_CONCAT(name,"
  prefix,                            // <prefix>
  buf_decl_close                     // "_buf)"
  > { };
