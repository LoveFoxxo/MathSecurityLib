// Copyright 2026 Marcus Edel (http://www.kurg.org)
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



/**
 * Compute the Cholesky decomposition using Vulkan.
 */
template<typename eT>
inline
std::tuple<bool, std::string>
chol(dev_mem_t<eT> mem, const uword n_rows)
  {
  coot_debug_sigprint();

  if (get_rt().vk_rt.is_valid() == false)
    {
    return std::make_tuple(false, "Vulkan runtime not valid");
    }

  magma_int_t info   = 0;
  magma_int_t status = 0;

  if constexpr (is_float<eT>::value)
    {
    status = magma_spotrf_gpu(MagmaUpper, n_rows, mem, n_rows, &info);
    }
  else if constexpr (is_double<eT>::value)
    {
    status = magma_dpotrf_gpu(MagmaUpper, n_rows, mem, n_rows, &info);
    }
  else
    {
    return std::make_tuple(false, "unknown data type, must be float or double");
    }

  if (status != MAGMA_SUCCESS)
    {
    return std::make_tuple(false, "MAGMA failure in potrf_gpu(): magma_int_t status = " + std::to_string(status));
    }

  if (info < 0)
    {
    std::ostringstream oss;
    oss << "parameter " << (-info) << " was incorrect on entry to MAGMA potrf_gpu()";
    return std::make_tuple(false, oss.str());
    }
  else if (info > 0)
    {
    std::ostringstream oss;
    oss << "factorisation failed: the leading minor of order " << info << " is not positive definite";
    return std::make_tuple(false, oss.str());
    }

  runtime_t& rt = get_rt().vk_rt;
  pipeline_t& pipe = rt.get_gen_ltri_set_zero_pipeline<eT>();

  VkDescriptorBufferInfo out_info = make_buffer_info(mem);

  std::array<VkDescriptorBufferInfo, 1> infos = { out_info };
  VkDescriptorSet set = create_descriptor_set(rt, pipe, infos.data(), (uint32_t) infos.size());

  const uint32_t gx = (uint32_t) ((n_rows + 15) / 16);
  const uint32_t gy = (uint32_t) ((n_rows + 15) / 16);

  dispatch_push<eye_push_t>(rt, pipe, set, [&](auto& push)
    {
    push.out_offset = mem.vk_mem_ptr.offset;
    push.n_rows = n_rows;
    push.n_cols = n_rows;
    }, gx, gy, 1);

  return std::make_tuple(true, "");
  }


