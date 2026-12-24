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
 * Solve the system A * X = B or A^T * X = B for square A using the LU factorisation using Vulkan.
 *
 * A is of size n_rows x n_rows, and is destroyed.
 * B is of size n_rows x n_cols, and is replaced with X.
 */
template<typename eT>
inline
std::tuple<bool, std::string>
solve_square_fast(dev_mem_t<eT> A, const bool trans_A, dev_mem_t<eT> B,
                  const uword n_rows, const uword n_cols)
  {
  coot_debug_sigprint();

  if (get_rt().vk_rt.is_valid() == false)
    {
    return std::make_tuple(false, "Vulkan runtime not valid");
    }

  if constexpr (is_float<eT>::value || is_double<eT>::value)
    {
    cpu_memory::mem_array<magma_int_t> ipiv_array(n_rows);
    magma_int_t* ipiv = ipiv_array.memptr();

    magma_int_t info = 0;
    if constexpr (is_float<eT>::value)
      magma_sgetrf_gpu((magma_int_t) n_rows, (magma_int_t) n_rows, A, (magma_int_t) n_rows, ipiv, &info);
    else if constexpr (is_double<eT>::value)
      magma_dgetrf_gpu((magma_int_t) n_rows, (magma_int_t) n_rows, A, (magma_int_t) n_rows, ipiv, &info);

    if (info < 0)
      {
      std::ostringstream oss;
      oss << "parameter " << -info << " was incorrect in call to magma_getrf_gpu()";
      return std::make_tuple(false, oss.str());
      }
    else if (info > 0)
      {
      std::ostringstream oss;
      oss << "decomposition failed, U(" << (info - 1) << ", " << (info - 1) << ") was found to be 0";
      return std::make_tuple(false, oss.str());
      }

    const magma_trans_t trans = trans_A ? MagmaTrans : MagmaNoTrans;
    if constexpr (is_float<eT>::value)
      magma_sgetrs_gpu(trans, (magma_int_t) n_rows, (magma_int_t) n_cols, A, (magma_int_t) n_rows, ipiv, B, (magma_int_t) n_rows, &info);
    else if constexpr (is_double<eT>::value)
      magma_dgetrs_gpu(trans, (magma_int_t) n_rows, (magma_int_t) n_cols, A, (magma_int_t) n_rows, ipiv, B, (magma_int_t) n_rows, &info);

    if (info != 0)
      {
      std::ostringstream oss;
      oss << "magma_getrs_gpu() failed with info=" << info;
      return std::make_tuple(false, oss.str());
      }

    return std::make_tuple(true, "");
    }
  else
    {
    return std::make_tuple(false, "unknown data type, must be float or double");
    }
  }
