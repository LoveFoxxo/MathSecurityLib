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
 * Compute the LU factorisation using Vulkan.
 */
template<typename eT>
inline
std::tuple<bool, std::string>
det(dev_mem_t<eT> in, const uword n_rows, eT& out_val)
  {
  coot_debug_sigprint();

  if (get_rt().vk_rt.is_valid() == false)
    {
    return std::make_tuple(false, "Vulkan runtime not valid");
    }

  if constexpr (is_float<eT>::value == false && is_double<eT>::value == false)
    {
    return std::make_tuple(false, "unknown data type, must be float or double");
    }
  else
    {
    cpu_memory::mem_array<int> ipiv_array(n_rows);
    int* ipiv = ipiv_array.memptr();

    magma_int_t info_magma = 0;
    if constexpr (is_float<eT>::value)
      {
      magma_sgetrf_gpu((magma_int_t) n_rows, (magma_int_t) n_rows, in, (magma_int_t) n_rows, ipiv, &info_magma);
      }
    else if constexpr (is_double<eT>::value)
      {
      magma_dgetrf_gpu((magma_int_t) n_rows, (magma_int_t) n_rows, in, (magma_int_t) n_rows, ipiv, &info_magma);
      }
    const blas_int info = (blas_int) info_magma;

    if (info < 0)
      {
      std::ostringstream oss;
      oss << "parameter " << -info << " was incorrect in call to magma_getrf_gpu()";
      return std::make_tuple(false, oss.str());
      }
    else if (info > 0)
      {
      out_val = eT(0);
      std::ostringstream oss;
      oss << "decomposition failed, U(" << (info - 1) << ", " << (info - 1) << ") was found to be 0";
      return std::make_tuple(false, oss.str());
      }

    eT P_det = eT(1);
    for (uword i = 0; i < n_rows; ++i)
      {
      if (uword(ipiv[i] - 1) != i)
        {
        P_det = -P_det;
        }
      }

    magma_queue_t q = coot::magma_queue_create();
    cpu_memory::mem_array<eT> diag_host(n_rows);
    if constexpr (is_float<eT>::value)
      {
      magma_sgetvector((magma_int_t) n_rows, in, (magma_int_t) (n_rows + 1), (float*) diag_host.memptr(), 1, q);
      }
    else if constexpr (is_double<eT>::value)
      {
      magma_dgetvector((magma_int_t) n_rows, in, (magma_int_t) (n_rows + 1), (double*) diag_host.memptr(), 1, q);
      }
    coot::magma_queue_destroy(q);

    eT U_det = eT(1);
    for (uword i = 0; i < n_rows; ++i)
      {
      U_det *= diag_host.memptr()[i];
      }

    out_val = P_det * U_det;
    return std::make_tuple(true, "");
    }
  }
