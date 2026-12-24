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
 * Compute the eigendecomposition using Vulkan.
 */
template<typename eT>
inline
std::tuple<bool, std::string>
eig_sym(dev_mem_t<eT> mem, const uword n_rows, const bool eigenvectors, dev_mem_t<eT> eigenvalues)
  {
  coot_debug_sigprint();

  if (get_rt().vk_rt.is_valid() == false)
    {
    return std::make_tuple(false, "Vulkan runtime not valid");
    }

  if constexpr (is_float<eT>::value || is_double<eT>::value)
    {
    const magma_vec_t jobz  = eigenvectors ? MagmaVec : MagmaNoVec;
    const magma_uplo_t uplo = MagmaUpper;

    magma_int_t info      = 0;
    magma_int_t status    = 0;
    magma_int_t aux_iwork = 0;
    eT aux_work           = eT(0);

    if constexpr (is_float<eT>::value)
      {
      status = magma_ssyevd_gpu(jobz, uplo, (magma_int_t) n_rows,
                                dev_mem_t<eT>{}, (magma_int_t) n_rows,
                                nullptr, nullptr, (magma_int_t) n_rows,
                                (float*) &aux_work, -1, &aux_iwork, -1, &info);
      }
    else if constexpr (is_double<eT>::value)
      {
      status = magma_dsyevd_gpu(jobz, uplo, (magma_int_t) n_rows,
                                dev_mem_t<eT>{}, (magma_int_t) n_rows,
                                nullptr, nullptr, (magma_int_t) n_rows,
                                (double*) &aux_work, -1, &aux_iwork, -1, &info);
      }

    if (status != MAGMA_SUCCESS)
      {
      if (info < 0)
        {
        std::ostringstream oss;
        oss << "parameter " << -info << " was incorrect on entry to magma_syevd_gpu() workspace size query";
        return std::make_tuple(false, oss.str());
        }
      return std::make_tuple(false, "magma_syevd_gpu() workspace size query failed");
      }

    const magma_int_t lwork  = (magma_int_t) aux_work;
    const magma_int_t liwork = aux_iwork;

    cpu_memory::mem_array<eT> w_host(n_rows);
    cpu_memory::mem_array<eT> work_host((size_t) lwork);
    cpu_memory::mem_array<eT> wA_host((size_t) n_rows * (size_t) n_rows);
    cpu_memory::mem_array<magma_int_t> iwork_host((size_t) liwork);

    if constexpr (is_float<eT>::value)
      {
      status = magma_ssyevd_gpu(jobz, uplo, (magma_int_t) n_rows,
                                mem, (magma_int_t) n_rows,
                                (float*) w_host.memptr(),
                                (float*) wA_host.memptr(), (magma_int_t) n_rows,
                                (float*) work_host.memptr(), lwork,
                                iwork_host.memptr(), liwork, &info);
      }
    else if constexpr (is_double<eT>::value)
      {
      status = magma_dsyevd_gpu(jobz, uplo, (magma_int_t) n_rows,
                                mem, (magma_int_t) n_rows,
                                (double*) w_host.memptr(),
                                (double*) wA_host.memptr(), (magma_int_t) n_rows,
                                (double*) work_host.memptr(), lwork,
                                iwork_host.memptr(), liwork, &info);
      }

    if (status != MAGMA_SUCCESS)
      {
      if (info < 0)
        {
        std::ostringstream oss;
        oss << "parameter " << -info << " was incorrect in call to magma_syevd_gpu()";
        return std::make_tuple(false, oss.str());
        }
      else
        {
        std::ostringstream oss;
        if (eigenvectors)
          {
          oss << "eigendecomposition failed: could not compute an eigenvalue while working on block submatrix " << info;
          }
        else
          {
          oss << "eigendecomposition failed: " << info << " off-diagonal elements of an intermediate tridiagonal form did not converge to 0";
          }
        return std::make_tuple(false, oss.str());
        }
      }

    magma_queue_t q = coot::magma_queue_create();
    if constexpr (is_float<eT>::value)
      {
      magma_ssetmatrix((magma_int_t) n_rows, 1, (float*) w_host.memptr(), (magma_int_t) n_rows, eigenvalues, (magma_int_t) n_rows, q);
      }
    else if constexpr (is_double<eT>::value)
      {
      magma_dsetmatrix((magma_int_t) n_rows, 1, (double*) w_host.memptr(), (magma_int_t) n_rows, eigenvalues, (magma_int_t) n_rows, q);
      }

    coot::magma_queue_destroy(q);
    return std::make_tuple(true, "");
    }
  else
    {
    return std::make_tuple(false, "unknown data type, must be float or double");
    }
  }
