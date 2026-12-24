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
 * Compute the singular value decomposition using Vulkan.
 *
 * This expects that n_rows < n_cols; if that's not true, transpose A (and handle the slightly different results).
 *
 * Note that this function will not throw but instead will return a bool indicating success or failure.
 */
template<typename eT>
inline
std::tuple<bool, std::string>
svd(dev_mem_t<eT> U, dev_mem_t<eT> S, dev_mem_t<eT> V, dev_mem_t<eT> A,
    const uword n_rows, const uword n_cols, const bool compute_u_vt)
  {
  coot_debug_sigprint();

  if (get_rt().vk_rt.is_valid() == false)
    {
    return std::make_tuple(false, "Vulkan runtime not valid");
    }

  if (n_rows < n_cols)
    {
    return std::make_tuple(false, "n_rows must be greater than or equal to n_cols");
    }

  const magma_vec_t job = compute_u_vt ? MagmaAllVec : MagmaNoVec;
  const uword min_rc    = std::min(n_rows, n_cols);

  magma_int_t lwork = -1;
  eT wquery         = eT(0);
  magma_int_t info  = 0;

  if constexpr (is_float<eT>::value)
    {
    magma_sgesvd(job, job, (magma_int_t) n_rows, (magma_int_t) n_cols,
                 nullptr, (magma_int_t) n_rows,
                 nullptr,
                 nullptr, (magma_int_t) n_rows,
                 nullptr, (magma_int_t) n_cols,
                 (float*) &wquery, lwork, &info);
    }
  else if constexpr (is_double<eT>::value)
    {
    magma_dgesvd(job, job, (magma_int_t) n_rows, (magma_int_t) n_cols,
                 nullptr, (magma_int_t) n_rows,
                 nullptr,
                 nullptr, (magma_int_t) n_rows,
                 nullptr, (magma_int_t) n_cols,
                 (double*) &wquery, lwork, &info);
    }
  else
    {
    return std::make_tuple(false, "unknown data type, must be float or double");
    }

  if (info != 0)
    {
    std::ostringstream oss;
    oss << "magma_*gesvd() workspace query failed with info=" << info;
    return std::make_tuple(false, oss.str());
    }
  lwork = (magma_int_t) wquery;

  const size_t U_elems  = compute_u_vt ? ((size_t) n_rows * (size_t) n_rows) : 0;
  const size_t VT_elems = compute_u_vt ? ((size_t) n_cols * (size_t) n_cols) : 0;

  std::vector<eT> A_host ((size_t) n_rows * (size_t) n_cols);
  std::vector<eT> U_host (U_elems);
  std::vector<eT> s_host (min_rc);
  std::vector<eT> VT_host(VT_elems);
  std::vector<eT> work ((size_t) lwork);

  magma_queue_t q = coot::magma_queue_create();

  if constexpr (is_float<eT>::value)
    {
    magma_sgetmatrix((magma_int_t) n_rows, (magma_int_t) n_cols, A,
                     (magma_int_t) n_rows, (float*) A_host.data(), (magma_int_t) n_rows, q);
    }
  else if constexpr (is_double<eT>::value)
    {
    magma_dgetmatrix((magma_int_t) n_rows, (magma_int_t) n_cols, A,
                     (magma_int_t) n_rows, (double*) A_host.data(), (magma_int_t) n_rows, q);
    }

  if constexpr (is_float<eT>::value)
    {
    magma_sgesvd(job, job, (magma_int_t) n_rows, (magma_int_t) n_cols,
                 (float*) A_host.data(), (magma_int_t) n_rows,
                 (float*) s_host.data(),
                 compute_u_vt ? (float*) U_host.data()  : nullptr, (magma_int_t) n_rows,
                 compute_u_vt ? (float*) VT_host.data() : nullptr, (magma_int_t) n_cols,
                 (float*) work.data(), lwork, &info);
    }
  else if constexpr (is_double<eT>::value)
    {
    magma_dgesvd(job, job, (magma_int_t) n_rows, (magma_int_t) n_cols,
                 (double*) A_host.data(), (magma_int_t) n_rows,
                 (double*) s_host.data(),
                 compute_u_vt ? (double*) U_host.data()  : nullptr, (magma_int_t) n_rows,
                 compute_u_vt ? (double*) VT_host.data() : nullptr, (magma_int_t) n_cols,
                 (double*) work.data(), lwork, &info);
    }
  if (info != 0)
    {
    coot::magma_queue_destroy(q);
    std::ostringstream oss;
    oss << "magma_*gesvd() failed with info=" << info;
    return std::make_tuple(false, oss.str());
    }

  if constexpr (is_float<eT>::value)
    {
    magma_ssetmatrix((magma_int_t) min_rc, 1, (float*) s_host.data(), (magma_int_t) min_rc,
                     S, (magma_int_t) min_rc, q);
    }
  else if constexpr (is_double<eT>::value)
    {
    magma_dsetmatrix((magma_int_t) min_rc, 1, (double*) s_host.data(), (magma_int_t) min_rc,
                     S, (magma_int_t) min_rc, q);
    }

  if (compute_u_vt)
    {
    if constexpr (is_float<eT>::value)
      {
      magma_ssetmatrix((magma_int_t) n_rows, (magma_int_t) n_rows, (float*) U_host.data(),
                       (magma_int_t) n_rows, U, (magma_int_t) n_rows, q);
      magma_ssetmatrix((magma_int_t) n_cols, (magma_int_t) n_cols, (float*) VT_host.data(),
                       (magma_int_t) n_cols, V, (magma_int_t) n_cols, q);
      }
    else if constexpr (is_double<eT>::value)
      {
      magma_dsetmatrix((magma_int_t) n_rows, (magma_int_t) n_rows, (double*) U_host.data(),
                       (magma_int_t) n_rows, U, (magma_int_t) n_rows, q);
      magma_dsetmatrix((magma_int_t) n_cols, (magma_int_t) n_cols, (double*) VT_host.data(),
                       (magma_int_t) n_cols, V, (magma_int_t) n_cols, q);
      }
    }

  coot::magma_queue_destroy(q);
  return std::make_tuple(true, "");
  }
