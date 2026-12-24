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

// TODO: parts of this file perform their computation on the CPU, we should change that.



// Assumption: the operation is not diagmat(A) * diagmat(B)!
// Assumption: if the non-diagonal matrix is transposed, it is not also the output!
template<typename eT>
inline
void
mul_diag
  (
  dev_mem_t<eT> C_mem,
  const uword C_n_rows,
  const uword C_n_cols,
  const eT alpha,
  const dev_mem_t<eT> A_mem,
  const bool A_is_diag,
  const bool A_trans,
  const uword A_row_offset,
  const uword A_col_offset,
  const uword A_M_n_rows,
  const dev_mem_t<eT> B_mem,
  const bool B_is_diag,
  const bool B_trans,
  const uword B_row_offset,
  const uword B_col_offset,
  const uword B_M_n_rows
  )
  {
  coot_debug_sigprint();

  if (C_n_rows == 0 || C_n_cols == 0)
    {
    return;
    }

  runtime_t& rt = get_rt().vk_rt;

  const VkDeviceSize A_byte_offset = VkDeviceSize(A_mem.vk_mem_ptr.offset + A_row_offset + A_col_offset * A_M_n_rows) * sizeof(eT);
  const VkDeviceSize B_byte_offset = VkDeviceSize(B_mem.vk_mem_ptr.offset + B_row_offset + B_col_offset * B_M_n_rows) * sizeof(eT);

  std::vector<eT> A;
  if (A_is_diag)
    {
    A.resize(C_n_rows);
    rt.copy_from_device_2d(A.data(), sizeof(eT), A_mem.vk_mem_ptr, A_byte_offset, VkDeviceSize(A_M_n_rows) * sizeof(eT), sizeof(eT), C_n_rows);
    }
  else
    {
    const uword A_n_rows = A_trans ? C_n_cols : C_n_rows;
    const uword A_n_cols = A_trans ? C_n_rows : C_n_cols;
    A.resize(A_n_rows * A_n_cols);
    rt.copy_from_device_2d(A.data(), VkDeviceSize(A_n_rows) * sizeof(eT), A_mem.vk_mem_ptr, A_byte_offset, VkDeviceSize(A_M_n_rows) * sizeof(eT), VkDeviceSize(A_n_rows) * sizeof(eT), A_n_cols);
    }

  std::vector<eT> B;
  if (B_is_diag)
    {
    B.resize(C_n_cols);
    rt.copy_from_device_2d(B.data(), sizeof(eT), B_mem.vk_mem_ptr, B_byte_offset, VkDeviceSize(B_M_n_rows) * sizeof(eT), sizeof(eT), C_n_cols);
    }
  else
    {
    const uword B_n_rows = B_trans ? C_n_cols : C_n_rows;
    const uword B_n_cols = B_trans ? C_n_rows : C_n_cols;
    B.resize(B_n_rows * B_n_cols);
    rt.copy_from_device_2d(B.data(), VkDeviceSize(B_n_rows) * sizeof(eT), B_mem.vk_mem_ptr, B_byte_offset, VkDeviceSize(B_M_n_rows) * sizeof(eT), VkDeviceSize(B_n_rows) * sizeof(eT), B_n_cols);
    }

  std::vector<eT> C(C_n_rows * C_n_cols);

  if (A_is_diag && !B_is_diag && !B_trans)
    {
    for (uword r = 0; r < C_n_rows; ++r)
      {
      const eT scale = alpha * A[r];
      for (uword c = 0; c < C_n_cols; ++c)
        {
        C[r + c * C_n_rows] = scale * B[r + c * C_n_rows];
        }
      }
    }
  else if (!A_is_diag && !A_trans && B_is_diag)
    {
    for (uword c = 0; c < C_n_cols; ++c)
      {
      const eT scale = alpha * B[c];
      for (uword r = 0; r < C_n_rows; ++r)
        {
        C[r + c * C_n_rows] = scale * A[r + c * C_n_rows];
        }
      }
    }
  else if (A_is_diag && !B_is_diag && B_trans)
    {
    for (uword r = 0; r < C_n_rows; ++r)
      {
      const eT scale = alpha * A[r];
      for (uword c = 0; c < C_n_cols; ++c)
        {
        C[r + c * C_n_rows] = scale * B[c + r * C_n_cols];
        }
      }
    }
  else if (!A_is_diag && A_trans && B_is_diag)
    {
    for (uword c = 0; c < C_n_cols; ++c)
      {
      const eT scale = alpha * B[c];
      for (uword r = 0; r < C_n_rows; ++r)
        {
        C[r + c * C_n_rows] = scale * A[c + r * C_n_cols];
        }
      }
    }
  else
    {
    coot_stop_runtime_error("coot::vulkan::mul_diag(): incorrect call, at least one matrix must be non-diagonal");
    }

  copy_into_dev_mem(C_mem, C.data(), C_n_rows * C_n_cols);
  }
