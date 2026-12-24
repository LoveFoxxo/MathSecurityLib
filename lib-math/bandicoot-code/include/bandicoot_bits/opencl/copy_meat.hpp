// Copyright 2019 Ryan Curtin (http://www.ratml.org)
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



template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::yes,
  void
  >::result
copy_from_dev_mem(eT* dest,
                  const dev_mem_t<eT> src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword src_row_offset,
                  const uword src_col_offset,
                  const uword src_M_n_rows)
  {
  coot_debug_sigprint();

  runtime_t::cq_guard guard;

  const size_t buffer_origin[3] = { sizeof(eT) * (src_row_offset + src.cl_mem_ptr.offset), src_col_offset, 0 };
  const size_t host_origin[3]   = { 0,                                                   0,              0 };
  const size_t region[3]        = { sizeof(eT) * n_rows,                                 n_cols,         1 };
  // use a blocking call
  const cl_int status = coot_wrapper(clEnqueueReadBufferRect)(get_rt().cl_rt.get_cq(),
                                                              src.cl_mem_ptr.ptr,
                                                              CL_TRUE,
                                                              buffer_origin,
                                                              host_origin,
                                                              region,
                                                              sizeof(eT) * src_M_n_rows,
                                                              0,
                                                              sizeof(eT) * n_rows,
                                                              0,
                                                              dest,
                                                              0,
                                                              NULL,
                                                              NULL);

  coot_check_cl_error(status, "Mat::copy_from_dev_mem(): couldn't access device memory" );
  }



template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::no,
  void
  >::result
copy_from_dev_mem(eT* dest,
                  const dev_mem_t<eT> src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword src_row_offset,
                  const uword src_col_offset,
                  const uword src_M_n_rows)
  {
  coot_debug_sigprint();

  typedef typename cl_type<eT>::type ceT;
  cpu_memory::mem_array<ceT> tmp_mem_array(n_rows * n_cols);
  ceT* tmp_mem = tmp_mem_array.memptr();

  runtime_t::cq_guard guard;

  const size_t buffer_origin[3] = { sizeof(ceT) * (src_row_offset + src.cl_mem_ptr.offset), src_col_offset, 0 };
  const size_t host_origin[3]   = { 0,                                                    0,              0 };
  const size_t region[3]        = { sizeof(ceT) * n_rows,                                 n_cols,         1 };
  // use a blocking call
  const cl_int status = coot_wrapper(clEnqueueReadBufferRect)(get_rt().cl_rt.get_cq(),
                                                              src.cl_mem_ptr.ptr,
                                                              CL_TRUE,
                                                              buffer_origin,
                                                              host_origin,
                                                              region,
                                                              sizeof(ceT) * src_M_n_rows,
                                                              0,
                                                              sizeof(ceT) * n_rows,
                                                              0,
                                                              tmp_mem,
                                                              0,
                                                              NULL,
                                                              NULL);

  if (status == 0)
    {
    for (uword i = 0; i < n_rows * n_cols; ++i)
      {
      dest[i] = from_cl_type<eT, ceT>(tmp_mem[i]);
      }
    }

  coot_check_cl_error(status, "Mat::copy_from_dev_mem(): couldn't access device memory" );

  }



template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::yes,
  void
  >::result
copy_into_dev_mem(dev_mem_t<eT> dest, const eT* src, const uword N)
  {
  coot_debug_sigprint();

  runtime_t::cq_guard guard;

  // use a blocking call
  cl_int status = coot_wrapper(clEnqueueWriteBuffer)(get_rt().cl_rt.get_cq(), dest.cl_mem_ptr.ptr, CL_TRUE, sizeof(eT) * dest.cl_mem_ptr.offset, sizeof(eT) * N, src, 0, NULL, NULL);

  coot_check_cl_error(status, "Mat::write_dev_mem(): couldn't access device memory");
  }



// Tediously convert all host values to the correct device value.
template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::no,
  void
  >::result
copy_into_dev_mem(dev_mem_t<eT> dest, const eT* src, const uword N)
  {
  coot_debug_sigprint();

  typedef typename cl_type<eT>::type ceT;
  cpu_memory::mem_array<ceT> tmp_mem_array(N);
  ceT* tmp_mem = tmp_mem_array.memptr();

  for (uword i = 0; i < N; ++i)
    {
    tmp_mem[i] = to_cl_type(src[i]);
    }

  runtime_t::cq_guard guard;

  // use a blocking call
  cl_int status = coot_wrapper(clEnqueueWriteBuffer)(get_rt().cl_rt.get_cq(), dest.cl_mem_ptr.ptr, CL_TRUE, sizeof(ceT) * dest.cl_mem_ptr.offset, sizeof(ceT) * N, tmp_mem, 0, NULL, NULL);

  coot_check_cl_error(status, "Mat::write_dev_mem(): couldn't access device memory");
  }



template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::yes,
  void
  >::result
copy_from_dev_mem(eT* dest,
                  const dev_mem_t<eT> src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword src_row_offset,
                  const uword src_col_offset,
                  const uword src_M_n_rows,
                  const uword dest_M_n_rows,
                  cl_command_queue queue_in)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)  { return; }

  if (queue_in == NULL)
    {
    runtime_t::cq_guard guard;
    copy_from_dev_mem(dest, src, n_rows, n_cols, src_row_offset, src_col_offset, src_M_n_rows, dest_M_n_rows, get_rt().cl_rt.get_cq());
    return;
    }

  const size_t buffer_origin[3] = { sizeof(eT) * (src_row_offset + src.cl_mem_ptr.offset), src_col_offset, 0 };
  const size_t host_origin[3]   = { 0, 0, 0 };
  const size_t region[3]        = { sizeof(eT) * n_rows, n_cols, 1 };

  const cl_int status = coot_wrapper(clEnqueueReadBufferRect)(queue_in,
                                                              src.cl_mem_ptr.ptr,
                                                              CL_TRUE,
                                                              buffer_origin,
                                                              host_origin,
                                                              region,
                                                              sizeof(eT) * src_M_n_rows,
                                                              0,
                                                              sizeof(eT) * dest_M_n_rows,
                                                              0,
                                                              dest,
                                                              0,
                                                              NULL,
                                                              NULL);

  coot_check_cl_error(status, "Mat::copy_from_dev_mem(): couldn't access device memory" );
  }



template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::yes,
  void
  >::result
copy_into_dev_mem(dev_mem_t<eT> dest,
                  const eT* src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword dest_row_offset,
                  const uword dest_col_offset,
                  const uword dest_M_n_rows,
                  const uword src_M_n_rows,
                  cl_command_queue queue_in)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)  { return; }

  if (queue_in == NULL)
    {
    runtime_t::cq_guard guard;
    copy_into_dev_mem(dest, src, n_rows, n_cols, dest_row_offset, dest_col_offset, dest_M_n_rows, src_M_n_rows, get_rt().cl_rt.get_cq());
    return;
    }

  const size_t buffer_origin[3] = { sizeof(eT) * (dest_row_offset + dest.cl_mem_ptr.offset), dest_col_offset, 0 };
  const size_t host_origin[3]   = { 0,                                                     0,               0 };
  const size_t region[3]        = { sizeof(eT) * n_rows,                                   n_cols,          1 };
  // blocking call on the supplied queue (ordered with prior work on that queue)
  const cl_int status = coot_wrapper(clEnqueueWriteBufferRect)(queue_in,
                                                               dest.cl_mem_ptr.ptr,
                                                               CL_TRUE,
                                                               buffer_origin,
                                                               host_origin,
                                                               region,
                                                               sizeof(eT) * dest_M_n_rows,
                                                               0,
                                                               sizeof(eT) * src_M_n_rows,
                                                               0,
                                                               src,
                                                               0,
                                                               NULL,
                                                               NULL);

  coot_check_cl_error(status, "Mat::copy_into_dev_mem(): couldn't access device memory" );
  }



template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::no,
  void
  >::result
copy_from_dev_mem(eT* dest,
                  const dev_mem_t<eT> src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword src_row_offset,
                  const uword src_col_offset,
                  const uword src_M_n_rows,
                  const uword dest_M_n_rows,
                  cl_command_queue queue)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)  { return; }

  typedef typename cl_type<eT>::type ceT;
  cpu_memory::mem_array<ceT> tmp_mem_array(n_rows * n_cols);
  ceT* tmp_mem = tmp_mem_array.memptr();

  dev_mem_t<ceT> src_c;
  src_c.cl_mem_ptr = src.cl_mem_ptr;
  copy_from_dev_mem<ceT>(tmp_mem, src_c, n_rows, n_cols, src_row_offset, src_col_offset, src_M_n_rows, n_rows, queue);

  for (uword col = 0; col < n_cols; ++col)
    {
    for (uword row = 0; row < n_rows; ++row)
      {
      dest[col * dest_M_n_rows + row] = eT(tmp_mem[col * n_rows + row]);
      }
    }
  }



template<typename eT>
inline
typename
enable_if2
  <
  is_same_type< eT, typename cl_type<eT>::type >::no,
  void
  >::result
copy_into_dev_mem(dev_mem_t<eT> dest,
                  const eT* src,
                  const uword n_rows,
                  const uword n_cols,
                  const uword dest_row_offset,
                  const uword dest_col_offset,
                  const uword dest_M_n_rows,
                  const uword src_M_n_rows,
                  cl_command_queue queue)
  {
  coot_debug_sigprint();

  if (n_rows == 0 || n_cols == 0)  { return; }

  typedef typename cl_type<eT>::type ceT;
  cpu_memory::mem_array<ceT> tmp_mem_array(n_rows * n_cols);
  ceT* tmp_mem = tmp_mem_array.memptr();

  for (uword col = 0; col < n_cols; ++col)
    {
    for (uword row = 0; row < n_rows; ++row)
      {
      tmp_mem[col * n_rows + row] = ceT(src[col * src_M_n_rows + row]);
      }
    }

  dev_mem_t<ceT> dest_c;
  dest_c.cl_mem_ptr = dest.cl_mem_ptr;
  copy_into_dev_mem<ceT>(dest_c, tmp_mem, n_rows, n_cols, dest_row_offset, dest_col_offset, dest_M_n_rows, n_rows, queue);
  }



template<typename T1, typename T2>
inline
void
copy(const Proxy<T2>& out, const Proxy<T1>& in)
  {
  coot_debug_sigprint();

  if (in.is_empty())
    {
    return;
    }

  // this should never happen since coot_rt_t casts T2 to the right dimensions
  coot_static_check( Proxy<T1>::num_dims != Proxy<T2>::num_dims, "coot::opencl::copy(): objects must have the same number of dimensions" );

  cl_kernel kernel = get_rt().cl_rt.get_kernel<kernel_id::copy, Proxy<T2>, Proxy<T1>>();

  // We need to instantiate all arguments with the right type in order to run the kernel.
  typename cl_args<Proxy<T2>, Proxy<T1>>::result args = to_cl_args(out, in);

  // Now set all the arguments.
  set_args(kernel, "coot::opencl::copy()", args);

  std::array<size_t, Proxy<T2>::num_dims> work_size = get_work_size(out);

  const cl_int status = coot_wrapper(clEnqueueNDRangeKernel)(get_rt().cl_rt.get_cq(), kernel, Proxy<T2>::num_dims, NULL, work_size.data(), NULL, 0, NULL, NULL);

  coot_check_cl_error(status, "coot::opencl::copy(): couldn't execute kernel");
  }
