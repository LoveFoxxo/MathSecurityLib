/**
 * Benchmark comparison of shuffle() between CUDA and OpenCL backends and CPU (Armadillo).
 */
#include <bandicoot>
#include <armadillo>

using namespace coot;



template<typename MatType>
void fill_randu(MatType& x)
  {
  arma::Mat<typename MatType::elem_type> cpu_x(x.n_rows, x.n_cols);

  fill_randu(cpu_x);

  x.copy_into_dev_mem(cpu_x.memptr(), x.n_elem);
  }



template<>
void fill_randu(arma::fmat& x)
  {
  x.randu();
  }



template<>
void fill_randu(arma::mat& x)
  {
  x.randu();
  }



template<>
void fill_randu(arma::Mat<s32>& x)
  {
  x = arma::randi<arma::Mat<s32>>(x.n_rows, x.n_cols, arma::distr_param(0, 10));
  }



template<>
void fill_randu(arma::Mat<s64>& x)
  {
  x = arma::randi<arma::Mat<s64>>(x.n_rows, x.n_cols, arma::distr_param(0, 10));
  }



template<typename MatType>
double run_benchmark(const uword rows, const uword cols, const uword dim, const coot_backend_t backend)
  {
  // set the correct backend
  get_rt().backend = backend;

  MatType x;
  x.set_size(rows, cols);
  fill_randu(x);
  MatType y(size(x));

  // finish all delayed operations
  get_rt().synchronise();

  wall_clock c;
  double t;

  c.tic();
  y = shuffle(x, dim);
  get_rt().synchronise();
  t = c.toc();

  // prevent optimization of accu() call
  if (y.n_elem == 0)
    std::cerr << "something wrong with the results!\n";

  return t;
  }



template<typename MatType>
void run_benchmarks(const uword rows,
                    const uword cols,
                    const uword dim,
                    const coot_backend_t backend,
                    const size_t trials,
                    const char* task_name,
                    const char* device_name,
                    const char* backend_name,
                    const char* elem_type,
                    std::ofstream& out)
  {
  for (size_t trial = 0; trial < trials; ++trial)
    {
    const double t = run_benchmark<MatType>(rows, cols, dim, backend);
    const double bw = (rows * cols * sizeof(typename MatType::elem_type) / t) / std::pow(2.0, 30.0);

    out << task_name << "," << device_name << "," << backend_name << "," << elem_type << ","
        << rows << "," << cols << "," << dim << "," << trial << "," << t << "," << bw << "\n";
    std::cout << task_name << ", " << device_name << ", " << backend_name << ", " << elem_type << ", "
        << rows << ", " << cols << ", " << dim << ", " << trial << ", " << t << ", " << bw << "\n";
    }
  }



int main(int argc, char** argv)
  {
  if (argc != 7)
    {
    std::cerr << "Usage: " << argv[0] << " device_name trials rows cols dim out_csv" << std::endl;
    exit(1);
    }

  const char* device_name = argv[1];
  const size_t trials = (size_t) atoi(argv[2]);
  const uword rows = (uword) atoi(argv[3]);
  const uword cols = (uword) atoi(argv[4]);
  const uword dim = (uword) atoi(argv[5]);
  const char* out_csv = argv[6];

  wall_clock c;

  std::cout << "shuffle: matrix shuffle benchmark comparison\n";
  std::cout << "  bandicoot version " << coot::coot_version::as_string() << '\n';
  std::cout << "  armadillo version " << arma::arma_version::as_string() << '\n';
  std::cout << '\n';

  // Time initialization.
  c.tic();
  coot::get_rt().cl_rt.init(false, 0, 0, true);
  coot::get_rt().cuda_rt.init(false, 0, 0, true);
  coot::get_rt().vk_rt.init(false, 0, 0, true);
  double time = c.toc();
  std::cout << "bandicoot initialization time: " << time << "s\n";

  std::ofstream out_file(out_csv, std::ios_base::app);
  if (!out_file.is_open())
    {
    std::cerr << "failed to open " << out_csv << "!\n";
    exit(1);
    }

  run_benchmarks<arma::Mat<s32>>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "cpu", "int32", out_file);
  run_benchmarks<coot::Mat<s32>>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "opencl", "int32", out_file);
  run_benchmarks<coot::Mat<s32>>(rows, cols, dim, CUDA_BACKEND, trials, "shuffle", device_name, "cuda", "int32", out_file);
  run_benchmarks<coot::Mat<s32>>(rows, cols, dim, VULKAN_BACKEND, trials, "shuffle", device_name, "vulkan", "int32", out_file);

  run_benchmarks<arma::Mat<s64>>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "cpu", "int64", out_file);
  run_benchmarks<coot::Mat<s64>>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "opencl", "int64", out_file);
  run_benchmarks<coot::Mat<s64>>(rows, cols, dim, CUDA_BACKEND, trials, "shuffle", device_name, "cuda", "int64", out_file);
  run_benchmarks<coot::Mat<s64>>(rows, cols, dim, VULKAN_BACKEND, trials, "shuffle", device_name, "vulkan", "int64", out_file);

  run_benchmarks<arma::fmat>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "cpu", "float", out_file);
  run_benchmarks<coot::fmat>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "opencl", "float", out_file);
  run_benchmarks<coot::fmat>(rows, cols, dim, CUDA_BACKEND, trials, "shuffle", device_name, "cuda", "float", out_file);
  run_benchmarks<coot::fmat>(rows, cols, dim, VULKAN_BACKEND, trials, "shuffle", device_name, "vulkan", "float", out_file);

  run_benchmarks<arma::mat>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "cpu", "double", out_file);
  run_benchmarks<coot::mat>(rows, cols, dim, CL_BACKEND, trials, "shuffle", device_name, "opencl", "double", out_file);
  run_benchmarks<coot::mat>(rows, cols, dim, CUDA_BACKEND, trials, "shuffle", device_name, "cuda", "double", out_file);
  run_benchmarks<coot::mat>(rows, cols, dim, VULKAN_BACKEND, trials, "shuffle", device_name, "vulkan", "double", out_file);
  }
