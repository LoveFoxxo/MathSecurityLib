/**
 * Benchmark comparison of matrix copies between CUDA and OpenCL backends.
 */
#include <bandicoot>
#include <armadillo>

using namespace coot;

template<typename MatType>
double run_benchmark(const uword rows, const uword cols, const coot_backend_t backend)
  {
  // set the correct backend
  get_rt().backend = backend;

  using arma::randi;
  using coot::randi;

  MatType x = randi<MatType>(rows, cols);
  MatType y;
  y.set_size(rows, cols);

  // finish all delayed operations
  get_rt().synchronise();

  wall_clock c;
  double t;

  c.tic();
  y = x.t();
  get_rt().synchronise();
  t = c.toc();

  return t;
  }



template<typename MatType>
void run_benchmarks(const uword rows,
                    const uword cols,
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
    const double t = run_benchmark<MatType>(rows, cols, backend);

    out << task_name << "," << device_name << "," << backend_name << "," << elem_type << ","
        << rows << "," << cols << "," << trial << "," << t << "\n";
    std::cout << task_name << ", " << device_name << ", " << backend_name << ", " << elem_type << ", "
        << rows << ", " << cols << ", " << trial << ", " << t << "\n";
    }
  }



int main(int argc, char** argv)
  {
  if (argc != 6)
    {
    std::cerr << "Usage: " << argv[0] << " device_name trials rows cols out_csv" << std::endl;
    exit(1);
    }

  const char* device_name = argv[1];
  const size_t trials = (size_t) atoi(argv[2]);
  const uword rows = (uword) atoi(argv[3]);
  const uword cols = (uword) atoi(argv[4]);
  const char* out_csv = argv[5];

  wall_clock c;

  std::cout << "fill: matrix fill with zeros benchmark comparison\n";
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

  run_benchmarks<arma::fmat>(rows, cols, CL_BACKEND, trials, "trans", device_name, "cpu", "float", out_file);
  run_benchmarks<coot::fmat>(rows, cols, CL_BACKEND, trials, "trans", device_name, "opencl", "float", out_file);
  run_benchmarks<coot::fmat>(rows, cols, CUDA_BACKEND, trials, "trans", device_name, "cuda", "float", out_file);
  run_benchmarks<coot::fmat>(rows, cols, VULKAN_BACKEND, trials, "trans", device_name, "vulkan", "float", out_file);

  run_benchmarks<arma::mat>(rows, cols, CL_BACKEND, trials, "trans", device_name, "cpu", "double", out_file);
  run_benchmarks<coot::mat>(rows, cols, CL_BACKEND, trials, "trans", device_name, "opencl", "double", out_file);
  run_benchmarks<coot::mat>(rows, cols, CUDA_BACKEND, trials, "trans", device_name, "cuda", "double", out_file);
  run_benchmarks<coot::mat>(rows, cols, VULKAN_BACKEND, trials, "trans", device_name, "vulkan", "double", out_file);

  run_benchmarks<arma::Mat<u32>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "cpu", "u32", out_file);
  run_benchmarks<coot::Mat<u32>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "opencl", "u32", out_file);
  run_benchmarks<coot::Mat<u32>>(rows, cols, CUDA_BACKEND, trials, "trans", device_name, "cuda", "u32", out_file);
  run_benchmarks<coot::Mat<u32>>(rows, cols, VULKAN_BACKEND, trials, "trans", device_name, "vulkan", "u32", out_file);

  run_benchmarks<arma::Mat<u64>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "cpu", "u64", out_file);
  run_benchmarks<coot::Mat<u64>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "opencl", "u64", out_file);
  run_benchmarks<coot::Mat<u64>>(rows, cols, CUDA_BACKEND, trials, "trans", device_name, "cuda", "u64", out_file);
  run_benchmarks<coot::Mat<u64>>(rows, cols, VULKAN_BACKEND, trials, "trans", device_name, "vulkan", "u64", out_file);

  run_benchmarks<arma::Mat<s32>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "cpu", "s32", out_file);
  run_benchmarks<coot::Mat<s32>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "opencl", "s32", out_file);
  run_benchmarks<coot::Mat<s32>>(rows, cols, CUDA_BACKEND, trials, "trans", device_name, "cuda", "s32", out_file);
  run_benchmarks<coot::Mat<s32>>(rows, cols, VULKAN_BACKEND, trials, "trans", device_name, "vulkan", "s32", out_file);

  run_benchmarks<arma::Mat<s64>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "cpu", "s64", out_file);
  run_benchmarks<coot::Mat<s64>>(rows, cols, CL_BACKEND, trials, "trans", device_name, "opencl", "s64", out_file);
  run_benchmarks<coot::Mat<s64>>(rows, cols, CUDA_BACKEND, trials, "trans", device_name, "cuda", "s64", out_file);
  run_benchmarks<coot::Mat<s64>>(rows, cols, VULKAN_BACKEND, trials, "trans", device_name, "vulkan", "s64", out_file);
  }
