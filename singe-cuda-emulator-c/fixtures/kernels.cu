// Kernels, module variables, shared memory, streams, and device printf through the runtime API.
#include <cstdio>
#include <cuda_runtime.h>

#define CUDA(call)                                                          \
  do {                                                                      \
    cudaError_t status = (call);                                            \
    if (status != cudaSuccess) {                                            \
      printf("%s failed: %s\n", #call, cudaGetErrorName(status));           \
      return 1;                                                             \
    }                                                                       \
  } while (0)

__device__ int counter;
__device__ float table[4] = {1.0f, 2.0f, 3.0f, 4.0f};
__constant__ float scale;

struct Pair {
  int first;
  double second;
};

__device__ float lookup(int index) { return table[index % 4]; }

__global__ void axpy(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = scale * x[i] + y[i] + lookup(i);
    atomicAdd(&counter, 1);
  }
}

template <typename T>
__global__ void fill(T* out, T value, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    out[i] = value + T(i);
  }
}

__global__ void block_sum(const int* in, int* out) {
  extern __shared__ int partial[];
  partial[threadIdx.x] = in[blockIdx.x * blockDim.x + threadIdx.x];
  __syncthreads();
  for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    out[blockIdx.x] = partial[0];
  }
}

__global__ void report(Pair pair, const char* label) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("report %s: %d %.3f %5.1f|%-4d|%x %s %c %g %e\n", label, pair.first, pair.second, 2.25f, 7, 255u,
           "device", 'z', 0.0001, 12345.678);
  }
}

__global__ void lanes() {
  printf("lane %d of block %d\n", threadIdx.x, blockIdx.x);
}

int main() {
  const int n = 100;
  float host_x[n], host_y[n];
  for (int i = 0; i < n; i++) {
    host_x[i] = float(i);
    host_y[i] = 1.0f;
  }

  int devices = 0;
  CUDA(cudaGetDeviceCount(&devices));
  cudaDeviceProp properties;
  CUDA(cudaGetDeviceProperties(&properties, 0));
  printf("devices: %d, warp size %d, compute capability at least 7.5: %d\n", devices > 0, properties.warpSize,
         properties.major * 10 + properties.minor >= 75);

  float *x, *y;
  CUDA(cudaMalloc(&x, n * sizeof(float)));
  CUDA(cudaMalloc(&y, n * sizeof(float)));
  CUDA(cudaMemcpy(x, host_x, n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(y, host_y, n * sizeof(float), cudaMemcpyHostToDevice));
  const float two = 2.0f;
  CUDA(cudaMemcpyToSymbol(scale, &two, sizeof(two)));
  const int zero = 0;
  CUDA(cudaMemcpyToSymbol(counter, &zero, sizeof(zero)));

  axpy<<<(n + 31) / 32, 32>>>(x, y, n);
  CUDA(cudaGetLastError());
  CUDA(cudaMemcpy(host_y, y, n * sizeof(float), cudaMemcpyDeviceToHost));
  int count = 0;
  CUDA(cudaMemcpyFromSymbol(&count, counter, sizeof(count)));
  printf("axpy: y[0] = %.1f, y[5] = %.1f, y[99] = %.1f, threads counted %d\n", host_y[0], host_y[5], host_y[99],
         count);

  float* table_address = nullptr;
  CUDA(cudaGetSymbolAddress((void**)&table_address, table));
  float third = 0;
  CUDA(cudaMemcpy(&third, table_address + 2, sizeof(float), cudaMemcpyDefault));
  size_t table_size = 0;
  CUDA(cudaGetSymbolSize(&table_size, table));
  printf("table: third entry %.1f, %zu bytes\n", third, table_size);

  cudaStream_t stream;
  CUDA(cudaStreamCreate(&stream));
  double* doubles;
  CUDA(cudaMalloc(&doubles, 1000 * sizeof(double)));
  fill<double><<<4, 64, 0, stream>>>(doubles, 0.5, 1000);
  double last = 0;
  CUDA(cudaMemcpyAsync(&last, doubles + 999, sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA(cudaStreamSynchronize(stream));
  printf("fill: last %.1f\n", last);

  const int blocks = 4, threads = 64;
  int host_in[blocks * threads];
  for (int i = 0; i < blocks * threads; i++) {
    host_in[i] = i;
  }
  int *in, *sums;
  CUDA(cudaMalloc(&in, sizeof(host_in)));
  CUDA(cudaMalloc(&sums, blocks * sizeof(int)));
  CUDA(cudaMemcpy(in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
  block_sum<<<blocks, threads, threads * sizeof(int)>>>(in, sums);
  int host_sums[blocks];
  CUDA(cudaMemcpy(host_sums, sums, sizeof(host_sums), cudaMemcpyDeviceToHost));
  printf("block sums: %d %d %d %d\n", host_sums[0], host_sums[1], host_sums[2], host_sums[3]);

  char* label;
  CUDA(cudaMalloc(&label, 8));
  CUDA(cudaMemcpy(label, "pair", 5, cudaMemcpyHostToDevice));
  report<<<1, 32>>>(Pair{42, 3.14159}, label);
  CUDA(cudaDeviceSynchronize());
  lanes<<<1, 2>>>();
  CUDA(cudaDeviceSynchronize());
  printf("printed before this line\n");

  CUDA(cudaFree(label));
  CUDA(cudaFree(in));
  CUDA(cudaFree(sums));
  CUDA(cudaFree(doubles));
  CUDA(cudaStreamDestroy(stream));
  CUDA(cudaFree(x));
  CUDA(cudaFree(y));
  printf("done\n");
  return 0;
}
