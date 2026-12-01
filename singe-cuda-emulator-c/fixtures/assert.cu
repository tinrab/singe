// A failing device assert stops the kernel and every later call reports cudaErrorAssert.
#include <cassert>
#include <cstdio>
#include <cuda_runtime.h>

__global__ void check(const int* values) {
  assert(values[threadIdx.x] < 3);
}

int main() {
  int host[4] = {0, 1, 2, 3};
  int* values;
  cudaMalloc(&values, sizeof(host));
  cudaMemcpy(values, host, sizeof(host), cudaMemcpyHostToDevice);
  check<<<1, 4>>>(values);
  cudaError_t status = cudaDeviceSynchronize();
  printf("synchronize: %s\n", cudaGetErrorName(status));
  printf("last error: %s\n", cudaGetErrorName(cudaGetLastError()));
  return status == cudaErrorAssert ? 0 : 1;
}
