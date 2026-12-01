// Under `memory=weak`, a block that waits for a flag can read data stored before the flag unless the writer fences between the two stores.
#include <cstdio>
#include <cuda_runtime.h>

constexpr int MESSAGES = 64;

template <bool FENCED>
__global__ void pass(int* data, volatile int* flags, int* stale) {
  if (blockIdx.x == 0) {
    for (int i = 0; i < MESSAGES; ++i) {
      data[i] = i + 1;
      if (FENCED) {
        __threadfence();
      }
      flags[i] = 1;
    }
  } else {
    for (int i = 0; i < MESSAGES; ++i) {
      while (flags[i] == 0) {
      }
      if (FENCED) {
        __threadfence();
      }
      if (data[i] != i + 1) {
        ++*stale;
      }
    }
  }
}

template <bool FENCED>
int run(int* data, int* flags, int* stale) {
  cudaMemset(data, 0, MESSAGES * sizeof(int));
  cudaMemset(flags, 0, MESSAGES * sizeof(int));
  cudaMemset(stale, 0, sizeof(int));
  pass<FENCED><<<2, 1>>>(data, flags, stale);
  int count = 0;
  cudaMemcpy(&count, stale, sizeof(count), cudaMemcpyDeviceToHost);
  return count;
}

int main() {
  int* data;
  int* flags;
  int* stale;
  cudaMalloc(&data, MESSAGES * sizeof(int));
  cudaMalloc(&flags, MESSAGES * sizeof(int));
  cudaMalloc(&stale, sizeof(int));
  printf("unfenced: %s\n", run<false>(data, flags, stale) > 0 ? "stale data" : "no stale data");
  printf("fenced: %s\n", run<true>(data, flags, stale) > 0 ? "stale data" : "no stale data");
  printf("last error: %s\n", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
