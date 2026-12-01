// Under a seeded schedule, a warp that runs ahead overwrites a shared buffer that another warp has not read yet, unless a barrier ends each round.
#include <cstdio>
#include <cuda_runtime.h>

constexpr int THREADS = 64;
constexpr int ROUNDS = 8;

template <bool SYNCHRONIZED>
__global__ void rotate(const int* input, int* output) {
  __shared__ int buffer[THREADS];
  int sum = 0;
  for (int round = 0; round < ROUNDS; ++round) {
    buffer[threadIdx.x] = input[round * THREADS + threadIdx.x];
    __syncthreads();
    sum += buffer[(threadIdx.x + 1) % THREADS];
    if (SYNCHRONIZED) {
      __syncthreads();
    }
  }
  output[threadIdx.x] = sum;
}

template <bool SYNCHRONIZED>
bool run(const int* input, int* output, const int* expected) {
  rotate<SYNCHRONIZED><<<1, THREADS>>>(input, output);
  int sums[THREADS];
  cudaMemcpy(sums, output, sizeof(sums), cudaMemcpyDeviceToHost);
  for (int i = 0; i < THREADS; ++i) {
    if (sums[i] != expected[i]) {
      return false;
    }
  }
  return true;
}

int main() {
  int host[ROUNDS * THREADS];
  int expected[THREADS] = {};
  for (int round = 0; round < ROUNDS; ++round) {
    for (int i = 0; i < THREADS; ++i) {
      host[round * THREADS + i] = round * 1000 + i;
    }
    for (int i = 0; i < THREADS; ++i) {
      expected[i] += host[round * THREADS + (i + 1) % THREADS];
    }
  }
  int* input;
  int* output;
  cudaMalloc(&input, sizeof(host));
  cudaMalloc(&output, THREADS * sizeof(int));
  cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice);
  printf("unsynchronized: %s\n", run<false>(input, output, expected) ? "right sums" : "wrong sums");
  printf("synchronized: %s\n", run<true>(input, output, expected) ? "right sums" : "wrong sums");
  printf("last error: %s\n", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
