// Thrust's sequence, transform, sort, and reduce, which compile CUB's kernels into the program.
#include <cstdio>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

struct Scramble {
  __host__ __device__ int operator()(int value) const { return (value * 7919) % 1000; }
};

int main() {
  const int n = 1000;
  thrust::device_vector<int> values(n);
  thrust::sequence(values.begin(), values.end());
  thrust::transform(values.begin(), values.end(), values.begin(), Scramble());
  thrust::sort(values.begin(), values.end(), thrust::greater<int>());
  int sum = thrust::reduce(values.begin(), values.end(), 0, thrust::plus<int>());
  printf("first %d, second %d, last %d, sum %d\n", int(values[0]), int(values[1]), int(values[n - 1]), sum);
  return 0;
}
