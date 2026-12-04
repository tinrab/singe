__device__ int position(int row, int chunk, int first, int second) {
  return row < chunk ? first + row : second + row - chunk;
}

extern "C" __global__ void attend(const float* queries, const float* block, float* maximums, float* sums, float* outputs,
                                  int chunk, int dim, int query_first, int query_second, int key_first, int key_second,
                                  float scale) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= 2 * chunk) {
    return;
  }

  const int query = position(row, chunk, query_first, query_second);
  const float* keys = block;
  const float* values = block + 2 * chunk * dim;
  float maximum = maximums[row];
  float sum = sums[row];
  float* output = outputs + row * dim;
  for (int key = 0; key < 2 * chunk; key++) {
    if (position(key, chunk, key_first, key_second) > query) {
      continue;
    }

    float score = 0;
    for (int d = 0; d < dim; d++) {
      score += queries[row * dim + d] * keys[key * dim + d];
    }
    score *= scale;
    const float next = fmaxf(maximum, score);
    const float correction = expf(maximum - next);
    const float weight = expf(score - next);
    sum = sum * correction + weight;
    for (int d = 0; d < dim; d++) {
      output[d] = output[d] * correction + weight * values[key * dim + d];
    }
    maximum = next;
  }
  maximums[row] = maximum;
  sums[row] = sum;
}

extern "C" __global__ void normalize(float* outputs, const float* sums, int rows, int dim) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < rows * dim) {
    outputs[index] /= sums[index / dim];
  }
}
