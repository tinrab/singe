// Pitched and 3D memory, stream capture into a graph launched three times, and stream, limit, and pointer queries.
// A grid of more CTAs than stay resident at once, each waiting for the CTA before it, occupancy, and cooperative launches.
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

__global__ void add_rows(int* rows, size_t pitch, int width, int value) {
  int* row = (int*)((char*)rows + blockIdx.x * pitch);
  for (int x = threadIdx.x; x < width; x += blockDim.x) {
    row[x] += value;
  }
}

__global__ void increment(int* counter) {
  atomicAdd(counter, 1);
}

__global__ void chain(int* tiles) {
  if (threadIdx.x == 0) {
    int previous = 0;
    if (blockIdx.x > 0) {
      while ((previous = ((volatile int*)tiles)[blockIdx.x - 1]) == 0) {
      }
    }
    tiles[blockIdx.x] = previous + 1;
    __threadfence();
  }
}

int main() {
  const int width = 5, height = 3;
  int host[height][width];
  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      host[y][x] = y * 10 + x;
    }
  }

  int* rows;
  size_t pitch;
  CUDA(cudaMallocPitch((void**)&rows, &pitch, width * sizeof(int), height));
  printf("pitch holds a row: %d\n", pitch >= width * sizeof(int));
  CUDA(cudaMemset2D(rows, pitch, 0, width * sizeof(int), height));
  CUDA(cudaMemcpy2D(rows, pitch, host, width * sizeof(int), width * sizeof(int), height, cudaMemcpyHostToDevice));
  add_rows<<<height, 32>>>(rows, pitch, width, 100);
  int back[height][width];
  CUDA(cudaMemcpy2D(back, width * sizeof(int), rows, pitch, width * sizeof(int), height, cudaMemcpyDeviceToHost));
  printf("2D:");
  for (int y = 0; y < height; y++) {
    printf(" %d..%d", back[y][0], back[y][width - 1]);
  }
  printf("\n");

  cudaExtent extent = make_cudaExtent(4 * sizeof(int), 2, 2);
  cudaPitchedPtr volume;
  CUDA(cudaMalloc3D(&volume, extent));
  CUDA(cudaMemset3D(volume, 0, extent));
  int cube[2][2][4];
  for (int i = 0; i < 16; i++) {
    (&cube[0][0][0])[i] = i;
  }
  cudaMemcpy3DParms upload = {};
  upload.srcPtr = make_cudaPitchedPtr(cube, 4 * sizeof(int), 4, 2);
  upload.dstPtr = volume;
  upload.extent = extent;
  upload.kind = cudaMemcpyHostToDevice;
  CUDA(cudaMemcpy3D(&upload));
  int corner[2] = {};
  cudaMemcpy3DParms download = {};
  download.srcPtr = volume;
  download.srcPos = make_cudaPos(3 * sizeof(int), 1, 1);
  download.dstPtr = make_cudaPitchedPtr(corner, sizeof(int), 1, 1);
  download.extent = make_cudaExtent(sizeof(int), 1, 1);
  download.kind = cudaMemcpyDeviceToHost;
  CUDA(cudaMemcpy3D(&download));
  printf("3D corner: %d\n", corner[0]);

  cudaStream_t stream;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  int* counter;
  CUDA(cudaMalloc(&counter, sizeof(int)));
  CUDA(cudaMemset(counter, 0, sizeof(int)));
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  cudaStreamCaptureStatus capturing;
  CUDA(cudaStreamIsCapturing(stream, &capturing));
  increment<<<2, 3, 0, stream>>>(counter);
  increment<<<1, 4, 0, stream>>>(counter);
  cudaGraph_t graph;
  CUDA(cudaStreamEndCapture(stream, &graph));
  int captured = -1;
  CUDA(cudaMemcpy(&captured, counter, sizeof(int), cudaMemcpyDeviceToHost));
  cudaGraphExec_t executable;
  CUDA(cudaGraphInstantiate(&executable, graph, 0));
  for (int i = 0; i < 3; i++) {
    CUDA(cudaGraphLaunch(executable, stream));
  }
  CUDA(cudaStreamSynchronize(stream));
  int launched = 0;
  CUDA(cudaMemcpy(&launched, counter, sizeof(int), cudaMemcpyDeviceToHost));
  printf("capture active: %d, before launch: %d, after three launches: %d\n",
         capturing == cudaStreamCaptureStatusActive, captured, launched);
  CUDA(cudaGraphExecDestroy(executable));
  CUDA(cudaGraphDestroy(graph));

  unsigned flags = 0;
  int priority = -1, device = -1;
  CUDA(cudaStreamGetFlags(stream, &flags));
  CUDA(cudaStreamGetPriority(stream, &priority));
  CUDA(cudaStreamGetDevice(stream, &device));
  printf("stream flags %u, priority %d, device %d\n", flags, priority, device);
  CUDA(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 1 << 24));
  size_t heap = 0;
  CUDA(cudaDeviceGetLimit(&heap, cudaLimitMallocHeapSize));
  printf("heap limit: %zu\n", heap);

  cudaPointerAttributes attributes;
  CUDA(cudaPointerGetAttributes(&attributes, rows));
  printf("rows: %s memory on device %d\n", attributes.type == cudaMemoryTypeDevice ? "device" : "other",
         attributes.device);
  int local = 0;
  CUDA(cudaPointerGetAttributes(&attributes, &local));
  printf("stack variable: %s\n", attributes.type == cudaMemoryTypeUnregistered ? "unregistered" : "other");

  const int ctas = 256;
  int* tiles = nullptr;
  CUDA(cudaMalloc(&tiles, ctas * sizeof(int)));
  CUDA(cudaMemset(tiles, 0, ctas * sizeof(int)));
  chain<<<ctas, 64>>>(tiles);
  CUDA(cudaGetLastError());
  int last = 0;
  CUDA(cudaMemcpy(&last, tiles + ctas - 1, sizeof(int), cudaMemcpyDeviceToHost));
  printf("chain of %d CTAs: %d\n", ctas, last);
  CUDA(cudaFree(tiles));

  int blocks = 0;
  CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, increment, 64, 0));
  printf("resident CTAs of 64 threads: %d\n", blocks);
  void* arguments[] = {&counter};
  CUDA(cudaLaunchCooperativeKernel((void*)increment, blocks, 64, arguments));
  cudaError_t oversized = cudaLaunchCooperativeKernel((void*)increment, 1024, 64, arguments);
  printf("cooperative launch of 1024 CTAs: %s\n", cudaGetErrorName(oversized));
  cudaGetLastError();
  int after = 0;
  CUDA(cudaMemcpy(&after, counter, sizeof(int), cudaMemcpyDeviceToHost));
  printf("counter after a cooperative launch: %d\n", after);

  CUDA(cudaStreamDestroy(stream));
  CUDA(cudaFree(counter));
  CUDA(cudaFree(volume.ptr));
  CUDA(cudaFree(rows));
  printf("last error: %s\n", cudaGetErrorName(cudaGetLastError()));
  return 0;
}
