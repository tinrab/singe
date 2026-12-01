// An NCCL all-reduce over every visible device, then a device-API all-reduce through symmetric windows.
// Device-API kernels need -DNCCL_GIN_GDAKI_ENABLE=0 -DNCCL_GIN_GPI_ENABLE=0 -DNCCL_GIN_EFA_GDA_ENABLE=0.
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

#define CUDA(call)                                                          \
  do {                                                                      \
    cudaError_t status = (call);                                            \
    if (status != cudaSuccess) {                                            \
      printf("%s failed: %s\n", #call, cudaGetErrorName(status));           \
      return 1;                                                             \
    }                                                                       \
  } while (0)

#define NCCL(call)                                                          \
  do {                                                                      \
    ncclResult_t status = (call);                                           \
    if (status != ncclSuccess) {                                            \
      printf("%s failed: %s\n", #call, ncclGetErrorString(status));         \
      return 1;                                                             \
    }                                                                       \
  } while (0)

__global__ void lsa_all_reduce(ncclDevComm comm, ncclWindow_t window, size_t count) {
  ncclLsaBarrierSession<ncclCoopCta> barrier{ncclCoopCta(), comm, ncclTeamTagLsa(), blockIdx.x};
  barrier.sync(ncclCoopCta(), cuda::memory_order_acquire);
  for (size_t index = threadIdx.x + blockDim.x * comm.lsaRank; index < count;
       index += blockDim.x * comm.lsaSize) {
    float sum = 0;
    for (int peer = 0; peer < comm.lsaSize; peer++) {
      sum += ((float*)ncclGetLsaPointer(window, 0, peer))[index];
    }
    for (int peer = 0; peer < comm.lsaSize; peer++) {
      ((float*)ncclGetLsaPointer(window, 0, peer))[index] = sum;
    }
  }
  barrier.sync(ncclCoopCta(), cuda::memory_order_release);
}

int main() {
  int ranks = 0;
  CUDA(cudaGetDeviceCount(&ranks));
  const size_t count = 256;
  std::vector<ncclComm_t> comms(ranks);
  NCCL(ncclCommInitAll(comms.data(), ranks, nullptr));

  std::vector<float*> buffers(ranks);
  std::vector<cudaStream_t> streams(ranks);
  for (int rank = 0; rank < ranks; rank++) {
    CUDA(cudaSetDevice(rank));
    CUDA(cudaStreamCreate(&streams[rank]));
    std::vector<float> host(count, float(rank + 1));
    CUDA(cudaMalloc(&buffers[rank], count * sizeof(float)));
    CUDA(cudaMemcpy(buffers[rank], host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  }

  NCCL(ncclGroupStart());
  for (int rank = 0; rank < ranks; rank++) {
    NCCL(ncclAllReduce(buffers[rank], buffers[rank], count, ncclFloat, ncclSum, comms[rank], streams[rank]));
  }
  NCCL(ncclGroupEnd());

  const float expected = float(ranks * (ranks + 1) / 2);
  bool all_reduced = true;
  for (int rank = 0; rank < ranks; rank++) {
    CUDA(cudaSetDevice(rank));
    CUDA(cudaStreamSynchronize(streams[rank]));
    std::vector<float> host(count);
    CUDA(cudaMemcpy(host.data(), buffers[rank], count * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : host) {
      all_reduced = all_reduced && value == expected;
    }
  }
  printf("all-reduce: %s\n", all_reduced ? "ok" : "wrong");

  std::vector<float*> symmetric(ranks);
  std::vector<ncclWindow_t> windows(ranks);
  std::vector<ncclDevComm> device_comms(ranks);
  for (int rank = 0; rank < ranks; rank++) {
    CUDA(cudaSetDevice(rank));
    NCCL(ncclMemAlloc((void**)&symmetric[rank], count * sizeof(float)));
    std::vector<float> host(count, float(rank + 1));
    CUDA(cudaMemcpy(symmetric[rank], host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  }
  NCCL(ncclGroupStart());
  for (int rank = 0; rank < ranks; rank++) {
    NCCL(ncclCommWindowRegister(comms[rank], symmetric[rank], count * sizeof(float), &windows[rank],
                                NCCL_WIN_COLL_SYMMETRIC));
  }
  NCCL(ncclGroupEnd());
  ncclDevCommRequirements requirements = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.lsaBarrierCount = 1;
  NCCL(ncclGroupStart());
  for (int rank = 0; rank < ranks; rank++) {
    NCCL(ncclDevCommCreate(comms[rank], &requirements, &device_comms[rank]));
  }
  NCCL(ncclGroupEnd());

  for (int rank = 0; rank < ranks; rank++) {
    CUDA(cudaSetDevice(rank));
    lsa_all_reduce<<<1, 64, 0, streams[rank]>>>(device_comms[rank], windows[rank], count);
    CUDA(cudaGetLastError());
  }
  bool device_reduced = true;
  for (int rank = 0; rank < ranks; rank++) {
    CUDA(cudaSetDevice(rank));
    CUDA(cudaStreamSynchronize(streams[rank]));
    std::vector<float> host(count);
    CUDA(cudaMemcpy(host.data(), symmetric[rank], count * sizeof(float), cudaMemcpyDeviceToHost));
    for (float value : host) {
      device_reduced = device_reduced && value == expected;
    }
  }
  printf("device all-reduce: %s\n", device_reduced ? "ok" : "wrong");

  for (int rank = 0; rank < ranks; rank++) {
    NCCL(ncclDevCommDestroy(comms[rank], &device_comms[rank]));
    NCCL(ncclCommWindowDeregister(comms[rank], windows[rank]));
    NCCL(ncclMemFree(symmetric[rank]));
    CUDA(cudaFree(buffers[rank]));
    CUDA(cudaStreamDestroy(streams[rank]));
    NCCL(ncclCommDestroy(comms[rank]));
  }
  return 0;
}
