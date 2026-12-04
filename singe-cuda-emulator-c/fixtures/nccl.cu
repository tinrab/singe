// An NCCL all-reduce over every visible device, a device-API all-reduce through symmetric windows, and the communicator lifecycle: simulated groups, scalable initialization, shrink, grow, suspend, and revoke.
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

// All-reduces rank + 1 over `comms`, whose rank r runs on device r, and prints whether every rank got the sum.
static int check_all_reduce(const char* name, const std::vector<ncclComm_t>& comms,
                            const std::vector<float*>& buffers, const std::vector<cudaStream_t>& streams,
                            size_t count) {
  const int ranks = int(comms.size());
  for (int rank = 0; rank < ranks; rank++) {
    CUDA(cudaSetDevice(rank));
    std::vector<float> host(count, float(rank + 1));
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
  printf("%s: %s\n", name, all_reduced ? "ok" : "wrong");
  return 0;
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
    CUDA(cudaMalloc(&buffers[rank], count * sizeof(float)));
  }
  if (check_all_reduce("all-reduce", comms, buffers, streams, count)) return 1;

  const float expected = float(ranks * (ranks + 1) / 2);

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

  // A simulated group runs nothing, so the next all-reduce still meets every rank.
  ncclSimInfo_t simulation = NCCL_SIM_INFO_INITIALIZER;
  NCCL(ncclGroupStart());
  for (int rank = 0; rank < ranks; rank++) {
    NCCL(ncclAllReduce(buffers[rank], buffers[rank], count, ncclFloat, ncclSum, comms[rank], streams[rank]));
  }
  NCCL(ncclGroupSimulateEnd(&simulation));
  if (check_all_reduce("after a simulated group", comms, buffers, streams, count)) return 1;

  ncclUniqueId ids[2];
  NCCL(ncclGetUniqueId(&ids[0]));
  NCCL(ncclGetUniqueId(&ids[1]));
  std::vector<ncclComm_t> scalable(ranks);
  NCCL(ncclGroupStart());
  for (int rank = 0; rank < ranks; rank++) {
    CUDA(cudaSetDevice(rank));
    NCCL(ncclCommInitRankScalable(&scalable[rank], ranks, rank, 2, ids, nullptr));
  }
  NCCL(ncclGroupEnd());
  if (check_all_reduce("scalable init", scalable, buffers, streams, count)) return 1;

  int excluded = ranks - 1;
  std::vector<ncclComm_t> shrunk(ranks - 1);
  NCCL(ncclGroupStart());
  for (int rank = 0; rank < ranks - 1; rank++) {
    NCCL(ncclCommShrink(comms[rank], &excluded, 1, &shrunk[rank], nullptr, NCCL_SHRINK_DEFAULT));
  }
  NCCL(ncclGroupEnd());
  if (check_all_reduce("shrink", shrunk, buffers, streams, count)) return 1;

  ncclUniqueId grow_id;
  NCCL(ncclCommGetUniqueId(shrunk[0], &grow_id));
  std::vector<ncclComm_t> grown(ranks);
  NCCL(ncclGroupStart());
  for (int rank = 0; rank < ranks - 1; rank++) {
    NCCL(ncclCommGrow(shrunk[rank], ranks, nullptr, -1, &grown[rank], nullptr));
  }
  CUDA(cudaSetDevice(ranks - 1));
  NCCL(ncclCommGrow(nullptr, ranks, &grow_id, ranks - 1, &grown[ranks - 1], nullptr));
  NCCL(ncclGroupEnd());
  if (check_all_reduce("grow", grown, buffers, streams, count)) return 1;

  uint64_t suspended = 0;
  NCCL(ncclCommSuspend(grown[0], NCCL_SUSPEND_MEM));
  NCCL(ncclCommMemStats(grown[0], ncclStatGpuMemSuspended, &suspended));
  ncclResult_t refused = ncclAllReduce(buffers[0], buffers[0], count, ncclFloat, ncclSum, grown[0], streams[0]);
  NCCL(ncclCommResume(grown[0]));
  printf("suspend: %s\n", suspended == 1 && refused == ncclInvalidUsage ? "ok" : "wrong");
  if (check_all_reduce("resume", grown, buffers, streams, count)) return 1;

  for (int rank = 0; rank < ranks; rank++) {
    NCCL(ncclCommRevoke(grown[rank], NCCL_REVOKE_DEFAULT));
  }
  refused = ncclAllReduce(buffers[0], buffers[0], count, ncclFloat, ncclSum, grown[0], streams[0]);
  printf("revoke: %s\n", refused == ncclInvalidUsage ? "ok" : "wrong");

  const char** keys = nullptr;
  int key_count = -1;
  ncclParamHandle_t parameter = nullptr;
  NCCL(ncclParamGetAllParameterKeys(&keys, &key_count));
  printf("parameters: %d keys, binding %s\n", key_count,
         ncclParamBind(&parameter, "NCCL_DEBUG") == ncclInvalidArgument ? "refused" : "accepted");
  ncclEncryptionConfig_t encryption = NCCL_ENCRYPTION_CONFIG_INITIALIZER;
  NCCL(ncclSetEncryption(&encryption));

  for (int rank = 0; rank < ranks; rank++) {
    NCCL(ncclCommDestroy(scalable[rank]));
    NCCL(ncclCommDestroy(grown[rank]));
    if (rank < ranks - 1) NCCL(ncclCommDestroy(shrunk[rank]));
  }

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
