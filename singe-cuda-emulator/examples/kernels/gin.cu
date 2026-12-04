#include <nccl_device.h>

extern "C" __global__ void gin_all_to_all(ncclWindow_t send_window, size_t send_offset, ncclWindow_t receive_window,
                                          size_t receive_offset, size_t count, ncclDevComm comm) {
  ncclGin gin{comm, 0};
  unsigned int signal = blockIdx.x;
  uint64_t signal_value = gin.readSignal(signal);

  ncclGinBarrierSession<ncclCoopCta> barrier{ncclCoopCta(), gin, ncclTeamTagWorld(), blockIdx.x};
  barrier.sync(ncclCoopCta(), cuda::memory_order_acquire, ncclGinFenceLevel::None);

  const int thread = threadIdx.x + blockIdx.x * blockDim.x;
  const int thread_count = blockDim.x * gridDim.x;
  const size_t size = count * sizeof(float);
  for (int peer = thread; peer < comm.nRanks; peer += thread_count) {
    gin.put(ncclTeamWorld(comm), peer, receive_window, receive_offset + comm.rank * size, send_window,
            send_offset + peer * size, size, ncclGin_WeakSignalInc{signal});
  }

  const int receiving_cta = (comm.rank % thread_count) / blockDim.x;
  if (blockIdx.x == receiving_cta) {
    gin.waitSignal(ncclCoopCta(), signal, signal_value + comm.nRanks);
  }
  gin.flush(ncclCoopCta());
  barrier.sync(ncclCoopCta(), cuda::memory_order_release, ncclGinFenceLevel::None);
}

extern "C" __global__ void gin_rail_exchange(ncclWindow_t send_window, ncclWindow_t receive_window, size_t count,
                                             ncclLLA2AHandle all_to_all, float* lsa_ranks, ncclDevComm comm) {
  ncclGin gin{comm, 0};
  ncclTeam rail = ncclTeamRail(comm);
  uint64_t signal_value = gin.readSignal(0);

  ncclGinBarrierSession<ncclCoopCta> rail_barrier{ncclCoopCta(), gin, ncclTeamTagRail(), 0};
  rail_barrier.sync(ncclCoopCta(), cuda::memory_order_acquire, ncclGinFenceLevel::None);
  const size_t size = count * sizeof(float);
  for (int peer = threadIdx.x; peer < rail.nRanks; peer += blockDim.x) {
    const int world_peer = ncclTeamRankToWorld(comm, rail, peer);
    gin.put(rail, peer, receive_window, comm.rank * size, send_window, world_peer * size, size,
            ncclGin_WeakSignalInc{0});
  }
  gin.waitSignal(ncclCoopCta(), 0, signal_value + rail.nRanks);
  gin.flush(ncclCoopCta());
  rail_barrier.sync(ncclCoopCta(), cuda::memory_order_release, ncclGinFenceLevel::None);

  ncclTeam lsa = ncclTeamLsa(comm);
  {
    ncclLLA2ASession<ncclCoopCta> session{ncclCoopCta(), comm, lsa, all_to_all, 0, lsa.nRanks};
    for (int peer = threadIdx.x; peer < lsa.nRanks; peer += blockDim.x) {
      session.send(peer, lsa.rank, float(comm.rank));
    }
    for (int slot = threadIdx.x; slot < lsa.nRanks; slot += blockDim.x) {
      lsa_ranks[slot] = session.recv<float>(slot);
    }
    session.endEpoch(ncclCoopCta());
  }

  ncclBarrierSession<ncclCoopCta> world{ncclCoopCta(), ncclTeamTagWorld(), gin, 0};
  world.sync(ncclCoopCta(), cuda::memory_order_release, ncclGinFenceLevel::None);
}
