mod host;

#[cfg(feature = "cuda")]
use std::sync::Mutex;
use std::{
    any::Any,
    cell::RefCell,
    collections::HashMap,
    env,
    error::Error as StdError,
    fmt::{self, Display, Formatter},
    mem,
    panic::{self, AssertUnwindSafe},
    result::Result as StdResult,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[cfg(feature = "cuda")]
use singe_cuda::device::Device as CudaDevice;
#[cfg(feature = "cuda")]
use singe_nccl::communicator::Communicator;

use self::host::{HostGroup, Side};
#[cfg(feature = "cuda")]
use crate::{
    backend::cuda::{
        CudaStream,
        collective::{self, Collective, Transfer},
        set_current_stream,
    },
    utility::to_i32,
};
use crate::{
    data_type::DataType,
    device::Device,
    error::{DistributedError, Error, Result},
    graph::capture,
    shape::Shape,
    tensor::Tensor,
    utility::to_i64,
};

static GROUPS: AtomicU32 = AtomicU32::new(0);

static KEYS: AtomicU64 = AtomicU64::new(0);

const FAILURE_WAIT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GroupId(u32);

impl Display for GroupId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "rank group {}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rank {
    pub group: GroupId,
    pub index: usize,
    pub count: usize,
    pub device: Device,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceSet(u64);

impl DeviceSet {
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    pub fn create(devices: &[Device]) -> Result<Self> {
        let mut set = Self::empty();
        for &device in devices {
            let Device::Cuda(id @ 0..64) = device else {
                return Err(DistributedError::DeviceSet { device }.into());
            };
            // A device at or below one already in the set repeats it or comes out of order.
            if set.0 >> id != 0 {
                return Err(DistributedError::Unordered { device }.into());
            }

            set.0 |= 1 << id;
        }
        Ok(set)
    }

    #[must_use]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[must_use]
    pub fn devices(self) -> Vec<Device> {
        (0..64)
            .filter(|&id| self.0 & (1 << id) != 0)
            .map(Device::Cuda)
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StoreKey(u64);

impl StoreKey {
    #[must_use]
    pub fn next() -> Self {
        Self(KEYS.fetch_add(1, Ordering::Relaxed))
    }
}

pub struct RankStore {
    rank: Rank,
    values: HashMap<StoreKey, Box<dyn Any>>,
}

impl RankStore {
    #[must_use]
    pub const fn rank(&self) -> Rank {
        self.rank
    }

    pub fn insert<T: 'static>(&mut self, key: StoreKey, value: T) {
        self.values.insert(key, Box::new(value));
    }

    pub fn get<T: 'static>(&self, key: StoreKey) -> Result<&T> {
        self.values
            .get(&key)
            .and_then(|value| value.downcast_ref())
            .ok_or_else(|| DistributedError::Stored.into())
    }

    pub fn get_mut<T: 'static>(&mut self, key: StoreKey) -> Result<&mut T> {
        self.values
            .get_mut(&key)
            .and_then(|value| value.downcast_mut())
            .ok_or_else(|| DistributedError::Stored.into())
    }

    pub fn remove(&mut self, key: StoreKey) {
        self.values.remove(&key);
    }
}

#[derive(Debug, Clone)]
enum Backend {
    Host(Arc<HostGroup>),
    #[cfg(feature = "cuda")]
    Nccl(NcclRank),
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct NcclRank {
    communicator: Arc<Mutex<Communicator>>,
    rendezvous: Option<Arc<HostGroup>>,
}

#[cfg(feature = "cuda")]
impl NcclRank {
    fn run(&self, collective: Collective, input: &Tensor) -> Result<Tensor> {
        collective::run(&self.communicator, collective, input, || {
            self.rendezvous
                .as_ref()
                .map_or(Ok(()), |rendezvous| rendezvous.meet())
        })
    }

    fn transfer(&self, transfer: Transfer, tensor: &Tensor, from: usize, to: usize) -> Result<()> {
        let side = match transfer {
            Transfer::Send { .. } => Side::Sender,
            Transfer::Receive { .. } => Side::Receiver,
        };
        collective::transfer(&self.communicator, transfer, tensor, || {
            self.rendezvous
                .as_ref()
                .map_or(Ok(()), |rendezvous| rendezvous.meet_pair(from, to, side))
        })
    }
}

impl Backend {
    fn abort(&self) {
        match self {
            Self::Host(host) => host.abort(),
            // The group is marked failed whether or not the abort succeeds, so it runs nothing more.
            #[cfg(feature = "cuda")]
            Self::Nccl(rank) => {
                if let Some(rendezvous) = &rank.rendezvous {
                    rendezvous.abort();
                }
                if let Ok(mut communicator) = rank.communicator.lock() {
                    communicator.abort().ok();
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Member {
    rank: Rank,
    backend: Backend,
}

impl Member {
    fn check_peer(&self, peer: usize) -> Result<()> {
        let Rank { index, count, .. } = self.rank;
        if peer >= count {
            return Err(DistributedError::Peer { peer, count }.into());
        }

        if peer == index {
            return Err(DistributedError::OwnPeer { rank: index }.into());
        }
        Ok(())
    }
}

thread_local! {
    static MEMBERSHIPS: RefCell<HashMap<GroupId, Member>> = RefCell::new(HashMap::new());
}

type Job = Box<dyn FnOnce(&mut RankStore) + Send>;

type RankError = Box<dyn StdError + Send + Sync>;

#[derive(Debug)]
pub struct RankGroup {
    id: GroupId,
    jobs: Vec<Sender<Job>>,
    threads: Vec<JoinHandle<()>>,
    backends: Vec<Backend>,
    failed: AtomicBool,
}

impl RankGroup {
    pub fn create(devices: &[Device]) -> Result<Self> {
        let &first = devices.first().ok_or(DistributedError::Empty)?;
        if let Some(&other) = devices
            .iter()
            .find(|device| mem::discriminant(*device) != mem::discriminant(&first))
        {
            return Err(DistributedError::MixedDevices { first, other }.into());
        }

        if let Some((index, &device)) = devices
            .iter()
            .enumerate()
            .find(|&(index, device)| device.is_cuda() && devices[..index].contains(device))
        {
            return Err(DistributedError::Repeated {
                device,
                rank: index,
            }
            .into());
        }

        let backends = match first {
            Device::Cpu => {
                let host = Arc::new(HostGroup::new(devices.len()));
                vec![Backend::Host(host); devices.len()]
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                let cuda_devices = devices
                    .iter()
                    .filter_map(|device| device.cuda_id())
                    .map(CudaDevice::new)
                    .collect::<Vec<_>>();
                let rendezvous = on_virtual_gpus().then(|| Arc::new(HostGroup::new(devices.len())));
                Communicator::create_all(&cuda_devices)?
                    .into_iter()
                    .map(|communicator| {
                        Backend::Nccl(NcclRank {
                            communicator: Arc::new(Mutex::new(communicator)),
                            rendezvous: rendezvous.clone(),
                        })
                    })
                    .collect()
            }
            device => return Err(DistributedError::Device { device }.into()),
        };

        let id = GroupId(GROUPS.fetch_add(1, Ordering::Relaxed));
        let mut group = Self {
            id,
            jobs: Vec::with_capacity(devices.len()),
            threads: Vec::with_capacity(devices.len()),
            backends: backends.clone(),
            failed: AtomicBool::new(false),
        };
        let (ready_sender, ready) = mpsc::channel();
        for (index, (&device, backend)) in devices.iter().zip(backends).enumerate() {
            let rank = Rank {
                group: id,
                index,
                count: devices.len(),
                device,
            };
            let (sender, jobs) = mpsc::channel::<Job>();
            let ready_sender = ready_sender.clone();
            let thread = thread::Builder::new()
                .name(format!("rank {index}"))
                .spawn(move || serve(rank, backend, &jobs, &ready_sender))
                .map_err(DistributedError::Spawn)?;
            group.jobs.push(sender);
            group.threads.push(thread);
        }

        drop(ready_sender);
        for _ in 0..devices.len() {
            ready.recv().map_err(|_| DistributedError::Stopped)??;
        }
        Ok(group)
    }

    #[must_use]
    pub const fn id(&self) -> GroupId {
        self.id
    }

    pub fn run<T, E, F>(&self, work: F) -> Result<Vec<T>>
    where
        T: Send + 'static,
        E: StdError + Send + Sync + 'static,
        F: Fn(&mut RankStore) -> StdResult<T, E> + Send + Sync + 'static,
    {
        if self.failed.load(Ordering::Acquire) {
            return Err(DistributedError::Failed.into());
        }

        let work = Arc::new(work);
        let (sender, results) = mpsc::channel();
        for jobs in &self.jobs {
            let work = Arc::clone(&work);
            let sender = sender.clone();
            let job: Job = Box::new(move |store| {
                let index = store.rank().index;
                let result = panic::catch_unwind(AssertUnwindSafe(|| work(store)))
                    .map_err(|_| RankError::from(DistributedError::Panicked { rank: index }))
                    .and_then(|result| result.map_err(RankError::from));
                // The controller waits for every rank's result, so its receiver outlives this send.
                sender.send((index, result)).ok();
            });
            jobs.send(job).map_err(|_| DistributedError::Stopped)?;
        }

        drop(sender);
        self.collect(&results)
    }

    pub fn remove(&self, key: StoreKey) {
        // A failed group has nothing left to free on its ranks.
        self.run(move |store| {
            store.remove(key);
            Ok::<_, Error>(())
        })
        .ok();
    }

    fn collect<T>(&self, results: &Receiver<(usize, StdResult<T, RankError>)>) -> Result<Vec<T>> {
        let mut values = (0..self.jobs.len()).map(|_| None).collect::<Vec<_>>();
        let mut failure = None;
        for _ in 0..values.len() {
            let (index, result) = if failure.is_some() {
                match results.recv_timeout(FAILURE_WAIT) {
                    Ok(next) => next,
                    // A rank still waiting in a collective that a failed rank never joined only returns once the collective is aborted.
                    Err(RecvTimeoutError::Timeout) => {
                        self.abort();
                        results.recv().map_err(|_| DistributedError::Stopped)?
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(DistributedError::Stopped.into());
                    }
                }
            } else {
                results.recv().map_err(|_| DistributedError::Stopped)?
            };
            match result {
                Ok(value) => values[index] = Some(value),
                Err(error) => {
                    failure.get_or_insert((index, error));
                }
            }
        }

        if let Some((rank, error)) = failure {
            // Ranks that all failed left their state as it was, but ranks that disagree no longer take the same steps.
            if values.iter().any(Option::is_some) {
                self.abort();
            }
            return Err(DistributedError::Rank {
                rank,
                source: error,
            }
            .into());
        }

        values
            .into_iter()
            .map(|value| value.ok_or_else(|| DistributedError::Stopped.into()))
            .collect()
    }

    fn abort(&self) {
        self.failed.store(true, Ordering::Release);
        for backend in &self.backends {
            backend.abort();
        }
    }
}

impl Drop for RankGroup {
    fn drop(&mut self) {
        self.jobs.clear();
        for thread in self.threads.drain(..) {
            thread.join().ok();
        }
    }
}

fn serve(rank: Rank, backend: Backend, jobs: &Receiver<Job>, ready: &Sender<Result<()>>) {
    let stream = match rank_stream(rank.device) {
        Ok(stream) => stream,
        Err(error) => {
            ready.send(Err(error)).ok();
            return;
        }
    };
    MEMBERSHIPS.with_borrow_mut(|memberships| {
        memberships.insert(rank.group, Member { rank, backend });
    });
    ready.send(Ok(())).ok();

    let mut store = RankStore {
        rank,
        values: HashMap::new(),
    };
    for job in jobs {
        job(&mut store);
    }

    // What the jobs left behind is freed on this thread's stream, before the stream goes.
    drop(store);
    MEMBERSHIPS.with_borrow_mut(|memberships| memberships.remove(&rank.group));
    drop(stream);
}

#[cfg(feature = "cuda")]
fn rank_stream(device: Device) -> Result<Option<(CudaStream, impl Sized)>> {
    if !device.is_cuda() {
        return Ok(None);
    }

    let stream = CudaStream::create(device)?;
    let guard = set_current_stream(&stream)?;
    Ok(Some((stream, guard)))
}

#[cfg(not(feature = "cuda"))]
const fn rank_stream(_device: Device) -> Result<Option<()>> {
    Ok(None)
}

#[cfg(feature = "cuda")]
fn on_virtual_gpus() -> bool {
    // Virtual GPUs hold a rank's stream at a collective until every rank has reached it, and a call that waits for the whole real GPU, such as a free or a module load, then waits forever for a rank that has not, so ranks meet on the host first.
    env::var("SINGE_EMULATOR").is_ok_and(|emulator| emulator.starts_with("gpu:"))
}

fn member(group: GroupId, device: Device) -> Result<Member> {
    if capture::is_active() {
        return Err(DistributedError::Captured.into());
    }

    let member = MEMBERSHIPS
        .with_borrow(|memberships| memberships.get(&group).cloned())
        .ok_or(DistributedError::NotMember { group })?;
    if member.rank.device != device {
        return Err(DistributedError::WrongDevice {
            device,
            expected: member.rank.device,
        }
        .into());
    }
    Ok(member)
}

impl Tensor {
    pub fn all_reduce(&self, group: GroupId) -> Result<Self> {
        let member = member(group, self.device())?;
        match &member.backend {
            Backend::Host(host) => host.all_reduce(member.rank.index, self),
            #[cfg(feature = "cuda")]
            Backend::Nccl(rank) => rank.run(Collective::AllReduce, self),
        }
    }

    pub fn all_gather(&self, group: GroupId, dim: i64) -> Result<Self> {
        let member = member(group, self.device())?;
        let pieces = match &member.backend {
            Backend::Host(host) => host.exchange(member.rank.index, self.contiguous()?)?,
            #[cfg(feature = "cuda")]
            Backend::Nccl(rank) => {
                let count = member.rank.count;
                let gathered = rank.run(Collective::AllGather { count }, self)?;
                let elements = to_i64(self.element_count(), "gathered elements")?;
                (0..count)
                    .map(|index| {
                        gathered
                            .narrow(0, to_i64(index, "rank")? * elements, elements)?
                            .reshape(self.shape().dimensions())
                    })
                    .collect::<Result<Vec<_>>>()?
            }
        };
        Self::concat(&pieces, dim)
    }

    pub fn broadcast(&self, group: GroupId, root: usize) -> Result<Self> {
        let member = member(group, self.device())?;
        if root >= member.rank.count {
            return Err(DistributedError::Root {
                root,
                count: member.rank.count,
            }
            .into());
        }

        match &member.backend {
            Backend::Host(host) => {
                let mut pieces = host.exchange(member.rank.index, self.contiguous()?)?;
                Ok(pieces.swap_remove(root))
            }
            #[cfg(feature = "cuda")]
            Backend::Nccl(rank) => {
                let root = to_i32(root, "root rank")?;
                rank.run(Collective::Broadcast { root }, self)
            }
        }
    }

    pub fn send(&self, group: GroupId, to: usize) -> Result<()> {
        let member = member(group, self.device())?;
        member.check_peer(to)?;
        let from = member.rank.index;
        let tensor = self.contiguous()?;
        match &member.backend {
            Backend::Host(host) => host.post(from, to, tensor),
            #[cfg(feature = "cuda")]
            Backend::Nccl(rank) => {
                let peer = to_i32(to, "peer rank")?;
                rank.transfer(Transfer::Send { peer }, &tensor, from, to)
            }
        }
    }

    pub fn receive(
        group: GroupId,
        from: usize,
        device: Device,
        data_type: DataType,
        shape: Shape,
    ) -> Result<Self> {
        let member = member(group, device)?;
        member.check_peer(from)?;
        let to = member.rank.index;
        match &member.backend {
            Backend::Host(host) => {
                let tensor = host.take(from, to)?;
                if tensor.data_type() != data_type || *tensor.shape() != shape {
                    return Err(DistributedError::Received { from }.into());
                }
                Ok(tensor)
            }
            #[cfg(feature = "cuda")]
            Backend::Nccl(rank) => {
                let tensor = Self::zeroed_on(device, data_type, shape)?;
                let peer = to_i32(from, "peer rank")?;
                rank.transfer(Transfer::Receive { peer }, &tensor, from, to)?;
                Ok(tensor)
            }
        }
    }
}

#[cfg(test)]
mod tests;
