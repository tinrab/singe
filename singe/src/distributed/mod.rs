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
    backend::registry::{CollectiveAttributes, Operation, ReceiveAttributes},
    data_type::DataType,
    device::Device,
    dispatch::call_one,
    error::{DistributedError, Error, Result},
    shape::{Shape, normalize_dim_usize},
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
pub struct NcclRank {
    communicator: Arc<Mutex<Communicator>>,
    rendezvous: Option<Arc<HostGroup>>,
}

#[cfg(feature = "cuda")]
impl NcclRank {
    pub(crate) fn communicator(&self) -> &Mutex<Communicator> {
        &self.communicator
    }

    pub(crate) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.communicator, &other.communicator)
    }

    pub(crate) const fn is_virtual(&self) -> bool {
        self.rendezvous.is_some()
    }

    pub(crate) fn meet(&self) -> Result<()> {
        self.rendezvous
            .as_ref()
            .map_or(Ok(()), |rendezvous| rendezvous.meet())
    }

    fn run(&self, collective: Collective, input: &Tensor) -> Result<Tensor> {
        collective::run(&self.communicator, collective, input, || self.meet())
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

fn membership(group: GroupId) -> Result<Member> {
    MEMBERSHIPS
        .with_borrow(|memberships| memberships.get(&group).cloned())
        .ok_or_else(|| DistributedError::NotMember { group }.into())
}

fn member(group: GroupId, device: Device) -> Result<Member> {
    let member = membership(group)?;
    if member.rank.device != device {
        return Err(DistributedError::WrongDevice {
            device,
            expected: member.rank.device,
        }
        .into());
    }
    Ok(member)
}

#[cfg(feature = "cuda")]
pub(crate) fn nccl_rank(group: GroupId, device: Device) -> Result<NcclRank> {
    match member(group, device)?.backend {
        Backend::Nccl(rank) => Ok(rank),
        Backend::Host(_) => Err(DistributedError::HostCaptured { group }.into()),
    }
}

fn attributes(group: GroupId, rank: usize) -> Result<CollectiveAttributes> {
    Ok(CollectiveAttributes {
        group,
        ranks: membership(group)?.rank.count,
        rank,
    })
}

impl Tensor {
    pub fn all_reduce(&self, group: GroupId) -> Result<Self> {
        call_one(Operation::AllReduce, attributes(group, 0)?.into(), &[self])
    }

    pub fn all_gather(&self, group: GroupId, dim: i64) -> Result<Self> {
        let axis = to_i64(
            normalize_dim_usize(dim, self.shape().rank())?,
            "gathered axis",
        )?;
        let gathered = call_one(Operation::AllGather, attributes(group, 0)?.into(), &[self])?;
        // The gathered tensor stacks the ranks' tensors on a leading axis, which moves beside `dim` and merges into it.
        gathered.movedim(0, axis)?.flatten(axis, axis + 1)
    }

    pub fn reduce_scatter(&self, group: GroupId, dim: i64) -> Result<Self> {
        let attributes = attributes(group, 0)?;
        let axis = normalize_dim_usize(dim, self.shape().rank())?;
        let ranks = to_i64(attributes.ranks, "ranks")?;
        let mut dimensions = self.shape().dimensions().to_vec();
        let length = dimensions[axis];
        if length % ranks != 0 {
            return Err(Error::invalid_argument(format!(
                "a reduce-scatter of {length} rows over {ranks} ranks"
            )));
        }

        dimensions[axis] = length / ranks;
        dimensions.insert(axis, ranks);
        // The ranks' parts move to a leading axis, which the reduce-scatter takes one row of.
        let parts = self
            .reshape(dimensions)?
            .movedim(to_i64(axis, "scattered axis")?, 0)?
            .contiguous()?;
        call_one(Operation::ReduceScatter, attributes.into(), &[&parts])
    }

    pub fn broadcast(&self, group: GroupId, root: usize) -> Result<Self> {
        let attributes = attributes(group, root)?;
        if root >= attributes.ranks {
            return Err(DistributedError::Root {
                root,
                count: attributes.ranks,
            }
            .into());
        }

        call_one(Operation::Broadcast, attributes.into(), &[self])
    }

    pub fn send(&self, group: GroupId, to: usize) -> Result<Self> {
        membership(group)?.check_peer(to)?;
        call_one(Operation::Send, attributes(group, to)?.into(), &[self])
    }

    pub fn receive(
        &self,
        group: GroupId,
        from: usize,
        data_type: DataType,
        width: i64,
    ) -> Result<Self> {
        let member = membership(group)?;
        member.check_peer(from)?;
        let attributes = ReceiveAttributes {
            group,
            ranks: member.rank.count,
            from,
            data_type,
            width,
        };
        call_one(Operation::Receive, attributes.into(), &[self])
    }
}

pub(crate) fn all_reduce(attributes: CollectiveAttributes, input: &Tensor) -> Result<Tensor> {
    let member = member(attributes.group, input.device())?;
    match &member.backend {
        Backend::Host(host) => host.all_reduce(member.rank.index, input),
        #[cfg(feature = "cuda")]
        Backend::Nccl(rank) => rank.run(Collective::AllReduce, input),
    }
}

pub(crate) fn all_gather(attributes: CollectiveAttributes, input: &Tensor) -> Result<Tensor> {
    let member = member(attributes.group, input.device())?;
    match &member.backend {
        Backend::Host(host) => {
            let pieces = host.exchange(member.rank.index, input.contiguous()?)?;
            Tensor::stack(&pieces, 0)
        }
        #[cfg(feature = "cuda")]
        Backend::Nccl(rank) => {
            let count = member.rank.count;
            let gathered = rank.run(Collective::AllGather { count }, input)?;
            let mut dimensions = vec![to_i64(count, "ranks")?];
            dimensions.extend_from_slice(input.shape().dimensions());
            gathered.reshape(dimensions)
        }
    }
}

pub(crate) fn reduce_scatter(attributes: CollectiveAttributes, input: &Tensor) -> Result<Tensor> {
    let member = member(attributes.group, input.device())?;
    match &member.backend {
        Backend::Host(host) => host
            .all_reduce(member.rank.index, input)?
            .select(0, to_i64(member.rank.index, "rank")?)?
            .contiguous(),
        #[cfg(feature = "cuda")]
        Backend::Nccl(rank) => {
            let count = member.rank.count;
            let scattered = rank.run(Collective::ReduceScatter { count }, input)?;
            scattered.reshape(input.shape().dimensions()[1..].to_vec())
        }
    }
}

pub(crate) fn broadcast(attributes: CollectiveAttributes, input: &Tensor) -> Result<Tensor> {
    let member = member(attributes.group, input.device())?;
    match &member.backend {
        Backend::Host(host) => {
            let mut pieces = host.exchange(member.rank.index, input.contiguous()?)?;
            Ok(pieces.swap_remove(attributes.rank))
        }
        #[cfg(feature = "cuda")]
        Backend::Nccl(rank) => {
            let root = to_i32(attributes.rank, "root rank")?;
            rank.run(Collective::Broadcast { root }, input)
        }
    }
}

pub(crate) fn send(attributes: CollectiveAttributes, input: &Tensor) -> Result<Tensor> {
    let member = member(attributes.group, input.device())?;
    let (from, to) = (member.rank.index, attributes.rank);
    member.check_peer(to)?;
    let tensor = input.contiguous()?;
    match &member.backend {
        Backend::Host(host) => host.post(from, to, tensor)?,
        #[cfg(feature = "cuda")]
        Backend::Nccl(rank) => {
            let peer = to_i32(to, "peer rank")?;
            rank.transfer(Transfer::Send { peer }, &tensor, from, to)?;
        }
    }
    Ok(input.clone())
}

pub(crate) fn receive(attributes: ReceiveAttributes, rows: &Tensor) -> Result<Tensor> {
    let device = rows.device();
    let member = member(attributes.group, device)?;
    let (from, to) = (attributes.from, member.rank.index);
    member.check_peer(from)?;
    let mut dimensions = rows.shape().dimensions().to_vec();
    dimensions.push(attributes.width);
    let shape = Shape::create(dimensions)?;
    match &member.backend {
        Backend::Host(host) => {
            let tensor = host.take(from, to)?;
            if tensor.data_type() != attributes.data_type || *tensor.shape() != shape {
                return Err(DistributedError::Received { from }.into());
            }
            Ok(tensor)
        }
        #[cfg(feature = "cuda")]
        Backend::Nccl(rank) => {
            let tensor = Tensor::zeroed_on(device, attributes.data_type, shape)?;
            let peer = to_i32(from, "peer rank")?;
            rank.transfer(Transfer::Receive { peer }, &tensor, from, to)?;
            Ok(tensor)
        }
    }
}

#[cfg(test)]
mod tests;
