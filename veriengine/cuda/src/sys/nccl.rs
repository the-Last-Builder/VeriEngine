//! Safe RAII wrapper for dynamically loaded NCCL 2.x communicators (`libnccl.so.2`),
//! collectives, grouped P2P transfers, and zero-CUDA-Driver emergency abort.

use std::ffi::{c_int, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use veriengine_step::DType;

use super::context::CudaContext;
use super::dlopen::{
    NCCL_SUM, NCCL_UNIQUE_ID_BYTES, NcclLib, dtype_to_nccl_data_type, ncclComm_t, ncclUniqueId,
};
use super::ipc::UnixGroupBootstrap;
use super::stream::CudaStream;
use crate::error::CudaError;

/// RAII owner of an NCCL 2.x communicator bound to one [`CudaContext`].
pub(crate) struct NcclComm {
    ctx: Arc<CudaContext>,
    lib: &'static NcclLib,
    raw: ncclComm_t,
    rank: u32,
    world_size: u32,
    aborted: AtomicBool,
}

// SAFETY: `ncclComm_t` is an opaque communicator handle owned exclusively by `NcclComm`;
// `abort()` is thread-safe with respect to concurrent stream work per NCCL 2.x spec.
unsafe impl Send for NcclComm {}
// SAFETY: Shared references only invoke thread-safe `ncclCommAbort` or stream-ordered ops
// serialized by the owning `Engine` (`&mut self` on `enqueue`).
unsafe impl Sync for NcclComm {}

impl NcclComm {
    /// Initializes an NCCL communicator for `(rank, world_size)` using `bootstrap` for
    /// `ncclUniqueId` distribution (when `world_size > 1`).
    pub(crate) fn init_group(
        ctx: Arc<CudaContext>,
        group_name: &str,
        rank: u32,
        world_size: u32,
        bootstrap: Option<&mut UnixGroupBootstrap>,
    ) -> Result<Self, CudaError> {
        let lib = NcclLib::load()?;
        let nranks = c_int::try_from(world_size).map_err(|_| {
            CudaError::caller_api(
                format!("NcclComm({group_name})"),
                "world_size fitting in c_int",
                world_size.to_string(),
                "NCCL world_size exceeds c_int::MAX",
            )
        })?;
        let my_rank = c_int::try_from(rank).map_err(|_| {
            CudaError::caller_api(
                format!("NcclComm({group_name})"),
                "rank fitting in c_int",
                rank.to_string(),
                "NCCL rank exceeds c_int::MAX",
            )
        })?;

        let unique_id = distribute_unique_id(lib, group_name, rank, world_size, bootstrap)?;

        let raw = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            let mut comm: ncclComm_t = std::ptr::null_mut();
            // SAFETY: `comm` is a valid stack out-pointer, `ctx` is current on this thread, and
            // all ranks in the group invoke `ncclCommInitRank` with the shared `unique_id`.
            let rc = unsafe { (lib.ncclCommInitRank)(&mut comm, nranks, unique_id, my_rank) };
            lib.check(rc, &format!("ncclCommInitRank({group_name})"))?;
            comm
        };

        Ok(Self {
            ctx,
            lib,
            raw,
            rank,
            world_size,
            aborted: AtomicBool::new(false),
        })
    }

    /// Rank of this worker within the communicator.
    pub(crate) fn rank(&self) -> u32 {
        self.rank
    }

    /// World size of this communicator.
    pub(crate) fn world_size(&self) -> u32 {
        self.world_size
    }

    /// Immediately aborts this communicator (pure NCCL API call; never calls CUDA Driver APIs).
    pub(crate) fn abort(&self) {
        if !self.aborted.swap(true, Ordering::AcqRel) && !self.raw.is_null() {
            // SAFETY: `self.raw` is a live NCCL communicator aborted at most once.
            let _ = unsafe { (self.lib.ncclCommAbort)(self.raw) };
        }
    }

    /// Starts an NCCL group call batch (`ncclGroupStart`).
    pub(crate) fn group_start(&self) -> Result<(), CudaError> {
        self.ctx.bind_current()?;
        // SAFETY: `ncclGroupStart` pairs with a matching `ncclGroupEnd` on this thread.
        let rc = unsafe { (self.lib.ncclGroupStart)() };
        self.lib.check(rc, "ncclGroupStart")
    }

    /// Ends an NCCL group call batch (`ncclGroupEnd`).
    pub(crate) fn group_end(&self) -> Result<(), CudaError> {
        self.ctx.bind_current()?;
        // SAFETY: `ncclGroupEnd` closes the active group opened by `ncclGroupStart`.
        let rc = unsafe { (self.lib.ncclGroupEnd)() };
        self.lib.check(rc, "ncclGroupEnd")
    }

    /// Enqueues sum `AllReduce` on `stream`.
    pub(crate) fn all_reduce_sum(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        count: usize,
        dtype: DType,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::all_reduce_sum")?;
        self.ctx.bind_current()?;
        // SAFETY: Caller validated device pointers, element counts, and `stream` on `self.ctx`.
        let rc = unsafe {
            (self.lib.ncclAllReduce)(
                src_ptr as *const c_void,
                dst_ptr as *mut c_void,
                count,
                nccl_dt,
                NCCL_SUM,
                self.raw,
                stream.raw(),
            )
        };
        self.lib.check(rc, "ncclAllReduce")
    }

    /// Enqueues `Broadcast` from `root` on `stream`.
    pub(crate) fn broadcast(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        count: usize,
        dtype: DType,
        root: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        let root_i32 = c_int::try_from(root).map_err(|_| {
            CudaError::caller_api(
                "ncclBroadcast.root",
                "root in c_int",
                root.to_string(),
                "overflow",
            )
        })?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::broadcast")?;
        self.ctx.bind_current()?;
        // SAFETY: Caller validated device pointers, element counts, `root`, and `stream`.
        let rc = unsafe {
            (self.lib.ncclBroadcast)(
                src_ptr as *const c_void,
                dst_ptr as *mut c_void,
                count,
                nccl_dt,
                root_i32,
                self.raw,
                stream.raw(),
            )
        };
        self.lib.check(rc, "ncclBroadcast")
    }

    /// Enqueues `AllGather` (`sendcount = count` elements per rank) on `stream`.
    pub(crate) fn all_gather(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        count: usize,
        dtype: DType,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::all_gather")?;
        self.ctx.bind_current()?;
        // SAFETY: Caller validated device pointers, per-rank element count, and `stream`.
        let rc = unsafe {
            (self.lib.ncclAllGather)(
                src_ptr as *const c_void,
                dst_ptr as *mut c_void,
                count,
                nccl_dt,
                self.raw,
                stream.raw(),
            )
        };
        self.lib.check(rc, "ncclAllGather")
    }

    /// Enqueues sum `ReduceScatter` (`recvcount = count` elements per rank) on `stream`.
    pub(crate) fn reduce_scatter_sum(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        count: usize,
        dtype: DType,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::reduce_scatter_sum")?;
        self.ctx.bind_current()?;
        // SAFETY: Caller validated device pointers, per-rank recv count, and `stream`.
        let rc = unsafe {
            (self.lib.ncclReduceScatter)(
                src_ptr as *const c_void,
                dst_ptr as *mut c_void,
                count,
                nccl_dt,
                NCCL_SUM,
                self.raw,
                stream.raw(),
            )
        };
        self.lib.check(rc, "ncclReduceScatter")
    }

    /// Enqueues symmetric `AllToAll` (`count_per_peer` elements sent to and received from every
    /// rank) via a single `ncclGroupStart` / `ncclGroupEnd` P2P batch on `stream`.
    pub(crate) fn all_to_all(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        count_per_peer: usize,
        dtype: DType,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        let elem_bytes = dtype.scalar_bytes().ok_or_else(|| {
            CudaError::verify(
                "ncclAllToAll.dtype",
                "byte-addressable dtype",
                format!("{dtype:?}"),
                "unsupported sub-byte dtype for AllToAll",
            )
        })? as u64;
        let chunk_bytes = (count_per_peer as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| {
                CudaError::caller_api("ncclAllToAll", "chunk bytes in u64", "overflow", "overflow")
            })?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::all_to_all")?;
        self.group_start()?;
        let res: Result<(), CudaError> = (|| {
            for peer in 0..self.world_size {
                let off = u64::from(peer).checked_mul(chunk_bytes).ok_or_else(|| {
                    CudaError::caller_api(
                        "ncclAllToAll",
                        "peer offset in u64",
                        "overflow",
                        "overflow",
                    )
                })?;
                let peer_i32 = c_int::try_from(peer).map_err(|_| {
                    CudaError::caller_api(
                        "ncclAllToAll.peer",
                        "peer in c_int",
                        peer.to_string(),
                        "overflow",
                    )
                })?;
                // SAFETY: Validated device pointer slice for `peer` within active NCCL group.
                let rc_s = unsafe {
                    (self.lib.ncclSend)(
                        (src_ptr + off) as *const c_void,
                        count_per_peer,
                        nccl_dt,
                        peer_i32,
                        self.raw,
                        stream.raw(),
                    )
                };
                self.lib.check(rc_s, "ncclSend(AllToAll)")?;
                // SAFETY: Validated device pointer slice for `peer` within active NCCL group.
                let rc_r = unsafe {
                    (self.lib.ncclRecv)(
                        (dst_ptr + off) as *mut c_void,
                        count_per_peer,
                        nccl_dt,
                        peer_i32,
                        self.raw,
                        stream.raw(),
                    )
                };
                self.lib.check(rc_r, "ncclRecv(AllToAll)")?;
            }
            Ok(())
        })();
        let end_res = self.group_end();
        res?;
        end_res
    }

    /// Enqueues simultaneous ring neighbor send (`(rank + delta) % W`) and recv (`(rank - delta) % W`)
    /// bracketed inside `ncclGroupStart` / `ncclGroupEnd` on `stream`.
    pub(crate) fn ring_send_recv(
        &self,
        src_ptr: u64,
        dst_ptr: u64,
        count: usize,
        dtype: DType,
        delta: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        let w = u64::from(self.world_size);
        let r = u64::from(self.rank);
        let d = u64::from(delta) % w;
        let send_peer = c_int::try_from((r + d) % w).map_err(|_| {
            CudaError::caller_api("RingSendRecv", "peer in c_int", "overflow", "overflow")
        })?;
        let recv_peer = c_int::try_from((r + w - d) % w).map_err(|_| {
            CudaError::caller_api("RingSendRecv", "peer in c_int", "overflow", "overflow")
        })?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::ring_send_recv")?;
        self.group_start()?;
        let res: Result<(), CudaError> = (|| {
            // SAFETY: Validated send slice and stream within active NCCL group.
            let rc_s = unsafe {
                (self.lib.ncclSend)(
                    src_ptr as *const c_void,
                    count,
                    nccl_dt,
                    send_peer,
                    self.raw,
                    stream.raw(),
                )
            };
            self.lib.check(rc_s, "ncclSend(RingSendRecv)")?;
            // SAFETY: Validated recv slice and stream within active NCCL group.
            let rc_r = unsafe {
                (self.lib.ncclRecv)(
                    dst_ptr as *mut c_void,
                    count,
                    nccl_dt,
                    recv_peer,
                    self.raw,
                    stream.raw(),
                )
            };
            self.lib.check(rc_r, "ncclRecv(RingSendRecv)")?;
            Ok(())
        })();
        let end_res = self.group_end();
        res?;
        end_res
    }

    /// Enqueues a single point-to-point `ncclSend` to `peer` on `stream`.
    pub(crate) fn send(
        &self,
        src_ptr: u64,
        count: usize,
        dtype: DType,
        peer: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        let peer_i32 = c_int::try_from(peer).map_err(|_| {
            CudaError::caller_api(
                "ncclSend.peer",
                "peer in c_int",
                peer.to_string(),
                "overflow",
            )
        })?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::send")?;
        self.ctx.bind_current()?;
        // SAFETY: Validated device pointer, count, peer rank, and live stream on `self.ctx`.
        let rc = unsafe {
            (self.lib.ncclSend)(
                src_ptr as *const c_void,
                count,
                nccl_dt,
                peer_i32,
                self.raw,
                stream.raw(),
            )
        };
        self.lib.check(rc, "ncclSend")
    }

    /// Enqueues a single point-to-point `ncclRecv` from `peer` on `stream`.
    pub(crate) fn recv(
        &self,
        dst_ptr: u64,
        count: usize,
        dtype: DType,
        peer: u32,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let nccl_dt = dtype_to_nccl_data_type(dtype)?;
        let peer_i32 = c_int::try_from(peer).map_err(|_| {
            CudaError::caller_api(
                "ncclRecv.peer",
                "peer in c_int",
                peer.to_string(),
                "overflow",
            )
        })?;
        self.ctx
            .ensure_same_device(stream.context(), "NcclComm::recv")?;
        self.ctx.bind_current()?;
        // SAFETY: Validated device pointer, count, peer rank, and live stream on `self.ctx`.
        let rc = unsafe {
            (self.lib.ncclRecv)(
                dst_ptr as *mut c_void,
                count,
                nccl_dt,
                peer_i32,
                self.raw,
                stream.raw(),
            )
        };
        self.lib.check(rc, "ncclRecv")
    }
}

impl Drop for NcclComm {
    fn drop(&mut self) {
        if !self.aborted.load(Ordering::Acquire) && !self.raw.is_null() {
            let _lifecycle = self.ctx.lock_context_lifecycle();
            let _ = self.ctx.bind_current();
            // SAFETY: `self.raw` was initialized by `ncclCommInitRank` and has not been aborted.
            let _ = unsafe { (self.lib.ncclCommDestroy)(self.raw) };
        }
    }
}

fn distribute_unique_id(
    lib: &NcclLib,
    group_name: &str,
    rank: u32,
    world_size: u32,
    bootstrap: Option<&mut UnixGroupBootstrap>,
) -> Result<ncclUniqueId, CudaError> {
    let mut uid = ncclUniqueId::default();
    if world_size == 1 {
        // SAFETY: `uid` is a valid aligned stack `ncclUniqueId`.
        let rc = unsafe { (lib.ncclGetUniqueId)(&mut uid) };
        lib.check(rc, "ncclGetUniqueId")?;
        return Ok(uid);
    }
    let boot = bootstrap.ok_or_else(|| {
        CudaError::caller_api(
            format!("EngineConfig.bootstrap.{group_name}"),
            format!(
                "UnixGroupBootstrap for multi-rank group `{group_name}` (world_size={world_size})"
            ),
            "missing",
            "multi-GPU collective/peer/multicast group requires a UnixGroupBootstrap entry in EngineConfig",
        )
    })?;
    if rank == 0 {
        // SAFETY: `uid` is a valid aligned stack `ncclUniqueId`.
        let rc = unsafe { (lib.ncclGetUniqueId)(&mut uid) };
        lib.check(rc, "ncclGetUniqueId")?;
        let _ = boot.all_gather_bytes(&uid.internal)?;
        Ok(uid)
    } else {
        let gathered = boot.all_gather_bytes(&[])?;
        let root_bytes = gathered.first().ok_or_else(|| {
            CudaError::cuda_driver(
                format!("NcclComm({group_name}).unique_id"),
                "root ncclUniqueId bytes",
                "empty gather",
                "missing rank 0 ncclUniqueId during group bootstrap",
            )
        })?;
        if root_bytes.len() != NCCL_UNIQUE_ID_BYTES {
            return Err(CudaError::cuda_driver(
                format!("NcclComm({group_name}).unique_id"),
                format!("{NCCL_UNIQUE_ID_BYTES} bytes"),
                format!("{} bytes", root_bytes.len()),
                "corrupted ncclUniqueId byte length from rank 0",
            ));
        }
        uid.internal.copy_from_slice(root_bytes);
        Ok(uid)
    }
}
