//! Resident distributed multi-GPU resources (`DistributedState`) owned by [`crate::Engine`] and
//! preserved across compatible `swap_graph` transitions (zero `unsafe`).
//!
//! Owns:
//! - Permanent exportable fixed-address `VmmRegion` allocations for every `BufferDecl.export == true`;
//! - Cross-process imported `ImportedPeerVmm` mappings + device pointer tables (`BufferKind::Peer`);
//! - Hardware NVLS `MulticastMapping` VA ranges (`BufferKind::Multicast`);
//! - Non-blocking `NcclComm` communicators for topology groups used by `Collective`/`Send`/`Recv`.

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::AsFd;
use std::sync::Arc;

use veriengine_step::{
    BufId, BufferDecl, BufferKind, CallArg, GroupId, LaunchAction, StepGraphIr, VarDecl,
    VerifiedStepGraph, graph_ir,
};
use veriengine_weights::RankAssignment;

use crate::error::CudaError;
use crate::sys::{
    CudaContext, DeviceBuffer, ImportedPeerVmm, MulticastMapping, NcclComm, UnixGroupBootstrap,
    VmmRegion, multicast_recommended_granularity,
};

struct PeerTableEntry {
    table_buf: DeviceBuffer,
    _imported_peers: Vec<ImportedPeerVmm>,
}

struct MulticastEntry {
    mapping: MulticastMapping,
    logical_bytes: u64,
}

/// Permanent multi-GPU distributed memory mappings and NCCL communicators owned by [`crate::Engine`].
pub(super) struct DistributedState {
    // Field drop order is critical for CUDA Driver API soundness:
    //   1. `multicast_mappings` unmaps and unbinds NVLS handles BEFORE freeing exported `VmmRegion`s;
    //   2. `peer_tables` frees pointer tables and unmaps peer VMM handles BEFORE local VMM regions;
    //   3. `exported_vmm` frees local exported VMM physical memory;
    //   4. `nccl_comms` destroys/aborts NCCL communicators last.
    multicast_mappings: BTreeMap<String, MulticastEntry>,
    peer_tables: BTreeMap<String, PeerTableEntry>,
    exported_vmm: BTreeMap<String, Arc<VmmRegion>>,
    nccl_comms: BTreeMap<String, Arc<NcclComm>>,
}

impl DistributedState {
    /// Initializes all exported VMM regions, `Peer` pointer tables, `Multicast` VA mappings,
    /// and NCCL communicators required by `verified`.
    pub(super) fn init(
        ctx: &Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        ranks: &RankAssignment,
        bootstrap: &mut BTreeMap<String, UnixGroupBootstrap>,
    ) -> Result<Self, CudaError> {
        let graph = graph_ir(verified.graph());
        let exported_vmm = init_exported_vmm(ctx, graph)?;
        validate_group_manifests(graph, ranks, &exported_vmm, bootstrap)?;
        let peer_tables = init_peer_tables(ctx, graph, ranks, &exported_vmm, bootstrap)?;
        let multicast_mappings =
            init_multicast_mappings(ctx, graph, ranks, &exported_vmm, bootstrap)?;
        let nccl_comms = init_nccl_comms(ctx, graph, ranks, bootstrap)?;

        Ok(Self {
            multicast_mappings,
            peer_tables,
            exported_vmm,
            nccl_comms,
        })
    }

    pub(super) fn exported_vmm(&self, name: &str) -> Option<&Arc<VmmRegion>> {
        self.exported_vmm.get(name)
    }

    pub(super) fn peer_table_ptr(&self, name: &str) -> Option<(u64, u64)> {
        self.peer_tables
            .get(name)
            .map(|e| (e.table_buf.device_ptr(), e.table_buf.size_bytes() as u64))
    }

    pub(super) fn multicast_ptr(&self, name: &str) -> Option<(u64, u64)> {
        self.multicast_mappings
            .get(name)
            .map(|e| (e.mapping.base_ptr(), e.logical_bytes))
    }

    pub(super) fn multicast_device_ptrs(&self) -> BTreeMap<String, u64> {
        self.multicast_mappings
            .iter()
            .map(|(k, v)| (k.clone(), v.mapping.base_ptr()))
            .collect()
    }

    pub(super) fn nccl_comm(&self, group_name: &str) -> Option<Arc<NcclComm>> {
        self.nccl_comms.get(group_name).cloned()
    }

    /// Immediately aborts all initialized NCCL communicators without calling CUDA Driver APIs.
    pub(super) fn abort_comms(&self) {
        for comm in self.nccl_comms.values() {
            comm.abort();
        }
    }
}

fn buffer_max_bytes_usize(decl: &BufferDecl, vars: &[VarDecl]) -> Result<usize, CudaError> {
    let raw = decl.max_bytes(vars).map_err(|err| {
        CudaError::verify(
            format!("buffers.{}.shape", decl.name),
            "evaluatable upper bound",
            err.to_string(),
            err.to_string(),
        )
    })?;
    usize::try_from(raw).map_err(|_| {
        CudaError::verify(
            format!("buffers.{}.shape", decl.name),
            "size fitting in usize",
            raw.to_string(),
            "distributed buffer byte size exceeds usize",
        )
    })
}

fn init_exported_vmm(
    ctx: &Arc<CudaContext>,
    graph: &StepGraphIr,
) -> Result<BTreeMap<String, Arc<VmmRegion>>, CudaError> {
    let mut required_mc_gran: BTreeMap<BufId, usize> = BTreeMap::new();
    for decl in &graph.buffers {
        if let BufferKind::Multicast { group, target } = decl.kind {
            let g_decl = &graph.groups[group.index()];
            let t_decl = &graph.buffers[target.index()];
            let max_bytes = buffer_max_bytes_usize(t_decl, &graph.vars)?;
            let gran = multicast_recommended_granularity(ctx, g_decl.size, max_bytes)?;
            required_mc_gran
                .entry(target)
                .and_modify(|v| *v = (*v).max(gran))
                .or_insert(gran);
        }
    }

    let mut exported_vmm: BTreeMap<String, Arc<VmmRegion>> = BTreeMap::new();
    for (idx, decl) in graph.buffers.iter().enumerate() {
        if !decl.export {
            continue;
        }
        if matches!(decl.kind, BufferKind::Weight { .. }) {
            return Err(CudaError::verify(
                format!("buffers.{}", decl.name),
                "Io, Carry, or Workspace buffer for export_buffer",
                "BufferKind::Weight",
                "Weight buffers cannot be exported as cross-GPU VMM buffers",
            ));
        }
        let buf_id = BufId(u32::try_from(idx).map_err(|_| {
            CudaError::verify("buffers", "index in u32", idx.to_string(), "overflow")
        })?);
        let max_bytes = buffer_max_bytes_usize(decl, &graph.vars)?;
        let min_gran = required_mc_gran.get(&buf_id).copied().unwrap_or(1);
        let vmm = VmmRegion::allocate_exportable_zeroed(
            Arc::clone(ctx),
            &decl.name,
            max_bytes,
            min_gran,
        )?;
        exported_vmm.insert(decl.name.clone(), Arc::new(vmm));
    }
    Ok(exported_vmm)
}

fn validate_group_manifests(
    graph: &StepGraphIr,
    ranks: &RankAssignment,
    exported_vmm: &BTreeMap<String, Arc<VmmRegion>>,
    bootstrap: &mut BTreeMap<String, UnixGroupBootstrap>,
) -> Result<(), CudaError> {
    let mut nccl_groups: BTreeSet<GroupId> = BTreeSet::new();
    for op in &graph.ops {
        for launch in &op.launches {
            match launch.action {
                LaunchAction::Collective { group, .. }
                | LaunchAction::Send { group, .. }
                | LaunchAction::Recv { group, .. } => {
                    nccl_groups.insert(group);
                }
                _ => {}
            }
        }
    }

    let mut group_peer_sizes: BTreeMap<GroupId, Vec<u64>> = BTreeMap::new();
    let mut group_mc_sizes: BTreeMap<GroupId, Vec<u64>> = BTreeMap::new();
    for decl in &graph.buffers {
        match decl.kind {
            BufferKind::Peer { group, target } => {
                let t_name = &graph.buffers[target.index()].name;
                let reserved = exported_vmm.get(t_name).map_or(0, |v| v.reserved_bytes());
                let bytes = u64::try_from(reserved).unwrap_or(u64::MAX);
                group_peer_sizes.entry(group).or_default().push(bytes);
            }
            BufferKind::Multicast { group, target } => {
                let t_name = &graph.buffers[target.index()].name;
                let reserved = exported_vmm.get(t_name).map_or(0, |v| v.reserved_bytes());
                let bytes = u64::try_from(reserved).unwrap_or(u64::MAX);
                group_mc_sizes.entry(group).or_default().push(bytes);
            }
            _ => {}
        }
    }

    let mut active_groups: BTreeSet<GroupId> = BTreeSet::new();
    active_groups.extend(nccl_groups.iter().copied());
    active_groups.extend(group_peer_sizes.keys().copied());
    active_groups.extend(group_mc_sizes.keys().copied());

    for gid in active_groups {
        let g_decl = &graph.groups[gid.index()];
        let (local_rank, world_size) = ranks.resolve(&g_decl.name)?;
        if world_size <= 1 {
            continue;
        }
        let boot = bootstrap.get_mut(&g_decl.name).ok_or_else(|| {
            CudaError::caller_api(
                format!("EngineConfig.bootstrap.{}", g_decl.name),
                format!(
                    "UnixGroupBootstrap for multi-rank group `{}` (world_size={world_size})",
                    g_decl.name
                ),
                "missing",
                "multi-GPU distributed group requires a UnixGroupBootstrap entry in EngineConfig",
            )
        })?;
        if boot.rank() != local_rank || boot.world_size() != world_size {
            return Err(CudaError::caller_api(
                format!("EngineConfig.bootstrap.{}", g_decl.name),
                format!("rank={local_rank}, world_size={world_size} matching RankAssignment"),
                format!("rank={}, world_size={}", boot.rank(), boot.world_size()),
                "UnixGroupBootstrap rank/world_size disagrees with RankAssignment",
            ));
        }
        let peers = group_peer_sizes.get(&gid).map_or(&[][..], Vec::as_slice);
        let mcs = group_mc_sizes.get(&gid).map_or(&[][..], Vec::as_slice);
        let uses_nccl = u8::from(nccl_groups.contains(&gid));
        let mut manifest = Vec::with_capacity(13 + (peers.len() + mcs.len()) * 8);
        manifest.extend_from_slice(&world_size.to_le_bytes());
        manifest.extend_from_slice(&(u32::try_from(peers.len()).unwrap_or(u32::MAX)).to_le_bytes());
        for &sz in peers {
            manifest.extend_from_slice(&sz.to_le_bytes());
        }
        manifest.extend_from_slice(&(u32::try_from(mcs.len()).unwrap_or(u32::MAX)).to_le_bytes());
        for &sz in mcs {
            manifest.extend_from_slice(&sz.to_le_bytes());
        }
        manifest.push(uses_nccl);

        let gathered = boot.all_gather_bytes(&manifest)?;
        let expected = gathered.first().map_or(&[][..], Vec::as_slice);
        for (peer_rank, entry) in gathered.iter().enumerate() {
            if entry.as_slice() != expected {
                return Err(CudaError::verify(
                    format!("groups.{}.manifest", g_decl.name),
                    format!("all ranks matching rank 0 distributed manifest ({expected:?})"),
                    format!("rank {peer_rank} manifest differs ({entry:?})"),
                    "distributed group resource layout mismatch across ranks before IPC/NCCL init",
                ));
            }
        }
    }
    Ok(())
}

/// Returns the `Peer` buffers that can be read by a non-collective launch.
///
/// Reference collective ops declare peer-table parameters for recipe compatibility even when their
/// `Collective` launch only consumes `src`/`dst`. Those tables are unused unless an op is replaced
/// by a kernel launch (for example a verikernel P2P allreduce), so hosts without peer access (such
/// as consumer GeForce GPUs) can run NCCL-only collectives without importing peer VMM handles.
fn peer_tables_consumed_by_kernels(graph: &StepGraphIr) -> BTreeSet<BufId> {
    let mut consumed = BTreeSet::new();
    for program in &graph.programs {
        for call in &program.calls {
            let op = &graph.ops[call.op.index()];
            let has_kernel_launch = op.launches.iter().any(|launch| {
                !matches!(
                    launch.action,
                    LaunchAction::Collective { .. }
                        | LaunchAction::Send { .. }
                        | LaunchAction::Recv { .. }
                )
            });
            if !has_kernel_launch {
                continue;
            }
            for arg in &call.args {
                if let CallArg::Buffer { buf, .. } = arg
                    && matches!(graph.buffers[buf.index()].kind, BufferKind::Peer { .. })
                {
                    consumed.insert(*buf);
                }
            }
        }
    }
    consumed
}

fn init_peer_tables(
    ctx: &Arc<CudaContext>,
    graph: &StepGraphIr,
    ranks: &RankAssignment,
    exported_vmm: &BTreeMap<String, Arc<VmmRegion>>,
    bootstrap: &mut BTreeMap<String, UnixGroupBootstrap>,
) -> Result<BTreeMap<String, PeerTableEntry>, CudaError> {
    let kernel_consumers = peer_tables_consumed_by_kernels(graph);
    let mut peer_tables: BTreeMap<String, PeerTableEntry> = BTreeMap::new();
    for (idx, decl) in graph.buffers.iter().enumerate() {
        let BufferKind::Peer { group, target } = decl.kind else {
            continue;
        };
        let g_decl = &graph.groups[group.index()];
        let (local_rank, world_size) = ranks.resolve(&g_decl.name)?;
        let buf_id = BufId(u32::try_from(idx).map_err(|_| {
            CudaError::verify("buffers", "index in u32", idx.to_string(), "overflow")
        })?);
        if !kernel_consumers.contains(&buf_id) {
            let table_bytes = usize::try_from(world_size)
                .map_err(|_| {
                    CudaError::verify(
                        format!("buffers.{}", decl.name),
                        "world_size fitting in usize",
                        world_size.to_string(),
                        "peer table group size exceeds usize",
                    )
                })?
                .checked_mul(8)
                .ok_or_else(|| {
                    CudaError::verify(
                        format!("buffers.{}", decl.name),
                        "non-overflowing peer table byte size",
                        world_size.to_string(),
                        "peer table byte size overflowed usize",
                    )
                })?;
            let table_buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), table_bytes)?;
            peer_tables.insert(
                decl.name.clone(),
                PeerTableEntry {
                    table_buf,
                    _imported_peers: Vec::new(),
                },
            );
            continue;
        }
        let t_decl = &graph.buffers[target.index()];
        let target_vmm = exported_vmm.get(&t_decl.name).ok_or_else(|| {
            CudaError::verify(
                format!("buffers.{}", decl.name),
                format!("exported VMM region for target `{}`", t_decl.name),
                "missing",
                "Peer table target buffer was not allocated as exportable VMM",
            )
        })?;

        let mut imported_peers = Vec::new();
        let mut ptrs = vec![0u64; world_size as usize];
        if world_size == 1 {
            ptrs[0] = target_vmm.base_ptr();
        } else {
            let boot = bootstrap.get_mut(&g_decl.name).ok_or_else(|| {
                CudaError::caller_api(
                    format!("EngineConfig.bootstrap.{}", g_decl.name),
                    format!(
                        "UnixGroupBootstrap for multi-rank Peer group `{}` (world_size={world_size})",
                        g_decl.name
                    ),
                    "missing",
                    "multi-GPU Peer table requires a UnixGroupBootstrap entry in EngineConfig",
                )
            })?;
            let local_fd = target_vmm.export_posix_fd(&t_decl.name)?;
            let exchanged = boot.exchange_fds(local_fd.as_fd())?;
            for (peer_rank, opt_fd) in exchanged.into_iter().enumerate() {
                if peer_rank == local_rank as usize {
                    ptrs[peer_rank] = target_vmm.base_ptr();
                } else {
                    let fd = opt_fd.ok_or_else(|| {
                        CudaError::cuda_driver(
                            format!("buffers.{}", decl.name),
                            format!("imported POSIX FD for peer rank {peer_rank}"),
                            "None",
                            "missing peer VMM file descriptor during SCM_RIGHTS exchange",
                        )
                    })?;
                    let imported = ImportedPeerVmm::import_from_fd(
                        Arc::clone(ctx),
                        &format!("{}.r{peer_rank}", decl.name),
                        fd.as_fd(),
                        target_vmm.reserved_bytes(),
                    )?;
                    ptrs[peer_rank] = imported.base_ptr();
                    imported_peers.push(imported);
                }
            }
            boot.barrier()?;
        }

        let mut host_bytes = Vec::with_capacity(ptrs.len() * 8);
        for p in &ptrs {
            host_bytes.extend_from_slice(&p.to_le_bytes());
        }
        let table_buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), host_bytes.len())?;
        table_buf.copy_from_host(0, &host_bytes)?;
        peer_tables.insert(
            decl.name.clone(),
            PeerTableEntry {
                table_buf,
                _imported_peers: imported_peers,
            },
        );
    }
    Ok(peer_tables)
}

fn init_multicast_mappings(
    ctx: &Arc<CudaContext>,
    graph: &StepGraphIr,
    ranks: &RankAssignment,
    exported_vmm: &BTreeMap<String, Arc<VmmRegion>>,
    bootstrap: &mut BTreeMap<String, UnixGroupBootstrap>,
) -> Result<BTreeMap<String, MulticastEntry>, CudaError> {
    let mut multicast_mappings: BTreeMap<String, MulticastEntry> = BTreeMap::new();
    for decl in &graph.buffers {
        let BufferKind::Multicast { group, target } = decl.kind else {
            continue;
        };
        let g_decl = &graph.groups[group.index()];
        let (local_rank, world_size) = ranks.resolve(&g_decl.name)?;
        let t_decl = &graph.buffers[target.index()];
        let target_vmm = exported_vmm.get(&t_decl.name).ok_or_else(|| {
            CudaError::verify(
                format!("buffers.{}", decl.name),
                format!("exported VMM region for target `{}`", t_decl.name),
                "missing",
                "Multicast target buffer was not allocated as exportable VMM",
            )
        })?;
        let mapping = MulticastMapping::create_and_bind(
            Arc::clone(ctx),
            &decl.name,
            local_rank,
            world_size,
            target_vmm,
            bootstrap.get_mut(&g_decl.name),
        )?;
        let logical_bytes = u64::try_from(target_vmm.logical_bytes()).map_err(|_| {
            CudaError::verify(
                format!("buffers.{}", decl.name),
                "logical bytes in u64",
                "overflow",
                "multicast logical byte length overflow",
            )
        })?;
        multicast_mappings.insert(
            decl.name.clone(),
            MulticastEntry {
                mapping,
                logical_bytes,
            },
        );
    }
    Ok(multicast_mappings)
}

fn init_nccl_comms(
    ctx: &Arc<CudaContext>,
    graph: &StepGraphIr,
    ranks: &RankAssignment,
    bootstrap: &mut BTreeMap<String, UnixGroupBootstrap>,
) -> Result<BTreeMap<String, Arc<NcclComm>>, CudaError> {
    let mut nccl_groups: BTreeSet<GroupId> = BTreeSet::new();
    for op in &graph.ops {
        for launch in &op.launches {
            match launch.action {
                LaunchAction::Collective { group, .. }
                | LaunchAction::Send { group, .. }
                | LaunchAction::Recv { group, .. } => {
                    nccl_groups.insert(group);
                }
                LaunchAction::Kernel { .. } | LaunchAction::Gemm { .. } => {}
            }
        }
    }
    let mut nccl_comms: BTreeMap<String, Arc<NcclComm>> = BTreeMap::new();
    for gid in nccl_groups {
        let g_decl = &graph.groups[gid.index()];
        let (local_rank, world_size) = ranks.resolve(&g_decl.name)?;
        let comm = NcclComm::init_group(
            Arc::clone(ctx),
            &g_decl.name,
            local_rank,
            world_size,
            bootstrap.get_mut(&g_decl.name),
        )?;
        nccl_comms.insert(g_decl.name.clone(), Arc::new(comm));
    }
    Ok(nccl_comms)
}
