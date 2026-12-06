//! Load-time `ProgramKind::Derive` staging with per-call `Source` liveness so peak VRAM
//! only holds final resident weights plus the widest live temporary `Source` buffer.

use std::collections::BTreeMap;
use std::sync::Arc;

use makos_step::{BufferKind, CallArg, DType, ProgramKind, StepGraph, WeightBind};

use super::loaded::LoadedGraph;
use crate::error::CudaError;
use crate::memory::DeviceBuffer;
use crate::resident::ResidentResources;
use crate::sys::CudaContext;
use crate::tensors::{
    RankAssignment, Tensors, WeightStagingPool, load_weight_bind_to_device_with_staging,
};

pub(super) type DeriveSourceMap = BTreeMap<String, DeriveSourceSpec>;
pub(super) type DeriveLivenessMap = BTreeMap<String, BTreeMap<String, (usize, usize)>>;

pub(super) struct DeriveSourceSpec {
    pub(super) bind: WeightBind,
    pub(super) dtype: DType,
    pub(super) size_bytes: usize,
}

pub(super) fn extract_derive_metadata(
    graph: &StepGraph,
) -> Result<(DeriveSourceMap, DeriveLivenessMap), CudaError> {
    let mut derive_sources = BTreeMap::new();
    for (s_name, decl) in &graph.buffers {
        if let BufferKind::Source { ref bind } = decl.kind {
            let size_u64 = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("buffers.{s_name}.size_bytes"),
                    "constant Source size",
                    err.clone(),
                    err,
                )
            })?;
            let size_bytes = usize::try_from(size_u64).map_err(|_| {
                CudaError::verify(
                    format!("buffers.{s_name}.size_bytes"),
                    "size in usize",
                    size_u64.to_string(),
                    "Source buffer size overflow",
                )
            })?;
            derive_sources.insert(
                s_name.clone(),
                DeriveSourceSpec {
                    bind: bind.clone(),
                    dtype: decl.dtype,
                    size_bytes,
                },
            );
        }
    }

    let mut derive_liveness = BTreeMap::new();
    for (prog_name, prog) in &graph.programs {
        if matches!(prog.kind, ProgramKind::Derive) {
            derive_liveness.insert(
                prog_name.clone(),
                compute_derive_source_liveness(graph, prog_name),
            );
        }
    }
    Ok((derive_sources, derive_liveness))
}

/// Executes all load-time `ProgramKind::Derive` programs call-by-call in serial order with strict
/// per-call `Source` liveness, reusing a single pinned staging pool and guaranteeing `lanes[0]`
/// synchronization BEFORE dropping any live `Source` buffers even on error paths.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_derive_programs(
    ctx: &Arc<CudaContext>,
    resident: &ResidentResources,
    profile: &mut LoadedGraph,
    derive_sources: &DeriveSourceMap,
    derive_liveness: &DeriveLivenessMap,
    tensors: &dyn Tensors,
    ranks: &RankAssignment,
    zero_vars: &[u64],
) -> Result<(usize, usize), CudaError> {
    let mut staging_pool = WeightStagingPool::new(Arc::clone(ctx))?;
    let mut freed_derive_sources = 0usize;
    let mut peak_live_derive_source_bytes = 0usize;

    for prog_idx in 0..profile.programs.len() {
        if !matches!(profile.programs[prog_idx].kind, ProgramKind::Derive) {
            continue;
        }
        let prog_name = profile.programs[prog_idx].name.clone();
        let empty_liveness = BTreeMap::new();
        let liveness = derive_liveness.get(&prog_name).unwrap_or(&empty_liveness);
        profile.pre_resolve_gemms_for_program(prog_idx, zero_vars)?;

        let mut live_bufs: BTreeMap<String, DeviceBuffer> = BTreeMap::new();
        let mut derive_ptrs: BTreeMap<String, u64> = BTreeMap::new();
        let mut live_bytes = 0usize;
        let num_calls = profile.programs[prog_idx].calls.len();

        let prog_res: Result<(), CudaError> = (|| {
            for call_idx in 0..num_calls {
                // Allocate & stream any Source buffers entering liveness at `call_idx`.
                for (s_name, &(first_use, _last_use)) in liveness {
                    if first_use != call_idx {
                        continue;
                    }
                    let Some(spec) = derive_sources.get(s_name) else {
                        return Err(CudaError::verify(
                            format!("buffers.{s_name}"),
                            "declared Source buffer metadata",
                            "missing",
                            "Source buffer metadata missing during Derive execution",
                        ));
                    };
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), spec.size_bytes)?;
                    resident.with_transfer_stream(|tstream| {
                        load_weight_bind_to_device_with_staging(
                            ctx,
                            tstream,
                            &mut staging_pool,
                            s_name,
                            &spec.bind,
                            spec.dtype,
                            &buf,
                            tensors,
                            ranks,
                        )
                    })?;
                    derive_ptrs.insert(s_name.clone(), buf.device_ptr());
                    live_bytes = live_bytes.saturating_add(buf.size_bytes());
                    peak_live_derive_source_bytes = peak_live_derive_source_bytes.max(live_bytes);
                    live_bufs.insert(s_name.clone(), buf);
                }

                // Emit this Derive call on lane 0 (serial program order is always a legal order).
                profile.ctx.bind_current()?;
                let call = &profile.programs[prog_idx].calls[call_idx];
                profile.emit_call_launches(
                    &prog_name,
                    call_idx,
                    call,
                    0,
                    &profile.lanes[0],
                    zero_vars,
                    &derive_ptrs,
                )?;

                // Release any Source buffers whose last consumer was `call_idx` immediately.
                let expiring: Vec<String> = liveness
                    .iter()
                    .filter_map(|(name, &(_first, last))| {
                        if last == call_idx {
                            Some(name.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                if !expiring.is_empty() {
                    profile.lanes[0].synchronize()?;
                    for s_name in expiring {
                        derive_ptrs.remove(&s_name);
                        if let Some(buf) = live_bufs.remove(&s_name) {
                            live_bytes = live_bytes.saturating_sub(buf.size_bytes());
                            freed_derive_sources += 1;
                            drop(buf);
                        }
                    }
                }
            }
            Ok(())
        })();

        // ALWAYS drain `lanes[0]` BEFORE `live_bufs` can drop on error or normal completion,
        // preventing GPU use-after-free when a later Source load or Derive call fails mid-program.
        let sync_res = profile.lanes[0].synchronize();
        drop(live_bufs);
        prog_res?;
        sync_res?;
    }

    Ok((freed_derive_sources, peak_live_derive_source_bytes))
}

/// Computes `[first_use_call_idx, last_use_call_idx]` for every `BufferKind::Source` buffer
/// referenced by a `ProgramKind::Derive` program so temporary source allocations are scoped to
/// their exact liveness interval instead of doubling peak VRAM across all layers.
pub(super) fn compute_derive_source_liveness(
    graph: &StepGraph,
    prog_name: &str,
) -> BTreeMap<String, (usize, usize)> {
    let mut intervals: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    if let Some(prog) = graph.programs.get(prog_name) {
        for (call_idx, call) in prog.calls.iter().enumerate() {
            for arg in call.args.values() {
                if let CallArg::Buffer { name, .. } = arg
                    && matches!(
                        graph.buffers.get(name).map(|b| &b.kind),
                        Some(BufferKind::Source { .. })
                    )
                {
                    intervals
                        .entry(name.clone())
                        .and_modify(|(_, last)| *last = call_idx)
                        .or_insert((call_idx, call_idx));
                }
            }
        }
    }
    intervals
}
