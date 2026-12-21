//! Unified load-time `ProgramKind::Init` execution with per-call `BufferKind::Staging` liveness
//! so peak VRAM only holds resident weights plus the widest live temporary `Staging` buffer.

use std::collections::BTreeMap;
use std::sync::Arc;

use veriengine_step::{BufferKind, CallArg, DType, ProgramKind, StepGraphIr};
use veriengine_weights::{RankAssignment, WeightBind, WeightBindings};

use super::compile::CompiledGraph;
use super::executor::GraphExecutor;
use crate::error::CudaError;
use crate::state_pool::StatePools;
use crate::sys::{CudaContext, DeviceBuffer};
use crate::weights::{Tensors, WeightBindTarget, WeightStagingPool};

pub(super) type InitStagingMap = BTreeMap<String, InitStagingSpec>;
pub(super) type InitLivenessMap = BTreeMap<String, BTreeMap<String, (usize, usize)>>;

pub(super) struct InitStagingSpec {
    pub(super) bind: WeightBind,
    pub(super) dtype: DType,
    pub(super) size_bytes: usize,
}

pub(super) fn extract_init_metadata(
    graph: &StepGraphIr,
    weight_bindings: &WeightBindings,
) -> Result<(InitStagingMap, InitLivenessMap), CudaError> {
    let mut staging_specs = BTreeMap::new();
    for decl in &graph.buffers {
        if matches!(decl.kind, BufferKind::Staging) {
            let bind = weight_bindings.get(&decl.name).ok_or_else(|| {
                CudaError::weight_artifact(
                    format!("weights.{}", decl.name),
                    "declared WeightBind entry for Staging buffer",
                    "missing",
                    "Staging buffer missing from WeightBindings",
                )
            })?;
            let size_u64 = decl.max_bytes(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("buffers.{}.shape", decl.name),
                    "constant Staging size",
                    err.to_string(),
                    err.to_string(),
                )
            })?;
            let size_bytes = usize::try_from(size_u64).map_err(|_| {
                CudaError::verify(
                    format!("buffers.{}.shape", decl.name),
                    "size in usize",
                    size_u64.to_string(),
                    "Staging buffer size overflow",
                )
            })?;
            staging_specs.insert(
                decl.name.clone(),
                InitStagingSpec {
                    bind: bind.clone(),
                    dtype: decl.dtype,
                    size_bytes,
                },
            );
        }
    }

    let mut init_liveness = BTreeMap::new();
    for prog in &graph.programs {
        if matches!(prog.kind, ProgramKind::Init) {
            init_liveness.insert(
                prog.name.clone(),
                compute_init_staging_liveness(graph, prog),
            );
        }
    }
    Ok((staging_specs, init_liveness))
}

/// Executes all load-time `ProgramKind::Init` programs call-by-call in serial order with strict
/// per-call `Staging` liveness, guaranteeing `lanes[0]` synchronization BEFORE dropping any live
/// `Staging` buffers even on error paths.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_init_programs(
    ctx: &Arc<CudaContext>,
    state_pools: &StatePools,
    compiled: &CompiledGraph,
    executor: &mut GraphExecutor,
    tensors: &dyn Tensors,
    ranks: &RankAssignment,
    zero_vars: &[u64],
    refresh_only: bool,
) -> Result<(usize, usize), CudaError> {
    let mut staging_pool = WeightStagingPool::new(Arc::clone(ctx))?;
    let mut freed_staging_buffers = 0usize;
    let mut peak_live_staging_bytes = 0usize;

    for prog_idx in 0..compiled.programs.len() {
        let prog = &compiled.programs[prog_idx];
        if !matches!(prog.kind, ProgramKind::Init) {
            continue;
        }
        if refresh_only && !prog.refresh_on_weight_reload {
            continue;
        }
        let prog_name = prog.name.clone();
        let empty_liveness = BTreeMap::new();
        let liveness = compiled
            .init_liveness
            .get(&prog_name)
            .unwrap_or(&empty_liveness);
        executor.pre_resolve_gemms_for_program(compiled, prog_idx, zero_vars)?;

        let mut live_bufs: BTreeMap<String, DeviceBuffer> = BTreeMap::new();
        let mut staging_ptrs: BTreeMap<String, u64> = BTreeMap::new();
        let mut live_bytes = 0usize;
        let num_calls = compiled.programs[prog_idx].calls.len();

        let prog_res: Result<(), CudaError> = (|| {
            for call_idx in 0..num_calls {
                for (s_name, &(first_use, _last_use)) in liveness {
                    if first_use != call_idx {
                        continue;
                    }
                    let Some(spec) = compiled.init_stagings.get(s_name) else {
                        return Err(CudaError::verify(
                            format!("buffers.{s_name}"),
                            "declared Staging buffer metadata",
                            "missing",
                            "Staging buffer metadata missing during Init execution",
                        ));
                    };
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), spec.size_bytes)?;
                    state_pools.with_transfer_stream(|tstream| {
                        staging_pool.load_weight_bind(
                            tstream,
                            WeightBindTarget {
                                buffer_name: s_name,
                                bind: &spec.bind,
                                expected_dtype: spec.dtype,
                                dst: &buf,
                            },
                            tensors,
                            ranks,
                        )
                    })?;
                    staging_ptrs.insert(s_name.clone(), buf.device_ptr());
                    live_bytes = live_bytes.saturating_add(buf.size_bytes());
                    peak_live_staging_bytes = peak_live_staging_bytes.max(live_bytes);
                    live_bufs.insert(s_name.clone(), buf);
                }

                ctx.bind_current()?;
                let call = &compiled.programs[prog_idx].calls[call_idx];
                executor.emit_call_launches_on_lane0(
                    &prog_name,
                    call_idx,
                    call,
                    zero_vars,
                    &staging_ptrs,
                )?;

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
                    executor.synchronize_lane0()?;
                    for s_name in expiring {
                        staging_ptrs.remove(&s_name);
                        if let Some(buf) = live_bufs.remove(&s_name) {
                            live_bytes = live_bytes.saturating_sub(buf.size_bytes());
                            freed_staging_buffers += 1;
                            drop(buf);
                        }
                    }
                }
            }
            Ok(())
        })();

        // ALWAYS drain `lanes[0]` BEFORE `live_bufs` can drop on error or normal completion.
        let sync_res = executor.synchronize_lane0();
        drop(live_bufs);
        prog_res?;
        sync_res?;
    }

    Ok((freed_staging_buffers, peak_live_staging_bytes))
}

fn compute_init_staging_liveness(
    graph: &StepGraphIr,
    prog: &veriengine_step::ProgramDecl,
) -> BTreeMap<String, (usize, usize)> {
    let mut intervals: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (call_idx, call) in prog.calls.iter().enumerate() {
        for arg in &call.args {
            if let CallArg::Buffer { buf, .. } = arg
                && let Some(b) = graph.buf(*buf)
                && matches!(b.kind, BufferKind::Staging)
            {
                intervals
                    .entry(b.name.clone())
                    .and_modify(|(_, last)| *last = call_idx)
                    .or_insert((call_idx, call_idx));
            }
        }
    }
    intervals
}
