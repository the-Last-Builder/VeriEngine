//! Built-in on-demand CUPTI kernel timing built over [`crate::sys::cupti`].
//!
//! Default-off with zero runtime overhead when disabled (`libcupti.so` is never `dlopen`ed until
//! a tracing session starts). Automatically negotiates Blackwell Hardware Event System timestamps
//! on `sm_100+` / `sm_120` with seamless fallback to CUPTI Activity software timestamps on older
//! GPUs, attributing every executed kernel back to `(program_name, call_idx, op_name, lane)`
//! across both eager execution and multi-lane CUDA Graph replay.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::engine::Engine;
use crate::error::CudaError;
use crate::sys::CudaContext;
use crate::sys::cupti as sys_cupti;

/// Active CUPTI timestamp acquisition backend negotiated for the GPU architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuptiTimestampSource {
    /// Blackwell Hardware Event System (`cuptiActivityEnableHWTrace(1)`).
    HardwareEventSystem,
    /// Portable CUPTI Activity software timestamps (`sm_80`–`sm_90a` and HES fallback).
    ActivitySoftware,
}

impl CuptiTimestampSource {
    /// Canonical lowercase label for CLI fact lines and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardwareEventSystem => "hes_hw",
            Self::ActivitySoftware => "activity_sw",
        }
    }
}

/// One GPU kernel execution record attributed back to its originating `StepGraph` call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelTimingRecord {
    pub program_name: Option<String>,
    pub call_idx: Option<usize>,
    pub op_name: Option<String>,
    pub lane: Option<usize>,
    pub kernel_name: String,
    pub start_ns: u64,
    pub end_ns: u64,
    pub duration_ns: u64,
    pub device_id: u32,
    pub stream_id: u32,
    pub grid: [i32; 3],
    pub block: [i32; 3],
    pub graph_id: u32,
    pub graph_node_id: u64,
    pub correlation_id: u32,
}

/// Complete captured CUPTI kernel trace returned when a tracing session completes.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuptiTraceCapture {
    pub timestamp_source: CuptiTimestampSource,
    pub records: Vec<KernelTimingRecord>,
    pub dropped_records: usize,
}

impl CuptiTraceCapture {
    /// Wall-clock GPU execution span (`max(end_ns) - min(start_ns)`) across all captured kernels.
    #[must_use]
    pub fn total_gpu_span_ns(&self) -> u64 {
        let mut min_start = u64::MAX;
        let mut max_end = 0u64;
        for r in &self.records {
            if r.start_ns > 0 && r.end_ns >= r.start_ns {
                min_start = min_start.min(r.start_ns);
                max_end = max_end.max(r.end_ns);
            }
        }
        if min_start <= max_end && min_start != u64::MAX {
            max_end - min_start
        } else {
            0
        }
    }
}

/// Attribution tag linking a CUPTI kernel launch or CUDA Graph node back to a `StepGraph` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CallAttribution {
    pub(crate) program_name: String,
    pub(crate) call_idx: usize,
    pub(crate) op_name: String,
    pub(crate) lane: usize,
}

static NEXT_ATTR_ID: AtomicU64 = AtomicU64::new(1);
static ATTR_TABLE: OnceLock<Mutex<BTreeMap<u64, CallAttribution>>> = OnceLock::new();

fn attr_table() -> &'static Mutex<BTreeMap<u64, CallAttribution>> {
    ATTR_TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn prune_orphaned_attrs(orphaned: &[u64]) {
    let Some(lock) = ATTR_TABLE.get() else {
        return;
    };
    let mut tbl = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for id in orphaned {
        tbl.remove(id);
    }
}

/// Number of currently tracked attributed CUDA Graph nodes retained in CUPTI collector state.
#[must_use]
pub fn live_attributed_graph_nodes() -> usize {
    sys_cupti::live_attributed_graph_nodes()
}

/// Number of live call-attribution metadata entries retained in the process-global CUPTI table.
#[must_use]
pub fn live_cupti_attr_entries() -> usize {
    let Some(lock) = ATTR_TABLE.get() else {
        return 0;
    };
    lock.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .len()
}

/// Fast-path relaxed atomic check (`false` by default = zero CUPTI overhead).
#[inline]
#[must_use]
pub fn is_tracing_active() -> bool {
    sys_cupti::is_tracing_active()
}

/// Active RAII CUPTI profiling session started against an [`Engine`].
///
/// Automatically disables CUPTI collection on drop if the caller unwinds before calling
/// [`CuptiSession::finish`], preventing leaked global profiling overhead.
#[must_use]
pub struct CuptiSession {
    ctx: Arc<CudaContext>,
    source: CuptiTimestampSource,
    active: bool,
}

impl CuptiSession {
    /// Synchronizes all active compute lanes on `engine` and starts an on-demand CUPTI kernel
    /// timing session (`libcupti.so` is `dlopen`ed lazily here).
    pub fn start(engine: &Engine) -> Result<Self, CudaError> {
        engine.synchronize_all_lanes()?;
        let ctx = Arc::clone(engine.context());
        let source = begin_session(&ctx)?;
        Ok(Self {
            ctx,
            source,
            active: true,
        })
    }

    /// Negotiated timestamp source (`HardwareEventSystem` on Blackwell or `ActivitySoftware`).
    #[must_use]
    pub fn timestamp_source(&self) -> CuptiTimestampSource {
        self.source
    }

    /// Synchronizes all active compute lanes on `engine`, flushes buffered CUPTI records,
    /// disables collection, and returns attributed per-kernel timing records.
    pub fn finish(mut self, engine: &Engine) -> Result<CuptiTraceCapture, CudaError> {
        engine.synchronize_all_lanes()?;
        self.active = false;
        end_session(&self.ctx)
    }
}

impl Drop for CuptiSession {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = end_session(&self.ctx);
        }
    }
}

/// RAII call attribution guard active only while CUPTI tracing is enabled.
pub(crate) struct CallScopeGuard {
    _raw: sys_cupti::RawCallScopeGuard,
}

impl CallScopeGuard {
    pub(crate) fn enter(attr: CallAttribution) -> Self {
        let attr_id = NEXT_ATTR_ID.fetch_add(1, Ordering::Relaxed);
        {
            let mut tbl = attr_table()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tbl.insert(attr_id, attr);
        }
        Self {
            _raw: sys_cupti::RawCallScopeGuard::enter(attr_id),
        }
    }
}

/// Enables CUPTI kernel timing on `ctx`.
pub(crate) fn begin_session(ctx: &CudaContext) -> Result<CuptiTimestampSource, CudaError> {
    sys_cupti::register_attr_prune_hook(prune_orphaned_attrs);
    let hw_active = sys_cupti::begin_collection(ctx)?;
    Ok(if hw_active {
        CuptiTimestampSource::HardwareEventSystem
    } else {
        CuptiTimestampSource::ActivitySoftware
    })
}

/// Flushes pending CUPTI records, disables collection, and returns attributed timing records.
pub(crate) fn end_session(ctx: &CudaContext) -> Result<CuptiTraceCapture, CudaError> {
    let raw = sys_cupti::end_collection(ctx)?;
    let source = if raw.hw_trace_active {
        CuptiTimestampSource::HardwareEventSystem
    } else {
        CuptiTimestampSource::ActivitySoftware
    };

    let retained_graph_attr_ids: BTreeSet<u64> = raw.graph_node_to_attr.values().copied().collect();
    let mut tbl = attr_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let mut records = Vec::with_capacity(raw.raw_kernels.len());
    for rec in raw.raw_kernels {
        let attr_id = if rec.graph_node_id != 0 {
            raw.graph_node_to_attr.get(&rec.graph_node_id).copied()
        } else {
            None
        }
        .or_else(|| raw.corr_to_ext.get(&rec.correlation_id).copied());

        let attr = attr_id.and_then(|id| tbl.get(&id));
        let duration_ns = rec.end_ns.saturating_sub(rec.start_ns);
        records.push(KernelTimingRecord {
            program_name: attr.map(|a| a.program_name.clone()),
            call_idx: attr.map(|a| a.call_idx),
            op_name: attr.map(|a| a.op_name.clone()),
            lane: attr.map(|a| a.lane),
            kernel_name: rec.kernel_name,
            start_ns: rec.start_ns,
            end_ns: rec.end_ns,
            duration_ns,
            device_id: rec.device_id,
            stream_id: rec.stream_id,
            grid: rec.grid,
            block: rec.block,
            graph_id: rec.graph_id,
            graph_node_id: rec.graph_node_id,
            correlation_id: rec.correlation_id,
        });
    }

    // Retain only attribution IDs referenced by persistent graph nodes so replayed graphs remain
    // attributed across sessions without leaking eager-call tags.
    tbl.retain(|id, _| retained_graph_attr_ids.contains(id));
    drop(tbl);

    records.sort_by_key(|r| (r.start_ns, r.end_ns, r.correlation_id));

    Ok(CuptiTraceCapture {
        timestamp_source: source,
        records,
        dropped_records: raw.dropped_records,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cupti_default_is_off_and_span_calc_works() {
        assert!(!is_tracing_active());
        let cap = CuptiTraceCapture {
            timestamp_source: CuptiTimestampSource::ActivitySoftware,
            records: vec![
                KernelTimingRecord {
                    program_name: Some("main".to_owned()),
                    call_idx: Some(0),
                    op_name: Some("op_a".to_owned()),
                    lane: Some(0),
                    kernel_name: "k0".to_owned(),
                    start_ns: 1000,
                    end_ns: 1500,
                    duration_ns: 500,
                    device_id: 0,
                    stream_id: 7,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    graph_id: 0,
                    graph_node_id: 0,
                    correlation_id: 1,
                },
                KernelTimingRecord {
                    program_name: Some("main".to_owned()),
                    call_idx: Some(1),
                    op_name: Some("op_b".to_owned()),
                    lane: Some(1),
                    kernel_name: "k1".to_owned(),
                    start_ns: 1200,
                    end_ns: 2100,
                    duration_ns: 900,
                    device_id: 0,
                    stream_id: 8,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    graph_id: 0,
                    graph_node_id: 0,
                    correlation_id: 2,
                },
            ],
            dropped_records: 0,
        };
        assert_eq!(cap.total_gpu_span_ns(), 1100);
    }
}
