//! Startup-only GPU memory policy. Only the device-owning thread samples live VRAM.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;
use std::sync::Arc;

use veriengine_cuda::{CudaContext, Engine, EngineConfig, StatePoolCapacity, VmmStateLayout};
use veriengine_step::{
    BufferKind, Diagnostic, ProgramKind, StepGraphIr, VerifiedStepGraph, WeightOrigin, graph_ir,
};
use veriengine_weights::SafetensorsDir;

const MIB: u64 = 1024 * 1024;
const UTILIZATION: &str = "VERIENGINE_GPU_MEMORY_UTILIZATION";
const RESERVE: &str = "VERIENGINE_CUDAGRAPH_RESERVE_MIB";

fn validate_utilization(value: f64) -> Result<f64, Diagnostic> {
    if value > 0.10 && value <= 0.98 {
        return Ok(value);
    }
    Err(Diagnostic::caller_api(
        UTILIZATION,
        "0.10 < utilization <= 0.98",
        value.to_string(),
        "invalid GPU memory utilization",
    ))
}

fn memory_policy(
    utilization: Option<OsString>,
    reserve_mib: Option<OsString>,
    capture: bool,
    buckets: usize,
) -> Result<(f64, u64), Diagnostic> {
    let utilization = match utilization {
        None => 0.90,
        Some(raw) => {
            validate_utilization(raw.to_str().and_then(|s| s.parse().ok()).ok_or_else(|| {
                Diagnostic::caller_api(
                    UTILIZATION,
                    "0.10 < utilization <= 0.98",
                    raw.to_string_lossy(),
                    "invalid GPU memory utilization",
                )
            })?)?
        }
    };
    let reserve = match reserve_mib {
        Some(raw) => raw
            .to_str()
            .and_then(|s| s.parse::<u64>().ok())
            .and_then(|mib| mib.checked_mul(MIB))
            .ok_or_else(|| {
                Diagnostic::caller_api(
                    RESERVE,
                    "non-negative integer MiB fitting in u64 bytes",
                    raw.to_string_lossy(),
                    "invalid CUDA Graph memory reserve",
                )
            })?,
        None if !capture => 512 * MIB,
        None => u64::try_from(buckets.max(1))
            .ok()
            .and_then(|count| count.checked_mul(160 * MIB))
            .and_then(|extra| extra.checked_add(2560 * MIB))
            .ok_or_else(|| {
                Diagnostic::caller_api(
                    "single_token_batch_buckets",
                    "reserve fitting in u64 bytes",
                    buckets.to_string(),
                    "CUDA Graph memory reserve overflow",
                )
            })?,
    };
    Ok((utilization, reserve))
}

/// Derives a physical page count from a post-allocation VRAM sample. Fixed weights,
/// workspace, PerSeq and driver allocations are already absent from `free_bytes`.
/// Rounding down to VMM granularity keeps the physical mapping within budget.
pub fn compute_auto_kv_pool_pages(
    free_bytes: u64,
    total_bytes: u64,
    target_util: f64,
    cudagraph_reserve_bytes: u64,
    paged_frame_bytes: u64,
    vmm_granularity: u64,
    min_pages: usize,
) -> Result<u32, Diagnostic> {
    let util = validate_utilization(target_util)?;
    if paged_frame_bytes == 0 || vmm_granularity == 0 {
        return Err(Diagnostic::caller_api(
            "kv_pool_pages",
            "positive frame size and VMM granularity",
            format!("frame={paged_frame_bytes}, granularity={vmm_granularity}"),
            "invalid Paged allocation geometry",
        ));
    }
    let target = (total_bytes as f64 * util) as u64;
    let headroom = total_bytes.saturating_sub(target);
    let available = free_bytes
        .min(total_bytes)
        .saturating_sub(headroom)
        .saturating_sub(cudagraph_reserve_bytes);
    let budget = available - available % vmm_granularity;
    let pages = u32::try_from(budget / paged_frame_bytes).unwrap_or(u32::MAX);
    let min_pages = u64::try_from(min_pages.max(1)).unwrap_or(u64::MAX);
    if u64::from(pages) < min_pages {
        let logical = u128::from(min_pages) * u128::from(paged_frame_bytes);
        let required = logical.next_multiple_of(u128::from(vmm_granularity));
        return Err(Diagnostic::caller_api(
            "kv_pool_pages",
            format!(
                "at least {min_pages} pages ({required} physical bytes, {logical} logical bytes) for max context and padding"
            ),
            format!(
                "{pages} pages ({budget} budget bytes, free={free_bytes}, total={total_bytes}, headroom={headroom}, cudagraph_reserve={cudagraph_reserve_bytes}, frame={paged_frame_bytes})"
            ),
            "insufficient GPU memory for automatic Paged state allocation; free VRAM or adjust the utilization and reserve",
        ));
    }
    Ok(pages)
}

// These logical sizes are for reporting only. Never subtract them again from live free memory.
fn resident_bytes(graph: &StepGraphIr, arena_bytes: usize) -> Result<(u64, u64), Diagnostic> {
    let mut weights = 0u64;
    let mut workspace = u64::try_from(arena_bytes).unwrap_or(u64::MAX);
    for decl in &graph.buffers {
        let total = match decl.kind {
            BufferKind::Weight {
                origin: WeightOrigin::External | WeightOrigin::Derived,
            } => &mut weights,
            BufferKind::Io(_) | BufferKind::Carry => &mut workspace,
            BufferKind::Workspace if decl.export => &mut workspace,
            _ => continue,
        };
        let size = decl.max_bytes(&graph.vars).map_err(|err| {
            Diagnostic::verify(
                format!("buffers.{}.shape", decl.name),
                "evaluatable byte size",
                err.to_string(),
                "invalid resident buffer size",
            )
        })?;
        *total = total.saturating_add(size);
    }
    Ok((weights, workspace))
}

pub(crate) fn load_runtime_engine(
    device_ordinal: i32,
    verified: VerifiedStepGraph,
    capacity: StatePoolCapacity,
    weights_path: &Path,
    config: EngineConfig,
    buckets: usize,
    min_pages: Option<usize>,
) -> Result<(Engine, u32), Diagnostic> {
    let capture = !config.eager_mode
        && graph_ir(verified.graph()).programs.iter().any(|program| {
            matches!(
                program.kind,
                ProgramKind::Step {
                    graph_capture: true
                }
            )
        });
    let (util, reserve) = memory_policy(
        std::env::var_os(UTILIZATION),
        std::env::var_os(RESERVE),
        capture,
        buckets,
    )?;
    let ctx = CudaContext::new(device_ordinal)?;
    let store = SafetensorsDir::open(weights_path)?;
    let Some(min_pages) = min_pages.filter(|_| capacity.total_pages == 0) else {
        let engine = Engine::load(ctx, verified, &capacity, &store, config)?;
        return Ok((engine, capacity.total_pages));
    };

    let mut total = 0;
    let engine = veriengine_cuda::engine::load_with_auto_kv_pool(
        Arc::clone(&ctx),
        verified,
        capacity.total_slots,
        &store,
        config,
        |layout, granularity| {
            let (free, total_bytes) = ctx.memory_info()?;
            total = total_bytes;
            compute_auto_kv_pool_pages(
                free,
                total,
                util,
                reserve,
                u64::try_from(layout.frame_size).unwrap_or(u64::MAX),
                u64::try_from(granularity).unwrap_or(u64::MAX),
                min_pages,
            )
        },
    )?;
    let pools = engine.state_pools();
    let Some(VmmStateLayout::Paged {
        total_pages,
        tokens_per_page,
        frame_size,
        ..
    }) = pools.paged_pool().map(|pool| pool.layout())
    else {
        return Err(Diagnostic::verify(
            "kv_pool_pages",
            "allocated Paged state",
            "missing",
            "Paged state layout differs from the loaded graph",
        ));
    };
    let pages = *total_pages;
    let tokens = u64::from(pages) * u64::from(*tokens_per_page);
    let (weights, workspace) = resident_bytes(
        graph_ir(engine.active_graph()),
        engine.workspace_memory_stats().0,
    )?;
    let per_seq = pools.per_seq_pool().map_or(0, |pool| pool.logical_bytes());
    let gib = 1024.0 * 1024.0 * 1024.0;
    eprintln!(
        "[veriengine-runtime] auto-sized kv_pool_pages={pages} ({:.2} GiB, {tokens} KV tokens; device={device_ordinal}, total={:.2} GiB, weights={:.2} GiB, workspace={:.2} GiB, per_seq={:.2} GiB, cudagraph_reserve={:.2} GiB, util={util})",
        f64::from(pages) * *frame_size as f64 / gib,
        total as f64 / gib,
        weights as f64 / gib,
        workspace as f64 / gib,
        per_seq as f64 / gib,
        reserve as f64 / gib
    );
    Ok((engine, pages))
}

/// Returns the live allocated `(kv_pool_pages, per_seq_slots)` of `engine`.
pub(crate) fn live_state_pool_capacity(engine: &Engine) -> (u32, u32) {
    let pools = engine.state_pools();
    let kv_pages = match pools.paged_pool().map(|pool| pool.layout()) {
        Some(VmmStateLayout::Paged { total_pages, .. }) => *total_pages,
        _ => 0,
    };
    let per_seq_slots = match pools.per_seq_pool().map(|pool| pool.layout()) {
        Some(VmmStateLayout::PerSeq { total_slots, .. }) => *total_slots,
        _ => 0,
    };
    (kv_pages, per_seq_slots)
}

/// Overrides live state-pool capacity variables whenever the active graph declares them.
pub(crate) fn inject_runtime_capacity_vars<H>(
    vars: &mut BTreeMap<String, u64>,
    var_handles: &BTreeMap<String, H>,
    kv_pool_pages: u32,
    per_seq_slots: u32,
) {
    let entries = [
        ("kv_pool_pages", kv_pool_pages, u64::from(kv_pool_pages)),
        (
            "kv_pool_pages_m1",
            kv_pool_pages,
            u64::from(kv_pool_pages.saturating_sub(1)),
        ),
        ("per_seq_slots", per_seq_slots, u64::from(per_seq_slots)),
        (
            "per_seq_slots_m1",
            per_seq_slots,
            u64::from(per_seq_slots.saturating_sub(1)),
        ),
    ];
    for (name, cap, value) in entries {
        if cap > 0 && var_handles.contains_key(name) {
            vars.insert(name.to_owned(), value);
        }
    }
}

/// Packs `vars` into `out` while overriding any declared live state-pool capacity variables.
pub(crate) fn pack_vars_with_runtime_capacities<H: Copy>(
    vars: &BTreeMap<String, u64>,
    var_handles: &BTreeMap<String, H>,
    kv_pool_pages: u32,
    per_seq_slots: u32,
    out: &mut Vec<(H, u64)>,
) {
    let overrides = [
        ("kv_pool_pages", kv_pool_pages, u64::from(kv_pool_pages)),
        (
            "kv_pool_pages_m1",
            kv_pool_pages,
            u64::from(kv_pool_pages.saturating_sub(1)),
        ),
        ("per_seq_slots", per_seq_slots, u64::from(per_seq_slots)),
        (
            "per_seq_slots_m1",
            per_seq_slots,
            u64::from(per_seq_slots.saturating_sub(1)),
        ),
    ];
    out.clear();
    for (var_name, &val) in vars {
        if let Some(&handle) = var_handles.get(var_name) {
            let effective = overrides
                .iter()
                .find(|&&(name, cap, _)| cap > 0 && name == var_name.as_str())
                .map_or(val, |&(_, _, v)| v);
            out.push((handle, effective));
        }
    }
    for (name, cap, value) in overrides {
        if cap > 0
            && !vars.contains_key(name)
            && let Some(&handle) = var_handles.get(name)
        {
            out.push((handle, value));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veriengine_step::{DType, ErrorCategory, StepBuilder};

    const GIB: u64 = 1024 * MIB;

    #[test]
    fn compute_auto_kv_pool_pages_uses_live_free_after_fixed_allocations() {
        let (util, reserve) = memory_policy(None, None, true, 4).unwrap();
        assert_eq!((util, reserve), (0.90, 3200 * MIB));
        // On a 96 GiB GPU with 64 GiB already used, retain 9.6 GiB plus the reserve.
        let pages =
            compute_auto_kv_pool_pages(32 * GIB, 96 * GIB, util, reserve, 2 * MIB, 2 * MIB, 8192)
                .unwrap();
        assert_eq!(pages, 9868);
        let fewer =
            compute_auto_kv_pool_pages(31 * GIB, 96 * GIB, util, reserve, 2 * MIB, 2 * MIB, 8192)
                .unwrap();
        assert_eq!(fewer, pages - 512);
    }

    #[test]
    fn compute_auto_kv_pool_pages_respects_capture_and_eager_reserves() {
        let capacity = |capture, buckets| {
            let (util, reserve) = memory_policy(None, None, capture, buckets).unwrap();
            compute_auto_kv_pool_pages(8 * GIB, 16 * GIB, util, reserve, MIB, MIB, 1).unwrap()
        };
        assert_eq!(capacity(true, 0), capacity(true, 1));
        assert_eq!(capacity(false, 0) - capacity(true, 1), 2720 - 512);
        assert_eq!(capacity(true, 1) - capacity(true, 3), 320);
        assert_eq!(capacity(false, 0), capacity(false, 3));
    }

    #[test]
    fn compute_auto_kv_pool_pages_tight_vram_rounds_physical_mapping_down() {
        // Four 3 MiB frames fit exactly in three 4 MiB VMM allocations.
        let capacity =
            |free| compute_auto_kv_pool_pages(free, 64 * MIB, 0.75, 2 * MIB, 3 * MIB, 4 * MIB, 4);
        assert_eq!(capacity(30 * MIB).unwrap(), 4);
        let err = capacity(30 * MIB - 1).unwrap_err();
        assert_eq!(err.category, ErrorCategory::CallerApi);
        assert_eq!(err.subject, "kv_pool_pages");
        assert!(err.expected.contains("12582912 physical bytes"));
        assert!(err.actual.contains("8388608 budget bytes"));
        assert!(err.actual.contains("free=31457279"));
        assert!(capacity(0).unwrap_err().actual.contains("0 pages"));
    }

    #[test]
    fn compute_auto_kv_pool_pages_rejects_invalid_geometry_and_caps_page_indices() {
        for (frame, granularity) in [(0, 1), (1, 0)] {
            assert!(
                compute_auto_kv_pool_pages(1024, 1024, 0.90, 0, frame, granularity, 1).is_err()
            );
        }
        assert_eq!(
            compute_auto_kv_pool_pages(u64::MAX, u64::MAX, 0.98, 0, 4096, 4096, 1).unwrap(),
            u32::MAX
        );
        assert!(
            compute_auto_kv_pool_pages(1, 2, 0.98, u64::MAX, u64::MAX, 4096, usize::MAX).is_err()
        );
    }

    #[test]
    fn memory_policy_rejects_invalid_and_overflowing_overrides() {
        assert_eq!(
            memory_policy(Some("0.98".into()), Some("0".into()), true, 5).unwrap(),
            (0.98, 0)
        );
        assert_eq!(
            memory_policy(Some("0.101".into()), Some("41".into()), false, 0).unwrap(),
            (0.101, 41 * MIB)
        );
        for value in ["", "0.10", "-1", "0.981", "NaN", "inf", "abc"] {
            let err = memory_policy(Some(value.into()), None, true, 1).unwrap_err();
            assert_eq!(err.category, ErrorCategory::CallerApi);
            assert_eq!(err.subject, UTILIZATION);
        }
        for value in ["", "-1", "1.5", "17592186044416"] {
            let err = memory_policy(None, Some(value.into()), false, 0).unwrap_err();
            assert_eq!(err.category, ErrorCategory::CallerApi);
            assert_eq!(err.subject, RESERVE);
        }
    }

    #[test]
    fn resident_bytes_counts_device_weights_and_derived_but_not_host_or_staging() {
        let mut builder = StepBuilder::new();
        builder.weight("a", DType::F32, [16]);
        builder.weight_derived("b", DType::F16, [4]);
        builder.host_weight("c", DType::U8, [256]);
        builder.staging("d", DType::U8, [128]);
        builder.workspace("e", DType::F32, [12u64]);
        builder.carry("f", DType::F32, [4]);
        builder.input("g", DType::U8, [8u64]);
        builder.output("h", DType::F32, [5u64]);
        let graph = builder.build();
        assert_eq!(resident_bytes(graph_ir(&graph), 256).unwrap(), (72, 300));
    }

    #[test]
    fn runtime_capacity_vars_override_only_declared_live_capacities() {
        let mut handles: BTreeMap<String, usize> = BTreeMap::new();
        handles.insert("tokens".to_owned(), 0);
        handles.insert("kv_pool_pages_m1".to_owned(), 1);
        handles.insert("per_seq_slots_m1".to_owned(), 2);

        let mut vars = BTreeMap::new();
        vars.insert("tokens".to_owned(), 4);
        vars.insert("kv_pool_pages_m1".to_owned(), 49_151);

        inject_runtime_capacity_vars(&mut vars, &handles, 36_864, 32);
        assert_eq!(vars.get("tokens"), Some(&4));
        assert_eq!(vars.get("kv_pool_pages_m1"), Some(&36_863));
        assert_eq!(vars.get("per_seq_slots_m1"), Some(&31));
        assert!(!vars.contains_key("kv_pool_pages"));

        let mut packed = Vec::new();
        let mut raw = BTreeMap::new();
        raw.insert("tokens".to_owned(), 4);
        raw.insert("kv_pool_pages_m1".to_owned(), 49_151);
        pack_vars_with_runtime_capacities(&raw, &handles, 36_864, 32, &mut packed);
        assert_eq!(packed, vec![(1, 36_863), (0, 4), (2, 31)]);
    }
}
