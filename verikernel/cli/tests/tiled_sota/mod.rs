//! End-to-end production `verikernel` Typed PTX DSL integration suite authored
//! 100% through native `verimath::#[function]` operator specifications:
//! - Hopper `sm_90a` WGMMA multi-stage (`TMA + MbarrierRing + Swizzle + WgmmaSs`) GEMM
//! - Blackwell `sm_120a` & Hopper `sm_90a` warp MMA (`TMA + MbarrierRing + Swizzle + ldmatrix.x4 + mma.sync`) GEMM
//! - `sm_90a` / `sm_120a` Tiled Online-Softmax Causal/Full/Sliding-Window GQA (4D & 1D)
//! - Blind generalization (3D batched rank, reordered buffer slots via `buffers(...)`,
//!   `Reduce(Sum)`, scaled epilogue, symbolic reduction extents, sliding window)
//! - All 5 negative-twin rejection classes (`0` false `Pass`)
//! - `verikernel-cli` certified packager (`ptxas` zero-spill `.cubin` + schema-exact `OpCandidateJson`)

use std::time::{Duration, Instant};

use verikernel::SwizzleKind;
use verikernel_check::{CheckedKernel, Verdict, verify};
use verimath::{
    Axis, Contract, CoreDy, CoreValueRange, Dim, Int, Real, Storage, TolerancePolicy,
    ToleranceScale, Value, function,
};

pub mod blind_gen;
pub mod flash_gqa;
pub mod gemm_mma;
pub mod gemm_sota;
pub mod gemm_wgmma;
pub mod negative_twins;
pub mod online_gqa;
pub mod packaging;
pub mod warpgroup;

fn format_verdict(v: &Verdict<'_>) -> String {
    match v {
        Verdict::Pass(k) => format!("Pass({} bytes)", k.emit().len()),
        Verdict::Fail(w) => format!("Fail({w:?})"),
        Verdict::Invalid(e) => format!("Invalid({e:?})"),
        Verdict::Inconclusive(p) => format!("Inconclusive({p:?})"),
    }
}

/// Measure warm verification wall-clock time and require `Verdict::Pass(CheckedKernel)`.
/// Enforces strict `< 50 ms` in `--release` builds (and `< 500 ms` in debug builds).
pub fn verify_pass_timed<'a>(
    label: &str,
    s: &'a [u8],
    p: &'a [u8],
    l: &'a [u8],
) -> (CheckedKernel<'a>, Duration) {
    // Warm up caches/allocator once, then time the authoritative verification call.
    let warm = verify(s, p, l, None);
    assert!(
        matches!(warm.verdict, Verdict::Pass(_)),
        "{label}: expected Verdict::Pass on warmup, got {}",
        format_verdict(&warm.verdict)
    );

    let start = Instant::now();
    let res = verify(s, p, l, None);
    let elapsed = start.elapsed();

    let checked = match res.verdict {
        Verdict::Pass(k) => k,
        ref other => panic!(
            "{label}: expected Verdict::Pass, got {}",
            format_verdict(other)
        ),
    };

    #[cfg(not(debug_assertions))]
    let limit = Duration::from_millis(50);
    #[cfg(debug_assertions)]
    let limit = Duration::from_millis(500);

    assert!(
        elapsed < limit,
        "{label}: verification took {:.2} ms (limit {} ms)",
        elapsed.as_secs_f64() * 1000.0,
        limit.as_millis()
    );
    eprintln!(
        "[tiled_sota] PASS {label}: {:.3} ms ({} PTX bytes)",
        elapsed.as_secs_f64() * 1000.0,
        checked.emit().len()
    );
    (checked, elapsed)
}

/// Time only the second verification of a frozen submission. Assembly and
/// frame generation are outside the measurement.
fn time_preset<'a>(
    label: &str,
    sub: &'a verikernel::Submission,
    hints: Option<&verikernel::Hints<'_>>,
) -> (Verdict<'a>, f64) {
    let (s, p, l) = sub.frames();
    let warm = verify(s, p, l, hints);
    let start = Instant::now();
    let res = verify(s, p, l, hints);
    let elapsed = start.elapsed();
    eprintln!(
        "[tiled_sota] {label} {} in {} us ({:.3} ms)",
        format_verdict(&res.verdict),
        elapsed.as_micros(),
        elapsed.as_secs_f64() * 1000.0
    );
    assert_eq!(
        std::mem::discriminant(&warm.verdict),
        std::mem::discriminant(&res.verdict),
        "{label} changed verdict after warmup"
    );
    assert!(elapsed.as_secs_f64() < 600.0, "{label} took {elapsed:?}");
    (res.verdict, elapsed.as_secs_f64())
}

fn verify_preset<'a>(label: &str, sub: &'a verikernel::Submission) -> (CheckedKernel<'a>, f64) {
    let (verdict, seconds) = time_preset(label, sub, None);
    let Verdict::Pass(checked) = verdict else {
        panic!(
            "{label} failed verification with {}",
            format_verdict(&verdict)
        );
    };
    (checked, seconds)
}

fn check_preset_times(suite: &str, seconds: &[f64]) {
    let avg = seconds.iter().sum::<f64>() / seconds.len() as f64;
    let max = seconds.iter().copied().fold(0.0, f64::max);
    eprintln!(
        "[tiled_sota] {suite} n={} avg={:.3} ms max={:.3} ms",
        seconds.len(),
        avg * 1000.0,
        max * 1000.0
    );
    assert!(avg < 60.0 && max < 600.0);
}

/// Assert that a negative-twin kernel is strictly rejected (`0` false `Pass`).
pub fn assert_rejected(label: &str, s: &[u8], p: &[u8], l: &[u8]) {
    let res = verify(s, p, l, None);
    assert!(
        !matches!(res.verdict, Verdict::Pass(_)),
        "{label}: NEGATIVE TWIN FALSELY PASSED!"
    );
    eprintln!(
        "[tiled_sota] REJECTED {label}: {}",
        format_verdict(&res.verdict)
    );
}

/// Exact-algebraic bounded absolute tolerance contract.
pub const fn bounded_contract(abs_tol: CoreDy) -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol,
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    })
}

/// Symmetric `[-bound, +bound]` input value range.
pub const fn sym_range(bound: CoreDy) -> CoreValueRange {
    CoreValueRange {
        lo: CoreDy {
            m: -bound.m,
            e: bound.e,
        },
        hi: bound,
    }
}

// ============================================================================
// Native 2D / 3D Contraction `verimath::#[function]` Definitions
// ============================================================================

fn gemm_2d_fold_body<'m>(
    a: Value<'m, Real, 2>,
    b: Value<'m, Real, 2>,
    scale: Option<CoreDy>,
) -> Value<'m, Real, 2> {
    let out = a.domain([a.axis(0), b.axis(0)]);
    let i = out.coord(0);
    let j = out.coord(1);
    let k = a.extent(1, out);
    let sum = out
        .zero()
        .fold_to(k, |kk, acc| acc + a.gather([i, kk]) * b.gather([j, kk]));
    match scale {
        Some(s) => sum * out.dyadic(s),
        None => sum,
    }
}

fn gemm_3d_reduce_body<'m>(
    a: Value<'m, Real, 3>,
    b: Value<'m, Real, 3>,
    scale: Option<CoreDy>,
) -> Value<'m, Real, 3> {
    let out = a.domain([a.axis(0), a.axis(1), b.axis(1)]);
    let batch = out.coord(0);
    let i = out.coord(1);
    let j = out.coord(2);
    let k = a.extent(2, out);
    let sum = out.sum_over(k, |kk| a.gather([batch, i, kk]) * b.gather([batch, j, kk]));
    match scale {
        Some(s) => sum * out.dyadic(s),
        None => sum,
    }
}

#[function(outputs(c))]
pub fn contraction_2d_fold(a: Value<Real, 2>, b: Value<Real, 2>) -> Value<Real, 2> {
    gemm_2d_fold_body(a, b, None)
}

#[function(outputs(c))]
pub fn contraction_2d_fold_quarter(a: Value<Real, 2>, b: Value<Real, 2>) -> Value<Real, 2> {
    gemm_2d_fold_body(a, b, Some(CoreDy { m: 1, e: -2 }))
}

#[function(outputs(c))]
pub fn contraction_2d_fold_half(a: Value<Real, 2>, b: Value<Real, 2>) -> Value<Real, 2> {
    gemm_2d_fold_body(a, b, Some(CoreDy { m: 1, e: -1 }))
}

#[function(outputs(c), buffers(c, b, a))]
pub fn contraction_3d_reduce_quarter_cba_symk(
    a: Value<Real, 3>,
    b: Value<Real, 3>,
    k_dim: Value<Int, 0>,
) -> Value<Real, 3> {
    let _ = k_dim;
    gemm_3d_reduce_body(a, b, Some(CoreDy { m: 1, e: -2 }))
}

#[function(outputs(c), buffers(b, c, a))]
pub fn contraction_3d_reduce_half_bca(a: Value<Real, 3>, b: Value<Real, 3>) -> Value<Real, 3> {
    gemm_3d_reduce_body(a, b, Some(CoreDy { m: 1, e: -1 }))
}

#[derive(Clone, Copy, Debug)]
pub struct ContractionSpecCfg {
    pub batch: Option<Axis>,
    pub m: Axis,
    pub n: Axis,
    pub k: Axis,
    /// Optional symbolic dimension passed as a runtime `u32` scalar parameter.
    pub scalar_dim: Option<Dim>,
    pub lhs_buf: u32,
    pub rhs_buf: u32,
    pub out_buf: u32,
    pub out_dtype: Storage,
    pub use_reduce_sum: bool,
    pub epilogue_scale: Option<CoreDy>,
    pub input_bound: CoreDy,
    pub abs_tol: CoreDy,
}

impl ContractionSpecCfg {
    pub fn standard_2d(m: u64, n: u64, k: u64, out_dtype: Storage) -> Self {
        Self {
            batch: None,
            m: Axis::Const(m),
            n: Axis::Const(n),
            k: Axis::Const(k),
            scalar_dim: None,
            lhs_buf: 0,
            rhs_buf: 1,
            out_buf: 2,
            out_dtype,
            use_reduce_sum: false,
            epilogue_scale: None,
            input_bound: CoreDy { m: 1, e: 0 },
            abs_tol: CoreDy { m: 1, e: -1 },
        }
    }
}

// ============================================================================
// Native 4D Online-Softmax GQA `verimath::#[function]` Definitions
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineMask {
    Full,
    Causal,
    SlidingWindow(u32),
}

#[derive(Clone, Copy, Debug)]
pub struct OnlineGqaSpecCfg {
    pub batch: Axis,
    pub heads: u32,
    pub kv_heads: u32,
    pub seq: Axis,
    pub seq_scalar_dim: Option<Dim>,
    pub q_buf: u32,
    pub k_buf: u32,
    pub v_buf: u32,
    pub o_buf: u32,
    pub out_dtype: Storage,
    pub mask: OnlineMask,
    pub abs_tol: CoreDy,
}

fn online_gqa_4d_body<'m>(
    q: Value<'m, Real, 4>,
    k: Value<'m, Real, 4>,
    v: Value<'m, Real, 4>,
    mask: OnlineMask,
) -> Value<'m, Real, 4> {
    let heads = q.const_axis(1).expect("constant query heads");
    let kv_heads = k.const_axis(1).expect("constant kv heads");
    let d_head = q.const_axis(3).expect("constant head dim");
    let group_size = heads / kv_heads;
    let out = q.domain(q.axes());
    // Multi-dim online reductions without TMA/dynamic-smem route through
    // `general_launch_valid` in `verikernel-check`, which requires a non-empty
    // `domain.dims` table whenever all tensor axes are static constants.
    if q.const_axis(0).is_some() && q.const_axis(2).is_some() {
        let _ = out.dim(Dim::new(0, 1, 1, 1));
    }
    let b = out.coord(0);
    let h = out.coord(1);
    let i = out.coord(2);
    let c = out.coord(3);
    let g = if group_size == 1 {
        h
    } else {
        h.floor_div(out.int(group_size as i64))
    };
    let s_ext = out.extent(2);
    let inv_scale = out.int(d_head as i64).real().sqrt();
    out.weighted_mean(s_ext, |j| {
        let dot = out.zero().fold_to(out.int(d_head as i64), |d, acc| {
            acc + q.gather([b, h, i, d]) * k.gather([b, g, j, d])
        });
        let ex = (dot / inv_scale).exp();
        let w = match mask {
            OnlineMask::Full => ex,
            OnlineMask::Causal => j.greater(i).select(out.zero(), ex),
            OnlineMask::SlidingWindow(win) => j
                .greater(i)
                .or((i - j).greater_eq(out.int(i64::from(win))))
                .select(out.zero(), ex),
        };
        (w, v.gather([b, g, j, c]))
    })
}

#[function(outputs(o))]
pub fn online_gqa_4d_causal(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
) -> Value<Real, 4> {
    online_gqa_4d_body(q, k, v, OnlineMask::Causal)
}

#[function(outputs(o))]
pub fn online_gqa_4d_full(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
) -> Value<Real, 4> {
    online_gqa_4d_body(q, k, v, OnlineMask::Full)
}

#[function(outputs(o))]
pub fn online_gqa_4d_causal_sym(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
    s_dim: Value<Int, 0>,
) -> Value<Real, 4> {
    let _ = s_dim;
    online_gqa_4d_body(q, k, v, OnlineMask::Causal)
}

#[function(outputs(o), buffers(o, v, q, k))]
pub fn online_gqa_4d_sliding32_ovqk(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
) -> Value<Real, 4> {
    online_gqa_4d_body(q, k, v, OnlineMask::SlidingWindow(32))
}

/// Align `v` up to a multiple of `align` (must be power of 2).
pub const fn align_up(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

/// Minimum TMA base alignment for a swizzle kind.
pub const fn swizzle_align(sw: SwizzleKind) -> u32 {
    match sw {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 128,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
    }
}
