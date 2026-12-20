//! Ghost state definitions, layout/ring/epoch/branch-history projections, and
//! shared-memory tile predicates for two-stage tensor-core online rescaling.
use super::cta_ctx::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Lifecycle of `q_bar` and the Q / O shared-memory span `arena_base[0..q_bytes]`.
pub ghost enum TcQPhase {
    Uninit,
    Init,
    Filling { issued: nat, expect_done: bool },
    Ready,
    ReusedForO,
}

/// Lifecycle of one KV ring slot `si in 0..stages`.
pub ghost enum TcSlotPhase {
    Uninit,
    Empty { ep: nat },
    Filling { ep: nat, iter: nat, issued: nat, expect_done: bool },
    Readable { ep: nat, iter: nat, arrived: Seq<bool> },
}

/// Hopper cooperative `V -> V_T` shared-memory transpose ghost tracker.
pub ghost struct TcVtGhost {
    pub iter: nat,
    pub warps_done: Seq<nat>,
    pub fenced: Seq<bool>,
    pub ready: bool,
}

/// Epilogue normalization, `StMatrixX4B16`, and 4D `TmaStoreS2G` ghost tracker.
pub ghost struct TcEpiGhost {
    pub warps_done: Seq<nat>,
    pub fenced: Seq<bool>,
    pub bar1_done: bool,
    pub stores_issued: nat,
    pub stores_committed: bool,
    pub store_read: Seq<bool>,
    pub store_retired: Seq<bool>,
    pub store_ev_base: Seq<int>,
}

/// Per-thread loop, accumulator, and numerical witness state.
pub ghost struct TcThreadGhost {
    pub iter: nat,
    pub q_waited: bool,
    pub slot_laps: Seq<nat>,
    pub empty_laps: Seq<nat>,
    pub s1_step: nat,
    pub s2_step: nat,
    pub s1_dots: Seq<TcStage1DotChain>,
    pub s_scaled: Seq<int>,
    pub p_f32: Seq<int>,
    pub p_bf16: Seq<u16>,
    pub o_acc: Seq<TcOnlineAccState>,
    pub o_tile: Seq<TcBf16TileStep>,
    pub m_prev: (int, int),
    pub m_prev_ideal: (Cut, Cut),
    pub alpha: (int, int),
    pub mass_tile: (int, int),
    pub o_norm_f32: Seq<int>,
    pub o_out_bf16: Seq<u16>,
}

/// Complete CTA-level ghost witness accompanying `CtaState`.
pub ghost struct TcCtaGhost {
    pub q_phase: TcQPhase,
    pub slots: Seq<TcSlotPhase>,
    pub vt: TcVtGhost,
    pub epi: TcEpiGhost,
    pub row_scores: Seq<Seq<int>>,
    pub th: Seq<TcThreadGhost>,
}

// ============================================================================
// Closed-Form Layout, Ring, Barrier Epoch, and Branch History Projections
// ============================================================================
/// Global query row for thread `t` and accumulator element `oi in 0..o_len`.
pub open spec fn tc_o_row(ctx: TcCtaCtx, t: int, oi: int) -> int {
    if (oi % 4) < 2 { ctx.t_row0(t) } else { ctx.t_row1(t) }
}

/// Feature column `0..feat_dim` for thread `t` and accumulator element `oi in 0..o_len`.
pub open spec fn tc_o_col(ctx: TcCtaCtx, t: int, oi: int) -> int {
    8 * (oi / 4) + 2 * (ctx.t_lane(t) % 4) + (oi % 2)
}

/// Local key offset `0..bc` for thread `t` and score element `si in 0..s_len`.
pub open spec fn tc_s_col(ctx: TcCtaCtx, t: int, si: int) -> int {
    8 * (si / 4) + 2 * (ctx.t_lane(t) % 4) + (si % 2)
}

/// Ring slot/parity/key formulas uniform across all `stages >= 2` and `iter >= 0`.
pub open spec fn tc_c_slot(stages: nat, iter: nat) -> nat { iter % stages }
pub open spec fn tc_c_par(stages: nat, iter: nat) -> nat { (iter / stages) % 2 }
pub open spec fn tc_p_slot(stages: nat, iter: nat) -> nat { ((iter + stages - 1) as nat) % stages }
pub open spec fn tc_p_par(stages: nat, iter: nat) -> nat { ((((iter + stages - 1) as nat) / stages) + 1) % 2 }
pub open spec fn tc_k_prod(stages: nat, bc: nat, iter: nat) -> nat { ((iter + stages - 1) as nat) * bc }

/// Number of `BarSync` instructions inside one KV loop iteration.
pub open spec fn tc_loop_bars_per_iter(geo: TcGeo) -> nat {
    match geo.backend {
        TcBackend::Wgmma => if geo.n_wgs == 2 { 2nat } else { 1nat },
        TcBackend::MmaSync => 0nat,
    }
}

/// Closed-form `bar_epoch` of a thread at `(iter, pc)`.
pub open spec fn tc_bar_epoch_of(ctx: TcCtaCtx, iter: nat, pc: nat) -> nat {
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let bpi = tc_loop_bars_per_iter(ctx.geo());
    if pc <= pcs.bar0_pc as nat {
        0nat
    } else if pc < pcs.loop_exit_pc as nat {
        let base = 1nat + iter * bpi;
        match ctx.geo().backend {
            TcBackend::MmaSync => base,
            TcBackend::Wgmma => {
                let pre = if ctx.geo().n_wgs == 2 && pc > lp.vt_bar_pre_pc->Some_0 as nat { 1nat } else { 0nat };
                let post = if pc > lp.vt_bar_post_pc as nat { 1nat } else { 0nat };
                base + pre + post
            },
        }
    } else if pc <= pcs.epi_bar0_pc as nat {
        1nat + ctx.num_iters() * bpi
    } else if pc <= pcs.epi_bar1_pc as nat {
        2nat + ctx.num_iters() * bpi
    } else {
        3nat + ctx.num_iters() * bpi
    }
}

/// Closed-form controlling-branch history of a thread at `(iter, pc)` for `scope`.
pub open spec fn tc_hist_of(ctx: TcCtaCtx, iter: nat, pc: nat, scope: CollectiveScope) -> Seq<(nat, bool)> {
    let bpc = (ctx.plan.pcs.loop_hdr_pc + 2) as nat;
    if !branch_controls_scope(ctx.lines(), bpc as int, scope) {
        Seq::empty()
    } else if pc >= ctx.plan.pcs.loop_exit_pc as nat {
        Seq::new(iter, |_: int| (bpc, false)).push((bpc, true))
    } else if pc > bpc {
        Seq::new(iter + 1, |_: int| (bpc, false))
    } else {
        Seq::new(iter, |_: int| (bpc, false))
    }
}

/// `Xor128B`-swizzled physical SMEM byte address of element `(row, col)` in a 64-col BF16 tile.
pub open spec fn tc_swz_half_addr(tile_base: int, row: int, col: int) -> int {
    tma_swizzle_addr(tile_base + 128 * row + 2 * col, SwizzleKind::Xor128B)
}

/// Exact Q SMEM tile `(w, dh)` populated with `ctx.q_half` and `smem_tma_sync = (q_bar, 0)`.
pub open spec fn tc_q_tile_ok(ctx: TcCtaCtx, st: CtaState, w: int, dh: int) -> bool {
    let base = ctx.q_tile_addr(w, dh);
    &&& (forall|r: int, c: int|
        #![trigger tc_swz_half_addr(base, r, c)]
        0 <= r < 64 && 0 <= c < 64 ==> {
            let phys = tc_swz_half_addr(base, r, c);
            let h = ctx.q_half(ctx.q_cta_row0() + 64 * w + r, 64 * dh + c);
            &&& smem_halves(st.smem).dom().contains(phys)
            &&& smem_halves(st.smem)[phys] == h
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(Cut::point(Storage::Bf16.decode(h as int)))
        })
    &&& (forall|a: int| base <= a < base + 8192 ==> {
        &&& #[trigger] st.smem.dom().contains(a)
        &&& !st.smem_unpublished_generic.dom().contains(a)
        &&& !st.smem_last_write.dom().contains(a)
        &&& st.smem_tma_sync.get(a) == Some((ctx.q_bar_addr(), 0nat))
    })
}

/// Exact K or V SMEM tile `(si, dh, is_v)` populated for KV iteration `iter` at `ep`.
pub open spec fn tc_kv_tile_ok(ctx: TcCtaCtx, st: CtaState, si: nat, dh: int, is_v: bool, iter: nat, ep: nat) -> bool {
    let bc = ctx.geo().bc as int;
    let base = if is_v { ctx.v_slot_addr(si, dh) } else { ctx.k_slot_addr(si, dh) };
    let bytes = ctx.geo().kv_half_bytes as int;
    &&& (forall|r: int, c: int|
        #![trigger tc_swz_half_addr(base, r, c)]
        0 <= r < bc && 0 <= c < 64 ==> {
            let phys = tc_swz_half_addr(base, r, c);
            let j = (iter as int) * bc + r;
            let d = 64 * dh + c;
            let h = if is_v { ctx.v_half(j, d) } else { ctx.k_half(j, d) };
            &&& smem_halves(st.smem).dom().contains(phys)
            &&& smem_halves(st.smem)[phys] == h
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(Cut::point(Storage::Bf16.decode(h as int)))
        })
    &&& (forall|a: int| base <= a < base + bytes ==> {
        &&& #[trigger] st.smem.dom().contains(a)
        &&& !st.smem_unpublished_generic.dom().contains(a)
        &&& !st.smem_last_write.dom().contains(a)
        &&& st.smem_tma_sync.get(a) == Some((ctx.full_bar_addr(si), ep))
    })
}

/// Sum of `remaining_bytes` across all `pending_loads` targeting barrier `mb`.
pub open spec fn tc_pending_rem(loads: Seq<PendingTmaLoad>, mb: int) -> nat
    decreases loads.len(),
{
    if loads.len() == 0 {
        0nat
    } else {
        let last = loads.last();
        tc_pending_rem(loads.drop_last(), mb) + (if last.mbar_addr == mb { last.remaining_bytes } else { 0nat })
    }
}

/// Global 4D output coordinate for `(w, dh, k in 0..4096)` of `TmaStoreS2G`.
pub open spec fn tc_out_pos(ctx: TcCtaCtx, w: int, dh: int, k: int) -> Shape {
    seq![ctx.cta_batch(), ctx.cta_head(), ctx.q_cta_row0() + 64 * w + k / 64, 64 * dh + k % 64]
}

/// Exact normalized BF16 output requirement for cell `(i, d)` in `O` against `OpSpec`.
pub open spec fn tc_out_bf16_ok(ctx: TcCtaCtx, i: int, d: int, b: u16) -> bool {
    let full = tc_nd_row_samples(&ctx.s, &ctx.inp, &ctx.sp(), ctx.cta_batch(), ctx.cta_head(), i, d);
    let exact0 = full.fold(0, ctx.sp().seq_len as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    &&& Storage::Bf16.finite(b as int)
    &&& Cut::point(Storage::Bf16.decode(b as int)).sub(y).abs().le(Cut::point(real_dy(ctx.sp().abs_tol)))
}

} // verus!
