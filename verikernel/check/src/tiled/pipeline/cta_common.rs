//! Shared CTA ghost state, invariant predicates, vector-clock / ring collective
//! advance lemmas, output-coordinate bijection, and terminal CTA-family assembly
//! shared by both WGMMA (`cta_wgmma`) and MMA (`cta_mma`) pipeline verifiers.
use super::plan::*;
use super::ring_complete::*;
use super::ring_layout::*;
use super::ring_service::*;
use super::ring_state::*;
use super::ring_steps::*;
use super::ring_tma::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::dot_error::*;
use crate::tiled::pipeline_ring::*;
use crate::tiled::tc_step::TcKTileAccCtx;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::hardware::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::{ring, Cut};
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::set_lib::*;

pub use super::cta_terminal::*;

verus! {

/// Per-CTA ghost state tracking multi-stage ring, barrier init, per-thread
/// loop iteration, visible accumulator values/ideals, and epilogue stores.
pub ghost struct PipeGhost {
    pub phase: nat,
    pub k_col: nat,
    pub ta: TmaActive,
    pub rem_arrive: nat,
    pub col_end_vc: Seq<nat>,
    pub t_iter: Seq<nat>,
    pub t_arrived: Seq<bool>,
    pub acc_words: Seq<Seq<int>>,
    pub acc_ideals: Seq<Seq<Cut>>,
    pub acc_steps: Seq<Seq<nat>>,
    pub init_full: Set<nat>,
    pub init_empty: Set<nat>,
    pub init_fenced: bool,
    pub store_done: Seq<Set<nat>>,
    pub store_ev_idx: Seq<Map<nat, int>>,
}

/// Number of entries in `arr[0..n]` equal to `false`.
pub open spec fn count_unarrived(arr: Seq<bool>, n: nat) -> nat
    decreases n,
{
    if n == 0 {
        0nat
    } else {
        count_unarrived(arr, (n - 1) as nat) + if arr[(n - 1) as int] {
            0nat
        } else {
            1nat
        }
    }
}

pub proof fn lemma_count_unarrived_all_false(arr: Seq<bool>, n: nat)
    requires
        arr.len() >= n,
        forall|i: int| 0 <= i < n ==> !arr[i],
    ensures
        count_unarrived(arr, n) == n,
    decreases n,
{
    if n > 0 {
        lemma_count_unarrived_all_false(arr, (n - 1) as nat);
    }
}

pub proof fn lemma_count_unarrived_all_true(arr: Seq<bool>, n: nat)
    requires
        arr.len() >= n,
        forall|i: int| 0 <= i < n ==> arr[i],
    ensures
        count_unarrived(arr, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_count_unarrived_all_true(arr, (n - 1) as nat);
    }
}

pub proof fn lemma_count_unarrived_set_true(arr: Seq<bool>, n: nat, idx: int)
    requires
        arr.len() >= n,
        0 <= idx < n,
        !arr[idx],
    ensures
        count_unarrived(arr, n) > 0,
        count_unarrived(arr.update(idx, true), n) + 1 == count_unarrived(arr, n),
    decreases n,
{
    if idx == (n - 1) as int {
        lemma_count_unarrived_prefix_eq(arr.update(idx, true), arr, (n - 1) as nat);
    } else {
        lemma_count_unarrived_set_true(arr, (n - 1) as nat, idx);
    }
}

proof fn lemma_count_unarrived_prefix_eq(a: Seq<bool>, b: Seq<bool>, n: nat)
    requires
        a.len() >= n && b.len() >= n,
        forall|i: int| 0 <= i < n ==> a[i] == b[i],
    ensures
        count_unarrived(a, n) == count_unarrived(b, n),
    decreases n,
{
    if n > 0 {
        lemma_count_unarrived_prefix_eq(a, b, (n - 1) as nat);
    }
}

pub proof fn lemma_count_unarrived_bound(arr: Seq<bool>, n: nat, idx: int)
    requires
        arr.len() >= n,
        0 <= idx < n,
    ensures
        count_unarrived(arr, n) <= n,
        !arr[idx] ==> count_unarrived(arr, n) >= 1,
    decreases n,
{
    if n > 0 {
        if idx < (n - 1) as int {
            lemma_count_unarrived_bound(arr, (n - 1) as nat, idx);
        } else {
            lemma_count_unarrived_max(arr, (n - 1) as nat);
        }
    }
}

proof fn lemma_count_unarrived_max(arr: Seq<bool>, n: nat)
    requires
        arr.len() >= n,
    ensures
        count_unarrived(arr, n) <= n,
    decreases n,
{
    if n > 0 {
        lemma_count_unarrived_max(arr, (n - 1) as nat);
    }
}

/// Local `(row_in_tile, col_in_tile)` owned by local thread `lt` and accumulator `ai`.
pub open spec fn acc_local_coord(kind: PipelineKind, lt: int, ai: nat) -> (int, int) {
    let (dr, dc) = kind.acc_offset(ai);
    let warp = lt / 32;
    let lane = lt % 32;
    let quad = lane / 4;
    let pair = lane % 4;
    match kind {
        PipelineKind::WgmmaSs { .. } => (16 * warp + quad + dr, 2 * pair + dc),
        PipelineKind::MmaSync { .. } => (quad + dr, 2 * pair + dc),
    }
}

/// Global output tensor coordinate owned by `(ctx, lt, ai)`.
pub open spec fn acc_global_pos(
    rl: RingLayout,
    kind: PipelineKind,
    ctx0: ThreadContext,
    lt: int,
    ai: nat,
) -> Shape {
    let (r_loc, c_loc) = acc_local_coord(kind, lt, ai);
    let r = rl.m_axis.eval(ctx0) * (rl.tile_m as int) + r_loc;
    let c = rl.n_axis.eval(ctx0) * (rl.tile_n as int) + c_loc;
    match rl.batch_dim {
        None => seq![r, c],
        Some((ba, _)) => seq![ba.eval(ctx0), r, c],
    }
}

/// Batch prefix shape for CTA context `ctx0`.
pub open spec fn cta_batch_prefix(rl: RingLayout, ctx0: ThreadContext) -> Shape {
    match rl.batch_dim {
        None => Seq::empty(),
        Some((ba, _)) => seq![ba.eval(ctx0)],
    }
}

/// Deterministic scaled F32 word for epilogue `MulRnF32` (uniquely defined when finite).
pub open spec fn scaled_word_for(arch: TargetArch, w: int, scale_bits: Option<u32>) -> int {
    match scale_bits {
        None => w,
        Some(sb) => choose|y: int| mul_rn_f32(arch, w, sb as int) == ScalarResult::Finite(set![y]),
    }
}

/// Build `SymEvalCtx` for thread `t` from `PipeGhost`.
pub open spec fn thread_eval_ctx(
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    g: PipeGhost,
    t: int,
) -> SymEvalCtx {
    let n_acc = plan.kind.num_acc();
    let sw = Seq::new(
        n_acc,
        |i: int| scaled_word_for(l.target_arch, g.acc_words[t][i], plan.env.scale_bits),
    );
    let si = Seq::new(
        n_acc,
        |i: int|
            match plan.env.scale_bits {
                None => g.acc_ideals[t][i],
                Some(sb) => g.acc_ideals[t][i].mul(Cut::point(Storage::F32.decode(sb as int))),
            },
    );
    SymEvalCtx {
        iter: g.t_iter[t],
        tile_k: plan.rl.tile_k as nat,
        k_limit: plan.cs.k_dim.eval(inp) as nat,
        stages: plan.rl.stages as nat,
        acc_words: g.acc_words[t],
        acc_ideals: g.acc_ideals[t],
        acc_has_override: Seq::new(n_acc, |i: int| g.acc_steps[t][i] > 0),
        scale_bits: match plan.env.scale_bits {
            None => 0int,
            Some(sb) => sb as int,
        },
        scaled_words: sw,
        scaled_ideals: si,
    }
}

/// Pack `PipelinePlan` numerical error parameters into `TcKTileAccCtx`.
pub open spec fn plan_tc_acc_ctx(l: &CoreLaunch, plan: &PipelinePlan) -> TcKTileAccCtx {
    let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
    let scale_abs = match plan.cs.epilogue {
        EpilogueOp::Identity => verimath_model::CoreDy { m: 1, e: 0 },
        EpilogueOp::Scale { factor } => verimath_model::CoreDy {
            m: if factor.m < 0 {
                (-factor.m) as i128
            } else {
                factor.m
            },
            e: factor.e,
        },
    };
    TcKTileAccCtx {
        err: plan.err,
        arch: l.target_arch,
        bound_a: plan.cs.bound_lhs,
        bound_b: plan.cs.bound_rhs,
        out_dtype: plan.cs.out_dtype,
        k_max: plan.cs.k_dim.max_val(),
        abs_tol: plan.cs.abs_tol,
        has_scale,
        scale_abs,
    }
}

/// Numerical and ideal accuracy invariant on accumulator `(t, ai)` after `g.acc_steps[t][ai]` steps.
pub open spec fn acc_elem_ok(
    plan: &PipelinePlan,
    inp: &InputState,
    ctx0: ThreadContext,
    g: PipeGhost,
    t: int,
    ai: int,
) -> bool {
    let (r_loc, c_loc) = acc_local_coord(plan.kind, t, ai as nat);
    let row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
    let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
    let batch = cta_batch_prefix(plan.rl, ctx0);
    let st = g.acc_steps[t][ai];
    let exact_r = contraction_exact_real(
        inp,
        plan.cs.lhs_buf as int,
        plan.cs.rhs_buf as int,
        batch,
        row,
        col,
        16 * st,
    );
    let w = g.acc_words[t][ai];
    &&& st <= plan.err.steps_max as nat
    &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
    &&& g.acc_ideals[t][ai] == Cut::point(exact_r)
    &&& abs(exact_r) <= (st as real) * real_dy(plan.err.block_mag)
    &&& abs(Storage::F32.decode(w) - exact_r) <= (st as real) * real_dy(plan.err.eps_step)
}

/// (a) Every emitted memory event is either an allowed read or a tracked output store.
#[verifier::opaque]
pub open spec fn pipe_events_list_ok(
    s: &OpSpec,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let out_buf = plan.cs.out_buf;
    forall|t: int, i: int|
        0 <= t < n && 0 <= i < st.events[t].len() ==> {
            let e = #[trigger] st.events[t][i];
            &&& valid_event_data(e)
            &&& if !e.is_write {
                exists|rb: u32, rp: Shape|
                    rb != out_buf && readable_buffer(s, rb as int) && event_at(
                        s,
                        inp,
                        base,
                        e,
                        rb,
                        rp,
                    )
            } else {
                exists|ai: nat|
                    ai < num_acc && g.store_done[t].contains(ai)
                        && g.store_ev_idx[t].dom().contains(ai) && g.store_ev_idx[t][ai] == i
                        && event_at(
                        s,
                        inp,
                        base,
                        e,
                        out_buf,
                        acc_global_pos(plan.rl, plan.kind, ctx0, t, ai),
                    )
            }
        }
}

/// (b) Every completed output store matches exact specification tolerance & ideal provenance.
#[verifier::opaque]
pub open spec fn pipe_stores_ok(
    s: &OpSpec,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let out_buf = plan.cs.out_buf;
    let out_d = plan.cs.out_dtype;
    let k_full = plan.cs.k_dim.eval(inp) as nat;
    forall|t: int, ai: nat|
        0 <= t < n && ai < num_acc && #[trigger] g.store_done[t].contains(ai) ==> {
            let pos = acc_global_pos(plan.rl, plan.kind, ctx0, t, ai);
            let ga = cell_address(s, inp, base, out_buf, pos);
            let batch = cta_batch_prefix(plan.rl, ctx0);
            let (r_loc, c_loc) = acc_local_coord(plan.kind, t, ai);
            let row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
            let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
            let raw_cut = Cut::point(
                contraction_exact_real(
                    inp,
                    plan.cs.lhs_buf as int,
                    plan.cs.rhs_buf as int,
                    batch,
                    row,
                    col,
                    k_full,
                ),
            );
            let ideal_c = plan.cs.epilogue.apply_cut(raw_cut);
            let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
            &&& g.store_ev_idx[t].dom().contains(ai)
            &&& 0 <= g.store_ev_idx[t][ai] < st.events[t].len()
            &&& {
                let e = st.events[t][g.store_ev_idx[t][ai]];
                let bits = le_bytes_to_bits(e.bytes);
                &&& e.is_write
                &&& event_at(s, inp, base, e, out_buf, pos)
                &&& valid_event_data(e)
                &&& out_d.finite(bits)
                &&& (!s.numerics.require_finite || reference_finite_storable(out_d, ref_v))
                &&& match resolved_policy(s, out_buf as int) {
                    Some(pol) => value_within(&pol, out_d.decode(bits), ref_v),
                    None => false,
                }
                &&& st.global_ideal.get(ga) == Some(ideal_c)
                &&& quantity::agrees(ref_v, Some(ideal_c))
            }
        }
}

/// (c) Every `global_ideal` key in this CTA belongs to a completed output store of this CTA.
#[verifier::opaque]
pub open spec fn pipe_global_ideal_dom_ok(
    s: &OpSpec,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    let out_buf = plan.cs.out_buf;
    forall|a: int| #[trigger]
        st.global_ideal.dom().contains(a) ==> exists|t: int, ai: nat|
            0 <= t < n && ai < num_acc && g.store_done[t].contains(ai) && a == cell_address(
                s,
                inp,
                base,
                out_buf,
                acc_global_pos(plan.rl, plan.kind, ctx0, t, ai),
            )
}

/// (d) Ordered epilogue store tail invariant: writes appear strictly in `store_sites` order.
#[verifier::opaque]
pub open spec fn pipe_store_tail_ok(plan: &PipelinePlan, st: CtaState, g: PipeGhost) -> bool {
    let n = plan.rl.num_threads as nat;
    let num_acc = plan.kind.num_acc();
    forall|t: int|
        0 <= t < n ==> {
            let pc = (#[trigger] st.threads[t]).pc;
            if pc <= plan.loop_exit_pc {
                g.store_done[t] == Set::<nat>::empty()
            } else {
                &&& (forall|si: int|
                    0 <= si < num_acc ==> (g.store_done[t].contains(
                        plan.store_sites@[si].acc_idx as nat,
                    ) <==> (#[trigger] plan.store_sites@[si]).pc < pc))
                &&& (forall|si: int|
                    0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).pc < pc
                        ==> g.store_ev_idx[t][plan.store_sites@[si].acc_idx as nat] == (
                    st.events[t].len() as int) - stores_before(
                        plan.store_sites@,
                        num_acc as int,
                        pc,
                    ) + si)
            }
        }
}

/// Event & `global_ideal` summary invariant for one CTA (conjunction of 4 opaque clauses).
pub open spec fn pipe_events_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    &&& pipe_events_list_ok(s, inp, base, ctx0, plan, st, g)
    &&& pipe_stores_ok(s, inp, base, ctx0, plan, st, g)
    &&& pipe_global_ideal_dom_ok(s, inp, base, ctx0, plan, st, g)
    &&& pipe_store_tail_ok(plan, st, g)
}

/// Establish `pipe_events_ok` at CTA initial state (`events` empty, `global_ideal` empty, `pc == 0`).
pub proof fn lemma_pipe_events_empty(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
)
    requires
        st.events.len() == plan.rl.num_threads as nat,
        st.threads.len() == plan.rl.num_threads as nat,
        g.store_done.len() == plan.rl.num_threads as nat,
        st.global_ideal == Map::<int, Cut>::empty(),
        forall|t: int|
            0 <= t < plan.rl.num_threads as int ==> (#[trigger] st.events[t]).len() == 0
                && st.threads[t].pc <= plan.loop_exit_pc && g.store_done[t] == Set::<nat>::empty(),
    ensures
        pipe_events_ok(s, l, inp, base, ctx0, plan, st, g),
{
    reveal(pipe_events_list_ok);
    reveal(pipe_stores_ok);
    reveal(pipe_global_ideal_dom_ok);
    reveal(pipe_store_tail_ok);
    assert forall|t: int| 0 <= t < plan.rl.num_threads as int implies st.threads[t].pc
        <= plan.loop_exit_pc && g.store_done[t] == Set::<nat>::empty() by {
        let _ = st.events[t];
    }
}

/// Frame lemma for `pipe_events_ok` across any non-store, non-TMA-service transition.
pub proof fn lemma_pipe_events_frame(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
)
    requires
        pipe_events_ok(s, l, inp, base, ctx0, plan, pre, g),
        pre.threads.len() == plan.rl.num_threads as nat,
        post.threads.len() == plan.rl.num_threads as nat,
        plan.store_sites@.len() == plan.kind.num_acc(),
        post.events == pre.events,
        post.global_ideal == pre.global_ideal,
        g2.store_done == g.store_done,
        g2.store_ev_idx == g.store_ev_idx,
        forall|t: int|
            0 <= t < plan.rl.num_threads as int ==> {
                let pc1 = (#[trigger] pre.threads[t]).pc;
                let pc2 = post.threads[t].pc;
                (pc1 == pc2) || (pc1 <= plan.loop_exit_pc && pc2 <= plan.loop_exit_pc) || (pc1
                    == plan.loop_exit_pc && pc2 == plan.loop_exit_pc + 1 && (forall|si: int|
                    0 <= si < plan.kind.num_acc() ==> (#[trigger] plan.store_sites@[si]).pc
                        >= plan.loop_exit_pc + 1)) || (pc1 > plan.loop_exit_pc && pc2 == pc1 + 1
                    && (forall|si: int|
                    0 <= si < plan.kind.num_acc() ==> (#[trigger] plan.store_sites@[si]).pc != pc1)
                    && stores_before(plan.store_sites@, plan.kind.num_acc() as int, pc2)
                    == stores_before(plan.store_sites@, plan.kind.num_acc() as int, pc1))
            },
    ensures
        pipe_events_ok(s, l, inp, base, ctx0, plan, post, g2),
{
    reveal(pipe_events_list_ok);
    reveal(pipe_stores_ok);
    reveal(pipe_global_ideal_dom_ok);
    reveal(pipe_store_tail_ok);
    let num_acc = plan.kind.num_acc();
    assert forall|t: int| 0 <= t < plan.rl.num_threads as int implies {
        let pc = (#[trigger] post.threads[t]).pc;
        if pc <= plan.loop_exit_pc {
            g2.store_done[t] == Set::<nat>::empty()
        } else {
            &&& (forall|si: int|
                0 <= si < num_acc ==> (g2.store_done[t].contains(
                    plan.store_sites@[si].acc_idx as nat,
                ) <==> (#[trigger] plan.store_sites@[si]).pc < pc))
            &&& (forall|si: int|
                0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).pc < pc
                    ==> g2.store_ev_idx[t][plan.store_sites@[si].acc_idx as nat] == (
                post.events[t].len() as int) - stores_before(plan.store_sites@, num_acc as int, pc)
                    + si)
        }
    } by {
        let _ = pre.threads[t];
    }
}

/// Helper: exact number of `store_sites[0..k]` with `pc < cur_pc`.
pub open spec fn stores_before(sites: Seq<OutStoreSite>, k: int, cur_pc: nat) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        stores_before(sites, k - 1, cur_pc) + if (sites[k - 1].pc as nat) < cur_pc {
            1int
        } else {
            0int
        }
    }
}

pub proof fn lemma_stores_before_all(sites: Seq<OutStoreSite>, k: int, cur_pc: nat)
    requires
        0 <= k <= sites.len(),
        forall|i: int| 0 <= i < k ==> (#[trigger] sites[i]).pc < cur_pc,
    ensures
        stores_before(sites, k, cur_pc) == k,
    decreases k,
{
    if k > 0 {
        lemma_stores_before_all(sites, k - 1, cur_pc);
    }
}

pub proof fn lemma_stores_before_step(sites: Seq<OutStoreSite>, k: int, pc: nat, hit: Option<int>)
    requires
        0 <= k <= sites.len(),
        forall|i: int, j: int|
            0 <= i < j < k ==> (#[trigger] sites[i]).pc < (#[trigger] sites[j]).pc,
        match hit {
            None => forall|i: int| 0 <= i < k ==> (#[trigger] sites[i]).pc != pc,
            Some(idx) => 0 <= idx < k && sites[idx].pc == pc,
        },
    ensures
        match hit {
            None => stores_before(sites, k, pc + 1) == stores_before(sites, k, pc),
            Some(idx) => stores_before(sites, k, pc) == idx && stores_before(sites, k, pc + 1)
                == idx + 1,
        },
    decreases k,
{
    if k > 0 {
        match hit {
            None => {
                lemma_stores_before_step(sites, k - 1, pc, None);
            },
            Some(idx) => {
                if idx == k - 1 {
                    assert forall|i: int| 0 <= i < k - 1 implies (#[trigger] sites[i]).pc < pc by {
                        assert(sites[i].pc < sites[k - 1].pc);
                    }
                    lemma_stores_before_all(sites, k - 1, pc);
                    lemma_stores_before_all(sites, k - 1, pc + 1);
                } else {
                    assert(sites[k - 1].pc > sites[idx].pc);
                    lemma_stores_before_step(sites, k - 1, pc, Some(idx));
                }
            },
        }
    }
}

/// Helper: prove `plan.env.valid_at` for any `ec` given the already-established CTA context facts.
proof fn lemma_grid_ctx_valid_ec(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    ec: SymEvalCtx,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, ctx, mem),
        placement::general_admissible(l, place),
        (ctx.coords.tid_x as int) < (plan.rl.num_threads as int),
        (ctx.coords.lane_id as int) == (ctx.coords.tid_x as int) % 32,
        0 <= plan.rl.m_axis.eval(ctx) && (plan.rl.m_axis.eval(ctx) + 1) * (plan.rl.tile_m as int)
            <= plan.cs.m_dim.eval(inp),
        0 <= plan.rl.n_axis.eval(ctx) && (plan.rl.n_axis.eval(ctx) + 1) * (plan.rl.tile_n as int)
            <= plan.cs.n_dim.eval(inp),
        match plan.rl.batch_dim {
            None => true,
            Some((ba, bd)) => 0 <= ba.eval(ctx) < bd.eval(inp),
        },
        ec.stages == plan.rl.stages as nat && ec.tile_k == plan.rl.tile_k as nat && ec.k_limit
            == plan.cs.k_dim.eval(inp) as nat && ec.iter * ec.tile_k <= ec.k_limit,
        match plan.env.scale_bits {
            None => true,
            Some(sb) => ec.scale_bits == sb as int && ec.scaled_words.len() == ec.acc_words.len()
                && ec.scaled_ideals.len() == ec.acc_ideals.len() && (forall|i: int|
                0 <= i < ec.acc_words.len() ==> {
                    let w = #[trigger] ec.acc_words[i];
                    let y = ec.scaled_words[i];
                    &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
                    &&& 0 <= y < 4294967296 && Storage::F32.finite(y)
                    &&& mul_rn_f32(ctx.target_arch, w, sb as int) == ScalarResult::Finite(set![y])
                    &&& ec.scaled_ideals[i] == ec.acc_ideals[i].mul(
                        Cut::point(Storage::F32.decode(sb as int)),
                    )
                }),
        },
    ensures
        plan.env.valid_at(s, l, inp, place, ctx, ec),
{
    reveal(PipelinePlan::geo_valid);
    assert(input_valid(s, inp) && parameters_valid(s, l)) by {
        reveal(binding);
    }
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, plan.rl);
    assert(plan.env.m_dim is Sym || plan.env.n_dim is Sym || plan.env.k_dim is Sym
        || matches!(plan.env.batch_dim, Some((_, DimSource::Sym { .. }))) ==> s.domain.dims@.len()
        > 0);
    assert(buffer_interval(s, l, inp, ctx, plan.env.out_buf)) by {
        reveal(binding);
        assert(plan.env.out_buf < s.domain.buffers@.len());
    }
    assert(size(buffer_shape(s, inp, plan.env.out_buf as int)) as int == (match plan.rl.batch_dim {
        None => 1int,
        Some((_, bd)) => bd.eval(inp),
    }) * plan.cs.m_dim.eval(inp) * plan.cs.n_dim.eval(inp)) by {
        reveal_with_fuel(size, 4);
        let m = plan.cs.m_dim.eval(inp);
        let n = plan.cs.n_dim.eval(inp);
        let sh = buffer_shape(s, inp, plan.env.out_buf as int);
        match plan.rl.batch_dim {
            None => {
                assert(sh =~= seq![m, n]);
                assert(sh.skip(1) =~= seq![n]);
                assert(sh.skip(1).skip(1) =~= Seq::<int>::empty());
                assert(size(sh) == (m as nat) * ((n as nat) * 1nat));
                assert(((m as nat) * ((n as nat) * 1nat)) as int == 1int * m * n)
                    by (nonlinear_arith)
                    requires
                        m >= 0 && n >= 0,
                ;
            },
            Some((_, bd)) => {
                let bv = bd.eval(inp);
                assert(sh =~= seq![bv, m, n]);
                assert(sh.skip(1) =~= seq![m, n]);
                assert(sh.skip(1).skip(1) =~= seq![n]);
                assert(sh.skip(1).skip(1).skip(1) =~= Seq::<int>::empty());
                assert(size(sh) == (bv as nat) * ((m as nat) * ((n as nat) * 1nat)));
                assert(((bv as nat) * ((m as nat) * ((n as nat) * 1nat))) as int == bv * m * n)
                    by (nonlinear_arith)
                    requires
                        bv >= 0 && m >= 0 && n >= 0,
                ;
            },
        }
    }
    assert(plan.env.out_elem_bytes as int == element::width(
        buffer_dtype_at(s, plan.env.out_buf as int),
    ) as int);
    assert forall|i: int| 0 <= i < l.params@.len() implies match #[trigger] l.params@[i].kind {
        CoreParamKind::Ptr { buf_id } => ctx.params_u64.dom().contains(buf_id),
        CoreParamKind::ScalarDim { dim_id } => ctx.params_u32.dom().contains(i as u32) && (
        ctx.params_u32[i as u32] as int) == scalar_dim_param_value(s, inp, dim_id),
        CoreParamKind::TensorMap { .. } => ctx.params_u64.dom().contains(i as u32),
        CoreParamKind::PeerPtrTable { .. } => false,
    } by {
        reveal(binding);
        reveal(parameters_valid);
        let _ = l.params@[i];
    }
    assert forall|rid: u32|
        match #[trigger] placement::general_binding(l, place, rid) {
            Some(r) => (r.base as int) + (r.bytes as int) <= 4294967296,
            None => true,
        } by {
        match placement::general_binding(l, place, rid) {
            Some(r) => {
                let i = choose|i: int| placement::names(l.shared_regions@, rid, i);
                let _ = place.offsets[i];
            },
            None => {},
        }
    }
    assert(match placement::general_binding(l, place, plan.rl.arena_region) {
        Some(r) => (r.base as int) % 128 == 0 && (plan.rl.slot_stride as int) % 128 == 0 && (
        plan.rl.stages as int) * (plan.rl.slot_stride as int) <= (r.bytes as int) && (
        r.bytes as int) <= 1048576,
        None => false,
    }) by {
        let i = choose|i: int|
            placement::names(l.shared_regions@, plan.rl.arena_region, i) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) >= (plan.rl.stages as nat) * (plan.rl.slot_stride as nat) && placement::region_bytes(
                l,
                l.shared_regions@[i],
            ) <= 1048576 && (l.shared_regions@[i].align_bytes as int) % 128 == 0;
        let r = placement::general_binding(l, place, plan.rl.arena_region)->Some_0;
        let al = l.shared_regions@[i].align_bytes as int;
        reveal(placement::general_shared);
        let j = choose|j: int| placement::names(l.shared_regions@, plan.rl.arena_region, j);
        let _ = l.shared_regions@[i];
        let _ = l.shared_regions@[j];
        assert(j == i);
        let _ = place.offsets[i];
        lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
        assert(plan.rl.a_bytes > 0 && plan.rl.slot_stride >= plan.rl.a_bytes) by (nonlinear_arith)
            requires
                plan.rl.a_bytes == 2 * plan.rl.tile_m * plan.rl.tile_k,
                plan.rl.tile_m >= 16 && plan.rl.tile_k >= 16,
                plan.rl.a_off + plan.rl.a_bytes <= plan.rl.b_off && plan.rl.b_off + plan.rl.b_bytes
                    <= plan.rl.slot_stride,
        ;
        lemma_fundamental_div_mod(plan.rl.slot_stride as int, 128);
        assert(plan.rl.slot_stride >= 128) by (nonlinear_arith)
            requires
                plan.rl.slot_stride > 0,
                (plan.rl.slot_stride as int) == 128 * ((plan.rl.slot_stride as int) / 128),
        ;
        assert(r.bytes >= (plan.rl.stages as nat) * (plan.rl.slot_stride as nat) && plan.rl.stages
            >= 2 && plan.rl.slot_stride >= 128 && r.bytes > 0) by (nonlinear_arith)
            requires
                r.bytes >= (plan.rl.stages as nat) * (plan.rl.slot_stride as nat),
                plan.rl.stages >= 2,
                plan.rl.slot_stride >= 128,
        ;
        assert((place.origin as int) + (place.offsets[i] as int) < 4294967296 && (r.base as int)
            == (place.origin as int) + (place.offsets[i] as int));
        assert(al > 0 && al % 128 == 0 && (r.base as int) % al == 0);
        lemma_fundamental_div_mod(r.base as int, al);
        lemma_fundamental_div_mod(al, 128);
        let q1 = (r.base as int) / al;
        let q2 = al / 128;
        assert((r.base as int) == 128 * (q1 * q2)) by (nonlinear_arith)
            requires
                r.base as int == al * q1,
                al == 128 * q2,
        ;
        lemma_fundamental_div_mod_converse(r.base as int, 128, q1 * q2, 0);
    }
}

/// Shared structural proof: `grid_contexts` produces valid `SymEnv` & `binding` for every CTA `c` and thread `lt`.
pub proof fn lemma_grid_ctx_env_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    lt: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        0 <= lt < plan.rl.num_threads as int,
    ensures
        ({
            let contexts = grid_contexts(l, inp, base, choices);
            let members = cta_members(l, contexts, c);
            let place = (svc.placements)(c);
            let ctx = members[lt];
            let gx = grid_extent_at(l, inp, 0) as int;
            let gy = grid_extent_at(l, inp, 1) as int;
            let gz = grid_extent_at(l, inp, 2) as int;
            &&& contexts.len() == grid_threads(l, inp) > 0
            &&& members.len() == plan.rl.num_threads as nat
            &&& placement::general_admissible(l, place)
            &&& binding(s, l, inp, ctx, mem)
            &&& ctx.params_u64 == base.params_u64 && ctx.params_u32 == base.params_u32
            &&& ctx.target_arch == l.target_arch
            &&& ctx.coords.tid_x as int == lt && ctx.coords.tid_y == 0 && ctx.coords.tid_z == 0
            &&& ctx.coords.lane_id as int == lt % 32
            &&& ctx.coords.cta_x == members[0].coords.cta_x
            &&& ctx.coords.cta_y == members[0].coords.cta_y
            &&& ctx.coords.cta_z == members[0].coords.cta_z
            &&& ctx.coords.cta_x as int == c % gx
            &&& ctx.coords.cta_y as int == (c / gx) % gy
            &&& ctx.coords.cta_z as int == c / (gx * gy)
            &&& 0 <= ctx.coords.cta_x < gx && 0 <= ctx.coords.cta_y < gy && 0 <= ctx.coords.cta_z
                < gz
            &&& 0 <= plan.rl.m_axis.eval(ctx) && (plan.rl.m_axis.eval(ctx) + 1) * (
            plan.rl.tile_m as int) <= plan.cs.m_dim.eval(inp)
            &&& 0 <= plan.rl.n_axis.eval(ctx) && (plan.rl.n_axis.eval(ctx) + 1) * (
            plan.rl.tile_n as int) <= plan.cs.n_dim.eval(inp)
            &&& match plan.rl.batch_dim {
                None => true,
                Some((ba, bd)) => 0 <= ba.eval(ctx) < bd.eval(inp),
            }
            &&& (forall|ec: SymEvalCtx|
                ec.stages == plan.rl.stages as nat && ec.tile_k == plan.rl.tile_k as nat
                    && ec.k_limit == plan.cs.k_dim.eval(inp) as nat && ec.iter * ec.tile_k
                    <= ec.k_limit && match plan.env.scale_bits {
                    None => true,
                    Some(sb) => ec.scale_bits == sb as int && ec.scaled_words.len()
                        == ec.acc_words.len() && ec.scaled_ideals.len() == ec.acc_ideals.len() && (
                    forall|i: int|
                        0 <= i < ec.acc_words.len() ==> {
                            let w = #[trigger] ec.acc_words[i];
                            let y = ec.scaled_words[i];
                            &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
                            &&& 0 <= y < 4294967296 && Storage::F32.finite(y)
                            &&& mul_rn_f32(ctx.target_arch, w, sb as int) == ScalarResult::Finite(
                                set![y],
                            )
                            &&& ec.scaled_ideals[i] == ec.acc_ideals[i].mul(
                                Cut::point(Storage::F32.decode(sb as int)),
                            )
                        }),
                } ==> #[trigger] plan.env.valid_at(s, l, inp, place, ctx, ec))
        }),
{
    reveal(PipelinePlan::geo_valid);
    reveal(grid_geometry);
    assert(input_valid(s, inp)) by {
        reveal(binding);
    }
    let contexts = grid_contexts(l, inp, base, choices);
    let b = block_threads(l) as int;
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let gz = grid_extent_at(l, inp, 2) as int;
    let place = (svc.placements)(c);
    assert(b == plan.rl.num_threads as int && l.block[0] as int == b && l.block[1] == 1
        && l.block[2] == 1) by {
        assert(b == (l.block[0] as int) * (l.block[1] as int) * (l.block[2] as int));
        assert(l.block[0] >= 1 && l.block[1] >= 1 && l.block[2] >= 1);
    }
    assert(gx >= 1 && gy >= 1 && gz >= 1);
    assert(grid_ctas(l, inp) as int == gx * gy * gz);
    let t = c * b + lt;
    assert(0 <= t < grid_threads(l, inp) as int) by (nonlinear_arith)
        requires
            0 <= c < grid_ctas(l, inp) as int && 0 <= lt < b && b > 0,
            grid_threads(l, inp) as int == (grid_ctas(l, inp) as int) * b,
            t == c * b + lt,
    ;
    lemma_fundamental_div_mod_converse(t, b, c, lt);
    lemma_small_mod(lt as nat, b as nat);
    lemma_basic_div(lt, b);
    lemma_mod_bound(c, gx);
    lemma_mod_bound(c / gx, gy);
    assert(c / (gx * gy) < gz) by {
        lemma_fundamental_div_mod(c, gx * gy);
        assert(gx * gy > 0) by (nonlinear_arith)
            requires
                gx >= 1 && gy >= 1,
        ;
        assert(c < (gx * gy) * gz) by (nonlinear_arith)
            requires
                c < gx * gy * gz,
        ;
        lemma_mod_bound(c, gx * gy);
        assert(c / (gx * gy) < gz) by (nonlinear_arith)
            requires
                c == (gx * gy) * (c / (gx * gy)) + c % (gx * gy),
                0 <= c % (gx * gy),
                c < (gx * gy) * gz,
                gx * gy > 0,
        ;
    }
    assert(0 <= c * b && c * b + b <= grid_threads(l, inp) as int) by (nonlinear_arith)
        requires
            0 <= c < grid_ctas(l, inp) as int && b > 0,
            grid_threads(l, inp) as int == (grid_ctas(l, inp) as int) * b,
    ;
    let ctx = contexts[t];
    assert(ctx == cta_members(l, contexts, c)[lt]);
    assert(cta_members(l, contexts, c)[0] == contexts[c * b]);
    lemma_fundamental_div_mod_converse(c * b, b, c, 0);
    assert(ctx.coords.cta_x as int == c % gx && ctx.coords.cta_y as int == (c / gx) % gy
        && ctx.coords.cta_z as int == c / (gx * gy));
    assert(ctx.coords.cta_x == cta_members(l, contexts, c)[0].coords.cta_x && ctx.coords.cta_y
        == cta_members(l, contexts, c)[0].coords.cta_y && ctx.coords.cta_z == cta_members(
        l,
        contexts,
        c,
    )[0].coords.cta_z);
    assert(binding(s, l, inp, ctx, mem)) by {
        reveal(binding);
        assert(ctx.params_u64 == base.params_u64 && ctx.params_u32 == base.params_u32);
        assert forall|bi: u32| bi < s.domain.buffers@.len() implies #[trigger] buffer_interval(
            s,
            l,
            inp,
            ctx,
            bi,
        ) by {
            assert(buffer_interval(s, l, inp, base, bi));
        }
        assert forall|bi: u32, pos: Shape| #[trigger]
            cell(s, inp, bi, pos) && readable_buffer(s, bi as int) implies {
            let d = buffer_dtype_at(s, bi as int);
            let a = cell_address(s, inp, ctx, bi, pos);
            &&& spec_bytes_initialized(mem, a, element::width(d))
            &&& element::load(d, mem, a) == old_bits(inp, bi as int, pos)
        } by {
            assert(cell_address(s, inp, ctx, bi, pos) == cell_address(s, inp, base, bi, pos));
        }
    }
    assert(0 <= plan.rl.m_axis.eval(ctx) && (plan.rl.m_axis.eval(ctx) + 1) * (plan.rl.tile_m as int)
        <= plan.cs.m_dim.eval(inp)) by {
        let gm = spec_eval_dim_expr(
            match plan.rl.m_axis {
                GridAxis::X => l.grid[0],
                GridAxis::Y => l.grid[1],
                GridAxis::Z => l.grid[2],
            },
            inp.dims,
        );
        let mv = plan.rl.m_axis.eval(ctx);
        assert(0 <= mv < gm && gm * (plan.rl.tile_m as int) == plan.cs.m_dim.eval(inp));
        assert((mv + 1) * (plan.rl.tile_m as int) <= gm * (plan.rl.tile_m as int))
            by (nonlinear_arith)
            requires
                mv + 1 <= gm,
                plan.rl.tile_m > 0,
        ;
    }
    assert(0 <= plan.rl.n_axis.eval(ctx) && (plan.rl.n_axis.eval(ctx) + 1) * (plan.rl.tile_n as int)
        <= plan.cs.n_dim.eval(inp)) by {
        let gn = spec_eval_dim_expr(
            match plan.rl.n_axis {
                GridAxis::X => l.grid[0],
                GridAxis::Y => l.grid[1],
                GridAxis::Z => l.grid[2],
            },
            inp.dims,
        );
        let nv = plan.rl.n_axis.eval(ctx);
        assert(0 <= nv < gn && gn * (plan.rl.tile_n as int) == plan.cs.n_dim.eval(inp));
        assert((nv + 1) * (plan.rl.tile_n as int) <= gn * (plan.rl.tile_n as int))
            by (nonlinear_arith)
            requires
                nv + 1 <= gn,
                plan.rl.tile_n > 0,
        ;
    }
    assert(match plan.rl.batch_dim {
        None => true,
        Some((ba, bd)) => 0 <= ba.eval(ctx) < bd.eval(inp),
    }) by {
        match plan.rl.batch_dim {
            None => {},
            Some((ba, _)) => {
                let gb = spec_eval_dim_expr(
                    match ba {
                        GridAxis::X => l.grid[0],
                        GridAxis::Y => l.grid[1],
                        GridAxis::Z => l.grid[2],
                    },
                    inp.dims,
                );
                assert(0 <= ba.eval(ctx) < gb);
            },
        }
    }
    assert forall|ec: SymEvalCtx|
        ec.stages == plan.rl.stages as nat && ec.tile_k == plan.rl.tile_k as nat && ec.k_limit
            == plan.cs.k_dim.eval(inp) as nat && ec.iter * ec.tile_k <= ec.k_limit
            && match plan.env.scale_bits {
            None => true,
            Some(sb) => ec.scale_bits == sb as int && ec.scaled_words.len() == ec.acc_words.len()
                && ec.scaled_ideals.len() == ec.acc_ideals.len() && (forall|i: int|
                0 <= i < ec.acc_words.len() ==> {
                    let w = #[trigger] ec.acc_words[i];
                    let y = ec.scaled_words[i];
                    &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
                    &&& 0 <= y < 4294967296 && Storage::F32.finite(y)
                    &&& mul_rn_f32(ctx.target_arch, w, sb as int) == ScalarResult::Finite(set![y])
                    &&& ec.scaled_ideals[i] == ec.acc_ideals[i].mul(
                        Cut::point(Storage::F32.decode(sb as int)),
                    )
                }),
        } implies #[trigger] plan.env.valid_at(s, l, inp, place, ctx, ec) by {
        lemma_grid_ctx_valid_ec(s, p, l, inp, place, ctx, mem, plan, ec);
    }
}

/// Advance the multi-stage ring collective counter `k_col -> k_col + 1` while recording
/// 16B shared-memory read rows on `slot_a(s_cur) U slot_b(s_cur)` at leader clock `clk_after`.
/// Shared by WGMMA (`WgmmaWaitGroup(0)`) AND MMA (first `LdMatrixX4B16` of iteration `k_col`).
pub proof fn lemma_ring_advance_col(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    col_end_vc: Seq<nat>,
    pre: CtaState,
    post: CtaState,
    rows: Set<int>,
    vc_after: Seq<nat>,
    clk_after: nat,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        k_col < num_iters,
        tma_active_done(ta),
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            0,
            col_end_vc,
            pre,
        ),
        cta_state_shapes(post, rl.num_threads as nat),
        pre.barriers[full_bar_addr(l, place, rl, k_col % (rl.stages as nat))].observed,
        ({
            let s_cur = k_col % (rl.stages as nat);
            let sa = slot_a_addr(l, place, rl, s_cur);
            let sb = slot_b_addr(l, place, rl, s_cur);
            &&& (forall|a: int|
                (sa <= a < sa + rl.a_bytes || sb <= a < sb + rl.b_bytes)
                    ==> !pre.smem_last_reads.dom().contains(a))
            &&& (forall|r: int| #[trigger]
                rows.contains(r) ==> (sa <= r && r + 16 <= sa + rl.a_bytes) || (sb <= r && r + 16
                    <= sb + rl.b_bytes))
        }),
        vc_after.len() == rl.num_threads as nat && vc_after[0] == clk_after,
        post.pending_loads == pre.pending_loads,
        post.pending_stores == pre.pending_stores,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write,
        post.smem_tma_sync == pre.smem_tma_sync,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_reads == record_smem_reads_rows(pre.smem_last_reads, rows, 0nat, clk_after),
        post.barriers == pre.barriers,
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma,
        forall|u: int, r: int|
            0 <= u < rl.num_threads as int && 0 <= r < rl.num_threads as int ==> post.vclock[u][r]
                >= pre.vclock[u][r],
    ensures
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            num_iters,
            k_col + 1,
            tma_active_idle(),
            rl.num_threads as nat,
            vc_after,
            post,
        ),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let n = rl.num_threads as nat;
    let s_cur = k_col % stgs;
    let lap = k_col / stgs;
    lemma_mod_bound(k_col as int, stgs as int);
    lemma_slot_laps_step(k_col, stgs, s_cur);
    lemma_cur_ne_prev_slot(k_col + 1, stgs);
    assert(forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len() == n)
        by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post);
    assert(ring_full_bars(l, place, rl, num_iters, k_col + 1, tma_active_idle(), post)) by {
        reveal(ring_full_bars);
        assert forall|si: nat| si < stgs implies slot_laps_done(k_col + 1, stgs, si) == (if si
            == s_cur {
            slot_laps_done(k_col, stgs, si) + 1
        } else {
            slot_laps_done(k_col, stgs, si)
        }) by {
            lemma_slot_laps_step(k_col, stgs, si);
        }
    }
    assert(ring_empty_bars(l, place, rl, num_iters, k_col + 1, tma_active_idle(), n, post)) by {
        reveal(ring_empty_bars);
        assert forall|si: nat| si < stgs implies slot_laps_done(k_col + 1, stgs, si) == (if si
            == s_cur {
            slot_laps_done(k_col, stgs, si) + 1
        } else {
            slot_laps_done(k_col, stgs, si)
        }) by {
            lemma_slot_laps_step(k_col, stgs, si);
        }
    }
    assert(ring_active_tiles(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        rl,
        num_iters,
        k_col + 1,
        tma_active_idle(),
        post,
    )) by {
        reveal(ring_active_tiles);
    }
    assert(ring_slot_tracking(
        l,
        place,
        rl,
        num_iters,
        k_col + 1,
        tma_active_idle(),
        n,
        vc_after,
        post,
    )) by {
        reveal(ring_slot_tracking);
        let sa = slot_a_addr(l, place, rl, s_cur);
        let sb = slot_b_addr(l, place, rl, s_cur);
        assert forall|si: nat, a: int|
            #![trigger post.smem_tma_sync.dom().contains(a), slot_a_addr(l, place, rl, si)]
            #![trigger post.smem_last_reads.dom().contains(a), slot_a_addr(l, place, rl, si)]
            si < stgs && (slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
            rl.a_bytes as int) || slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si)
                + (rl.b_bytes as int)) implies {
            let done = slot_laps_done(k_col + 1, stgs, si);
            &&& (post.smem_tma_sync.dom().contains(a) ==> {
                let (mb, ep) = post.smem_tma_sync[a];
                mb == full_bar_addr(l, place, rl, si) && ep < done
            })
            &&& (done == 0 ==> !post.smem_tma_sync.dom().contains(a)
                && !post.smem_last_reads.dom().contains(a))
            &&& (post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
                post.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && if si == s_cur {
                    post.smem_last_reads[a][r] <= vc_after[r as int]
                } else {
                    done > 0 && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                        empty_bar_addr(l, place, rl, si),
                        (done - 1) as nat,
                    )][r as int]
                })
        } by {
            lemma_slot_laps_step(k_col, stgs, si);
            if si == s_cur {
                if post.smem_last_reads.dom().contains(a) {
                    assert(!pre.smem_last_reads.dom().contains(a));
                    assert(post.smem_last_reads[a] == Map::<nat, nat>::empty().insert(
                        0nat,
                        clk_after,
                    ));
                }
            } else {
                lemma_slot_spans_disjoint(s, l, cs, place, rl, si, s_cur);
                assert(!byte_in_rows16(rows, a)) by {
                    if exists|r: int| rows.contains(r) && r <= a < r + 16 {
                        let r = choose|r: int| rows.contains(r) && r <= a < r + 16;
                        assert((sa <= a < sa + rl.a_bytes) || (sb <= a < sb + rl.b_bytes));
                    }
                }
                assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a));
            }
        }
    }
}

/// Record additional 16B shared-memory read rows on the just-advanced slot `(k_col - 1) % S`
/// while advancing `col_end_vc -> vc_after` monotonically (used by subsequent MMA `LdMatrix` ops).
pub proof fn lemma_ring_record_extra_reads(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    col_end_vc: Seq<nat>,
    pre: CtaState,
    post: CtaState,
    rows: Set<int>,
    vc_after: Seq<nat>,
    clk_after: nat,
)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        0 < k_col <= num_iters,
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            num_iters,
            k_col,
            tma_active_idle(),
            rl.num_threads as nat,
            col_end_vc,
            pre,
        ),
        cta_state_shapes(post, rl.num_threads as nat),
        ({
            let s_prev = ((k_col - 1) as nat) % (rl.stages as nat);
            let sa = slot_a_addr(l, place, rl, s_prev);
            let sb = slot_b_addr(l, place, rl, s_prev);
            forall|r: int| #[trigger]
                rows.contains(r) ==> (sa <= r && r + 16 <= sa + rl.a_bytes) || (sb <= r && r + 16
                    <= sb + rl.b_bytes)
        }),
        vc_after.len() == rl.num_threads as nat && vc_after[0] == clk_after,
        forall|u: int| 0 <= u < rl.num_threads as int ==> vc_after[u] >= col_end_vc[u],
        post.pending_loads == pre.pending_loads,
        post.pending_stores == pre.pending_stores,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write,
        post.smem_tma_sync == pre.smem_tma_sync,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_reads == record_smem_reads_rows(pre.smem_last_reads, rows, 0nat, clk_after),
        post.barriers == pre.barriers,
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma,
        forall|u: int, r: int|
            0 <= u < rl.num_threads as int && 0 <= r < rl.num_threads as int ==> post.vclock[u][r]
                >= pre.vclock[u][r],
    ensures
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            num_iters,
            k_col,
            tma_active_idle(),
            rl.num_threads as nat,
            vc_after,
            post,
        ),
{
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    let stgs = rl.stages as nat;
    let n = rl.num_threads as nat;
    let kp = (k_col - 1) as nat;
    let s_prev = kp % stgs;
    lemma_mod_bound(kp as int, stgs as int);
    lemma_slot_laps_step(kp, stgs, s_prev);
    assert(forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len() == n)
        by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post);
    lemma_ring_full_bars_frame(l, place, rl, num_iters, k_col, tma_active_idle(), pre, post);
    lemma_ring_empty_bars_frame(l, place, rl, num_iters, k_col, tma_active_idle(), n, pre, post);
    assert(ring_active_tiles(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        rl,
        num_iters,
        k_col,
        tma_active_idle(),
        post,
    )) by {
        reveal(ring_active_tiles);
    }
    assert(ring_slot_tracking(l, place, rl, num_iters, k_col, tma_active_idle(), n, vc_after, post))
        by {
        reveal(ring_slot_tracking);
        let sa = slot_a_addr(l, place, rl, s_prev);
        let sb = slot_b_addr(l, place, rl, s_prev);
        assert forall|si: nat, a: int|
            #![trigger post.smem_tma_sync.dom().contains(a), slot_a_addr(l, place, rl, si)]
            #![trigger post.smem_last_reads.dom().contains(a), slot_a_addr(l, place, rl, si)]
            si < stgs && (slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
            rl.a_bytes as int) || slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si)
                + (rl.b_bytes as int)) implies {
            let done = slot_laps_done(k_col, stgs, si);
            &&& (post.smem_tma_sync.dom().contains(a) ==> {
                let (mb, ep) = post.smem_tma_sync[a];
                mb == full_bar_addr(l, place, rl, si) && ep < done
            })
            &&& (done == 0 ==> !post.smem_tma_sync.dom().contains(a)
                && !post.smem_last_reads.dom().contains(a))
            &&& (post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
                post.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && if si == s_prev {
                    post.smem_last_reads[a][r] <= vc_after[r as int]
                } else {
                    done > 0 && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                        empty_bar_addr(l, place, rl, si),
                        (done - 1) as nat,
                    )][r as int]
                })
        } by {
            if si == s_prev {
                if post.smem_last_reads.dom().contains(a) {
                    assert forall|r: nat| #[trigger]
                        post.smem_last_reads[a].dom().contains(r) implies (r as int) < n
                        && post.smem_last_reads[a][r] <= vc_after[r as int] by {
                        if byte_in_rows16(rows, a) && r == 0 {
                            if pre.smem_last_reads.dom().contains(a)
                                && pre.smem_last_reads[a].dom().contains(0nat) {
                                assert(pre.smem_last_reads[a][0nat] <= col_end_vc[0]
                                    <= vc_after[0]);
                            }
                        } else {
                            assert(pre.smem_last_reads.dom().contains(a)
                                && pre.smem_last_reads[a].dom().contains(r));
                            assert(pre.smem_last_reads[a][r] <= col_end_vc[r as int]
                                <= vc_after[r as int]);
                        }
                    }
                }
            } else {
                lemma_slot_spans_disjoint(s, l, cs, place, rl, si, s_prev);
                assert(!byte_in_rows16(rows, a)) by {
                    if exists|r: int| rows.contains(r) && r <= a < r + 16 {
                        let r = choose|r: int| rows.contains(r) && r <= a < r + 16;
                        assert((sa <= a < sa + rl.a_bytes) || (sb <= a < sb + rl.b_bytes));
                    }
                }
                assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a));
            }
        }
    }
}

} // verus!
