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
use verikernel_model::satisfaction::kernel_lines;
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
        count_unarrived(arr, (n - 1) as nat) + if arr[(n - 1) as int] { 0nat } else { 1nat }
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
        Some(sb) => choose|y: int|
            mul_rn_f32(arch, w, sb as int) == ScalarResult::Finite(set![y]),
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
                    0 <= si < num_acc ==> (
                        g.store_done[t].contains(plan.store_sites@[si].acc_idx as nat) <==> (
                            #[trigger] plan.store_sites@[si]
                        ).pc < pc
                    ))
                &&& (forall|si: int|
                    0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).pc < pc ==>
                        g.store_ev_idx[t][plan.store_sites@[si].acc_idx as nat]
                            == (st.events[t].len() as int) - stores_before(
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
                && st.threads[t].pc <= plan.loop_exit_pc && g.store_done[t]
                == Set::<nat>::empty(),
    ensures
        pipe_events_ok(s, l, inp, base, ctx0, plan, st, g),
{
    reveal(pipe_events_list_ok);
    reveal(pipe_stores_ok);
    reveal(pipe_global_ideal_dom_ok);
    reveal(pipe_store_tail_ok);
    assert forall|t: int| 0 <= t < plan.rl.num_threads as int implies
        st.threads[t].pc <= plan.loop_exit_pc && g.store_done[t] == Set::<nat>::empty()
    by {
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
                (pc1 == pc2)
                    || (pc1 <= plan.loop_exit_pc && pc2 <= plan.loop_exit_pc)
                    || (pc1 == plan.loop_exit_pc && pc2 == plan.loop_exit_pc + 1 && (forall|si: int|
                        0 <= si < plan.kind.num_acc() ==> (#[trigger] plan.store_sites@[si]).pc
                            >= plan.loop_exit_pc + 1))
                    || (pc1 > plan.loop_exit_pc && pc2 == pc1 + 1 && (forall|si: int|
                        0 <= si < plan.kind.num_acc() ==> (#[trigger] plan.store_sites@[si]).pc
                            != pc1) && stores_before(
                        plan.store_sites@,
                        plan.kind.num_acc() as int,
                        pc2,
                    ) == stores_before(plan.store_sites@, plan.kind.num_acc() as int, pc1))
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
                0 <= si < num_acc ==> (
                    g2.store_done[t].contains(plan.store_sites@[si].acc_idx as nat) <==> (
                        #[trigger] plan.store_sites@[si]
                    ).pc < pc
                ))
            &&& (forall|si: int|
                0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).pc < pc ==>
                    g2.store_ev_idx[t][plan.store_sites@[si].acc_idx as nat]
                        == (post.events[t].len() as int) - stores_before(
                        plan.store_sites@,
                        num_acc as int,
                        pc,
                    ) + si)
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
        stores_before(sites, k - 1, cur_pc) + if (sites[k - 1].pc as nat) < cur_pc { 1int } else {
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

pub proof fn lemma_stores_before_step(
    sites: Seq<OutStoreSite>,
    k: int,
    pc: nat,
    hit: Option<int>,
)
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
        ec.stages == plan.rl.stages as nat && ec.tile_k == plan.rl.tile_k as nat
            && ec.k_limit == plan.cs.k_dim.eval(inp) as nat && ec.iter * ec.tile_k <= ec.k_limit,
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
        || matches!(plan.env.batch_dim, Some((_, DimSource::Sym { .. })))
        ==> s.domain.dims@.len() > 0);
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
    assert(plan.env.out_elem_bytes as int == element::width(buffer_dtype_at(
        s,
        plan.env.out_buf as int,
    )) as int);
    assert forall|i: int| 0 <= i < l.params@.len() implies match #[trigger] l.params@[i].kind {
        CoreParamKind::Ptr { buf_id } => ctx.params_u64.dom().contains(buf_id),
        CoreParamKind::ScalarDim { dim_id } => ctx.params_u32.dom().contains(i as u32) && (
            ctx.params_u32[i as u32] as int
        ) == scalar_dim_param_value(s, inp, dim_id),
        CoreParamKind::TensorMap { .. } => ctx.params_u64.dom().contains(i as u32),
    } by {
        reveal(binding);
        reveal(parameters_valid);
        let _ = l.params@[i];
    }
    assert forall|rid: u32| match #[trigger] placement::general_binding(l, place, rid) {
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
            plan.rl.stages as int
        ) * (plan.rl.slot_stride as int) <= (r.bytes as int) && (r.bytes as int) <= 1048576,
        None => false,
    }) by {
        let i = choose|i: int|
            placement::names(l.shared_regions@, plan.rl.arena_region, i)
                && placement::region_bytes(l, l.shared_regions@[i]) >= (plan.rl.stages as nat) * (
                plan.rl.slot_stride as nat
            ) && placement::region_bytes(l, l.shared_regions@[i]) <= 1048576 && (
                l.shared_regions@[i].align_bytes as int
            ) % 128 == 0;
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
                plan.rl.a_off + plan.rl.a_bytes <= plan.rl.b_off
                    && plan.rl.b_off + plan.rl.b_bytes <= plan.rl.slot_stride,
        ;
        lemma_fundamental_div_mod(plan.rl.slot_stride as int, 128);
        assert(plan.rl.slot_stride >= 128) by (nonlinear_arith)
            requires
                plan.rl.slot_stride > 0,
                (plan.rl.slot_stride as int) == 128 * ((plan.rl.slot_stride as int) / 128),
        ;
        assert(r.bytes >= (plan.rl.stages as nat) * (plan.rl.slot_stride as nat)
            && plan.rl.stages >= 2 && plan.rl.slot_stride >= 128 && r.bytes > 0)
            by (nonlinear_arith)
            requires
                r.bytes >= (plan.rl.stages as nat) * (plan.rl.slot_stride as nat),
                plan.rl.stages >= 2,
                plan.rl.slot_stride >= 128,
        ;
        assert((place.origin as int) + (place.offsets[i] as int) < 4294967296
            && (r.base as int) == (place.origin as int) + (place.offsets[i] as int));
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
            &&& 0 <= ctx.coords.cta_x < gx && 0 <= ctx.coords.cta_y < gy
                && 0 <= ctx.coords.cta_z < gz
            &&& 0 <= plan.rl.m_axis.eval(ctx) && (plan.rl.m_axis.eval(ctx) + 1) * (
                plan.rl.tile_m as int
            ) <= plan.cs.m_dim.eval(inp)
            &&& 0 <= plan.rl.n_axis.eval(ctx) && (plan.rl.n_axis.eval(ctx) + 1) * (
                plan.rl.tile_n as int
            ) <= plan.cs.n_dim.eval(inp)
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
    assert(ctx.coords.cta_x == cta_members(l, contexts, c)[0].coords.cta_x
        && ctx.coords.cta_y == cta_members(l, contexts, c)[0].coords.cta_y
        && ctx.coords.cta_z == cta_members(l, contexts, c)[0].coords.cta_z);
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
            s, l, inp, place, ctx0, mem, rl, num_iters, k_col, ta, 0, col_end_vc, pre,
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
            0 <= u < rl.num_threads as int && 0 <= r < rl.num_threads as int
                ==> post.vclock[u][r] >= pre.vclock[u][r],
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
        s, l, inp, place, ctx0, mem, rl, num_iters, k_col + 1, tma_active_idle(), post,
    )) by {
        reveal(ring_active_tiles);
    }
    assert(ring_slot_tracking(
        l, place, rl, num_iters, k_col + 1, tma_active_idle(), n, vc_after, post,
    )) by {
        reveal(ring_slot_tracking);
        let sa = slot_a_addr(l, place, rl, s_cur);
        let sb = slot_b_addr(l, place, rl, s_cur);
        assert forall|si: nat, a: int|
            #![trigger post.smem_tma_sync.dom().contains(a), slot_a_addr(l, place, rl, si)]
            #![trigger post.smem_last_reads.dom().contains(a), slot_a_addr(l, place, rl, si)]
            si < stgs && (slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
                rl.a_bytes as int
            ) || slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si) + (
                rl.b_bytes as int
            )) implies {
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
            0 <= u < rl.num_threads as int && 0 <= r < rl.num_threads as int
                ==> post.vclock[u][r] >= pre.vclock[u][r],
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
        s, l, inp, place, ctx0, mem, rl, num_iters, k_col, tma_active_idle(), post,
    )) by {
        reveal(ring_active_tiles);
    }
    assert(ring_slot_tracking(
        l, place, rl, num_iters, k_col, tma_active_idle(), n, vc_after, post,
    )) by {
        reveal(ring_slot_tracking);
        let sa = slot_a_addr(l, place, rl, s_prev);
        let sb = slot_b_addr(l, place, rl, s_prev);
        assert forall|si: nat, a: int|
            #![trigger post.smem_tma_sync.dom().contains(a), slot_a_addr(l, place, rl, si)]
            #![trigger post.smem_last_reads.dom().contains(a), slot_a_addr(l, place, rl, si)]
            si < stgs && (slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
                rl.a_bytes as int
            ) || slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si) + (
                rl.b_bytes as int
            )) implies {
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
                    assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r)
                        implies (r as int) < n && post.smem_last_reads[a][r] <= vc_after[r as int]
                    by {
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

/// Exact inverse of `acc_local_coord(kind, lt, ai)` on `[0, tile_m) x [0, tile_n)`.
pub open spec fn local_coord_owner(kind: PipelineKind, r_loc: int, c_loc: int) -> (int, nat) {
    match kind {
        PipelineKind::WgmmaSs { .. } => {
            let (t, i) = wg::d_slot(r_loc, c_loc);
            (t, i as nat)
        },
        PipelineKind::MmaSync { n_panels, .. } => {
            let mp = r_loc / 16;
            let r16 = r_loc % 16;
            let np = c_loc / 8;
            let c8 = c_loc % 8;
            let lt = 4 * (r16 % 8) + (c8 / 2);
            let j = 2 * (r16 / 8) + (c8 % 2);
            let ai = 4 * (mp * (n_panels as int) + np) + j;
            (lt, ai as nat)
        },
    }
}

pub proof fn lemma_local_coord_bijection(
    kind: PipelineKind,
    rl: RingLayout,
    r_loc: int,
    c_loc: int,
)
    requires
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => rl.num_threads == 128 && rl.tile_m == 64
                && rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
            PipelineKind::MmaSync { m_panels, n_panels, .. } => rl.num_threads == 32 && (m_panels
                == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
        },
        0 <= r_loc < rl.tile_m as int,
        0 <= c_loc < rl.tile_n as int,
    ensures
        ({
            let (lt, ai) = local_coord_owner(kind, r_loc, c_loc);
            &&& 0 <= lt < rl.num_threads as int
            &&& ai < kind.num_acc()
            &&& acc_local_coord(kind, lt, ai) == (r_loc, c_loc)
        }),
{
    match kind {
        PipelineKind::WgmmaSs { n_dim, .. } => {
            let (t, i) = wg::d_slot(r_loc, c_loc);
            let warp = r_loc / 16;
            let r16 = r_loc % 16;
            let group = r16 / 8;
            let quad = r16 % 8;
            let blk8 = c_loc / 8;
            let c8 = c_loc % 8;
            let pair = c8 / 2;
            let sub = c8 % 2;
            assert(0 <= warp < 4 && 0 <= group < 2 && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= sub
                < 2 && 0 <= blk8 < (n_dim as int) / 8);
            assert(t == 32 * warp + 4 * quad + pair && i == 4 * blk8 + 2 * group + sub);
            assert(t / 32 == warp && (t % 32) / 4 == quad && t % 4 == pair);
            assert(i / 4 == blk8 && (i % 4) / 2 == group && i % 2 == sub);
        },
        PipelineKind::MmaSync { m_panels, n_panels, .. } => {
            let mp = r_loc / 16;
            let r16 = r_loc % 16;
            let np = c_loc / 8;
            let c8 = c_loc % 8;
            let lt = 4 * (r16 % 8) + (c8 / 2);
            let j = 2 * (r16 / 8) + (c8 % 2);
            let panel = mp * (n_panels as int) + np;
            let ai = 4 * panel + j;
            assert(0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= r16 < 16 && 0
                <= c8 < 8 && 0 <= j < 4 && 0 <= lt < 32);
            assert(0 <= panel < (m_panels as int) * (n_panels as int)) by (nonlinear_arith)
                requires
                    0 <= mp < m_panels as int && 0 <= np < n_panels as int,
                    panel == mp * (n_panels as int) + np,
            ;
            assert((ai as nat) < kind.num_acc()) by (nonlinear_arith)
                requires
                    0 <= panel < (m_panels as int) * (n_panels as int),
                    0 <= j < 4 && ai == 4 * panel + j,
                    kind.num_acc() == 4 * (m_panels as nat) * (n_panels as nat),
            ;
            lemma_fundamental_div_mod_converse(ai, 4, panel, j);
            lemma_fundamental_div_mod_converse(panel, n_panels as int, mp, np);
            assert(lt / 32 == 0 && (lt % 32) / 4 == r16 % 8 && lt % 4 == c8 / 2);
            assert(j / 2 == r16 / 8 && j % 2 == c8 % 2);
        },
    }
}

pub proof fn lemma_local_coord_injective(
    kind: PipelineKind,
    rl: RingLayout,
    lt: int,
    ai: nat,
)
    requires
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => rl.num_threads == 128 && rl.tile_m == 64
                && rl.tile_n == n_dim && (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
            PipelineKind::MmaSync { m_panels, n_panels, .. } => rl.num_threads == 32 && (m_panels
                == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels == 4)
                && rl.tile_m == 16 * m_panels && rl.tile_n == 8 * n_panels,
        },
        0 <= lt < rl.num_threads as int,
        ai < kind.num_acc(),
    ensures
        ({
            let (r_loc, c_loc) = acc_local_coord(kind, lt, ai);
            &&& 0 <= r_loc < rl.tile_m as int
            &&& 0 <= c_loc < rl.tile_n as int
            &&& local_coord_owner(kind, r_loc, c_loc) == (lt, ai)
        }),
{
    let (r_loc, c_loc) = acc_local_coord(kind, lt, ai);
    match kind {
        PipelineKind::WgmmaSs { n_dim, .. } => {
            let warp = lt / 32;
            let lane = lt % 32;
            let quad = lane / 4;
            let pair = lane % 4;
            let blk8 = (ai as int) / 4;
            let group = ((ai as int) % 4) / 2;
            let sub = (ai as int) % 2;
            assert(0 <= warp < 4 && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= group < 2 && 0 <= sub
                < 2 && 0 <= blk8 < (n_dim as int) / 8);
            assert(r_loc == 16 * warp + 8 * group + quad && c_loc == 8 * blk8 + 2 * pair + sub);
            assert(r_loc / 16 == warp && (r_loc % 16) / 8 == group && (r_loc % 16) % 8 == quad);
            assert(c_loc / 8 == blk8 && (c_loc % 8) / 2 == pair && (c_loc % 8) % 2 == sub);
            assert(32 * warp + 4 * quad + pair == lt);
            assert(4 * blk8 + 2 * group + sub == ai as int);
        },
        PipelineKind::MmaSync { m_panels, n_panels, .. } => {
            let quad = lt / 4;
            let pair = lt % 4;
            let panel = (ai as int) / 4;
            let j = (ai as int) % 4;
            let mp = panel / (n_panels as int);
            let np = panel % (n_panels as int);
            assert(0 <= panel < (m_panels as int) * (n_panels as int)) by (nonlinear_arith)
                requires
                    0 <= ai < 4 * (m_panels as int) * (n_panels as int),
                    panel == (ai as int) / 4,
            ;
            assert(0 <= mp < m_panels as int) by {
                lemma_fundamental_div_mod(panel, n_panels as int);
                lemma_mod_bound(panel, n_panels as int);
                assert(mp < m_panels as int) by (nonlinear_arith)
                    requires
                        panel == (n_panels as int) * mp + np,
                        0 <= np && panel < (m_panels as int) * (n_panels as int),
                        n_panels > 0,
                ;
            }
            assert(0 <= np < n_panels as int && 0 <= quad < 8 && 0 <= pair < 4 && 0 <= j < 4);
            assert(r_loc == 16 * mp + 8 * (j / 2) + quad && c_loc == 8 * np + 2 * pair + (j % 2));
            assert(r_loc / 16 == mp && (r_loc % 16) / 8 == j / 2 && (r_loc % 16) % 8 == quad);
            assert(c_loc / 8 == np && (c_loc % 8) / 2 == pair && (c_loc % 8) % 2 == j % 2);
            lemma_fundamental_div_mod(panel, n_panels as int);
            assert(4 * (mp * (n_panels as int) + np) + (2 * (j / 2) + (j % 2)) == ai as int);
        },
    }
}

/// Map `(cta_m, cta_n, cta_b)` to linear CTA index `c = (cz * gy + cy) * gx + cx`.
pub open spec fn cta_of_tile(
    l: &CoreLaunch,
    inp: &InputState,
    rl: RingLayout,
    cta_m: int,
    cta_n: int,
    cta_b: int,
) -> int {
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let cx = if rl.m_axis is X {
        cta_m
    } else if rl.n_axis is X {
        cta_n
    } else if rl.batch_dim matches Some((GridAxis::X, _)) {
        cta_b
    } else {
        0int
    };
    let cy = if rl.m_axis is Y {
        cta_m
    } else if rl.n_axis is Y {
        cta_n
    } else if rl.batch_dim matches Some((GridAxis::Y, _)) {
        cta_b
    } else {
        0int
    };
    let cz = if rl.m_axis is Z {
        cta_m
    } else if rl.n_axis is Z {
        cta_n
    } else if rl.batch_dim matches Some((GridAxis::Z, _)) {
        cta_b
    } else {
        0int
    };
    (cz * gy + cy) * gx + cx
}

pub open spec fn pipe_owner_of(
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    pos: Shape,
) -> (int, int, int) {
    let num_acc = plan.kind.num_acc();
    let is_3d = plan.rl.batch_dim is Some;
    let r = if is_3d { 1int } else { 0int };
    let b_v = if is_3d { pos[0] } else { 0int };
    let row = pos[r];
    let col = pos[r + 1];
    let c = cta_of_tile(
        l,
        inp,
        plan.rl,
        row / (plan.rl.tile_m as int),
        col / (plan.rl.tile_n as int),
        b_v,
    );
    let (lt, ai) = local_coord_owner(
        plan.kind,
        row % (plan.rl.tile_m as int),
        col % (plan.rl.tile_n as int),
    );
    let si = choose|si: int| 0 <= si < num_acc && plan.store_sites@[si].acc_idx == ai as u32;
    (c, lt, (cta_runs[c].last().events[lt].len() as int) - (num_acc as int) + si)
}

pub open spec fn pipe_ideal_of(inp: &InputState, plan: &PipelinePlan, pos: Shape) -> Cut {
    let is_3d = plan.rl.batch_dim is Some;
    let r = if is_3d { 1int } else { 0int };
    let k_full = plan.cs.k_dim.eval(inp) as nat;
    plan.cs.epilogue.apply_cut(
        Cut::point(
            contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                pos.subrange(0, r),
                pos[r],
                pos[r + 1],
                k_full,
            ),
        ),
    )
}

proof fn lemma_terminal_owner_one(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
    pos: Shape,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        cta_runs.len() == grid_ctas(l, inp),
        ghosts.len() == grid_ctas(l, inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> {
                let run = #[trigger] cta_runs[c];
                let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
                &&& run.len() >= 1
                &&& cta_state_shapes(run.last(), plan.rl.num_threads as nat)
                &&& (forall|t: int|
                    0 <= t < plan.rl.num_threads as int ==> run.last().threads[t].pc
                        == plan.ret_pc as nat)
                &&& pipe_events_ok(s, l, inp, base, members[0], plan, run.last(), ghosts[c])
            },
        inside(buffer_shape(s, inp, plan.cs.out_buf as int), pos),
    ensures
        ({
            let out_buf = plan.cs.out_buf;
            let (c, lt, i) = pipe_owner_of(l, inp, plan, cta_runs, pos);
            let d = buffer_dtype_at(s, out_buf as int);
            &&& 0 <= c < cta_runs.len()
            &&& 0 <= lt < block_threads(l) as int
            &&& 0 <= i < cta_runs[c].last().events[lt].len()
            &&& {
                let e = cta_runs[c].last().events[lt][i];
                let bits = le_bytes_to_bits(e.bytes);
                let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
                &&& e.is_write
                &&& event_at(s, inp, base, e, out_buf, pos)
                &&& valid_event_data(e)
                &&& d.finite(bits)
                &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
                &&& match resolved_policy(s, out_buf as int) {
                    Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                    None => false,
                }
                &&& cta_runs[c].last().global_ideal.get(cell_address(s, inp, base, out_buf, pos))
                    == Some(pipe_ideal_of(inp, plan, pos))
                &&& quantity::agrees(ref_v, Some(pipe_ideal_of(inp, plan, pos)))
            }
        }),
{
    reveal(PipelinePlan::geo_valid);
    reveal(PipelinePlan::sites_valid);
    assert(input_valid(s, inp)) by {
        reveal(binding);
    }
    lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
    let contexts = grid_contexts(l, inp, base, choices);
    let num_acc = plan.kind.num_acc();
    let is_3d = plan.rl.batch_dim is Some;
    let r = if is_3d { 1int } else { 0int };
    let b_v = if is_3d { pos[0] } else { 0int };
    let row = pos[r];
    let col = pos[r + 1];
    let cm = row / (plan.rl.tile_m as int);
    let cn = col / (plan.rl.tile_n as int);
    let rl_m = row % (plan.rl.tile_m as int);
    let rl_n = col % (plan.rl.tile_n as int);
    lemma_fundamental_div_mod(row, plan.rl.tile_m as int);
    lemma_mod_bound(row, plan.rl.tile_m as int);
    lemma_fundamental_div_mod(col, plan.rl.tile_n as int);
    lemma_mod_bound(col, plan.rl.tile_n as int);
    assert(0 <= cm && cm * (plan.rl.tile_m as int) < plan.cs.m_dim.eval(inp)
        && 0 <= cn && cn * (plan.rl.tile_n as int) < plan.cs.n_dim.eval(inp)) by (nonlinear_arith)
        requires
            0 <= row < plan.cs.m_dim.eval(inp),
            0 <= col < plan.cs.n_dim.eval(inp),
            plan.rl.tile_m > 0 && plan.rl.tile_n > 0,
            row == (plan.rl.tile_m as int) * cm + rl_m,
            0 <= rl_m < plan.rl.tile_m as int,
            col == (plan.rl.tile_n as int) * cn + rl_n,
            0 <= rl_n < plan.rl.tile_n as int,
    ;
    lemma_local_coord_bijection(plan.kind, plan.rl, rl_m, rl_n);
    let (lt, ai) = local_coord_owner(plan.kind, rl_m, rl_n);
    let c = cta_of_tile(l, inp, plan.rl, cm, cn, b_v);
    lemma_cta_of_tile_bounds(s, p, l, inp, plan, cm, cn, b_v);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, lt);
    let members = cta_members(l, contexts, c);
    lemma_cta_of_tile_eval(s, p, l, inp, plan, members[0], c, cm, cn, b_v);
    assert(acc_global_pos(plan.rl, plan.kind, members[0], lt, ai) =~= pos);
    assert(exists|si: int| 0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).acc_idx == ai as u32)
        by {
        assert(has_store_site(plan.store_sites@, ai as u32));
        reveal(has_store_site);
    }
    let si = choose|si: int| 0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).acc_idx == ai as u32;
    assert(plan.store_sites@[si].pc < plan.ret_pc);
    lemma_stores_before_all(plan.store_sites@, num_acc as int, plan.ret_pc as nat);
    assert(ghosts[c].store_done[lt].contains(ai) && ghosts[c].store_ev_idx[lt][ai] == (
        cta_runs[c].last().events[lt].len() as int
    ) - (num_acc as int) + si) by {
        reveal(pipe_store_tail_ok);
        let _ = cta_runs[c].last().threads[lt];
    }
    assert(cta_batch_prefix(plan.rl, members[0]) =~= pos.subrange(0, r));
    reveal(pipe_stores_ok);
}

proof fn lemma_terminal_event_one(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
    c: int,
    lt: int,
    i: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        cta_runs.len() == grid_ctas(l, inp),
        ghosts.len() == grid_ctas(l, inp),
        0 <= c < cta_runs.len(),
        0 <= lt < block_threads(l) as int,
        cta_runs[c].len() >= 1,
        cta_state_shapes(cta_runs[c].last(), plan.rl.num_threads as nat),
        forall|t: int|
            0 <= t < plan.rl.num_threads as int ==> cta_runs[c].last().threads[t].pc
                == plan.ret_pc as nat,
        pipe_events_ok(
            s,
            l,
            inp,
            base,
            cta_members(l, grid_contexts(l, inp, base, choices), c)[0],
            plan,
            cta_runs[c].last(),
            ghosts[c],
        ),
        0 <= i < cta_runs[c].last().events[lt].len(),
    ensures
        ({
            let out_buf = plan.cs.out_buf;
            let e = cta_runs[c].last().events[lt][i];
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
                exists|pos: Shape|
                    inside(buffer_shape(s, inp, out_buf as int), pos)
                        && pipe_owner_of(l, inp, plan, cta_runs, pos) == (c, lt, i) && event_at(
                        s,
                        inp,
                        base,
                        e,
                        out_buf,
                        pos,
                    )
            }
        }),
{
    assert(input_valid(s, inp)) by {
        reveal(binding);
    }
    assert(plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s)) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
    let contexts = grid_contexts(l, inp, base, choices);
    let out_buf = plan.cs.out_buf;
    let num_acc = plan.kind.num_acc();
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, lt);
    let members = cta_members(l, contexts, c);
    let e = cta_runs[c].last().events[lt][i];
    reveal(pipe_events_list_ok);
    if e.is_write {
        let ai = choose|ai: nat|
            ai < num_acc && ghosts[c].store_done[lt].contains(ai)
                && ghosts[c].store_ev_idx[lt].dom().contains(ai)
                && ghosts[c].store_ev_idx[lt][ai] == i && event_at(
                s,
                inp,
                base,
                e,
                out_buf,
                acc_global_pos(plan.rl, plan.kind, members[0], lt, ai),
            );
        let pos = acc_global_pos(plan.rl, plan.kind, members[0], lt, ai);
        lemma_local_coord_injective(plan.kind, plan.rl, lt, ai);
        lemma_cta_of_tile_inv(s, p, l, inp, plan, members[0], c);
        assert(plan.store_sites@.len() == num_acc && plan.loop_exit_pc < plan.ret_pc && (forall|
            k: int,
        |
            0 <= k < num_acc ==> (#[trigger] plan.store_sites@[k]).pc < plan.ret_pc) && exists|
            si: int,
        | 0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).acc_idx == ai as u32) by {
            reveal(PipelinePlan::sites_valid);
            assert(has_store_site(plan.store_sites@, ai as u32));
            reveal(has_store_site);
        }
        let si = choose|si: int|
            0 <= si < num_acc && (#[trigger] plan.store_sites@[si]).acc_idx == ai as u32;
        lemma_stores_before_all(plan.store_sites@, num_acc as int, plan.ret_pc as nat);
        let r = if plan.rl.batch_dim is Some { 1int } else { 0int };
        let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai);
        let row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc;
        let col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc;
        lemma_fundamental_div_mod_converse(row, plan.rl.tile_m as int, plan.rl.m_axis.eval(members[0]), r_loc);
        lemma_fundamental_div_mod_converse(col, plan.rl.tile_n as int, plan.rl.n_axis.eval(members[0]), c_loc);
        assert(pos[r] == row && pos[r + 1] == col);
        assert(local_coord_owner(plan.kind, row % (plan.rl.tile_m as int), col % (plan.rl.tile_n as int)) == (lt, ai));
        assert(ghosts[c].store_ev_idx[lt][ai] == (cta_runs[c].last().events[lt].len() as int) - (
            num_acc as int
        ) + si) by {
            reveal(pipe_store_tail_ok);
            let _ = cta_runs[c].last().threads[lt];
        }
        assert(pipe_owner_of(l, inp, plan, cta_runs, pos) == (c, lt, i));
        assert(inside(buffer_shape(s, inp, out_buf as int), pos));
    }
}

proof fn lemma_terminal_global_ideal_one(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
    c: int,
    a: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        cta_runs.len() == grid_ctas(l, inp),
        ghosts.len() == grid_ctas(l, inp),
        0 <= c < cta_runs.len(),
        cta_runs[c].len() >= 1,
        cta_state_shapes(cta_runs[c].last(), plan.rl.num_threads as nat),
        pipe_events_ok(
            s,
            l,
            inp,
            base,
            cta_members(l, grid_contexts(l, inp, base, choices), c)[0],
            plan,
            cta_runs[c].last(),
            ghosts[c],
        ),
        cta_runs[c].last().global_ideal.dom().contains(a),
    ensures
        exists|pos: Shape|
            inside(buffer_shape(s, inp, plan.cs.out_buf as int), pos)
                && pipe_owner_of(l, inp, plan, cta_runs, pos).0 == c && a == cell_address(
                s,
                inp,
                base,
                plan.cs.out_buf,
                pos,
            ),
{
    reveal(PipelinePlan::geo_valid);
    assert(input_valid(s, inp)) by {
        reveal(binding);
    }
    lemma_plan_rl_kind_valid(plan, s, p, l, kernel_lines(p));
    let contexts = grid_contexts(l, inp, base, choices);
    let out_buf = plan.cs.out_buf;
    let num_acc = plan.kind.num_acc();
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let members = cta_members(l, contexts, c);
    reveal(pipe_global_ideal_dom_ok);
    let (lt, ai) = choose|t: int, ai: nat|
        0 <= t < plan.rl.num_threads as int && ai < num_acc && ghosts[c].store_done[t].contains(ai)
            && a == cell_address(
            s,
            inp,
            base,
            out_buf,
            acc_global_pos(plan.rl, plan.kind, members[0], t, ai),
        );
    let pos = acc_global_pos(plan.rl, plan.kind, members[0], lt, ai);
    lemma_local_coord_injective(plan.kind, plan.rl, lt, ai);
    lemma_cta_of_tile_inv(s, p, l, inp, plan, members[0], c);
    let r = if plan.rl.batch_dim is Some { 1int } else { 0int };
    let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai);
    let row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc;
    let col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc;
    lemma_fundamental_div_mod_converse(row, plan.rl.tile_m as int, plan.rl.m_axis.eval(members[0]), r_loc);
    lemma_fundamental_div_mod_converse(col, plan.rl.tile_n as int, plan.rl.n_axis.eval(members[0]), c_loc);
    assert(pos[r] == row && pos[r + 1] == col);
    assert(inside(buffer_shape(s, inp, out_buf as int), pos)) by {
        assert(0 <= row < plan.cs.m_dim.eval(inp)) by (nonlinear_arith)
            requires
                0 <= plan.rl.m_axis.eval(members[0]),
                (plan.rl.m_axis.eval(members[0]) + 1) * (plan.rl.tile_m as int)
                    <= plan.cs.m_dim.eval(inp),
                0 <= r_loc < plan.rl.tile_m as int,
                row == plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc,
        ;
        assert(0 <= col < plan.cs.n_dim.eval(inp)) by (nonlinear_arith)
            requires
                0 <= plan.rl.n_axis.eval(members[0]),
                (plan.rl.n_axis.eval(members[0]) + 1) * (plan.rl.tile_n as int)
                    <= plan.cs.n_dim.eval(inp),
                0 <= c_loc < plan.rl.tile_n as int,
                col == plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc,
        ;
        let sh = buffer_shape(s, inp, out_buf as int);
        match plan.rl.batch_dim {
            None => {
                assert(sh =~= seq![plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)]);
                assert(pos =~= seq![row, col]);
            },
            Some((ba, bd)) => {
                assert(sh =~= seq![bd.eval(inp), plan.cs.m_dim.eval(inp), plan.cs.n_dim.eval(inp)]);
                assert(pos =~= seq![ba.eval(members[0]), row, col]);
                assert(0 <= ba.eval(members[0]) < bd.eval(inp));
            },
        }
    }
    assert(pipe_owner_of(l, inp, plan, cta_runs, pos).0 == c && inside(
        buffer_shape(s, inp, out_buf as int),
        pos,
    ));
}

/// Shared terminal CTA family obligation assembly invoking `cta_family::lemma_cta_family_to_obligations`.
pub proof fn lemma_pipe_terminal_family(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PipeGhost>,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        cta_runs.len() == grid_ctas(l, inp),
        ghosts.len() == grid_ctas(l, inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> {
                let run = #[trigger] cta_runs[c];
                let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
                &&& run.len() >= 1
                &&& cta_state_shapes(run.last(), plan.rl.num_threads as nat)
                &&& (forall|t: int|
                    0 <= t < plan.rl.num_threads as int ==> run.last().threads[t].pc
                        == plan.ret_pc as nat)
                &&& pipe_events_ok(s, l, inp, base, members[0], plan, run.last(), ghosts[c])
            },
    ensures
        ({
            let contexts = grid_contexts(l, inp, base, choices);
            let traces = cta_family_traces(l, inp, cta_runs);
            let words = merged_cta_global_ideal(cta_runs);
            let init = spec_initial_state_for_program(p, mem);
            &&& conflict_free(traces)
            &&& grid_event_data(traces)
            &&& cta_global_ideal_unique(cta_runs)
            &&& (forall|t: int|
                0 <= t < traces.len() ==> accesses_allowed(
                    s,
                    inp,
                    contexts[t],
                    #[trigger] traces[t],
                ))
            &&& store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& (forall|after: Map<int, int>| #[trigger]
                grid_completion(mem, after, traces) ==> {
                    &&& ideal_image_matches(
                        s,
                        inp,
                        contexts[0],
                        ThreadState { mem: after, ..init },
                        IdealValues { words, ..verikernel_model::ideal::empty_ideal() },
                    )
                    &&& run_obligations(
                        s,
                        inp,
                        &observation(s, inp, contexts[0], after, traces, Storage::F32),
                    )
                })
        }),
{
    reveal(PipelinePlan::geo_valid);
    let contexts = grid_contexts(l, inp, base, choices);
    let out_buf = plan.cs.out_buf;
    let owner_of = |pos: Shape| pipe_owner_of(l, inp, plan, cta_runs, pos);
    let ideal_of = |pos: Shape| pipe_ideal_of(inp, plan, pos);
    assert(grid_ctas(l, inp) > 0) by {
        reveal(grid_geometry);
        let gx = grid_extent_at(l, inp, 0);
        let gy = grid_extent_at(l, inp, 1);
        let gz = grid_extent_at(l, inp, 2);
        assert(gx * gy * gz >= 1) by (nonlinear_arith)
            requires
                gx >= 1 && gy >= 1 && gz >= 1,
        ;
    }
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, 0, 0);
    assert forall|pos: Shape| #[trigger] inside(buffer_shape(s, inp, out_buf as int), pos) implies {
        let (c, lt, i) = owner_of(pos);
        let d = buffer_dtype_at(s, out_buf as int);
        &&& 0 <= c < cta_runs.len()
        &&& 0 <= lt < block_threads(l) as int
        &&& 0 <= i < cta_runs[c].last().events[lt].len()
        &&& {
            let e = cta_runs[c].last().events[lt][i];
            let bits = le_bytes_to_bits(e.bytes);
            let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
            &&& e.is_write
            &&& event_at(s, inp, base, e, out_buf, pos)
            &&& valid_event_data(e)
            &&& d.finite(bits)
            &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
            &&& match resolved_policy(s, out_buf as int) {
                Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                None => false,
            }
            &&& cta_runs[c].last().global_ideal.get(cell_address(s, inp, base, out_buf, pos))
                == Some(ideal_of(pos))
            &&& quantity::agrees(ref_v, Some(ideal_of(pos)))
        }
    } by {
        lemma_terminal_owner_one(s, p, l, inp, base, mem, choices, svc, plan, cta_runs, ghosts, pos);
    }
    assert forall|c: int, lt: int, i: int|
        0 <= c < cta_runs.len() && 0 <= lt < block_threads(l) as int && 0 <= i
            < cta_runs[c].last().events[lt].len() implies {
        let e = #[trigger] cta_runs[c].last().events[lt][i];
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
            exists|pos: Shape|
                inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos) == (c, lt, i)
                    && event_at(s, inp, base, e, out_buf, pos)
        }
    } by {
        lemma_terminal_event_one(
            s, p, l, inp, base, mem, choices, svc, plan, cta_runs, ghosts, c, lt, i,
        );
    }
    assert forall|c: int, a: int|
        0 <= c < cta_runs.len() && #[trigger] cta_runs[c].last().global_ideal.dom().contains(a)
        implies exists|pos: Shape|
        inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos).0 == c && a
            == cell_address(s, inp, base, out_buf, pos) by {
        lemma_terminal_global_ideal_one(
            s, p, l, inp, base, mem, choices, svc, plan, cta_runs, ghosts, c, a,
        );
    }
    lemma_cta_family_to_obligations(
        s,
        p,
        l,
        inp,
        base,
        contexts,
        mem,
        cta_runs,
        out_buf,
        owner_of,
        ideal_of,
    );
}

proof fn lemma_cta_of_tile_bounds(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    cm: int,
    cn: int,
    cb: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        input_valid(s, inp),
        grid_geometry(s, l, inp),
        0 <= cm && cm * (plan.rl.tile_m as int) < plan.cs.m_dim.eval(inp),
        0 <= cn && cn * (plan.rl.tile_n as int) < plan.cs.n_dim.eval(inp),
        match plan.rl.batch_dim {
            None => cb == 0,
            Some((_, bd)) => 0 <= cb < bd.eval(inp),
        },
    ensures
        0 <= cta_of_tile(l, inp, plan.rl, cm, cn, cb) < grid_ctas(l, inp) as int,
{
    reveal(PipelinePlan::geo_valid);
    reveal(grid_geometry);
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let gz = grid_extent_at(l, inp, 2) as int;
    let gm = spec_eval_dim_expr(
        match plan.rl.m_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    let gn = spec_eval_dim_expr(
        match plan.rl.n_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    assert(cm < gm && cn < gn) by (nonlinear_arith)
        requires
            cm * (plan.rl.tile_m as int) < gm * (plan.rl.tile_m as int),
            cn * (plan.rl.tile_n as int) < gn * (plan.rl.tile_n as int),
            plan.rl.tile_m > 0 && plan.rl.tile_n > 0,
    ;
    let cx = if plan.rl.m_axis is X {
        cm
    } else if plan.rl.n_axis is X {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::X, _)) {
        cb
    } else {
        0int
    };
    let cy = if plan.rl.m_axis is Y {
        cm
    } else if plan.rl.n_axis is Y {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Y, _)) {
        cb
    } else {
        0int
    };
    let cz = if plan.rl.m_axis is Z {
        cm
    } else if plan.rl.n_axis is Z {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Z, _)) {
        cb
    } else {
        0int
    };
    assert(0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz);
    assert(0 <= (cz * gy + cy) * gx + cx < gx * gy * gz) by (nonlinear_arith)
        requires
            0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz,
    ;
}

proof fn lemma_cta_of_tile_eval(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    ctx0: ThreadContext,
    c: int,
    cm: int,
    cn: int,
    cb: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        input_valid(s, inp),
        grid_geometry(s, l, inp),
        0 <= cm && cm * (plan.rl.tile_m as int) < plan.cs.m_dim.eval(inp),
        0 <= cn && cn * (plan.rl.tile_n as int) < plan.cs.n_dim.eval(inp),
        match plan.rl.batch_dim {
            None => cb == 0,
            Some((_, bd)) => 0 <= cb < bd.eval(inp),
        },
        c == cta_of_tile(l, inp, plan.rl, cm, cn, cb),
        ctx0.coords.cta_x as int == c % (grid_extent_at(l, inp, 0) as int),
        ctx0.coords.cta_y as int == (c / (grid_extent_at(l, inp, 0) as int)) % (grid_extent_at(
            l,
            inp,
            1,
        ) as int),
        ctx0.coords.cta_z as int == c / ((grid_extent_at(l, inp, 0) as int) * (grid_extent_at(
            l,
            inp,
            1,
        ) as int)),
    ensures
        plan.rl.m_axis.eval(ctx0) == cm,
        plan.rl.n_axis.eval(ctx0) == cn,
        match plan.rl.batch_dim {
            None => true,
            Some((ba, _)) => ba.eval(ctx0) == cb,
        },
{
    reveal(PipelinePlan::geo_valid);
    reveal(grid_geometry);
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let gz = grid_extent_at(l, inp, 2) as int;
    let gm = spec_eval_dim_expr(
        match plan.rl.m_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    let gn = spec_eval_dim_expr(
        match plan.rl.n_axis {
            GridAxis::X => l.grid[0],
            GridAxis::Y => l.grid[1],
            GridAxis::Z => l.grid[2],
        },
        inp.dims,
    );
    assert(cm < gm && cn < gn) by (nonlinear_arith)
        requires
            cm * (plan.rl.tile_m as int) < gm * (plan.rl.tile_m as int),
            cn * (plan.rl.tile_n as int) < gn * (plan.rl.tile_n as int),
            plan.rl.tile_m > 0 && plan.rl.tile_n > 0,
    ;
    let cx = if plan.rl.m_axis is X {
        cm
    } else if plan.rl.n_axis is X {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::X, _)) {
        cb
    } else {
        0int
    };
    let cy = if plan.rl.m_axis is Y {
        cm
    } else if plan.rl.n_axis is Y {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Y, _)) {
        cb
    } else {
        0int
    };
    let cz = if plan.rl.m_axis is Z {
        cm
    } else if plan.rl.n_axis is Z {
        cn
    } else if plan.rl.batch_dim matches Some((GridAxis::Z, _)) {
        cb
    } else {
        0int
    };
    assert(0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz);
    lemma_fundamental_div_mod_converse(c, gx, cz * gy + cy, cx);
    lemma_fundamental_div_mod_converse(cz * gy + cy, gy, cz, cy);
    assert(c == cz * (gx * gy) + (cy * gx + cx)) by (nonlinear_arith)
        requires
            c == (cz * gy + cy) * gx + cx,
    ;
    assert(0 <= cy * gx + cx < gx * gy) by (nonlinear_arith)
        requires
            0 <= cx < gx && 0 <= cy < gy,
    ;
    lemma_fundamental_div_mod_converse(c, gx * gy, cz, cy * gx + cx);
}

proof fn lemma_cta_of_tile_inv(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    plan: &PipelinePlan,
    ctx0: ThreadContext,
    c: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        input_valid(s, inp),
        grid_geometry(s, l, inp),
        0 <= c < grid_ctas(l, inp) as int,
        ctx0.coords.cta_x as int == c % (grid_extent_at(l, inp, 0) as int),
        ctx0.coords.cta_y as int == (c / (grid_extent_at(l, inp, 0) as int)) % (grid_extent_at(
            l,
            inp,
            1,
        ) as int),
        ctx0.coords.cta_z as int == c / ((grid_extent_at(l, inp, 0) as int) * (grid_extent_at(
            l,
            inp,
            1,
        ) as int)),
    ensures
        cta_of_tile(
            l,
            inp,
            plan.rl,
            plan.rl.m_axis.eval(ctx0),
            plan.rl.n_axis.eval(ctx0),
            match plan.rl.batch_dim {
                None => 0int,
                Some((ba, _)) => ba.eval(ctx0),
            },
        ) == c,
{
    reveal(PipelinePlan::geo_valid);
    reveal(grid_geometry);
    let gx = grid_extent_at(l, inp, 0) as int;
    let gy = grid_extent_at(l, inp, 1) as int;
    let gz = grid_extent_at(l, inp, 2) as int;
    let cx = ctx0.coords.cta_x as int;
    let cy = ctx0.coords.cta_y as int;
    let cz = ctx0.coords.cta_z as int;
    lemma_fundamental_div_mod(c, gx);
    lemma_fundamental_div_mod(c / gx, gy);
    lemma_div_denominator(c, gx, gy);
    assert(cz == (c / gx) / gy);
    assert(0 <= cx < gx && 0 <= cy < gy && 0 <= cz < gz) by {
        lemma_mod_bound(c, gx);
        lemma_mod_bound(c / gx, gy);
        lemma_fundamental_div_mod(c, gx * gy);
        lemma_mod_bound(c, gx * gy);
        assert(gx * gy > 0 && c < (gx * gy) * gz) by (nonlinear_arith)
            requires
                gx >= 1 && gy >= 1 && gz >= 1,
                c < gx * gy * gz,
        ;
        assert(cz < gz) by (nonlinear_arith)
            requires
                c == (gx * gy) * cz + c % (gx * gy),
                0 <= c % (gx * gy),
                c < (gx * gy) * gz,
                gx * gy > 0,
        ;
    }
    let b_v = match plan.rl.batch_dim {
        None => 0int,
        Some((ba, _)) => ba.eval(ctx0),
    };
    let rx = if plan.rl.m_axis is X {
        plan.rl.m_axis.eval(ctx0)
    } else if plan.rl.n_axis is X {
        plan.rl.n_axis.eval(ctx0)
    } else if plan.rl.batch_dim matches Some((GridAxis::X, _)) {
        b_v
    } else {
        0int
    };
    let ry = if plan.rl.m_axis is Y {
        plan.rl.m_axis.eval(ctx0)
    } else if plan.rl.n_axis is Y {
        plan.rl.n_axis.eval(ctx0)
    } else if plan.rl.batch_dim matches Some((GridAxis::Y, _)) {
        b_v
    } else {
        0int
    };
    let rz = if plan.rl.m_axis is Z {
        plan.rl.m_axis.eval(ctx0)
    } else if plan.rl.n_axis is Z {
        plan.rl.n_axis.eval(ctx0)
    } else if plan.rl.batch_dim matches Some((GridAxis::Z, _)) {
        b_v
    } else {
        0int
    };
    assert(rx == cx && ry == cy && rz == cz);
    assert((cz * gy + cy) * gx + cx == c) by (nonlinear_arith)
        requires
            c == gx * (c / gx) + cx,
            c / gx == gy * cz + cy,
    ;
}

} // verus!
