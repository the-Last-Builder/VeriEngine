//! Extra CTA invariant (`mma_extra_inv`), combinatorial site-counting helpers,
//! initialization, `BarSync` transition, and lockstep convergence for `MmaSync`
//! multi-stage contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::plan::*;
use super::ring_layout::*;
use super::ring_state::*;
use crate::tiled::ctx::*;
use verikernel_model::effects::element;
use verikernel_model::ideal::IdealValues;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::ThreadContext;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::rounds;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Canonical warp-0 `WarpState` view matching `cta_step_warp(..., g = 0)`.
pub open spec fn mma_warp0_ws(st: CtaState) -> rounds::WarpState {
    rounds::WarpState {
        threads: st.threads.subrange(32 * 0int, 32 * 0int + 32),
        ideals: Seq::new(
            32,
            |lane: int| IdealValues { regs: st.ideal_regs[32 * 0 + lane], words: st.global_ideal },
        ),
        traces: st.events.subrange(32 * 0int, 32 * 0int + 32),
    }
}

/// Intra-tile `(line, kk)` coordinate loaded by `LdMatrixX4B16` for data lane `lane`,
/// register index `i in 0..4`, and half `h in 0..2`.
#[verifier::opaque]
pub open spec fn mma_load_elem(n_panels: u32, ld: MmaLoadSite, lane: int, i: int, h: int) -> (
    int,
    int,
) {
    let g = lane / 4;
    let t = 2 * (lane % 4) + h;
    let line = if !ld.is_a && n_panels == 1 {
        g
    } else {
        16 * (ld.panel as int) + 8 * (i % 2) + g
    };
    let kk = 16 * (ld.ks as int) + 8 * (i / 2) + t;
    (line, kk)
}

/// Dynamic visit count of compute site `site_pc` already completed by lane `t`.
pub open spec fn lane_site_count(
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
    t: int,
    site_pc: usize,
) -> nat {
    let pc = st.threads[t].pc;
    if pc >= plan.loop_exit_pc as nat {
        g.t_iter[t]
    } else if pc > site_pc as nat {
        g.t_iter[t] + 1
    } else {
        g.t_iter[t]
    }
}

/// Number of `steps[0..k]` targeting `(mp, np)` with `steps[i].pc < pc`.
pub open spec fn panel_steps_before(
    steps: Seq<MmaStepSite>,
    k: int,
    pc: nat,
    mp: u32,
    np: u32,
) -> nat
    decreases k,
{
    if k <= 0 {
        0nat
    } else {
        let st = steps[k - 1];
        panel_steps_before(steps, k - 1, pc, mp, np) + if st.mp == mp && st.np == np && (
        st.pc as nat) < pc {
            1nat
        } else {
            0nat
        }
    }
}

/// Exact tile A/B byte and ideal contents for the just-advanced iteration `k_prev`
/// (without requiring `smem_last_reads` to stay empty across multiple `ldmatrix` sites).
#[verifier::opaque]
pub open spec fn prev_tiles_data_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    k_prev: nat,
    st: CtaState,
) -> bool {
    let slot = k_prev % (rl.stages as nat);
    let base_a = slot_a_addr(l, place, rl, slot);
    let base_b = slot_b_addr(l, place, rl, slot);
    &&& (forall|a: int|
        base_a <= a < base_a + (rl.a_bytes as int) ==> #[trigger] st.smem.dom().contains(a))
    &&& (forall|a: int|
        base_b <= a < base_b + (rl.b_bytes as int) ==> #[trigger] st.smem.dom().contains(a))
    &&& (forall|row: int, kk: int|
        0 <= row < rl.tile_m as int && 0 <= kk < rl.tile_k as int ==> {
            let pos = lhs_global_pos(ctx0, rl, k_prev, row, kk);
            let ga = cell_address(s, inp, ctx0, rl.lhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                base_a + (row * (rl.tile_k as int) + kk) * 2,
                rl.swizzle_a,
            );
            &&& base_a <= phys && phys + 2 <= base_a + (rl.a_bytes as int)
            &&& phys % 2 == 0
            &&& st.smem.get(phys) == Some(mem[ga])
            &&& st.smem.get(phys + 1) == Some(mem[ga + 1])
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
            )
        })
    &&& (forall|col: int, kk: int|
        0 <= col < rl.tile_n as int && 0 <= kk < rl.tile_k as int ==> {
            let pos = rhs_global_pos(ctx0, rl, k_prev, col, kk);
            let ga = cell_address(s, inp, ctx0, rl.rhs_buf, pos);
            let phys = #[trigger] tma_swizzle_addr(
                base_b + (col * (rl.tile_k as int) + kk) * 2,
                rl.swizzle_b,
            );
            &&& base_b <= phys && phys + 2 <= base_b + (rl.b_bytes as int)
            &&& phys % 2 == 0
            &&& st.smem.get(phys) == Some(mem[ga])
            &&& st.smem.get(phys + 1) == Some(mem[ga + 1])
            &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, mem, ga))),
            )
        })
}

/// True iff `%r` register `rid` loaded at `ld_pc` has not been overwritten before `cur_pc`.
pub open spec fn mma_load_reg_live(
    lines: Seq<FlatPtxLine>,
    ld_pc: usize,
    cur_pc: nat,
    rid: u32,
) -> bool {
    (ld_pc as nat) < cur_pc && forall|q: int|
        (ld_pc as int) < q < (cur_pc as int) ==> !line_writes_r(#[trigger] lines[q], rid)
}

/// Exact packed BF16 word and ideal cuts held in `ld.dst_r4[j]` of lane `lane` for `k_prev`.
pub open spec fn mma_loaded_reg_ok(
    inp: &InputState,
    ctx0: ThreadContext,
    rl: RingLayout,
    n_panels: u32,
    k_prev: nat,
    ld: MmaLoadSite,
    st: CtaState,
    lane: int,
    j: int,
) -> bool {
    let rid = ld.dst_r4[j].id;
    let (l0, k0) = mma_load_elem(n_panels, ld, lane, j, 0);
    let (l1, k1) = mma_load_elem(n_panels, ld, lane, j, 1);
    let buf = if ld.is_a {
        rl.lhs_buf
    } else {
        rl.rhs_buf
    };
    let pos0 = if ld.is_a {
        lhs_global_pos(ctx0, rl, k_prev, l0, k0)
    } else {
        rhs_global_pos(ctx0, rl, k_prev, l0, k0)
    };
    let pos1 = if ld.is_a {
        lhs_global_pos(ctx0, rl, k_prev, l1, k1)
    } else {
        rhs_global_pos(ctx0, rl, k_prev, l1, k1)
    };
    let b0 = old_bits(inp, buf as int, pos0);
    let b1 = old_bits(inp, buf as int, pos1);
    &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
    &&& (rid as int) < st.threads[lane].r.len()
    &&& st.threads[lane].r[rid as int] == Some(b0 + 65536 * b1)
    &&& st.packed_regs[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
    &&& st.packed_regs[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
}

/// Named trigger wrapper for one live loaded `%r` fragment slot in `mma_regs_ok`.
pub open spec fn mma_reg_slot_ok(
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
    lane: int,
    li: int,
    j: int,
) -> bool {
    match (plan.kind, &plan.compute) {
        (PipelineKind::MmaSync { n_panels, .. }, ComputeSites::Mma { loads, steps }) => {
            let pc = st.threads[lane].pc;
            let ld = loads@[li];
            (g.t_iter[lane] == (g.k_col - 1) as nat && (loads@[0].pc as nat) < pc <= (
            steps@.last().pc as nat) && mma_load_reg_live(lines, ld.pc, pc, ld.dst_r4[j].id))
                ==> mma_loaded_reg_ok(
                inp,
                ctx0,
                plan.rl,
                n_panels,
                (g.k_col - 1) as nat,
                ld,
                st,
                lane,
                j,
            )
        },
        _ => false,
    }
}

/// Named trigger wrapper for one accumulator step count in `mma_acc_steps_ok`.
pub open spec fn mma_acc_step_slot_ok(
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
    lane: int,
    mp: int,
    np: int,
    j: int,
) -> bool {
    match (plan.kind, &plan.compute) {
        (PipelineKind::MmaSync { n_panels, k_steps, .. }, ComputeSites::Mma { steps, .. }) => {
            let pc = st.threads[lane].pc;
            let ai = 4 * (mp * (n_panels as int) + np) + j;
            pc < plan.loop_exit_pc as nat ==> g.acc_steps[lane][ai] == g.t_iter[lane] * (
            k_steps as nat) + panel_steps_before(
                steps@,
                steps@.len() as int,
                pc,
                mp as u32,
                np as u32,
            )
        },
        _ => false,
    }
}

/// (1) Warp-collective lockstep invariant across all `loads` and `steps` sites.
#[verifier::opaque]
pub open spec fn mma_lockstep_ok(plan: &PipelinePlan, st: CtaState, g: PipeGhost) -> bool {
    match (plan.kind, &plan.compute) {
        (PipelineKind::MmaSync { .. }, ComputeSites::Mma { loads, steps }) => {
            &&& (forall|li: int, lane: int|
                0 <= li < loads@.len() && 0 <= lane < 32 ==> #[trigger] lane_site_count(
                    plan,
                    st,
                    g,
                    lane,
                    loads@[li].pc,
                ) == lane_site_count(plan, st, g, 0, loads@[li].pc))
            &&& (forall|si: int, lane: int|
                0 <= si < steps@.len() && 0 <= lane < 32 ==> #[trigger] lane_site_count(
                    plan,
                    st,
                    g,
                    lane,
                    steps@[si].pc,
                ) == lane_site_count(plan, st, g, 0, steps@[si].pc))
        },
        _ => false,
    }
}

/// (2) Live loaded BF16 fragment register contents and packed ideals inside `(loads[0].pc ..= steps.last().pc]`.
#[verifier::opaque]
pub open spec fn mma_regs_ok(
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    match (plan.kind, &plan.compute) {
        (PipelineKind::MmaSync { .. }, ComputeSites::Mma { loads, .. }) => g.phase == 1 && g.k_col
            > 0 ==> forall|lane: int, li: int, j: int|
            0 <= lane < 32 && 0 <= li < loads@.len() && 0 <= j < 4 ==> #[trigger] mma_reg_slot_ok(
                inp,
                lines,
                ctx0,
                plan,
                st,
                g,
                lane,
                li,
                j,
            ),
        _ => false,
    }
}

/// (3) Exact per-panel accumulator step count matching `panel_steps_before`.
#[verifier::opaque]
pub open spec fn mma_acc_steps_ok(plan: &PipelinePlan, st: CtaState, g: PipeGhost) -> bool {
    match (plan.kind, &plan.compute) {
        (PipelineKind::MmaSync { m_panels, n_panels, .. }, ComputeSites::Mma { .. }) => forall|
            lane: int,
            mp: int,
            np: int,
            j: int,
        |
            0 <= lane < 32 && 0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j < 4
                ==> #[trigger] mma_acc_step_slot_ok(plan, st, g, lane, mp, np, j),
        _ => false,
    }
}

/// Complete `MmaSync`-specific CTA invariant accompanying `pipe_common_inv`.
pub open spec fn mma_extra_inv(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    st: CtaState,
    g: PipeGhost,
) -> bool {
    &&& st.pending_wgmmas.len() == 0
    &&& mma_lockstep_ok(plan, st, g)
    &&& (g.phase == 1 && g.k_col > 0 && g.t_iter[0] < g.k_col ==> prev_tiles_data_ok(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        plan.rl,
        (g.k_col - 1) as nat,
        st,
    ))
    &&& mma_regs_ok(inp, lines, ctx0, plan, st, g)
    &&& mma_acc_steps_ok(plan, st, g)
}

/// `PipelineStepCtx` wrapper for `mma_extra_inv`.
pub open spec fn mma_extra(pc: PipelineStepCtx, st: CtaState, g: PipeGhost) -> bool {
    mma_extra_inv(
        &pc.vc.s,
        &pc.vc.l,
        &pc.vc.inp,
        pc.place(),
        pc.lines(),
        pc.ctx0(),
        pc.vc.mem,
        &pc.plan,
        st,
        g,
    )
}

/// Named trigger predicate: some site in `steps[0..k]` has `(mp, np, ks)` with `pc < limit`.
pub open spec fn has_panel_step_before(
    steps: Seq<MmaStepSite>,
    k: int,
    pc: nat,
    mp: u32,
    np: u32,
    ks: int,
) -> bool {
    exists|i: int|
        0 <= i < k && (#[trigger] steps[i]).mp == mp && steps[i].np == np && steps[i].ks
            == ks as u32 && (steps[i].pc as nat) < pc
}

pub proof fn lemma_int_seq_set_elem(xs: Seq<int>, x: int)
    requires
        int_seq_set(xs).contains(x),
    ensures
        exists|p: int| 0 <= p < xs.len() && xs[p] == x,
    decreases xs.len(),
{
    if xs.len() > 0 {
        if xs.last() == x {
            assert(xs[xs.len() - 1] == x);
        } else {
            lemma_int_seq_set_elem(xs.drop_last(), x);
            let p = choose|p: int| 0 <= p < xs.drop_last().len() && xs.drop_last()[p] == x;
            assert(xs[p] == x);
        }
    }
}

pub proof fn lemma_panel_steps_step_pc(
    steps: Seq<MmaStepSite>,
    k: int,
    pc: nat,
    mp: u32,
    np: u32,
    hit: Option<int>,
)
    requires
        0 <= k <= steps.len(),
        mma_steps_sorted(steps),
        match hit {
            None => forall|i: int| 0 <= i < k ==> (#[trigger] steps[i]).pc as nat != pc,
            Some(idx) => 0 <= idx < k && steps[idx].pc as nat == pc,
        },
    ensures
        (forall|i: int| 0 <= i < k ==> (#[trigger] steps[i]).pc as nat >= pc)
            ==> panel_steps_before(steps, k, pc, mp, np) == 0,
        match hit {
            None => panel_steps_before(steps, k, pc + 1, mp, np) == panel_steps_before(
                steps,
                k,
                pc,
                mp,
                np,
            ),
            Some(idx) => panel_steps_before(steps, k, pc + 1, mp, np) == panel_steps_before(
                steps,
                k,
                pc,
                mp,
                np,
            ) + (if steps[idx].mp == mp && steps[idx].np == np {
                1nat
            } else {
                0nat
            }),
        },
    decreases k,
{
    reveal(mma_steps_sorted);
    if k > 0 {
        match hit {
            None => {
                lemma_panel_steps_step_pc(steps, k - 1, pc, mp, np, None);
            },
            Some(idx) => {
                if idx == k - 1 {
                    assert forall|i: int| 0 <= i < k - 1 implies (#[trigger] steps[i]).pc as nat
                        != pc by {
                        assert(steps[i].pc < steps[idx].pc);
                    }
                    lemma_panel_steps_step_pc(steps, k - 1, pc, mp, np, None);
                } else {
                    assert(steps[k - 1].pc > steps[idx].pc);
                    lemma_panel_steps_step_pc(steps, k - 1, pc, mp, np, Some(idx));
                }
            },
        }
    }
}

/// Inductive helper: count of `steps[0..k]` with `(mp, np)` and `ks < ks_lim` equals `ks_lim`
/// once `k` passes all `ks < ks_lim` sites and stops before any `ks >= ks_lim` site.
pub proof fn lemma_panel_steps_count_exact(
    steps: Seq<MmaStepSite>,
    k_steps: u32,
    mp: u32,
    np: u32,
    ks_lim: nat,
    pc: nat,
    k: int,
)
    requires
        0 <= k <= steps.len(),
        ks_lim <= k_steps as nat,
        mma_steps_sorted(steps),
        mma_steps_ks_ordered(steps),
        forall|i: int| 0 <= i < steps.len() ==> ((#[trigger] steps[i]).ks as nat) < k_steps as nat,
        forall|ks: int|
            0 <= ks < ks_lim ==> #[trigger] has_panel_step_before(steps, k, pc, mp, np, ks),
        forall|i: int|
            0 <= i < k && (#[trigger] steps[i]).mp == mp && steps[i].np == np && (
            steps[i].pc as nat) < pc ==> (steps[i].ks as nat) < ks_lim,
    ensures
        panel_steps_before(steps, k, pc, mp, np) == ks_lim,
    decreases k,
{
    reveal(mma_steps_sorted);
    reveal(mma_steps_ks_ordered);
    if k == 0 {
        if ks_lim > 0 {
            assert(has_panel_step_before(steps, k, pc, mp, np, 0));
            assert(false);
        }
    } else {
        let last = steps[k - 1];
        if last.mp == mp && last.np == np && (last.pc as nat) < pc {
            assert((last.ks as nat) < ks_lim);
            assert(last.ks as nat == ks_lim - 1) by {
                if (last.ks as nat) < ks_lim - 1 {
                    let ks2 = (ks_lim - 1) as int;
                    assert(has_panel_step_before(steps, k, pc, mp, np, ks2));
                    let i2 = choose|i: int|
                        0 <= i < k && (#[trigger] steps[i]).mp == mp && steps[i].np == np
                            && steps[i].ks == ks2 as u32 && (steps[i].pc as nat) < pc;
                    if i2 < k - 1 {
                        assert(steps[i2].ks < steps[k - 1].ks);
                    }
                    assert(false);
                }
            }
            assert forall|ks: int|
                0 <= ks < (ks_lim - 1) as nat implies #[trigger] has_panel_step_before(
                steps,
                k - 1,
                pc,
                mp,
                np,
                ks,
            ) by {
                assert(has_panel_step_before(steps, k, pc, mp, np, ks));
                let i = choose|i: int|
                    0 <= i < k && (#[trigger] steps[i]).mp == mp && steps[i].np == np && steps[i].ks
                        == ks as u32 && (steps[i].pc as nat) < pc;
                assert(i < k - 1);
            }
            assert forall|i: int|
                0 <= i < k - 1 && (#[trigger] steps[i]).mp == mp && steps[i].np == np && (
                steps[i].pc as nat) < pc implies (steps[i].ks as nat) < (ks_lim - 1) as nat by {
                assert(steps[i].ks < steps[k - 1].ks);
            }
            lemma_panel_steps_count_exact(steps, k_steps, mp, np, (ks_lim - 1) as nat, pc, k - 1);
        } else {
            assert forall|ks: int| 0 <= ks < ks_lim implies #[trigger] has_panel_step_before(
                steps,
                k - 1,
                pc,
                mp,
                np,
                ks,
            ) by {
                assert(has_panel_step_before(steps, k, pc, mp, np, ks));
                let i = choose|i: int|
                    0 <= i < k && (#[trigger] steps[i]).mp == mp && steps[i].np == np && steps[i].ks
                        == ks as u32 && (steps[i].pc as nat) < pc;
                assert(i < k - 1);
            }
            lemma_panel_steps_count_exact(steps, k_steps, mp, np, ks_lim, pc, k - 1);
        }
    }
}

/// Establish `mma_extra_inv` at `cta_initial`.
pub proof fn lemma_mma_extra_init(pc: PipelineStepCtx, st: CtaState, g: PipeGhost)
    requires
        pc.plan.valid(&pc.vc.s, &pc.vc.p, &pc.vc.l, pc.lines()),
        pc.plan.kind is MmaSync,
        st == cta_initial(&pc.vc.p, pc.vc.mem, 32),
        g.phase == 0,
        g.t_iter.len() == 32 && g.acc_steps.len() == 32,
        forall|t: int|
            0 <= t < 32 ==> g.t_iter[t] == 0 && g.acc_steps[t].len() == pc.plan.kind.num_acc() && (
            forall|ai: int| 0 <= ai < pc.plan.kind.num_acc() ==> g.acc_steps[t][ai] == 0),
    ensures
        mma_extra(pc, st, g),
{
    let plan = &pc.plan;
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(mma_compute_sites_ok);
    reveal(mma_lockstep_ok);
    reveal(mma_regs_ok);
    reveal(mma_acc_steps_ok);
    let (m_panels, n_panels) = (plan.kind->MmaSync_m_panels, plan.kind->MmaSync_n_panels);
    let steps = plan.compute->Mma_steps@;
    assert forall|lane: int, mp: int, np: int, j: int|
        0 <= lane < 32 && 0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j
            < 4 implies #[trigger] mma_acc_step_slot_ok(plan, st, g, lane, mp, np, j) by {
        let ai = 4 * (mp * (n_panels as int) + np) + j;
        assert(0 <= ai < plan.kind.num_acc()) by (nonlinear_arith)
            requires
                0 <= mp < m_panels as int,
                0 <= np < n_panels as int,
                0 <= j < 4,
                ai == 4 * (mp * (n_panels as int) + np) + j,
                plan.kind.num_acc() == 4 * (m_panels as nat) * (n_panels as nat),
        ;
        lemma_panel_steps_step_pc(steps, steps.len() as int, 0nat, mp as u32, np as u32, None);
    }
}

/// Preserve `mma_extra_inv` across `BarSync` (`phase 0 -> 1`, `k_col == 0`).
pub proof fn lemma_mma_extra_barsync(
    pc: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
)
    requires
        pc.plan.valid(&pc.vc.s, &pc.vc.p, &pc.vc.l, pc.lines()),
        pc.plan.kind is MmaSync,
        g.phase == 0 && g2.phase == 1 && g2.k_col == 0,
        mma_extra(pc, pre, g),
        post.pending_wgmmas.len() == 0,
        post.threads.len() == 32 && g2.t_iter.len() == 32 && g2.acc_steps.len() == 32,
        forall|t: int|
            0 <= t < 32 ==> (#[trigger] post.threads[t]).pc == pc.plan.barsync_pc as nat + 1
                && g2.t_iter[t] == 0 && g2.acc_steps[t].len() == pc.plan.kind.num_acc() && (forall|
                ai: int,
            |
                0 <= ai < pc.plan.kind.num_acc() ==> g2.acc_steps[t][ai] == 0),
    ensures
        mma_extra(pc, post, g2),
{
    let plan = &pc.plan;
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::compute_valid);
    reveal(mma_compute_sites_ok);
    reveal(mma_lockstep_ok);
    reveal(mma_regs_ok);
    reveal(mma_acc_steps_ok);
    let (m_panels, n_panels) = (plan.kind->MmaSync_m_panels, plan.kind->MmaSync_n_panels);
    let steps = plan.compute->Mma_steps@;
    assert forall|lane: int, mp: int, np: int, j: int|
        0 <= lane < 32 && 0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j
            < 4 implies #[trigger] mma_acc_step_slot_ok(plan, post, g2, lane, mp, np, j) by {
        let ai = 4 * (mp * (n_panels as int) + np) + j;
        assert(0 <= ai < plan.kind.num_acc()) by (nonlinear_arith)
            requires
                0 <= mp < m_panels as int,
                0 <= np < n_panels as int,
                0 <= j < 4,
                ai == 4 * (mp * (n_panels as int) + np) + j,
                plan.kind.num_acc() == 4 * (m_panels as nat) * (n_panels as nat),
        ;
        lemma_panel_steps_step_pc(
            steps,
            steps.len() as int,
            plan.barsync_pc as nat + 1,
            mp as u32,
            np as u32,
            None,
        );
    }
}

/// Lockstep convergence lemma: if lane `t` is at compute site `c_pc > loads[0].pc` with
/// `g.t_iter[t] == g.k_col - 1`, then every lane `u` has `g.t_iter[u] == g.k_col - 1`,
/// `loads[0].pc < u.pc <= c_pc`, and any lane `u` with `u.pc < c_pc` is not at any compute PC.
pub proof fn lemma_mma_lockstep_converge(
    pc: PipelineStepCtx,
    st: CtaState,
    g: PipeGhost,
    t: int,
    c_pc: usize,
)
    requires
        pc.plan.valid(&pc.vc.s, &pc.vc.p, &pc.vc.l, pc.lines()),
        pc.plan.kind is MmaSync,
        0 <= t < 32,
        g.phase == 1,
        pipe_phase1_ok(
            &pc.vc.s,
            &pc.vc.l,
            &pc.vc.inp,
            pc.place(),
            pc.lines(),
            pc.ctx0(),
            pc.vc.mem,
            &pc.plan,
            pc.num_iters(),
            st,
            g,
        ),
        mma_lockstep_ok(&pc.plan, st, g),
        st.threads[t].pc == c_pc as nat,
        is_compute_pc(&pc.plan.compute, c_pc),
        c_pc > pc.plan.compute->Mma_loads@[0].pc,
    ensures
        g.k_col > 0,
        forall|u: int|
            #![trigger st.threads[u]]
            0 <= u < 32 ==> g.t_iter[u] == (g.k_col - 1) as nat && (
            pc.plan.compute->Mma_loads@[0].pc as nat) < st.threads[u].pc && st.threads[u].pc
                <= c_pc as nat && (st.threads[u].pc < c_pc as nat ==> !is_compute_pc(
                &pc.plan.compute,
                st.threads[u].pc as usize,
            )),
{
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let plan = &pc.plan;
    let lines = pc.lines();
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(plan.compute is Mma && plan.compute->Mma_loads@.len() > 0) by {
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
    }
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    assert(plan.wait_full_pc + 1 < loads[0].pc && c_pc < plan.arrive_empty_pc
        && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc
        && plan.ret_pc + 1 == lines.len() && col_advance_pc(plan) == loads[0].pc) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
    }
    reveal(pipe_phase1_ok);
    reveal(mma_lockstep_ok);
    let _ = st.threads[t];
    assert(g.k_col > 0 && g.t_iter[t] == (g.k_col - 1) as nat);
    assert(lane_site_count(plan, st, g, t, c_pc) == (g.k_col - 1) as nat);
    assert forall|u: int| #![trigger st.threads[u]] 0 <= u < 32 implies g.t_iter[u] == (g.k_col
        - 1) as nat && (plan.compute->Mma_loads@[0].pc as nat) < st.threads[u].pc
        && st.threads[u].pc <= c_pc as nat && (st.threads[u].pc < c_pc as nat ==> !is_compute_pc(
        &plan.compute,
        st.threads[u].pc as usize,
    )) by {
        let _ = st.threads[u];
        if exists|li: int| 0 <= li < loads.len() && loads[li].pc == c_pc {
            let li = choose|li: int| 0 <= li < loads.len() && loads[li].pc == c_pc;
            assert(lane_site_count(plan, st, g, u, loads[li].pc) == lane_site_count(
                plan,
                st,
                g,
                0,
                loads[li].pc,
            ));
            assert(lane_site_count(plan, st, g, t, loads[li].pc) == lane_site_count(
                plan,
                st,
                g,
                0,
                loads[li].pc,
            ));
        } else {
            let si = choose|si: int| 0 <= si < steps.len() && steps[si].pc == c_pc;
            assert(lane_site_count(plan, st, g, u, steps[si].pc) == lane_site_count(
                plan,
                st,
                g,
                0,
                steps[si].pc,
            ));
            assert(lane_site_count(plan, st, g, t, steps[si].pc) == lane_site_count(
                plan,
                st,
                g,
                0,
                steps[si].pc,
            ));
        }
        assert(g.t_iter[u] == (g.k_col - 1) as nat && (loads[0].pc as nat) < st.threads[u].pc
            <= c_pc as nat);
        if st.threads[u].pc < c_pc as nat && is_compute_pc(
            &plan.compute,
            st.threads[u].pc as usize,
        ) {
            let c2 = st.threads[u].pc as usize;
            assert((c2 as nat) == st.threads[u].pc);
            assert(lane_site_count(plan, st, g, t, c2) == g.k_col);
            assert(lane_site_count(plan, st, g, u, c2) == (g.k_col - 1) as nat);
            if exists|li: int| 0 <= li < loads.len() && loads[li].pc == c2 {
                let li = choose|li: int| 0 <= li < loads.len() && loads[li].pc == c2;
                assert(lane_site_count(plan, st, g, u, loads[li].pc) == lane_site_count(
                    plan,
                    st,
                    g,
                    0,
                    loads[li].pc,
                ));
                assert(lane_site_count(plan, st, g, t, loads[li].pc) == lane_site_count(
                    plan,
                    st,
                    g,
                    0,
                    loads[li].pc,
                ));
            } else {
                let si = choose|si: int| 0 <= si < steps.len() && steps[si].pc == c2;
                assert(lane_site_count(plan, st, g, u, steps[si].pc) == lane_site_count(
                    plan,
                    st,
                    g,
                    0,
                    steps[si].pc,
                ));
                assert(lane_site_count(plan, st, g, t, steps[si].pc) == lane_site_count(
                    plan,
                    st,
                    g,
                    0,
                    steps[si].pc,
                ));
            }
            assert(false);
        }
    }
    assert forall|u: int| 0 <= u < 32 implies g.t_iter[u] == (g.k_col - 1) as nat by {
        let _ = st.threads[u];
    }
}

} // verus!
