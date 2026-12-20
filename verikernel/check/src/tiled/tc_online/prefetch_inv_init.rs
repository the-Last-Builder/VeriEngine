//! Instruction counts, fragment values, and the composition and initialization of the CTA invariant.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::spec_laws::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

/// Number of `issue_pcs[0..4]` strictly less than `pc`.
pub open spec fn pf_wgmma_issued_before(issue_pcs: Seq<usize>, pc: nat) -> nat
    decreases issue_pcs.len(),
{
    if issue_pcs.len() == 0 {
        0nat
    } else {
        pf_wgmma_issued_before(issue_pcs.drop_last(), pc) + (if issue_pcs.last() < pc {
            1nat
        } else {
            0nat
        })
    }
}

/// Number of `store_sites[0..k]` strictly less than `pc`.
pub open spec fn pf_scalar_before(sites: Seq<PfScalarStoreSite>, pc: nat) -> nat
    decreases sites.len(),
{
    if sites.len() == 0 {
        0nat
    } else {
        pf_scalar_before(sites.drop_last(), pc) + (if sites.last().pc < pc {
            1nat
        } else {
            0nat
        })
    }
}

/// Number of `epi_store_sites[0..nb]` strictly less than `pc`.
pub open spec fn pf_tma_stores_before(sites: Seq<PfTmaStoreSite>, pc: nat) -> nat
    decreases sites.len(),
{
    if sites.len() == 0 {
        0nat
    } else {
        pf_tma_stores_before(sites.drop_last(), pc) + (if sites.last().pc < pc {
            1nat
        } else {
            0nat
        })
    }
}

/// Exact BF16 input element `(bits, ideal)` loaded into `(lane, i, h)` by `ld_sites[4*ks + pi]`.
pub open spec fn pf_ld_frag_cell(
    rc: PfRingCtx,
    k_tile: nat,
    ks: int,
    pi: int,
    lane: int,
    i: int,
    h: int,
) -> (int, Cut) {
    let is_b = pi >= 2;
    let panel = pi % 2;
    let r_loc = 16 * panel + 8 * (i % 2) + (lane / 4);
    let c_loc = 16 * ks + 8 * (i / 2) + 2 * (lane % 4) + h;
    let r_g = (if is_b {
        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
    } else {
        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
    }) + r_loc;
    let c_g = (k_tile as int) * 64 + c_loc;
    let buf = if is_b {
        rc.lay.rhs_buf
    } else {
        rc.lay.lhs_buf
    };
    let bits = old_bits(&rc.inp, buf as int, seq![r_g, c_g]);
    (bits, Cut::point(Storage::Bf16.decode(bits)))
}

/// (3) Accumulator values & ideal cuts, pending WGMMAs, and Blackwell loaded fragments.
pub open spec fn pf_acc_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    &&& pf_acc_regs_inv(se, plan, g, st)
    &&& pf_acc_wgmma_inv(se, plan, g, st)
    &&& pf_acc_mma_inv(se, plan, g, st)
}

/// (4a) Epilogue ghost sequence shapes.
pub open spec fn pf_epi_shapes_inv(rc: PfRingCtx, g: PrefetchGhost) -> bool {
    let n = rc.lay.num_threads as nat;
    let nb = rc.lay.n_blks as nat;
    &&& g.epi_st_done.len() == 4
    &&& g.epi_fenced.len() == n
    &&& g.epi_store_retired.len() == nb && g.epi_store_ev_base.len() == nb
    &&& g.scalar_stored.len() == n && g.scalar_ev_idx.len() == n
    &&& (forall|t: int| 0 <= t < n ==> (#[trigger] g.scalar_ev_idx[t]).len() == 32)
}

/// (4) Epilogue convert / StMatrix / fence / barrier / TMA-store / scalar-store invariant.
pub open spec fn pf_epi_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    &&& pf_epi_shapes_inv(se.rc, g)
    &&& pf_epi_tma_smem_inv(se, plan, g, st)
    &&& pf_epi_tma_stores_inv(se, plan, g, st)
    &&& pf_epi_scalar_inv(se, plan, g, st)
}

/// Complete inductive CTA invariant (transparent conjunction of 5 opaque parts).
pub open spec fn pf_cta_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    &&& pf_ctrl_inv(se, plan, g, st)
    &&& pf_sym_inv(se, plan, g, st)
    &&& pf_acc_inv(se, plan, g, st)
    &&& pf_epi_inv(se, plan, g, st)
    &&& pf_events_inv(se, plan, g, st)
}

/// Scalar PC-order projection from `pf_plan_valid` (1 reveal per assert-by).
pub proof fn lemma_pf_plan_pc_order(
    plan: &PrefetchPlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
)
    requires
        pf_plan_valid(plan, s, p, l, lines),
    ensures
        plan.init_br_pc < plan.init_fence_pc < plan.init_join_pc,
        plan.barsync_pc == plan.init_join_pc + 1,
        plan.barsync_pc < plan.pro_br_pc < plan.pro_join_pc < plan.loop_hdr_pc,
        plan.loop_br_pc == plan.loop_hdr_pc + 2,
        plan.loop_br_pc < plan.prod.outer_br_pc && plan.prod.inner_br_pc == plan.prod.outer_br_pc
            + 1,
        plan.prod.inner_br_pc < plan.prod.wait_empty_lbl_pc && plan.prod.wait_empty_pc
            == plan.prod.wait_empty_lbl_pc + 1,
        plan.prod.wait_empty_pc + 1 < plan.prod.a_pc < plan.prod.b_pc < plan.prod.expect_pc
            && plan.prod.expect_pc < plan.prod.inner_join_pc && plan.prod.outer_join_pc
            == plan.prod.inner_join_pc + 1,
        plan.prod.outer_join_pc < plan.wait_full_lbl_pc && plan.wait_full_pc
            == plan.wait_full_lbl_pc + 1,
        plan.wait_full_pc + 1 < plan.arrive_empty_pc < plan.loop_back_pc,
        plan.loop_exit_pc == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc < lines.len(),
{
    assert(plan.ret_pc < lines.len()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(plan.init_br_pc < plan.init_fence_pc < plan.init_join_pc && plan.barsync_pc
        == plan.init_join_pc + 1) by {
        reveal(pf_init_valid);
    }
    assert(plan.barsync_pc < plan.pro_br_pc < plan.pro_join_pc < plan.loop_hdr_pc) by {
        reveal(pf_pro_valid);
    }
    assert(plan.loop_br_pc == plan.loop_hdr_pc + 2 && plan.loop_br_pc < plan.prod.outer_br_pc
        && plan.prod.inner_br_pc == plan.prod.outer_br_pc + 1 && plan.prod.inner_br_pc
        < plan.prod.wait_empty_lbl_pc && plan.prod.wait_empty_pc == plan.prod.wait_empty_lbl_pc + 1
        && plan.prod.wait_empty_pc + 1 < plan.prod.a_pc < plan.prod.b_pc < plan.prod.expect_pc
        && plan.prod.expect_pc < plan.prod.inner_join_pc && plan.prod.outer_join_pc
        == plan.prod.inner_join_pc + 1 && plan.prod.outer_join_pc < plan.wait_full_lbl_pc
        && plan.wait_full_pc == plan.wait_full_lbl_pc + 1 && plan.wait_full_pc + 1
        < plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc == plan.loop_back_pc + 1
        && plan.loop_exit_pc < plan.ret_pc) by {
        reveal(pf_loop_ctrl_valid);
    }
}

/// Helper: zero `pf_*_before` counts and positive epilogue PCs when `plan.loop_exit_pc > 0`.
proof fn lemma_pf_before_zero(plan: &PrefetchPlan, l: &CoreLaunch, lines: Seq<FlatPtxLine>)
    requires
        pf_epi_valid(plan, l, lines),
        plan.loop_exit_pc > 0,
        plan.flavor is WgmmaTmaEpi ==> 1 <= plan.lay.n_blks <= 4,
    ensures
        match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi {
                epi_cvt_sites,
                epi_st_sites,
                epi_fence_pc,
                epi_wait_pc,
                epi_br_pc,
                epi_store_sites,
                epi_commit_pc,
                epi_bulk_wait_pc,
                ..
            } => {
                &&& pf_tma_stores_before(epi_store_sites@, 0) == 0nat
                &&& epi_fence_pc > 0 && epi_wait_pc > 0 && epi_br_pc > 0
                &&& epi_commit_pc > 0 && epi_bulk_wait_pc > 0
                &&& epi_st_sites@.len() == 4 * (plan.lay.n_blks as int)
                &&& epi_cvt_sites@.len() == 16 * (plan.lay.n_blks as int)
                &&& (forall|sc: int|
                    0 <= sc < 4 * (plan.lay.n_blks as int) ==> (#[trigger] epi_st_sites@[sc]).pc
                        > 0)
                &&& (forall|sc: int, ri: int|
                    0 <= sc < 4 * (plan.lay.n_blks as int) && 0 <= ri < 4 ==> (
                    #[trigger] epi_cvt_sites@[4 * sc + ri]).pc > 0)
            },
            PrefetchFlavor::MmaScalarEpi { store_sites, .. } => {
                pf_scalar_before(store_sites@, 0) == 0nat
            },
        },
{
    reveal(pf_epi_valid);
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { epi_cvt_sites, epi_st_sites, epi_store_sites, .. } => {
            assert forall|k: int| 0 <= k < epi_store_sites@.len() implies (
            #[trigger] epi_store_sites@[k]).pc > 0 by {}
            lemma_tma_before_zero_aux(epi_store_sites@);
            assert forall|sc: int, ri: int|
                0 <= sc < 4 * (plan.lay.n_blks as int) && 0 <= ri < 4 implies (
            #[trigger] epi_cvt_sites@[4 * sc + ri]).pc > 0 by {
                assert(epi_st_sites@[sc].pc > 0);
            }
        },
        PrefetchFlavor::MmaScalarEpi { store_sites, .. } => {
            assert forall|k: int| 0 <= k < store_sites@.len() implies (
            #[trigger] store_sites@[k]).pc > 0 by {}
            lemma_scalar_before_zero_aux(store_sites@);
        },
    }
}

proof fn lemma_tma_before_zero_aux(sites: Seq<PfTmaStoreSite>)
    requires
        forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc > 0,
    ensures
        pf_tma_stores_before(sites, 0) == 0nat,
    decreases sites.len(),
{
    if sites.len() > 0 {
        let prev = sites.drop_last();
        assert forall|k: int| 0 <= k < prev.len() implies (#[trigger] prev[k]).pc > 0 by {
            assert(prev[k] == sites[k]);
        }
        lemma_tma_before_zero_aux(prev);
        assert(sites.last() == sites[sites.len() - 1]);
    }
}

proof fn lemma_scalar_before_zero_aux(sites: Seq<PfScalarStoreSite>)
    requires
        forall|k: int| 0 <= k < sites.len() ==> (#[trigger] sites[k]).pc > 0,
    ensures
        pf_scalar_before(sites, 0) == 0nat,
    decreases sites.len(),
{
    if sites.len() > 0 {
        let prev = sites.drop_last();
        assert forall|k: int| 0 <= k < prev.len() implies (#[trigger] prev[k]).pc > 0 by {
            assert(prev[k] == sites[k]);
        }
        lemma_scalar_before_zero_aux(prev);
        assert(sites.last() == sites[sites.len() - 1]);
    }
}

/// Isolated `pf_ctrl_inv` at `cta_initial`.
proof fn lemma_pf_init_ctrl(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_step_env_ok(se),
        spec_mem_well_formed(se.rc.mem),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
    ensures
        pf_ctrl_inv(
            se,
            plan,
            pf_init_ghost(se.rc.lay),
            cta_initial(p, se.rc.mem, se.contexts.len()),
        ),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    let st = cta_initial(p, rc.mem, se.contexts.len());
    let g = pf_init_ghost(rc.lay);
    let n = rc.lay.num_threads as nat;
    assert(n == 128 || n == 32) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_cta_initial_well_formed(p, rc.mem, n);
    assert(forall|i: int|
        0 <= i < plan.init_sites@.len() ==> (#[trigger] plan.init_sites@[i]).pc > 0) by {
        reveal(pf_init_valid);
    }
    assert(Seq::new(0nat, |_k: int| (plan.loop_br_pc as nat, false)) =~= Seq::<
        (nat, bool),
    >::empty());
    assert(st.next_bulk_group == Map::<nat, nat>::empty());
    reveal(pf_ctrl_inv);
}

/// Isolated `pf_epi_inv` at `cta_initial`.
proof fn lemma_pf_init_epi(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
    ensures
        pf_epi_inv(
            se,
            plan,
            pf_init_ghost(se.rc.lay),
            cta_initial(p, se.rc.mem, se.contexts.len()),
        ),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    assert((rc.lay.is_tma_epi() ==> rc.lay.num_threads == 128 && 1 <= rc.lay.n_blks <= 4) && (
    !rc.lay.is_tma_epi() ==> rc.lay.num_threads == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    assert((plan.flavor is WgmmaTmaEpi) == rc.lay.is_tma_epi()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    lemma_pf_before_zero(plan, &rc.l, se.lines);
    reveal(pf_epi_tma_smem_inv);
    reveal(pf_epi_tma_stores_inv);
    reveal(pf_epi_scalar_inv);
    reveal(spec_thread_bulk_group);
}

/// Establish `pf_cta_inv` on `cta_initial`.
pub proof fn lemma_pf_init_inv(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_step_env_ok(se),
        spec_mem_well_formed(se.rc.mem),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
    ensures
        pf_cta_inv(
            se,
            plan,
            pf_init_ghost(se.rc.lay),
            cta_initial(p, se.rc.mem, se.contexts.len()),
        ),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_init_ctrl(se, p, plan);
    lemma_pf_init_epi(se, p, plan);
    let rc = se.rc;
    let st = cta_initial(p, rc.mem, se.contexts.len());
    let g = pf_init_ghost(rc.lay);
    let n = rc.lay.num_threads as nat;
    assert(pf_sym_inv(se, plan, g, st)) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(pf_sym_inv);
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] st.threads[t];
            let ec = pf_eval_ctx(rc, g, t);
            let ac = PfAgreeCtx { l: rc.l, place: rc.place, ctx: se.contexts[t], ec };
            let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
            plan.sym_at@[0].agrees(ac, th, iv)
        } by {
            reveal(PfSymFile::agrees);
        }
    }
    assert(pf_acc_inv(se, plan, g, st)) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(pf_acc_regs_inv);
        reveal(pf_acc_wgmma_inv);
        reveal(pf_acc_mma_inv);
        reveal(pf_acc_val_ok);
        reveal(PrefetchLayout::valid);
        assert forall|t: int, ai: int|
            #![trigger g.acc_words[t], g.acc_steps[ai]]
            0 <= t < n && 0 <= ai < rc.lay.num_acc() implies pf_acc_val_ok(
            rc,
            plan,
            g.acc_steps[ai],
            t,
            ai,
            g.acc_words[t][ai],
            g.acc_ideals[t][ai],
        ) by {
            lemma_zero(false);
        }
    }
    assert(pf_events_inv(se, plan, g, st)) by {
        reveal(pf_events_inv);
    }
}

} // verus!
