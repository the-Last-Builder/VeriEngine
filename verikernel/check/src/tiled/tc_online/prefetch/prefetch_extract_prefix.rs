//! Validate the initialization and prologue prefixes and transfer them to the plan.
use super::prefetch_extract_init::*;
use super::prefetch_extract_pro::*;
use super::prefetch_extract_pro_slot::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_eval::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use vstd::prelude::*;

verus! {

/// Transparent conjunction of `pf_init_prefix_ctrl` and `pf_init_prefix_sites`.
pub(super) open spec fn pf_init_prefix_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    io: PfInitOut,
) -> bool {
    pf_init_prefix_ctrl(l, lay, env, lines, sa, io) && pf_init_prefix_sites(
        l,
        lay,
        env,
        lines,
        sa,
        io,
    )
}

/// Opaque prologue prefix validity on `sa_pro[barsync_pc..loop_hdr_pc]`.
#[verifier::opaque]
pub(super) open spec fn pf_pro_prefix_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa: Seq<PfSymFile>,
    barsync_pc: usize,
    po: PfProOut,
) -> bool {
    &&& barsync_pc < po.pro_br_pc < po.pro_join_pc < po.loop_hdr_pc < lines.len()
    &&& sa.len() == po.loop_hdr_pc
    &&& (forall|pc: int|
        barsync_pc < pc < po.pro_br_pc ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& (po.pro_br_pred.id as int) < sa[po.pro_br_pc as int].p@.len()
    &&& sa[po.pro_br_pc as int].p@[po.pro_br_pred.id as int] == PfSymPred::IsLeader
    &&& pf_branch_if_neg(lines, po.pro_br_pc as int, po.pro_br_pred, po.pro_join_pc as int)
    &&& pf_sym_subsumes(sa[po.pro_br_pc as int], sa[po.pro_br_pc as int + 1])
    &&& pf_sym_subsumes(sa[po.pro_br_pc as int], sa[po.pro_join_pc as int])
    &&& po.pro_slots@.len() == (lay.stages - 1) as nat
    &&& (forall|s: int|
        #![trigger po.pro_slots@[s]]
        0 <= s < (lay.stages - 1) as nat ==> {
            let ps = po.pro_slots@[s];
            &&& (s > 0 ==> po.pro_slots@[s - 1].expect_pc < ps.a_pc)
            &&& pf_pro_slot_ok(
                lay,
                lines,
                sa,
                ps,
                s,
                po.pro_br_pc,
                po.pro_join_pc,
                sa[ps.expect_pc as int + 1],
            )
        })
    &&& (forall|pc: int|
        po.pro_br_pc < pc < po.pro_join_pc && !(exists|s: int|
            0 <= s < (lay.stages - 1) as nat && (po.pro_slots@[s].a_pc == pc
                || po.pro_slots@[s].b_pc == pc || po.pro_slots@[s].expect_pc == pc))
            ==> pf_pure_line_ok(l, env, lines[pc], sa[pc], sa[pc + 1]))
    &&& (forall|pc: int|
        po.pro_join_pc <= pc < po.loop_hdr_pc - 1 ==> pf_pure_line_ok(
            l,
            env,
            #[trigger] lines[pc],
            sa[pc],
            sa[pc + 1],
        ))
    &&& pf_pure_line_ok(
        l,
        env,
        lines[po.loop_hdr_pc as int - 1],
        sa[po.loop_hdr_pc as int - 1],
        po.mid_at_hdr,
    )
}

/// Transparent conjunction of `pf_init_prefix_ok` and `pf_pro_prefix_ok`.
pub(super) open spec fn pf_init_pro_prefix_ok(
    l: &CoreLaunch,
    lay: PrefetchLayout,
    env: PfSymEnv,
    lines: Seq<FlatPtxLine>,
    sa_init: Seq<PfSymFile>,
    sa_pro: Seq<PfSymFile>,
    io: PfInitOut,
    po: PfProOut,
) -> bool {
    let f = sa_pro[io.barsync_pc as int + 1];
    &&& pf_init_prefix_ok(l, lay, env, lines, sa_init, io)
    &&& pf_pro_prefix_ok(l, lay, env, lines, sa_pro, io.barsync_pc, po)
    &&& f.r@ == io.cur_after_bar.r@ && f.rd@ == io.cur_after_bar.rd@ && f.p@ == io.cur_after_bar.p@
        && f.f@ == io.cur_after_bar.f@
}

pub(super) proof fn lemma_pf_finish_init(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    sa_init: Seq<PfSymFile>,
    io: PfInitOut,
)
    requires
        sa_init.len() == plan.barsync_pc + 1 && plan.sym_at@.len() == plan.ret_pc + 1 && plan.ret_pc
            < lines.len(),
        plan.barsync_pc < plan.ret_pc,
        forall|k: int| 0 <= k <= plan.barsync_pc ==> plan.sym_at@[k] == sa_init[k],
        ({
            let f = plan.sym_at@[plan.barsync_pc as int + 1];
            f.r@ == io.cur_after_bar.r@ && f.rd@ == io.cur_after_bar.rd@ && f.p@
                == io.cur_after_bar.p@ && f.f@ == io.cur_after_bar.f@
        }),
        pf_init_prefix_ok(l, plan.lay, plan.env, lines, sa_init, io),
        plan.init_br_pc == io.init_br_pc && plan.init_br_pred == io.init_br_pred && plan.init_sites@
            == io.init_sites@ && plan.init_fence_pc == io.init_fence_pc && plan.init_join_pc
            == io.init_join_pc && plan.barsync_pc == io.barsync_pc,
    ensures
        pf_init_valid(plan, l, lines),
{
    reveal(pf_init_prefix_ctrl);
    reveal(pf_init_prefix_sites);
    reveal(pf_init_valid);
    reveal(pf_init_sites_ordered_unique);
    assert forall|k: int| 0 <= k <= plan.barsync_pc implies (#[trigger] plan.sym_at@[k])
        == sa_init[k] by {}
}

pub(super) proof fn lemma_pf_finish_pro(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    sa_pro: Seq<PfSymFile>,
    po: PfProOut,
)
    requires
        sa_pro.len() == plan.loop_hdr_pc && plan.sym_at@.len() == plan.ret_pc + 1 && plan.ret_pc
            < lines.len(),
        plan.barsync_pc < plan.loop_hdr_pc < plan.ret_pc,
        forall|k: int| 0 <= k < plan.loop_hdr_pc ==> plan.sym_at@[k] == sa_pro[k],
        pf_pro_prefix_ok(l, plan.lay, plan.env, lines, sa_pro, plan.barsync_pc, po),
        plan.pro_br_pc == po.pro_br_pc && plan.pro_br_pred == po.pro_br_pred && plan.pro_slots@
            == po.pro_slots@ && plan.pro_join_pc == po.pro_join_pc && plan.loop_hdr_pc
            == po.loop_hdr_pc,
        pf_sym_loop_entry_ok(
            plan.lay.stages,
            plan.acc_regs(),
            po.mid_at_hdr,
            plan.sym_at@[plan.loop_hdr_pc as int],
        ),
    ensures
        pf_pro_valid(plan, l, lines),
{
    reveal(pf_pro_prefix_ok);
    reveal(pf_pro_valid);
    reveal(pf_pro_slot_ok);
    assert forall|k: int| 0 <= k < plan.loop_hdr_pc implies (#[trigger] plan.sym_at@[k])
        == sa_pro[k] by {}
    assert(pf_pure_line_ok(
        l,
        plan.env,
        lines[plan.loop_hdr_pc as int - 1],
        plan.sym_at@[plan.loop_hdr_pc as int - 1],
        po.mid_at_hdr,
    ) && pf_sym_loop_entry_ok(
        plan.lay.stages,
        plan.acc_regs(),
        po.mid_at_hdr,
        plan.sym_at@[plan.loop_hdr_pc as int],
    ));
}

/// Isolated prologue wrapper packing `pf_pro_prefix_ok`.
fn pf_extract_pro_wrap(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
    barsync_pc: usize,
    cur_after_bar: PfSymFile,
) -> (out: Option<PfProOut>)
    requires
        barsync_pc + 1 < lines@.len() <= usize::MAX,
        old(sym_at)@.len() == barsync_pc + 1,
        pf_sym_dims_ok(cur_after_bar, p),
        2 <= lay.stages <= 16,
        (lay.stages as int) * (lay.slot_stride as int) <= 1048576,
        lay.b_off < lay.slot_stride,
        pf_env_matches_lay(*env, *lay),
    ensures
        out is Some ==> {
            let po = out->Some_0;
            let sa = final(sym_at)@;
            &&& barsync_pc < po.pro_br_pc < po.pro_join_pc < po.loop_hdr_pc < lines@.len()
            &&& sa.len() == po.loop_hdr_pc
            &&& pf_sym_dims_ok(po.mid_at_hdr, p)
            &&& (forall|k: int| 0 <= k <= barsync_pc ==> sa[k] == old(sym_at)@[k])
            &&& (forall|k: int|
                barsync_pc < k < po.loop_hdr_pc ==> pf_sym_dims_ok(#[trigger] sa[k], p))
            &&& sa[barsync_pc as int + 1] == cur_after_bar
            &&& pf_pro_prefix_ok(l, *lay, *env, lines@, sa, barsync_pc, po)
        },
{
    let pro_out = pf_extract_pro(p, l, lay, env, lines, sym_at, barsync_pc, cur_after_bar)?;
    proof {
        reveal(pf_pro_prefix_ok);
    }
    Some(pro_out)
}

type PfInitProOut = (PfInitOut, PfProOut, Ghost<Seq<PfSymFile>>, Ghost<Seq<PfSymFile>>);

/// Extract init + prologue prefix and pack `pf_init_pro_prefix_ok`.
pub(super) fn pf_extract_init_pro(
    p: &KernelProgram,
    l: &CoreLaunch,
    lay: &PrefetchLayout,
    env: &PfSymEnv,
    lines: &Vec<FlatPtxLine>,
    sym_at: &mut Vec<PfSymFile>,
) -> (out: Option<PfInitProOut>)
    requires
        lines@.len() > 0 && lines@.len() <= usize::MAX,
        old(sym_at)@.len() == 0,
        2 <= lay.stages <= 16,
        lay.num_threads == 128 || lay.num_threads == 32,
        (lay.stages as int) * (lay.slot_stride as int) <= 1048576,
        lay.b_off < lay.slot_stride,
        pf_env_matches_lay(*env, *lay),
    ensures
        out is Some ==> {
            let (io, po, sa_init_g, sa_pro_g) = out->Some_0;
            let sa_init = sa_init_g@;
            let sa_pro = sa_pro_g@;
            &&& io.init_br_pc < io.init_fence_pc < io.init_join_pc
            &&& io.barsync_pc == io.init_join_pc + 1
            &&& io.barsync_pc < po.pro_br_pc < po.pro_join_pc < po.loop_hdr_pc < lines@.len()
            &&& sa_init.len() == io.barsync_pc + 1
            &&& sa_pro.len() == po.loop_hdr_pc && final(sym_at)@ == sa_pro
            &&& pf_sym_dims_ok(po.mid_at_hdr, p)
            &&& (forall|k: int|
                0 <= k <= io.barsync_pc ==> pf_sym_dims_ok(#[trigger] sa_init[k], p))
            &&& (forall|i: int| 0 <= i < p.reg_r_count ==> sa_init[0].r@[i] == PfSymU32::Unknown)
            &&& (forall|i: int| 0 <= i < p.reg_rd_count ==> sa_init[0].rd@[i] == PfSymU64::Unknown)
            &&& (forall|i: int| 0 <= i < p.reg_p_count ==> sa_init[0].p@[i] == PfSymPred::Unknown)
            &&& (forall|i: int| 0 <= i < p.reg_f_count ==> sa_init[0].f@[i] == PfSymF32::Unknown)
            &&& (forall|k: int| 0 <= k <= io.barsync_pc ==> sa_pro[k] == sa_init[k])
            &&& (forall|k: int|
                io.barsync_pc < k < po.loop_hdr_pc ==> pf_sym_dims_ok(#[trigger] sa_pro[k], p))
            &&& pf_init_pro_prefix_ok(l, *lay, *env, lines@, sa_init, sa_pro, io, po)
        },
{
    let init_out = pf_extract_init(p, l, lay, env, lines, sym_at)?;
    let ghost sa_init = sym_at@;
    let cur_after_bar = init_out.cur_after_bar.clone_file();
    let pro_out = pf_extract_pro_wrap(
        p,
        l,
        lay,
        env,
        lines,
        sym_at,
        init_out.barsync_pc,
        cur_after_bar,
    )?;
    let ghost sa_pro = sym_at@;
    Some((init_out, pro_out, Ghost(sa_init), Ghost(sa_pro)))
}

} // verus!
