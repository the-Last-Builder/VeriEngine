//! Verified symbolic scanner for CTA prologue (`0..=split_bra_pc`), checking
//! monotone PC ordering, `mbarrier.init` sites, `fence.mbarrier_init`, `bar.sync`,
//! and role-split branch (`split_bra_pc`).
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_eq::*;
use super::super::sym_step::*;
use super::super::WgInitBarSite;
use super::helpers::*;
use super::prescan::*;
use super::scan_prologue_init::*;
use super::sym_walk::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Verified CTA prologue postcondition matching `wg_pcs_valid` on `0..=split_bra_pc`.
#[verifier::opaque]
pub(super) open spec fn prologue_scan_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    init_sites: Seq<WgInitBarSite>,
    sym: Seq<WgSymFile>,
) -> bool {
    let lay = ctx.lay;
    &&& raw_pcs_ordered(r, lines.len())
    &&& sym.len() > r.split_bra_pc as nat
    &&& (forall|pc: int|
        0 <= pc <= r.split_bra_pc as int ==> {
            &&& (#[trigger] sym[pc]).r.len() == p.reg_r_count as nat
            &&& sym[pc].rd.len() == p.reg_rd_count as nat
            &&& sym[pc].p.len() == p.reg_p_count as nat
            &&& wg_sym_file_wf(lay, ctx.epi_off, sym[pc])
        })
    &&& (forall|i: int| 0 <= i < sym[0].r.len() ==> sym[0].r[i] is Unknown)
    &&& (forall|i: int| 0 <= i < sym[0].rd.len() ==> sym[0].rd[i] is Unknown)
    &&& (forall|i: int| 0 <= i < sym[0].p.len() ==> sym[0].p[i] is Unknown)
    &&& wg_pure_range_ok(lay, ctx.epi_off, ctx.c_pid, lines, sym, 0, r.init_bra_pc as int)
    &&& match lines[r.init_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[r.init_bra_pc as int].p.len() && sym[r.init_bra_pc as int].p[pred.id as int]
            == WgSymPred::IsLeader && spec_find_label(lines, target_label) == Some(
            r.init_join_pc as nat,
        ),
        _ => false,
    }
    &&& wg_sym_subsumes(sym[r.init_bra_pc as int], sym[r.init_bra_pc as int + 1])
    &&& wg_sym_subsumes(sym[r.init_bra_pc as int], sym[r.init_join_pc as int])
    &&& wg_sym_subsumes(sym[r.init_fence_pc as int], sym[r.init_join_pc as int])
    &&& init_sites.len() == 2 * (lay.stages as nat)
    &&& (forall|k: int|
        0 <= k < init_sites.len() ==> {
            let site = #[trigger] init_sites[k];
            &&& (r.init_bra_pc as int) < (site.pc as int) < (r.init_fence_pc as int)
            &&& site.stage == (k / 2) as u32 && site.is_full == (k % 2 == 0)
            &&& (k > 0 ==> init_sites[k - 1].pc < site.pc)
            &&& match lines[site.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierInit {
                        target: MbarTarget::AddrReg { addr },
                        expected_arrivals,
                    },
                } => (addr.id as int) < sym[site.pc as int].r.len()
                    && sym[site.pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
                    region: if site.is_full {
                        lay.full_region
                    } else {
                        lay.empty_region
                    },
                    slot_stride: 0,
                    wg_a_off: false,
                    const_off: (site.stage * 8) as u32,
                } && expected_arrivals == (if site.is_full {
                    1u32
                } else {
                    lay.cons_threads() as u32
                }) && sym[site.pc as int + 1] == sym[site.pc as int],
                _ => false,
            }
        })
    &&& match r.epi_tma {
        None => true,
        Some(et) => (r.init_bra_pc as int) < (et.epi_bar_init_pc as int) < (r.init_fence_pc as int)
            && (forall|k: int|
            0 <= k < init_sites.len() ==> (#[trigger] init_sites[k]).pc != et.epi_bar_init_pc)
            && lines[et.epi_bar_init_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::StaticRegion { region_id: et.epi_bar_region },
                expected_arrivals: lay.cons_threads() as u32,
            },
        }) && sym[et.epi_bar_init_pc as int + 1] == sym[et.epi_bar_init_pc as int],
    }
    &&& (forall|pc: int|
        (r.init_bra_pc as int) < pc < (r.init_fence_pc as int) && (forall|k: int|
            0 <= k < init_sites.len() ==> (#[trigger] init_sites[k]).pc as int != pc)
            && match r.epi_tma {
            Some(et) => pc != et.epi_bar_init_pc as int,
            None => true,
        } ==> match #[trigger] lines[pc] {
            FlatPtxLine::Inst { inst } => wg_step_sym_inst(
                lay,
                ctx.epi_off,
                ctx.c_pid,
                sym[pc],
                inst,
                sym[pc + 1],
            ),
            _ => false,
        })
    &&& lines[r.init_fence_pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::FenceMbarrierInitReleaseCluster,
    })
    &&& lines[r.init_join_pc as int] is Label && sym[r.bar_sync_pc as int]
        == sym[r.init_join_pc as int]
    &&& lines[r.bar_sync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
    &&& sym[r.bar_sync_pc as int + 1] == sym[r.bar_sync_pc as int]
    &&& wg_pure_range_ok(
        lay,
        ctx.epi_off,
        ctx.c_pid,
        lines,
        sym,
        r.bar_sync_pc as int + 1,
        r.split_bra_pc as int,
    )
    &&& match lines[r.split_bra_pc as int] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
            < sym[r.split_bra_pc as int].p.len() && sym[r.split_bra_pc as int].p[pred.id as int]
            == WgSymPred::IsProd && spec_find_label(lines, target_label) == Some(
            r.cons_label_pc as nat,
        ),
        _ => false,
    }
    &&& !branch_controls_scope(lines, r.init_bra_pc as int, CollectiveScope::Block)
    &&& !branch_controls_scope(lines, r.init_bra_pc as int, CollectiveScope::Warp)
    &&& !branch_controls_scope(lines, r.init_bra_pc as int, CollectiveScope::Warpgroup)
    &&& !branch_controls_scope(lines, r.split_bra_pc as int, CollectiveScope::Block)
}

/// Lift `prologue_scan_ok` from a prefix `s1` to a longer `s2`.
pub(super) proof fn lemma_lift_prologue_ok(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    init_sites: Seq<WgInitBarSite>,
    ss: (Seq<WgSymFile>, Seq<WgSymFile>),
)
    requires
        prologue_scan_ok(ctx, p, lines, r, init_sites, ss.0),
        ss.1.len() > r.split_bra_pc as nat,
        forall|k: int| 0 <= k <= r.split_bra_pc as int ==> #[trigger] ss.1[k] == ss.0[k],
    ensures
        prologue_scan_ok(ctx, p, lines, r, init_sites, ss.1),
{
    reveal(prologue_scan_ok);
    lemma_pure_range_congr(ctx, lines, ss.0, ss.1, (0, r.init_bra_pc as int));
    lemma_pure_range_congr(
        ctx,
        lines,
        ss.0,
        ss.1,
        (r.bar_sync_pc as int + 1, r.split_bra_pc as int),
    );
    assert forall|pc: int|
        (r.init_bra_pc as int) < pc < (r.init_fence_pc as int) && (forall|k: int|
            0 <= k < init_sites.len() ==> (#[trigger] init_sites[k]).pc as int != pc)
            && match r.epi_tma {
            Some(et) => pc != et.epi_bar_init_pc as int,
            None => true,
        } implies match #[trigger] lines[pc] {
        FlatPtxLine::Inst { inst } => wg_step_sym_inst(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            ss.1[pc],
            inst,
            ss.1[pc + 1],
        ),
        _ => false,
    } by {
        assert(ss.1[pc] == ss.0[pc] && ss.1[pc + 1] == ss.0[pc + 1]);
    };
}

proof fn lemma_finish_prologue(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: Seq<FlatPtxLine>,
    r: RawWgSkeleton,
    init_sites: Seq<WgInitBarSite>,
    syms_sinit: (Seq<ExecWgSymFile>, Seq<ExecWgSymFile>),
)
    requires
        raw_pcs_ordered(r, lines.len()),
        r.init_bra_pc + 1 < r.init_fence_pc,
        syms_sinit.0.len() == r.split_bra_pc as nat + 1,
        syms_sinit.1.len() == r.init_fence_pc as nat,
        forall|k: int|
            0 <= k < r.init_fence_pc as int ==> #[trigger] syms_sinit.0[k] == syms_sinit.1[k],
        forall|pc: int|
            0 <= pc <= r.split_bra_pc as int ==> exec_sym_dims_wf(
                ctx,
                p,
                #[trigger] syms_sinit.0[pc],
            ),
        forall|i: int| 0 <= i < syms_sinit.0[0]@.r.len() ==> syms_sinit.0[0]@.r[i] is Unknown,
        forall|i: int| 0 <= i < syms_sinit.0[0]@.rd.len() ==> syms_sinit.0[0]@.rd[i] is Unknown,
        forall|i: int| 0 <= i < syms_sinit.0[0]@.p.len() ==> syms_sinit.0[0]@.p[i] is Unknown,
        wg_pure_range_ok(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            lines,
            sym_vec_view(syms_sinit.0),
            0,
            r.init_bra_pc as int,
        ),
        wg_pure_range_ok(
            ctx.lay,
            ctx.epi_off,
            ctx.c_pid,
            lines,
            sym_vec_view(syms_sinit.0),
            r.bar_sync_pc as int + 1,
            r.split_bra_pc as int,
        ),
        init_block_ok(
            ctx,
            lines,
            r,
            init_sites,
            syms_sinit.1,
            syms_sinit.0[r.init_fence_pc as int]@,
        ),
        match lines[r.init_bra_pc as int] {
            FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
                < syms_sinit.0[r.init_bra_pc as int]@.p.len()
                && syms_sinit.0[r.init_bra_pc as int]@.p[pred.id as int] == WgSymPred::IsLeader
                && spec_find_label(lines, target_label) == Some(r.init_join_pc as nat),
            _ => false,
        },
        wg_sym_subsumes(
            syms_sinit.0[r.init_bra_pc as int]@,
            syms_sinit.0[r.init_bra_pc as int + 1]@,
        ),
        wg_sym_subsumes(syms_sinit.0[r.init_bra_pc as int]@, syms_sinit.0[r.init_join_pc as int]@),
        wg_sym_subsumes(
            syms_sinit.0[r.init_fence_pc as int]@,
            syms_sinit.0[r.init_join_pc as int]@,
        ),
        lines[r.init_fence_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceMbarrierInitReleaseCluster,
        }),
        lines[r.init_join_pc as int] is Label && syms_sinit.0[r.bar_sync_pc as int]@
            == syms_sinit.0[r.init_join_pc as int]@,
        lines[r.bar_sync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        syms_sinit.0[r.bar_sync_pc as int + 1]@ == syms_sinit.0[r.bar_sync_pc as int]@,
        match lines[r.split_bra_pc as int] {
            FlatPtxLine::BranchIf { pred, negated: true, target_label } => (pred.id as int)
                < syms_sinit.0[r.split_bra_pc as int]@.p.len()
                && syms_sinit.0[r.split_bra_pc as int]@.p[pred.id as int] == WgSymPred::IsProd
                && spec_find_label(lines, target_label) == Some(r.cons_label_pc as nat),
            _ => false,
        },
        !branch_controls_scope(lines, r.init_bra_pc as int, CollectiveScope::Block),
        !branch_controls_scope(lines, r.init_bra_pc as int, CollectiveScope::Warp),
        !branch_controls_scope(lines, r.init_bra_pc as int, CollectiveScope::Warpgroup),
        !branch_controls_scope(lines, r.split_bra_pc as int, CollectiveScope::Block),
    ensures
        prologue_scan_ok(ctx, p, lines, r, init_sites, sym_vec_view(syms_sinit.0)),
{
    reveal(init_block_ok);
    reveal(sym_step_rel);
    reveal(prologue_scan_ok);
}

/// Verified scanner for CTA prologue (`0..=split_bra_pc`).
pub(super) fn verify_prologue(
    ctx: ScanCtx,
    p: &KernelProgram,
    lines: &Vec<FlatPtxLine>,
    r: &RawWgSkeleton,
) -> (out: Option<(Vec<WgInitBarSite>, Vec<ExecWgSymFile>, ExecWgSymFile)>)
    requires
        scan_ctx_wf(ctx),
    ensures
        out is Some ==> {
            let (sites, syms, at_split) = out->Some_0;
            &&& raw_pcs_ordered(*r, lines@.len())
            &&& syms@.len() == r.split_bra_pc as nat + 1
            &&& at_split@ == syms@[r.split_bra_pc as int]@
            &&& exec_sym_dims_wf(ctx, p, at_split)
            &&& prologue_scan_ok(ctx, p, lines@, *r, sites@, sym_vec_view(syms@))
        },
{
    if !check_raw_pcs_ordered(r, lines.len()) {
        return None;
    }
    let mut syms: Vec<ExecWgSymFile> = Vec::with_capacity(lines.len());
    let sym0 = ExecWgSymFile::new(
        p.reg_r_count as usize,
        p.reg_rd_count as usize,
        p.reg_p_count as usize,
    );
    let ghost sym0_v = sym0@;
    proof {
        reveal(wg_sym_file_wf);
    }
    let cur = exec_step_pure_range(ctx, p, lines, &mut syms, sym0, (0, r.init_bra_pc))?;
    match &lines[r.init_bra_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => {
            if (pred.id as usize) >= cur.p.len() || !sym_pred_eq(
                cur.p[pred.id as usize],
                WgSymPred::IsLeader,
            ) {
                return None;
            }
            if exec_find_label(lines, *target_label) != Some(r.init_join_pc) {
                return None;
            }
        },
        _ => return None,
    }
    let at_init_bra = cur.clone_file();
    syms.push(cur);
    let ghost s_r0 = syms@;
    proof {
        lemma_close_range(ctx, lines@, s_r0, (0, r.init_bra_pc as int));
    }
    let (init_sites, cur) = scan_init_block(ctx, p, lines, r, &mut syms, &at_init_bra)?;
    let ghost s_init = syms@;
    if !matches!(lines[r.init_fence_pc], FlatPtxLine::Inst { inst: KernelInst::FenceMbarrierInitReleaseCluster }) {
        return None;
    }
    if !exec_sym_subsumes(&cur, &at_init_bra) || !exec_sym_subsumes(&at_init_bra, &at_init_bra) {
        return None;
    }
    syms.push(cur);
    if !matches!(lines[r.init_join_pc], FlatPtxLine::Label { .. }) {
        return None;
    }
    syms.push(at_init_bra.clone_file());
    if !matches!(lines[r.bar_sync_pc], FlatPtxLine::Inst { inst: KernelInst::BarSync }) {
        return None;
    }
    syms.push(at_init_bra.clone_file());
    let cur = exec_step_pure_range(
        ctx,
        p,
        lines,
        &mut syms,
        at_init_bra,
        (r.bar_sync_pc + 1, r.split_bra_pc),
    )?;
    match &lines[r.split_bra_pc] {
        FlatPtxLine::BranchIf { pred, negated: true, target_label } => {
            if (pred.id as usize) >= cur.p.len() || !sym_pred_eq(
                cur.p[pred.id as usize],
                WgSymPred::IsProd,
            ) {
                return None;
            }
            if exec_find_label(lines, *target_label) != Some(r.cons_label_pc) {
                return None;
            }
        },
        _ => return None,
    }
    if !exec_check_no_scope(lines, r.init_bra_pc, CollectiveScope::Block) || !exec_check_no_scope(
        lines,
        r.init_bra_pc,
        CollectiveScope::Warp,
    ) || !exec_check_no_scope(lines, r.init_bra_pc, CollectiveScope::Warpgroup)
        || !exec_check_no_scope(lines, r.split_bra_pc, CollectiveScope::Block) {
        return None;
    }
    let at_split = cur.clone_file();
    syms.push(cur);
    proof {
        lemma_close_range(ctx, lines@, syms@, (r.bar_sync_pc as int + 1, r.split_bra_pc as int));
        lemma_closed_to_wg_pure(ctx, lines@, s_r0, syms@, (0, r.init_bra_pc as int));
        lemma_closed_to_wg_pure(
            ctx,
            lines@,
            syms@,
            syms@,
            (r.bar_sync_pc as int + 1, r.split_bra_pc as int),
        );
        assert(forall|k: int| 0 <= k <= r.init_bra_pc as int ==> #[trigger] syms@[k] == s_r0[k]);
        assert(forall|k: int| 0 <= k < r.init_fence_pc as int ==> #[trigger] syms@[k] == s_init[k]);
        assert(syms@[0]@ == sym0_v);
        assert(forall|pc: int|
            0 <= pc <= r.split_bra_pc as int ==> exec_sym_dims_wf(ctx, p, #[trigger] syms@[pc]));
        lemma_finish_prologue(ctx, p, lines@, *r, init_sites@, (syms@, s_init));
    }
    Some((init_sites, syms, at_split))
}

} // verus!
