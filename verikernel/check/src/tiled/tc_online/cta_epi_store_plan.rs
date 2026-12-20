//! Leader-only store sequence and progress of its pending queue.
use super::cta_ctx::*;
use super::cta_epi_image::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_queue::*;
use super::cta_epi_tail::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_tiles::*;
use super::plan_epi::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_first(ctx: TcCtaCtx) -> int {
    ctx.plan.pcs.epi_store_if_pc as int + 1
}

pub open spec fn epi_second(ctx: TcCtaCtx) -> int {
    epi_first(ctx) + (if ctx.geo().d_halves == 1 {
        1int
    } else {
        3int
    })
}

pub open spec fn epi_count(ctx: TcCtaCtx, pc: int) -> nat {
    tc_epi_stores_issued_at(ctx.geo(), epi_first(ctx), pc)
}

pub open spec fn epi_issue_pc(ctx: TcCtaCtx, pc: int) -> bool {
    epi_first(ctx) <= pc < ctx.plan.epi.store_end_pc - 2 && epi_count(ctx, pc) < epi_count(
        ctx,
        pc + 1,
    )
}

pub open spec fn epi_wd(ctx: TcCtaCtx, i: int) -> (int, int) {
    if ctx.geo().d_halves == 1 {
        (i, 0int)
    } else {
        (i / 2, i % 2)
    }
}

pub proof fn lemma_epi_store_plan(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        ({
            let p = ctx.plan.pcs;
            let e = ctx.plan.epi;
            let g = ctx.geo();
            let r = ctx.plan.regs;
            let end = e.store_end_pc as int;
            &&& if_block_bounds(ctx.lines(), p.epi_store_if_pc as int, end, r.is_leader)
            &&& epi_tma_stores_valid(ctx.lines(), g, &r, &e, epi_first(ctx), end)
            &&& end == epi_second(ctx) + 2 + (if g.n_wgs == 1 {
                0int
            } else if g.d_halves == 1 {
                3int
            } else {
                5int
            })
            &&& (g.n_wgs == 2 ==> e.row_tmp_r.id != e.src_tmp_r.id && !persist_r_ids(&r).contains(
                e.row_tmp_r.id,
            ))
            &&& (g.n_wgs == 2 || g.d_halves == 2 ==> !persist_r_ids(&r).contains(e.src_tmp_r.id))
            &&& ctx.lines()[p.ret_pc as int] is Ret
        }),
{
    lemma_epi_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_epilogue_valid);
    reveal(tc_regs_disjoint);
}

pub proof fn lemma_epi_store_line(ctx: TcCtaCtx, pc: int)
    requires
        ctx.wf(),
        ctx.plan.pcs.epi_store_if_pc <= pc <= ctx.plan.epi.store_end_pc,
    ensures
        ({
            let ln = ctx.lines()[pc];
            let e = ctx.plan.epi;
            let end = e.store_end_pc as int;
            let g = ctx.geo();
            let r = ctx.plan.regs;
            let inst = ln->Inst_inst;
            let p = epi_second(ctx);
            let s = epi_first(ctx);
            let (w, d) = epi_wd(ctx, epi_count(ctx, pc) as int);
            &&& (pc == s - 1 ==> ln is BranchIf)
            &&& (pc == end ==> ln is Label)
            &&& (s <= pc < end ==> ln is Inst)
            &&& (pc == end - 2 ==> inst is BulkCommitGroup)
            &&& (ln is Inst && inst is BulkWaitGroup ==> pc == end - 1)
            &&& (pc == end - 1 ==> inst == (KernelInst::BulkWaitGroup {
                max_pending: 0,
                read_only: false,
            }))
            &&& (end - 2 <= pc <= end ==> epi_count(ctx, pc) == g.n_wgs * g.d_halves)
            &&& (epi_issue_pc(ctx, pc) ==> {
                &&& epi_tile(ctx, w, d) && epi_index(ctx, w, d) == epi_count(ctx, pc)
                &&& epi_count(ctx, pc + 1) == epi_count(ctx, pc) + 1
                &&& tma_store_4d_at(
                    ctx.lines(),
                    pc,
                    g.o_map_id,
                    e.desc_o_r,
                    if d == 0 {
                        r.d0
                    } else {
                        r.d64->Some_0
                    },
                    if w == 0 {
                        r.q_cta_row0
                    } else {
                        e.row_tmp_r
                    },
                    r.head,
                    r.batch,
                    if w == 0 && d == 0 {
                        r.arena_base
                    } else {
                        e.src_tmp_r
                    },
                )
            })
            &&& (s <= pc < end - 2 && !epi_issue_pc(ctx, pc) ==> {
                &&& epi_count(ctx, pc + 1) == epi_count(ctx, pc)
                &&& inst is AddU32
                &&& if pc == p {
                    g.n_wgs == 2 && inst == (KernelInst::AddU32 {
                        dst_r: e.row_tmp_r,
                        lhs_r: r.q_cta_row0,
                        rhs_u32: U32Operand::Imm { val: 64 },
                    })
                } else {
                    let off = if pc == s + 1 {
                        8192int
                    } else if pc == p + 1 {
                        g.q_wg_bytes as int
                    } else {
                        g.q_wg_bytes as int + 8192
                    };
                    &&& ((g.d_halves == 2 && pc == s + 1) || (g.n_wgs == 2 && pc == p + 1) || (
                    g.n_wgs == 2 && g.d_halves == 2 && pc == p + 3))
                    &&& inst == (KernelInst::AddU32 {
                        dst_r: e.src_tmp_r,
                        lhs_r: r.arena_base,
                        rhs_u32: U32Operand::Imm { val: off as u32 },
                    })
                }
            })
            &&& !line_in_scope(ln, CollectiveScope::Block) && !line_in_scope(
                ln,
                CollectiveScope::Warp,
            )
            &&& !line_in_scope(ln, CollectiveScope::Warpgroup)
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_store_plan(ctx);
    let g = ctx.geo();
    let s = epi_first(ctx);
    let p = epi_second(ctx);
    let end = ctx.plan.epi.store_end_pc as int;
    if g.d_halves == 1 {
        assert(g.n_wgs * g.d_halves == g.n_wgs) by (nonlinear_arith)
            requires
                g.d_halves == 1,
        ;
    } else {
        assert(g.n_wgs * g.d_halves == 2 * g.n_wgs) by (nonlinear_arith)
            requires
                g.d_halves == 2,
        ;
    }
    if s <= pc < end - 2 {
        assert(pc == s || pc == s + 1 || pc == s + 2 || pc == p || pc == p + 1 || pc == p + 2 || pc
            == p + 3 || pc == p + 4);
        if epi_issue_pc(ctx, pc) {
            let (w, d) = epi_wd(ctx, epi_count(ctx, pc) as int);
            assert(epi_tile(ctx, w, d));
            lemma_epi_index(ctx, w, d);
            assert(epi_index(ctx, w, d) == epi_count(ctx, pc));
            if pc == s {
            } else if pc == s + 2 {
                assert(g.d_halves == 2);
            } else if pc == p + 2 {
            } else {
                assert(pc == p + 4);
            }
        }
    }
}

pub proof fn lemma_epi_branch_scopes(ctx: TcCtaCtx)
    requires
        ctx.wf(),
    ensures
        forall|sc: CollectiveScope|
            !#[trigger] branch_controls_scope(ctx.lines(), ctx.plan.pcs.epi_store_if_pc as int, sc),
{
    lemma_epi_layout(ctx);
    lemma_epi_store_plan(ctx);
    let b = ctx.plan.pcs.epi_store_if_pc as int;
    assert forall|i: int, sc: CollectiveScope|
        b < i < ctx.lines().len() implies !#[trigger] line_in_scope(ctx.lines()[i], sc) by {
        if i < ctx.plan.pcs.ret_pc as int {
            lemma_epi_store_line(ctx, i);
        }
    }
}

pub open spec fn epi_pending(ctx: TcCtaCtx, pc: nat, w: int, d: int) -> PendingTmaStore {
    PendingTmaStore {
        issuer: 0,
        issue_pc: pc,
        map_id: ctx.geo().o_map_id,
        smem_addr: ctx.q_tile_addr(w, d),
        total_bytes: 8192,
        coords: epi_coords(ctx, w, d),
        group_id: None,
        smem_read_done: false,
        snapshot_bytes: Seq::empty(),
        snapshot_ideals: Seq::empty(),
    }
}

pub proof fn lemma_epi_store_queue(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        g.epi.bar1_done,
        !g.epi.stores_committed,
        epi_tail(ctx, pre, post),
        if g2.epi.stores_committed {
            &&& g2 == (TcCtaGhost { epi: TcEpiGhost { stores_committed: true, ..g.epi }, ..g })
            &&& post.pending_stores == spec_bulk_commit_stores(pre.pending_stores, 0, 0)
            &&& post.next_bulk_group == Map::empty().insert(0nat, 1nat)
        } else {
            let (w, d) = epi_wd(ctx, g.epi.stores_issued as int);
            &&& epi_tile(ctx, w, d) && epi_index(ctx, w, d) == g.epi.stores_issued
            &&& g2 == (TcCtaGhost {
                epi: TcEpiGhost { stores_issued: g.epi.stores_issued + 1, ..g.epi },
                ..g
            })
            &&& post.pending_stores == pre.pending_stores.push(
                epi_pending(ctx, pre.threads[0].pc, w, d),
            )
            &&& post.next_bulk_group == pre.next_bulk_group
        },
    ensures
        tc_inv_pending(ctx, post, g2),
        epi_queue(ctx, post, g2),
{
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_epi_local_inv);
    reveal(tc_inv_pending);
    reveal(spec_bulk_commit_stores);
    let a = pre.pending_stores;
    let b = post.pending_stores;
    let n = g.epi.stores_issued as int;
    let (w, d) = epi_wd(ctx, n);
    let commit = g2.epi.stores_committed;
    if !commit {
        lemma_epi_index(ctx, w, d);
        lemma_epi_ledger(ctx, pre, g, n);
        assert(!g.epi.store_retired[n] && !g.epi.store_read[n]);
        assert(!epi_has(a, ctx.arena_base() + 8192 * n));
        assert(b[a.len() as int].smem_addr == ctx.arena_base() + 8192 * n);
    }
    assert forall|j: int| #![trigger b[j]] 0 <= j < b.len() implies epi_present(ctx, g2, b[j]) by {
        if j < a.len() {
            let (u, v) = lemma_epi_at(ctx, pre, g, j);
            assert(epi_at(ctx, g2, b[j], u, v));
        } else {
            assert(epi_at(ctx, g2, b[j], w, d));
        }
    }
    assert forall|j: int| 0 <= j < a.len() implies (#[trigger] b[j]).smem_addr
        == a[j].smem_addr by {}
    assert forall|j: int, k: int| 0 <= j < k < b.len() implies (#[trigger] b[j]).smem_addr != (
    #[trigger] b[k]).smem_addr by {
        if k == a.len() {
            assert(a[j].smem_addr != ctx.arena_base() + 8192 * n);
        }
    }
    assert forall|ti: int|
        0 <= ti < ctx.geo().n_wgs * ctx.geo().d_halves implies #[trigger] epi_item(
        post.pending_stores,
        ctx.arena_base(),
        g2.epi.stores_issued,
        g2.epi.store_read,
        g2.epi.store_retired,
        ti,
    ) by {
        lemma_epi_ledger(ctx, pre, g, ti);
        let adr = ctx.arena_base() + 8192 * ti;
        assert(epi_has(a, adr) == (ti < n && !g.epi.store_retired[ti]));
        if epi_has(a, adr) {
            let j = choose|j: int| 0 <= j < a.len() && (#[trigger] a[j]).smem_addr == adr;
            assert(b[j].smem_addr == adr);
        }
        if epi_has(b, adr) {
            let j = choose|j: int| 0 <= j < b.len() && (#[trigger] b[j]).smem_addr == adr;
            if j < a.len() {
                assert(a[j].smem_addr == adr);
            } else {
                assert(ti == n);
            }
        }
        if !commit && ti == n {
            assert(b[a.len() as int].smem_addr == adr);
        }
    }
    assert(epi_ledger(
        ctx,
        post.pending_stores,
        g2.epi.stores_issued,
        g2.epi.store_read,
        g2.epi.store_retired,
    ));
    lemma_epi_change(ctx, pre, post, g, g2);
}

} // verus!
