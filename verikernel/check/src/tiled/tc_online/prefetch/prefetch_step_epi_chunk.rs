//! Numerical and publication obligations for a newly staged 16 by 16 tile.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_cvt::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_step_epi_matrix::*;
use super::prefetch_step_epi_output::*;
use super::prefetch_step_epi_publication::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_warp::*;
use super::prefetch_step_frame::*;
use super::tma_epi_fence::*;
use super::tma_epi_stmatrix::*;
use super::tma_epi_types::*;
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_st_ghost(g: PrefetchGhost, w: int) -> PrefetchGhost {
    PrefetchGhost { epi_st_done: g.epi_st_done.update(w, g.epi_st_done[w] + 1), ..g }
}

spec fn pf_chunk_value(rc: PfRingCtx, b: CtaState, d: EpiStMatrixArgs, r: int, c: int) -> bool {
    let x = d.box_b.cell_addr(r, c);
    let l = 32 * d.g;
    let clk = b.vclock[l][l];
    &&& b.smem.dom().contains(x) && b.smem.dom().contains(x + 1)
    &&& smem_ideal_typed(Storage::Bf16, b.smem_ideal, x) is Some
    &&& pf_out_cell_ok(
        rc,
        d.box_b.global_pos(r, c),
        seq![b.smem[x], b.smem[x + 1]],
        smem_ideal_typed(Storage::Bf16, b.smem_ideal, x)->Some_0,
    )
    &&& b.smem_last_write.get(x) == Some((l as nat, clk)) && b.smem_last_write.get(x + 1) == Some(
        (l as nat, clk),
    )
    &&& !b.smem_tma_sync.dom().contains(x) && !b.smem_tma_sync.dom().contains(x + 1)
}

proof fn lemma_pf_select_half(
    se: PfStepEnv,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
    cv: PfCvtSite,
    at: (int, int),
)
    requires
        pf_packed_pair(se, g, a, t, cv, at.0),
        0 <= at.1 < 2,
    ensures
        ({
            let ai = 2 * at.0 + at.1;
            &&& (spec_current_r(a.threads[t], cv.dst_r) matches Ok(v) && cvt_rn_bf16_f32(
                se.contexts[t].target_arch,
                g.acc_words[t][ai],
            ).allows(bf16_half(v as u32, at.1) as int))
            &&& a.packed_regs[t].get((cv.dst_r.id, at.1)) == Some(g.acc_ideals[t][ai])
        }),
{
    hide(cvt_rn_bf16_f32);
    let (j, h) = at;
    let v = spec_current_r(a.threads[t], cv.dst_r)->Ok_0;
    if h != 0 {
        assert(h == 1);
    }
    assert(cvt_rn_bf16_f32(se.contexts[t].target_arch, g.acc_words[t][2 * j + h]).allows(
        bf16_half(v as u32, h) as int,
    ));
}

proof fn lemma_pf_chunk_position(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    w: int,
    sc: int,
    at: (int, int, int),
)
    requires
        rc.lay.is_tma_epi(),
        0 <= w < 4,
        0 <= sc < 4 * rc.lay.n_blks,
        0 <= at.0 < 32,
        0 <= at.1 < 4,
        0 <= at.2 < 2,
    ensures
        ({
            let (lane, i, h) = at;
            let d = pf_st_arg(rc, plan, w, sc);
            let r = d.row0 + 8 * (i % 2) + lane / 4;
            let c = 16 * d.chunk + 8 * (i / 2) + 2 * (lane % 4) + h;
            let (row, col) = pf_out_coord(
                rc.lay,
                rc.ctx0,
                32 * w + lane,
                (8 * sc + 2 * i + h) as nat,
            );
            d.box_b.global_pos(r, c) == seq![row, col]
        }),
{
    let (lane, i, h) = at;
    let ai = 8 * sc + 2 * i + h;
    assert(ai / 4 == 2 * sc + i / 2 && ai % 4 == 2 * (i % 2) + h);
    assert((32 * w + lane) / 32 == w && (32 * w + lane) % 32 == lane);
    assert(16 * sc == 64 * (sc / 4) + 16 * (sc % 4));
}

proof fn lemma_pf_chunk_cell(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    at: (int, int, int),
)
    requires
        pf_warp_entry(se, p, plan, g, sp.pre, at.0),
        ({
            let d = pf_st_arg(se.rc, plan, at.0, g.epi_st_done[at.0] as int);
            &&& pf_matrix_move(sp, d) && pf_warp_site(se, sp.pre, d)
            &&& d.row0 <= at.1 < d.row0 + 16 && 16 * d.chunk <= at.2 < 16 * d.chunk + 16
        }),
    ensures
        pf_chunk_value(
            se.rc,
            sp.post,
            pf_st_arg(se.rc, plan, at.0, g.epi_st_done[at.0] as int),
            at.1,
            at.2,
        ),
{
    hide(cvt_rn_bf16_f32);
    let (w, r, c) = at;
    let rc = se.rc;
    let sc = g.epi_st_done[w] as int;
    let d = pf_st_arg(rc, plan, w, sc);
    let (lane, i, h) = lemma_tma_epi_cell_to_slot(r - d.row0, c - 16 * d.chunk);
    let t = 32 * w + lane;
    let ai = 8 * sc + 2 * i + h;
    lemma_pf_epi_entry(se, p, plan, g, sp.pre, 32 * w);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    lemma_pf_output_layout(rc);
    lemma_pf_cv_site(se, plan, sc, i);
    assert(sp.pre.threads[t].pc == d.pc);
    lemma_pf_acc_read(se, plan, g, sp.pre, t, ai);
    lemma_pf_output_value(rc, p, plan, se.lines, g, (t, ai));
    let cv = pf_cv_sites(plan)[4 * sc + i];
    assert(cv.pc < pf_st_sites(plan)[sc].pc && cv.dst_r == d.vals_r4[i]);
    lemma_pf_live_pair(se, plan, g, sp.pre, t, (sc, i));
    lemma_pf_select_half(se, g, sp.pre, t, cv, (4 * sc + i, h));
    assert(pf_matrix_cell(sp, d, lane, i, h));
    let (row, col) = pf_out_coord(rc.lay, rc.ctx0, t, ai as nat);
    lemma_pf_chunk_position(rc, plan, w, sc, (lane, i, h));
    assert(d.box_b.global_pos(r, c) == seq![row, col]);
    let v = spec_current_r(sp.pre.threads[t], d.vals_r4[i])->Ok_0;
    let hv = bf16_half(v as u32, h) as int;
    assert(se.contexts[t].target_arch == rc.l.target_arch);
    assert(cvt_rn_bf16_f32(rc.l.target_arch, g.acc_words[t][ai]).allows(hv));
    assert(pf_out_cell_ok(rc, seq![row, col], pf_pair_bytes(hv), g.acc_ideals[t][ai]));
}

pub(super) proof fn lemma_pf_new_chunk(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    w: int,
)
    requires
        pf_warp_entry(se, p, plan, g, sp.pre, w),
        ({
            let d = pf_st_arg(se.rc, plan, w, g.epi_st_done[w] as int);
            &&& pf_matrix_move(sp, d) && pf_warp_site(se, sp.pre, d)
        }),
    ensures
        pf_epi_st_chunk_ok(
            se.rc,
            pf_st_ghost(g, w),
            sp.post,
            plan.flavor->WgmmaTmaEpi_epi_arrive_pc,
            plan.flavor->WgmmaTmaEpi_epi_wait_pc,
            w,
            g.epi_st_done[w] as int,
        ),
{
    let a = sp.pre;
    let b = sp.post;
    let h = pf_st_ghost(g, w);
    let sc = g.epi_st_done[w] as int;
    let d = pf_st_arg(se.rc, plan, w, sc);
    let fset = pf_fenced_set(g.epi_fenced);
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    let wp = plan.flavor->WgmmaTmaEpi_epi_wait_pc;
    lemma_pf_stage_order(se, plan);
    assert(d.pc < plan.flavor->WgmmaTmaEpi_epi_fence_pc);
    assert(b.threads[32 * w].pc <= ap);
    assert(!pf_leader_ready(wp, h, b));
    assert forall|u: int| 32 * w <= u < 32 * w + 32 implies (#[trigger] b.vclock[u])[32 * w]
        >= b.vclock[32 * w][32 * w] && !fset.contains(u) by {
        assert(b.threads[u].pc == d.pc + 1);
        assert(a.threads[32 * w + (u - 32 * w)].pc == d.pc);
        reveal(pf_epi_tma_smem_inv);
        lemma_pf_fenced_set_contains(g.epi_fenced, u);
    }
    assert forall|r: int, c: int|
        d.row0 <= r < d.row0 + 16 && 16 * d.chunk <= c < 16 * d.chunk + 16 implies {
        let x = #[trigger] d.box_b.cell_addr(r, c);
        &&& pf_chunk_value(se.rc, b, d, r, c)
        &&& tma_epi_byte_causal_ok(b, 0, 128, fset, w, x)
        &&& tma_epi_byte_causal_ok(b, 0, 128, fset, w, x + 1)
    } by {
        lemma_pf_chunk_cell(se, p, plan, g, sp, (w, r, c));
        let x = d.box_b.cell_addr(r, c);
        lemma_tma_epi_causal_from_stmatrix(b, 0, 128, fset, w, x);
        lemma_tma_epi_causal_from_stmatrix(b, 0, 128, fset, w, x + 1);
    }
    reveal(pf_epi_st_chunk_ok);
}

} // verus!
