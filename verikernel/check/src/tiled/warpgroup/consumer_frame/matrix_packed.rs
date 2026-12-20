//! A packed epilogue register supplies the two output bytes and their ideal value.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_epi_frame::*;
use super::cons_epi_intro::*;
use super::cons_helpers::*;
use super::cons_wgmma_sync::*;
use super::epi_geom::*;
use super::epi_stmatrix_cells::*;
use super::epi_stmatrix_exists::*;
use super::epi_stmatrix_step::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::cta_inv::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::matrix as warp_mat;
use verikernel_model::warp::matrix::SharedRange;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::matrix_inputs::*;
use super::matrix_site::*;
verus! {

#[verifier::rlimit(40)]
pub proof fn lemma_packed_cell(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    ct: int,
    ch: int,
    i: int,
    h: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        0 <= ct < plan.layout.cons_threads(),
        0 <= i < 4,
        0 <= h < 2,
        plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } && 0 <= ch
            < stmatrix_sites@.len() && pre.threads[128 + ct].pc == stmatrix_sites@[ch].pc,
    ensures
        ({
            let lay = plan.layout;
            let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
            let reg = sm.vals[i];
            let t = 128 + ct;
            let word = spec_current_r(pre.threads[t], reg)->Ok_0;
            let bits = bf16_half(word as u32, h) as int;
            let (row, col) = wg_cell_coord(ctx, plan, ct, 8 * ch + 2 * i + h);
            let exact = contraction_exact_cut(
                &ctx.inp,
                lay.lhs_buf as int,
                lay.rhs_buf as int,
                Seq::empty(),
                row,
                col,
                lay.k_val as nat,
            );
            &&& wg_out_bytes_ok(ctx, plan, row, col, seq![bits % 256, bits / 256])
            &&& pre.packed_regs[t].get((reg.id, h)) == Some(exact)
        }),
{
    hide(wg_out_bytes_ok);

    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    let lay = plan.layout;
    let sm = plan.epilogue->TmaStoreS2g_stmatrix_sites@[ch];
    let rid = sm.vals[i].id as int;
    let t = 128 + ct;
    let th = pre.threads[t];
    let ai = 8 * ch + 2 * i;
    assert(plan.pcs.cons_exit_label_pc < th.pc < plan.pcs.done_label_pc);
    assert(0 <= ai && ai + 1 < 32 && rid < plan.sym_at@[th.pc as int].r.len()
        && plan.sym_at@[th.pc as int].r[rid] == WgSymU32::PackedBf16 {
        lo_acc: ai as u32,
        hi_acc: (ai + 1) as u32,
    }) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
        assert(ch < lay.tile_n / 16);
    }
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    reveal(wg_epi_inv);
    assert(plan.sym_at@[pre.threads[128 + ct].pc as int].r[rid] is PackedBf16);
    assert(th.r[rid] is Some);
    assert(spec_state_well_formed(th));
    assert(rid < th.r.len()) by {
        reveal(wg_cons_inv);
        reveal(WgSymFile::matches_thread);
        assert(g.cons_iter[ct] == lay.trips());
        assert(plan.sym_at@[th.pc as int].matches_thread(
            wg_eval_env(ctx, plan, t, lay.trips()),
            th,
        ));
    }
    let word = th.r[rid]->Some_0;
    assert(spec_current_r(th, sm.vals[i]) == Ok(word));
    super::cons_epi_tma_cvt::lemma_u32_bf16_halves_bytes(word);
    let bits = bf16_half(word as u32, h) as int;
    if h == 0 {
        assert(seq![bits % 256, bits / 256] =~= seq![word % 256, (word / 256) % 256]);
    } else {
        assert(h == 1);
        assert(seq![bits % 256, bits / 256] =~= seq![
            (word / 65536) % 256,
            (word / 16777216) % 256,
        ]);
    }
}

} // verus!
