//! Match the leader load to its exact map, address and four coordinates.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_prefetch::*;
use super::cta_ring_header::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_regs::*;
use super::cta_ring_step::*;
use super::cta_sym_sound::*;
use super::cta_tma_kv::*;
use super::cta_tma_q::*;
use super::plan_pat::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_load_inst(ctx: TcCtaCtx, pc: int, k: nat) -> (info: TcKvIssue)
    requires
        ctx.wf(),
        ({
            let b = ctx.plan.pcs.loop_body_pc as int;
            pc == b + 12 || pc == b + 13 || ctx.geo().d_halves == 2 && (pc == b + 15 || pc == b
                + 17)
        }),
    ensures
        ({
            let geo = ctx.geo();
            let n = geo.stages as nat;
            let b = ctx.plan.pcs.loop_body_pc as int;
            let r = &ctx.plan.regs;
            let lsc = ctx.plan.lp.lsc@;
            let dst = if info.dh == 1 {
                lsc[5]
            } else if info.is_v {
                lsc[4]
            } else {
                lsc[3]
            };
            let desc = if info.is_v {
                r.desc_v
            } else {
                r.desc_k
            };
            &&& info.si == tc_c_slot(n, k) && info.ep == k / n && info.iter == k
            &&& 0 <= info.dh < geo.d_halves
            &&& (info.dh == 1) == (pc == b + 15 || pc == b + 17)
            &&& info.is_v == (pc == b + 13 || pc == b + 17)
            &&& info.issued() == tc_loop_pref_issued_at(geo, b, pc)
            &&& info.issued() + 1 == tc_loop_pref_issued_at(geo, b, pc + 1)
            &&& lsc.len() == 16
            &&& tma_load_4d_at(
                ctx.lines(),
                pc,
                info.map_id(geo),
                desc,
                dst,
                if info.dh == 1 {
                    r.d64->Some_0
                } else {
                    r.d0
                },
                r.k_prod,
                r.kv_head,
                r.batch,
                MbarTarget::AddrReg { addr: lsc[0] },
            )
        }),
{
    hide(persist_r_ids);
    lemma_prologue_geo_facts(ctx);
    lemma_ring_pref_plan(ctx);
    let n = ctx.geo().stages as nat;
    let b = ctx.plan.pcs.loop_body_pc as int;
    TcKvIssue {
        si: tc_c_slot(n, k),
        ep: k / n,
        iter: k,
        dh: if pc >= b + 15 {
            1int
        } else {
            0int
        },
        is_v: pc == b + 13 || pc == b + 17,
    }
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_pref_load_info(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (info:
    TcKvIssue)
    requires
        tc_ring_lane(ctx, pre, g, 0),
        ctx.plan.pcs.loop_body_pc + 12 <= pre.threads[0].pc < ctx.plan.lp.pref_inner_end as nat,
        ({
            let pc = pre.threads[0].pc as int;
            let geo = ctx.geo();
            let b = ctx.plan.pcs.loop_body_pc as int;
            pc == b + 12 || pc == b + 13 || geo.d_halves == 2 && (pc == b + 15 || pc == b + 17)
        }),
    ensures
        ({
            let geo = ctx.geo();
            let n = geo.stages as nat;
            let th = pre.threads[0];
            let k = (g.th[0].iter + n - 1) as nat;
            let b = ctx.plan.pcs.loop_body_pc as int;
            let line = ctx.lines()[th.pc as int];
            let ld = info.ld(ctx, pre);
            &&& info.si == tc_c_slot(n, k) && info.iter == k && k < ctx.num_iters() && info.ep == k
                / n
            &&& 0 <= info.dh < geo.d_halves
            &&& info.issued() == tc_loop_pref_issued_at(geo, b, th.pc as int)
            &&& info.issued() + 1 == tc_loop_pref_issued_at(geo, b, th.pc as int + 1)
            &&& tc_kv_slot_pre(g, info) && tc_kv_reuse_ready(ctx, pre, info)
            &&& line is Inst
            &&& match line->Inst_inst {
                KernelInst::TmaLoadG2S { map_id, desc_rd, dst_smem, coords, mbar } => {
                    &&& map_id == ld.map_id
                    &&& spec_current_rd(th, desc_rd) == Ok(
                        ctx.members()[0].params_u64[info.param_id(geo)] as int,
                    )
                    &&& spec_current_r(th, dst_smem) == Ok(ld.smem_addr)
                    &&& resolve_mbar_target(&ctx.l, ctx.place(), th, mbar) == Some(ld.mbar_addr)
                    &&& coords@.len() == 4
                    &&& (forall|i: int|
                        0 <= i < 4 ==> spec_current_r(th, #[trigger] coords@[i]) is Ok
                            && tma_signed_coord(spec_current_r(th, coords@[i])->Ok_0)
                            == ld.coords[i])
                },
                _ => false,
            }
        }),
{
    hide(tc_th_persist_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let stages = geo.stages as nat;
    let pc = pre.threads[0].pc as int;
    lemma_ring_inputs(ctx, pre, g, 0);
    lemma_ring_registers(ctx, pre, g, 0);
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_ring_local_inv);
    }
    let it0 = g.th[0].iter;
    let p_iter = (it0 + stages - 1) as nat;
    let ps = tc_c_slot(stages, p_iter);
    lemma_prefetch_bound(ctx, p_iter as int);
    let info = lemma_load_inst(ctx, pc, p_iter);
    assert(tc_kv_slot_pre(g, info));
    assert(tc_kv_reuse_ready(ctx, pre, info));
    lemma_coordinate_limits(ctx);
    assert({
        let r = &ctx.plan.regs;
        let th = pre.threads[0];
        &&& spec_current_r(th, r.d0) == Ok(0)
        &&& (geo.d_halves == 2 ==> r.d64 is Some && spec_current_r(th, r.d64->Some_0) == Ok(64))
        &&& spec_current_r(th, r.batch) == Ok(ctx.cta_batch())
        &&& spec_current_r(th, r.kv_head) == Ok(ctx.kv_head())
        &&& spec_current_rd(th, r.desc_k) == Ok(ctx.members()[0].params_u64[geo.k_param_id] as int)
        &&& spec_current_rd(th, r.desc_v) == Ok(ctx.members()[0].params_u64[geo.v_param_id] as int)
    }) by {
        reveal(tc_th_persist_ok);
    }
    let coords = ctx.lines()[pc]->Inst_inst->TmaLoadG2S_coords@;
    let th = pre.threads[0];
    let ld = info.ld(ctx, pre);
    assert(spec_current_r(th, coords[0]) == Ok(ld.coords[0]));
    assert(spec_current_r(th, coords[1]) == Ok(ld.coords[1]));
    assert(spec_current_r(th, coords[2]) == Ok(ld.coords[2]));
    assert(spec_current_r(th, coords[3]) == Ok(ld.coords[3]));
    assert(spec_current_r(th, ctx.lines()[pc]->Inst_inst->TmaLoadG2S_dst_smem) == Ok(ld.smem_addr));
    lemma_coord_reads(th, coords, ld.coords);
    assert(ctx.full_bar_addr(ps) % 8 == 0 && smem_span_bound(
        &ctx.l,
        ctx.place(),
        ctx.full_bar_addr(ps),
        8,
    ));
    info
}

} // verus!
