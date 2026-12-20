//! Register projection for a four-dimensional tensor store and the two bulk-group operations.
use super::cta_ctx::*;
use super::cta_epi_image::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_store_plan::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_prefetch::*;
use super::cta_sym_aux::*;
use super::cta_terminal_geom::*;
use super::cta_tma_tiles::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_operands(ctx: TcCtaCtx, pre: CtaState, w: int, d: int) -> bool {
    let th = pre.threads[0];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let rs = inst->TmaStoreS2G_coords@;
    &&& ctx.lines()[th.pc as int] is Inst
    &&& inst is TmaStoreS2G && inst->TmaStoreS2G_map_id == ctx.geo().o_map_id
    &&& spec_current_rd(th, inst->TmaStoreS2G_desc_rd) == Ok(
        ctx.members()[0].params_u64[ctx.geo().o_param_id] as int,
    )
    &&& spec_current_r(th, inst->TmaStoreS2G_src_smem) == Ok(ctx.q_tile_addr(w, d))
    &&& (forall|i: int| 0 <= i < rs.len() ==> spec_current_r(th, #[trigger] rs[i]) is Ok)
    &&& Seq::new(rs.len(), |i: int| tma_signed_coord(spec_current_r(th, rs[i])->Ok_0))
        == epi_coords(ctx, w, d)
}

proof fn lemma_epi_coords(th: ThreadState, rs: Seq<Reg32>, args: Seq<int>)
    requires
        rs.len() == 4,
        args.len() == 4,
        spec_current_r(th, rs[0]) == Ok(args[0]),
        0 <= args[0] < 2147483648,
        spec_current_r(th, rs[1]) == Ok(args[1]),
        0 <= args[1] < 2147483648,
        spec_current_r(th, rs[2]) == Ok(args[2]),
        0 <= args[2] < 2147483648,
        spec_current_r(th, rs[3]) == Ok(args[3]),
        0 <= args[3] < 2147483648,
    ensures
        forall|i: int| 0 <= i < rs.len() ==> spec_current_r(th, #[trigger] rs[i]) is Ok,
        Seq::new(rs.len(), |i: int| tma_signed_coord(spec_current_r(th, rs[i])->Ok_0)) == args,
{
    lemma_coord_reads(th, rs, args);
    assert(Seq::new(rs.len(), |i: int| tma_signed_coord(spec_current_r(th, rs[i])->Ok_0)) =~= args);
}

#[verifier::rlimit(18)]
proof fn lemma_epi_operands(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_issue_pc(ctx, pre.threads[0].pc as int),
    ensures
        ({
            let n = g.epi.stores_issued as int;
            let (w, d) = epi_wd(ctx, n);
            &&& epi_tile(ctx, w, d) && epi_index(ctx, w, d) == n
            &&& epi_operands(ctx, pre, w, d)
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_th_loop_ok);
    hide(tc_epi_st_ok);
    hide(tc_epi_norm_ok);
    hide(epi_bytes);
    hide(epi_queue);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_store_plan(ctx);
    let th = pre.threads[0];
    let pc = th.pc as int;
    lemma_epi_store_line(ctx, pc);
    reveal(tc_epi_local_inv);
    reveal(tc_inv_threads);
    let (w, d) = epi_wd(ctx, g.epi.stores_issued as int);
    assert(tc_th_persist_ok(ctx, pre, g, 0) && tc_th_epi_ok(ctx, pre, g, 0));
    assert(g.epi.stores_issued == epi_count(ctx, pc));
    let inst = ctx.lines()[pc]->Inst_inst;
    let rs = inst->TmaStoreS2G_coords@;
    assert(inst is TmaStoreS2G && rs.len() == 4);
    if w == 0 && d == 0 {
        assert(ctx.q_tile_addr(w, d) == ctx.arena_base());
    } else if w == 0 {
        assert(d == 1 && pc == epi_first(ctx) + 2);
    } else if d == 0 {
        assert(w == 1 && pc == epi_second(ctx) + 2);
    } else {
        assert(w == 1 && d == 1 && pc == epi_second(ctx) + 4);
    }
    assert(spec_current_r(th, inst->TmaStoreS2G_src_smem) == Ok(ctx.q_tile_addr(w, d)));
    let args = epi_coords(ctx, w, d);
    assert(0 <= ctx.q_cta_row0() + 64 * w < ctx.geo().seq_len);
    assert(0 <= ctx.cta_head() < ctx.geo().heads && 0 <= ctx.cta_batch() < ctx.geo().batch);
    assert(ctx.geo().seq_len <= 4096);
    if d == 0 {
        assert(rs[0] == ctx.plan.regs.d0);
    } else {
        assert(rs[0] == ctx.plan.regs.d64->Some_0);
    }
    if w == 0 {
        assert(rs[1] == ctx.plan.regs.q_cta_row0);
    } else {
        assert(rs[1] == ctx.plan.epi.row_tmp_r);
    }
    lemma_coordinate_limits(ctx);
    lemma_epi_coords(th, rs, args);
}

proof fn lemma_epi_issue_allowed(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, w: int, d: int)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_issue_pc(ctx, pre.threads[0].pc as int),
        epi_tile(ctx, w, d),
    ensures
        ({
            let m = ctx.l.tensor_maps@[ctx.geo().o_map_id as int];
            let dtype = buffer_dtype_at(&ctx.s, m.buf_id as int);
            let width = element::width(dtype);
            let base = ctx.q_tile_addr(w, d);
            let pos = epi_coords(ctx, w, d);
            &&& pre.pending_wgmmas.len() == 0
            &&& smem_span_bound(&ctx.l, ctx.place(), base, 8192)
            &&& base % 1024 == 0
            &&& smem_free_of_pending_loads(pre.pending_loads, base, 8192)
            &&& tma_box_in_bounds(
                buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int),
                pos,
                m.box_dims@,
                m.elem_strides@,
            )
            &&& (forall|a: int|
                base <= a < base + 8192 ==> #[trigger] smem_byte_readable(
                    pre.vclock[0],
                    pre.tma_acquired[0],
                    pre,
                    a,
                    true,
                ))
            &&& (forall|k: int|
                0 <= k < 4096 ==> {
                    let a = #[trigger] tma_swizzle_addr(base + k * (width as int), m.swizzle);
                    &&& base <= a && a + width <= base + 8192 && smem_ideal_typed(
                        dtype,
                        pre.smem_ideal,
                        a,
                    ) is Some
                })
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(epi_queue);
    hide(tc_epi_norm_ok);
    hide(tc_epi_st_ok);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_byte_readable);
    hide(smem_ideal_typed);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    lemma_epi_map(ctx);
    lemma_output_shape(ctx);
    reveal(tc_epi_local_inv);
    reveal(tc_inv_shapes);
    let th = pre.threads[0];
    let base = ctx.q_tile_addr(w, d);
    let ps = epi_pending(ctx, th.pc, w, d);
    let m = ctx.l.tensor_maps@[ctx.geo().o_map_id as int];
    let dtype = buffer_dtype_at(&ctx.s, m.buf_id as int);
    let width = element::width(dtype);
    lemma_q_tile_geom(ctx, w, d);
    lemma_box_bounds(buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int), ps.coords, 64);
    assert(g.epi.bar1_done && g.q_phase is ReusedForO);
    assert forall|a: int| base <= a < base + 8192 implies #[trigger] smem_byte_readable(
        pre.vclock[0],
        pre.tma_acquired[0],
        pre,
        a,
        true,
    ) by {
        assert(pre.smem.dom().contains(a));
    }
    assert forall|k: int| 0 <= k < 4096 implies {
        let a = #[trigger] tma_swizzle_addr(base + k * (width as int), m.swizzle);
        &&& base <= a && a + width <= base + 8192 && smem_ideal_typed(
            dtype,
            pre.smem_ideal,
            a,
        ) is Some
    } by {
        assert(k * (width as int) == 2 * k) by (nonlinear_arith)
            requires
                width == 2,
        ;
        lemma_epi_image(ctx, pre, g, w, d, k);
    }
    assert(smem_free_of_pending_loads(pre.pending_loads, base, 8192));
    assert(tma_box_in_bounds(
        buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int),
        ps.coords,
        m.box_dims@,
        m.elem_strides@,
    ));
    assert forall|k: int| 0 <= k < 4096 implies !protected_location(
        &ctx.s,
        m.buf_id as int,
        #[trigger] tma_global_pos(m.box_dims@, m.elem_strides@, ps.coords, k),
    ) by {}
}

pub proof fn lemma_epi_issue(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_issue_pc(ctx, pre.threads[0].pc as int),
    ensures
        tc_step_env(ctx).step_single(pre, post, 0),
        forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, 0) ==> p == post,
        ({
            let th = pre.threads[0];
            let (w, d) = epi_wd(ctx, g.epi.stores_issued as int);
            &&& epi_tile(ctx, w, d) && epi_index(ctx, w, d) == g.epi.stores_issued
            &&& post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
                pending_stores: pre.pending_stores.push(epi_pending(ctx, th.pc, w, d)),
                wgmma_unfenced_r: mark_unfenced_r(
                    pre.wgmma_unfenced_r,
                    0,
                    ctx.lines()[th.pc as int]->Inst_inst,
                ),
                ..pre
            })
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(smem_byte_readable);
    hide(smem_ideal_typed);
    hide(tma_box_in_bounds);
    hide(tma_global_pos);
    hide(protected_location);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    lemma_epi_operands(ctx, pre, g);
    lemma_epi_map(ctx);
    let th = pre.threads[0];
    let inst = ctx.lines()[th.pc as int]->Inst_inst;
    let (w, d) = epi_wd(ctx, g.epi.stores_issued as int);
    let ps = epi_pending(ctx, th.pc, w, d);
    lemma_epi_issue_allowed(ctx, pre, g, w, d);
    assert(ctx.lines()[th.pc as int] is Inst && inst is TmaStoreS2G);
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        pending_stores: pre.pending_stores.push(ps),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        ..pre
    };
    reveal(cta_step_single_thread);
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, 0, inst));
    assert(tc_step_env(ctx).step_single(pre, post, 0));
    post
}

pub proof fn lemma_epi_bulk(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (post: CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        ctx.plan.epi.store_end_pc - 2 <= pre.threads[0].pc < ctx.plan.epi.store_end_pc,
        pre.threads[0].pc == ctx.plan.epi.store_end_pc - 1 ==> pre.pending_stores.len() == 0,
    ensures
        tc_step_env(ctx).step_single(pre, post, 0),
        forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, 0) ==> p == post,
        ({
            let th = pre.threads[0];
            let threads = pre.threads.update(0, spec_with_pc(th, th.pc + 1));
            if th.pc == ctx.plan.epi.store_end_pc - 2 {
                post == (CtaState {
                    threads,
                    pending_stores: spec_bulk_commit_stores(pre.pending_stores, 0, 0),
                    next_bulk_group: Map::empty().insert(0nat, 1nat),
                    ..pre
                })
            } else {
                post == (CtaState {
                    threads,
                    vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
                    ..pre
                })
            }
        }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_pending);
    reveal(tc_epi_local_inv);
    let th = pre.threads[0];
    let threads = pre.threads.update(0, spec_with_pc(th, th.pc + 1));
    lemma_epi_store_line(ctx, th.pc as int);
    reveal(cta_step_single_thread);
    reveal(spec_thread_bulk_group);
    if th.pc == ctx.plan.epi.store_end_pc - 2 {
        CtaState {
            threads,
            pending_stores: spec_bulk_commit_stores(pre.pending_stores, 0, 0),
            next_bulk_group: Map::empty().insert(0nat, 1nat),
            ..pre
        }
    } else {
        CtaState { threads, vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)), ..pre }
    }
}

pub proof fn lemma_epi_wait_empty(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        pre.threads[0].pc == ctx.plan.epi.store_end_pc - 1,
        tc_step_env(ctx).step_single(pre, post, 0),
    ensures
        pre.pending_stores.len() == 0,
{
    lemma_epi_layout(ctx);
    lemma_epi_store_line(ctx, pre.threads[0].pc as int);
    reveal(tc_inv_pending);
    reveal(tc_epi_local_inv);
    reveal(cta_step_single_thread);
    reveal(spec_thread_bulk_group);
    assert(g.epi.stores_committed);
    assert(bulk_group_retired(pre.pending_stores, 0, 0));
    if pre.pending_stores.len() > 0 {
        assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
    }
}

} // verus!
