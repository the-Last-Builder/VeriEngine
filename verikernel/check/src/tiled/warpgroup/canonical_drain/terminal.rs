//! Terminal CTA events and their exact output values.
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::epi_global_store::*;
use super::super::consumer_frame::global_address::*;
use super::super::consumer_frame::result::*;
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::tile_owner::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::ctx::TiledVerifyCtx;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::dispatch::*;
use super::super::consumer_frame::epi_output_ok::*;
use super::super::plan_cons_valid::*;
use super::grid::*;
use crate::tiled::cta_family::*;
use verikernel_model::global_effects::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;

verus! {

pub open spec fn exact(vc: TiledVerifyCtx, plan: WgPlan, pos: Shape) -> Cut {
    let l = plan.layout;
    contraction_exact_cut(
        &vc.inp,
        l.lhs_buf as int,
        l.rhs_buf as int,
        Seq::empty(),
        pos[0],
        pos[1],
        l.k_val as nat,
    )
}

pub proof fn lemma_terminal(
    vc: TiledVerifyCtx,
    plan: WgPlan,
    runs: Seq<Seq<CtaState>>,
    c: int,
) -> (g: WgGhost)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        cta_terminal_family(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc, runs),
        0 <= c < vc.ctas(),
    ensures
        ({
            let ctx = cta(vc, c);
            let st = runs[c].last();
            &&& wg_cta_inv(ctx, plan, st, g) && g.bar_done && wg_epi_inv(ctx, plan, st, g)
            &&& runs.len() == vc.ctas() && runs[c].len() > 0 && st.events.len() == block_threads(
                &vc.l,
            )
            &&& (forall|t: int|
                128 <= t < ctx.n_threads() ==> (#[trigger] st.threads[t]).pc == plan.pcs.ret_pc)
            &&& (plan.epilogue is TmaStoreS2g ==> g.epi.s2g_retired)
        }),
{
    lemma_member(vc, plan, c);
    let ctx = cta(vc, c);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    reveal(cta_terminal_family);
    reveal(cta_prefix);
    let st = runs[c].last();
    let g = super::lemma_wg_prefix_inv(ctx, plan, runs[c]);
    assert(wg_epi_inv(ctx, plan, st, g) && wg_prologue_inv(ctx, plan, st, g)) by {
        reveal(wg_cta_inv);
    }
    assert(st.threads.len() == ctx.n_threads() && st.events.len() == ctx.n_threads()) by {
        reveal(wg_prologue_inv);
    }
    reveal(cta_terminal);
    if !g.bar_done {
        let pc = st.threads[128].pc;
        assert(ctx.lines()[pc as int] is Ret);
        reveal(wg_prologue_inv);
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
        if pc < plan.pcs.init_bra_pc {
            assert(ctx.lines()[pc as int] is Inst);
        }
        assert(false);
    }
    assert forall|t: int| 128 <= t < ctx.n_threads() implies (#[trigger] st.threads[t]).pc
        == plan.pcs.ret_pc by {
        lemma_consumer_pc(ctx, plan, st, g, t);
    }
    assert(st.threads[128].pc == plan.pcs.ret_pc);
    reveal(wg_epi_inv);
    g
}

#[verifier::rlimit(60)]
proof fn lemma_global_write(vc: TiledVerifyCtx, plan: WgPlan, runs: Seq<Seq<CtaState>>, pos: Shape)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        cta_terminal_family(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc, runs),
        inside(buffer_shape(&vc.s, &vc.inp, plan.layout.out_buf as int), pos),
        plan.epilogue is GlobalStore,
    ensures
        ({
            let (c, t, i) = owner(plan, pos);
            let st = runs[c].last();
            let ev = st.events[t][i];
            let addr = cell_address(&vc.s, &vc.inp, vc.base, plan.layout.out_buf, pos);
            &&& 0 <= c < runs.len() && 128 <= t < block_threads(&vc.l) && 0 <= i
                < st.events[t].len()
            &&& ev.is_write && ev.addr == addr && ev.width == plan.layout.elem_bytes()
            &&& st.global_ideal.get(addr) == Some(exact(vc, plan, pos))
            &&& wg_out_bytes_ok(cta(vc, c), plan, pos[0], pos[1], ev.bytes)
        }),
{
    hide(wg_out_bytes_ok);
    hide(owner);
    hide(wg_cell_coord);
    let (ct, a) = lemma_cell_location(vc, plan, pos);
    let (c, t, i) = owner(plan, pos);
    lemma_member(vc, plan, c);
    let ctx = cta(vc, c);
    let st = runs[c].last();
    let g = lemma_terminal(vc, plan, runs, c);
    lemma_cons_wg_pc_order(ctx, plan);
    let stores = plan.epilogue->GlobalStore_stores;
    assert(stores@.len() == plan.layout.num_acc() && stores@[a].pc < plan.pcs.done_label_pc) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    assert(st.threads[128 + ct].pc == plan.pcs.ret_pc);
    reveal(wg_epi_inv);
    assert(a < g.epi.stores_done[ct]);
    assert(g.epi.store_ev_idx[ct].dom().contains(a as nat));
    assert(st.events[t][i].is_write);
    assert(cell_address(&vc.s, &vc.inp, vc.base, plan.layout.out_buf, pos) == cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.ctx0(),
        plan.layout.out_buf,
        seq![pos[0], pos[1]],
    ));
}

#[verifier::rlimit(60)]
proof fn lemma_tma_write(vc: TiledVerifyCtx, plan: WgPlan, runs: Seq<Seq<CtaState>>, pos: Shape)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        cta_terminal_family(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc, runs),
        inside(buffer_shape(&vc.s, &vc.inp, plan.layout.out_buf as int), pos),
        plan.epilogue is TmaStoreS2g,
    ensures
        ({
            let (c, t, i) = owner(plan, pos);
            let st = runs[c].last();
            let ev = st.events[t][i];
            let addr = cell_address(&vc.s, &vc.inp, vc.base, plan.layout.out_buf, pos);
            &&& 0 <= c < runs.len() && 128 <= t < block_threads(&vc.l) && 0 <= i
                < st.events[t].len()
            &&& ev.is_write && ev.addr == addr && ev.width == plan.layout.elem_bytes()
            &&& st.global_ideal.get(addr) == Some(exact(vc, plan, pos))
            &&& wg_out_bytes_ok(cta(vc, c), plan, pos[0], pos[1], ev.bytes)
        }),
{
    hide(wg_out_bytes_ok);
    lemma_grid(vc, plan);
    lemma_locate(vc, plan, pos);
    let (c, t, i) = owner(plan, pos);
    let l = plan.layout;
    let n = l.tile_n as int;
    let m = l.tile_m as int;
    let r = pos[0] % m;
    let j = pos[1] % n;
    let ctx = cta(vc, c);
    let st = runs[c].last();
    lemma_member(vc, plan, c);
    let g = lemma_terminal(vc, plan, runs, c);
    lemma_cons_wg_pc_order(ctx, plan);
    reveal(wg_epi_inv);
    assert(l.out_dtype is Bf16) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
    }
    assert(0 <= i < m * n) by (nonlinear_arith)
        requires
            i == r * n + j,
            0 <= r < m,
            0 <= j < n,
    ;
    lemma_fundamental_div_mod_converse(i, n, r, j);
    assert(st.events[128][i].is_write);
    assert(pos =~= seq![pos[0], pos[1]]);
}

proof fn lemma_bytes(ctx: WgCtx, plan: WgPlan, pos: Shape, b: Seq<int>)
    requires
        wg_out_bytes_ok(ctx, plan, pos[0], pos[1], b),
        plan.layout.out_dtype is Bf16 || plan.layout.out_dtype is F32,
    ensures
        ({
            let l = plan.layout;
            let bytes = le_bytes_to_bits(b);
            let v = contraction_exact_real(
                &ctx.inp,
                l.lhs_buf as int,
                l.rhs_buf as int,
                Seq::empty(),
                pos[0],
                pos[1],
                l.k_val as nat,
            );
            &&& b.len() == l.elem_bytes() && (forall|j: int|
                0 <= j < b.len() ==> 0 <= #[trigger] b[j] < 256)
            &&& l.out_dtype.finite(bytes) && abs(l.out_dtype.decode(bytes) - v) <= real_dy(
                plan.err.total_err,
            )
        }),
{
    let bits = le_bytes_to_bits(b);
    let l = plan.layout;
    reveal_with_fuel(le_bytes_to_bits, 5);
    if l.out_dtype is Bf16 {
        assert(b.len() == 2 && b.skip(1) =~= seq![b[1]] && b.skip(1).skip(1) =~= Seq::<
            int,
        >::empty());
        assert(bits == b[0] + 256 * b[1]);
    } else {
        assert(b.len() == 4 && b.skip(1) =~= seq![b[1], b[2], b[3]] && b.skip(1).skip(1) =~= seq![
            b[2],
            b[3],
        ] && b.skip(1).skip(1).skip(1) =~= seq![b[3]] && b.skip(1).skip(1).skip(1).skip(1)
            =~= Seq::<int>::empty());
        assert(bits == b[0] + 256 * b[1] + 65536 * b[2] + 16777216 * b[3]);
    }
}

proof fn lemma_accuracy(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    pos: Shape,
    ca: (int, int),
    bits: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        g.bar_done,
        0 <= ca.0 < plan.layout.cons_threads(),
        0 <= ca.1 < plan.layout.num_acc(),
        st.threads[128 + ca.0].pc > plan.pcs.cons_exit_label_pc,
        pos == seq![pos[0], pos[1]],
        wg_cell_coord(ctx, plan, ca.0, ca.1) == (pos[0], pos[1]),
        0 <= pos[0] < plan.layout.m_val,
        0 <= pos[1] < plan.layout.n_val,
        plan.layout.out_dtype.finite(bits),
        ({
            let l = plan.layout;
            let v = contraction_exact_real(
                &ctx.inp,
                l.lhs_buf as int,
                l.rhs_buf as int,
                Seq::empty(),
                pos[0],
                pos[1],
                l.k_val as nat,
            );
            abs(l.out_dtype.decode(bits) - v) <= real_dy(plan.err.total_err)
        }),
    ensures
        ({
            let l = plan.layout;
            let out = l.out_buf;
            let d = buffer_dtype_at(&ctx.s, out as int);
            let ref_v = eval_expr(
                &ctx.s,
                &ctx.inp,
                pos,
                Seq::empty(),
                &ctx.s.math.outputs@[0].body,
            );
            &&& d == l.out_dtype && out < ctx.s.domain.buffers@.len() && reference_finite_storable(
                d,
                ref_v,
            )
            &&& match resolved_policy(&ctx.s, out as int) {
                Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                None => false,
            }
            &&& quantity::agrees(
                ref_v,
                Some(
                    contraction_exact_cut(
                        &ctx.inp,
                        l.lhs_buf as int,
                        l.rhs_buf as int,
                        Seq::empty(),
                        pos[0],
                        pos[1],
                        l.k_val as nat,
                    ),
                ),
            )
        }),
{
    let l = plan.layout;
    let (ct, a) = ca;
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_output_plan(ctx, plan);
    lemma_final_acc(ctx, plan, st, g, 128 + ct, a);
    lemma_wg_out_err_to_spec(
        &ctx.s,
        &ctx.inp,
        WgOutAccArgs {
            arch: ctx.l.target_arch,
            cs: plan.cs,
            err: plan.err,
            row: pos[0],
            col: pos[1],
            k_full: l.k_val as nat,
            steps: l.trips() * l.k_steps as nat,
            f32_bits: g.acc_words[ct][a],
        },
        bits,
    );
    lemma_contraction_cut_is_point(
        &ctx.inp,
        l.lhs_buf as int,
        l.rhs_buf as int,
        Seq::empty(),
        pos[0],
        pos[1],
        l.k_val as nat,
    );
    reveal(ContractionSpec::valid);
}

proof fn lemma_local_cell(ctx: WgCtx, plan: WgPlan, r: int, j: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= r < plan.layout.tile_m,
        0 <= j < plan.layout.tile_n,
    ensures
        ({
            let (cw, lt, a) = wg_global_d_owner(r, j);
            let ct = 128 * cw + lt;
            let pos = position(ctx, plan, r, j);
            &&& 0 <= ct < plan.layout.cons_threads() && 0 <= a < plan.layout.num_acc()
            &&& wg_cell_coord(ctx, plan, ct, a) == (pos[0], pos[1])
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_wg_global_owner_bijection(plan.layout.cons_wgs as int, plan.layout.tile_n as int, r, j);
    let (cw, lt, a) = wg_global_d_owner(r, j);
    assert((128 * cw + lt) / 128 == cw && (128 * cw + lt) % 128 == lt);
}

#[verifier::rlimit(60)]
proof fn lemma_cell_location(vc: TiledVerifyCtx, plan: WgPlan, pos: Shape) -> (ca: (int, int))
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        inside(buffer_shape(&vc.s, &vc.inp, plan.layout.out_buf as int), pos),
    ensures
        ({
            let ctx = cta(vc, owner(plan, pos).0);
            let l = plan.layout;
            let addr = cell_address(&vc.s, &vc.inp, vc.base, l.out_buf, pos);
            &&& 0 <= owner(plan, pos).0 < vc.ctas()
            &&& (plan.epilogue is GlobalStore ==> owner(plan, pos).1 == 128 + ca.0 && owner(
                plan,
                pos,
            ).2 == ca.1)
            &&& pos == seq![pos[0], pos[1]] && 0 <= pos[0] < l.m_val && 0 <= pos[1] < l.n_val
            &&& 0 <= ca.0 < l.cons_threads() && 0 <= ca.1 < l.num_acc()
            &&& wg_cell_coord(ctx, plan, ca.0, ca.1) == (pos[0], pos[1])
            &&& 0 <= addr && addr + l.elem_bytes() <= 18446744073709551616
            &&& l.elem_bytes() == verikernel_model::effects::element::width(l.out_dtype)
        }),
{
    hide(wg_cell_coord);
    hide(wg_global_d_owner);
    lemma_grid(vc, plan);
    lemma_locate(vc, plan, pos);
    let (c, t, i) = owner(plan, pos);
    let l = plan.layout;
    let n = l.tile_n as int;
    let r = pos[0] % (l.tile_m as int);
    let j = pos[1] % n;
    let ctx = cta(vc, c);
    lemma_member(vc, plan, c);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_local_cell(ctx, plan, r, j);
    let (cw, lt, a) = wg_global_d_owner(r, j);
    let ct = 128 * cw + lt;
    assert(wg_cell_coord(ctx, plan, ct, a) == (pos[0], pos[1]));
    assert(pos =~= seq![pos[0], pos[1]]);

    assert(0 <= ct < l.cons_threads() && 0 <= a < l.num_acc());
    lemma_wg_out_addr_eq(ctx, plan, ct, a);
    assert(cell_address(&vc.s, &vc.inp, vc.base, l.out_buf, pos) == cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.ctx0(),
        l.out_buf,
        seq![pos[0], pos[1]],
    ));
    assert(0 <= pos[0] < l.m_val && 0 <= pos[1] < l.n_val);
    (ct, a)
}

#[verifier::rlimit(80)]
pub proof fn lemma_owner(vc: TiledVerifyCtx, plan: WgPlan, runs: Seq<Seq<CtaState>>, pos: Shape)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        cta_terminal_family(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc, runs),
        inside(buffer_shape(&vc.s, &vc.inp, plan.layout.out_buf as int), pos),
    ensures
        ({
            let (c, t, i) = owner(plan, pos);
            let st = runs[c].last();
            let ev = st.events[t][i];
            let out = plan.layout.out_buf;
            let d = buffer_dtype_at(&vc.s, out as int);
            let bits = le_bytes_to_bits(ev.bytes);
            let ref_v = eval_expr(&vc.s, &vc.inp, pos, Seq::empty(), &vc.s.math.outputs@[0].body);
            &&& 0 <= c < runs.len() && 128 <= t < block_threads(&vc.l) && 0 <= i
                < st.events[t].len()
            &&& ev.is_write && event_at(&vc.s, &vc.inp, vc.base, ev, out, pos) && valid_event_data(
                ev,
            )
            &&& d.finite(bits) && reference_finite_storable(d, ref_v)
            &&& match resolved_policy(&vc.s, out as int) {
                Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                None => false,
            }
            &&& st.global_ideal.get(cell_address(&vc.s, &vc.inp, vc.base, out, pos)) == Some(
                exact(vc, plan, pos),
            )
            &&& quantity::agrees(ref_v, Some(exact(vc, plan, pos)))
        }),
{
    hide(wg_out_bytes_ok);
    hide(Storage::finite);
    hide(Storage::decode);
    let (ct, a) = lemma_cell_location(vc, plan, pos);
    if plan.epilogue is GlobalStore {
        lemma_global_write(vc, plan, runs, pos);
    } else {
        lemma_tma_write(vc, plan, runs, pos);
    }
    let (c, t, i) = owner(plan, pos);
    let l = plan.layout;
    let ctx = cta(vc, c);
    let st = runs[c].last();
    let ev = st.events[t][i];
    let bits = le_bytes_to_bits(ev.bytes);
    lemma_member(vc, plan, c);
    let g = lemma_terminal(vc, plan, runs, c);
    lemma_cons_wg_pc_order(ctx, plan);
    assert(l.out_dtype is Bf16 || l.out_dtype is F32) by {
        lemma_output_plan(ctx, plan);
    }
    lemma_bytes(ctx, plan, pos, ev.bytes);
    assert(st.threads[128 + ct].pc == plan.pcs.ret_pc);
    assert(l.out_dtype.finite(bits));
    lemma_accuracy(ctx, plan, st, g, pos, (ct, a), bits);
    assert(ev.addr == cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), l.out_buf, seq![pos[0], pos[1]]));
    assert(event_at(&vc.s, &vc.inp, vc.base, ev, l.out_buf, pos));
    assert(valid_event_data(ev));
    assert(quantity::agrees(
        eval_expr(&vc.s, &vc.inp, pos, Seq::empty(), &vc.s.math.outputs@[0].body),
        Some(exact(vc, plan, pos)),
    ));

}

} // verus!
