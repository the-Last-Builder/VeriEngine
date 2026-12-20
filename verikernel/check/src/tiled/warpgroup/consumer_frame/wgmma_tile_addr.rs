//! Consumer WGMMA shared-memory tile readability, descriptor equality, and BF16
//! input-correspondence lemmas (`<= 6` args/fn, opaque `wg_wgmma_half_ok`).
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgPlan};
use super::cons_helpers::*;
use super::cons_inv_intro::*;
use super::cons_wgmma_sync::lemma_cons_wg_pc_order;
use super::wgmma_tile_geom::*;
use crate::swizzle::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::warp::matrix::SharedRange;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::old_bits;
use verimath_model::opspec::tensor::inside;
use verimath_model::opspec::value::{abs, real_dy};
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Opaque per-`(line, kk)` WGMMA operand BF16 value, ideal cut, and input-bound witness.
#[verifier::opaque]
pub open spec fn wg_wgmma_half_ok(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    q: WgTileQuery,
    line: int,
    kk: int,
) -> bool {
    let lay = plan.layout;
    let rows = q.rows(plan);
    let sb = q.slot_base(ctx, plan);
    let sbytes = q.slot_bytes(plan);
    let buf_id = if q.is_b { lay.rhs_buf as int } else { lay.lhs_buf as int };
    let bound = if q.is_b { plan.cs.bound_rhs } else { plan.cs.bound_lhs };
    let outer = if q.is_b {
        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + line
    } else {
        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + 64 * q.cwg + line
    };
    let k_g = (q.k_iter as int) * (lay.tile_k as int) + 16 * q.ks + kk;
    let bits = old_bits(&ctx.inp, buf_id, seq![outer, k_g]);
    let halves = smem_halves(st.smem);
    let a0_opt = general_wgmma_row(&ctx.l, ctx.place(), q.word, rows, line, kk);
    let half = general_wgmma_half_addr(&ctx.l, ctx.place(), q.word, rows, line, kk);
    &&& a0_opt is Some && sb <= a0_opt->Some_0 && a0_opt->Some_0 + 16 <= sb + sbytes
    &&& halves.dom().contains(half) && halves[half] as int == bits
    &&& Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) == Some(Cut::point(Storage::Bf16.decode(bits)))
}

/// Pure congruence helper from `wg_tile_{a,b}_loaded` + precomputed `a0`/`half` to
/// `wg_wgmma_half_ok` & `smem_byte_readable` (ZERO swizzle/div/mod arithmetic!).
proof fn lemma_wg_wgmma_one_coord(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    q: WgTileQuery,
    vc_acq: (Seq<nat>, Map<int, nat>, SharedRange),
    coord: (int, int),
)
    requires ({
        let lay = plan.layout;
        let sw = if q.is_b { lay.swizzle_b } else { lay.swizzle_a };
        let sb = q.slot_base(ctx, plan);
        let full_row = if q.is_b { coord.0 } else { 64 * q.cwg + coord.0 };
        let full_kk = 16 * q.ks + coord.1;
        let buf_id = if q.is_b { lay.rhs_buf as int } else { lay.lhs_buf as int };
        let bound = if q.is_b { plan.cs.bound_rhs } else { plan.cs.bound_lhs };
        let outer = if q.is_b { (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + coord.0 }
            else { (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + full_row };
        let pos = seq![outer, (q.k_iter as int) * (lay.tile_k as int) + full_kk];
        let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf_id as u32, pos);
        let bits = old_bits(&ctx.inp, buf_id, pos);
        let a0_opt = general_wgmma_row(&ctx.l, ctx.place(), q.word, q.rows(plan), coord.0, coord.1);
        let half = general_wgmma_half_addr(&ctx.l, ctx.place(), q.word, q.rows(plan), coord.0, coord.1);
        &&& lay.stages >= 2 && 0 <= sb && sb + q.slot_bytes(plan) <= 4294967296
        &&& 0 <= full_row < (if q.is_b { lay.tile_n as int } else { lay.tile_m as int })
        &&& 0 <= full_kk < (lay.tile_k as int)
        &&& a0_opt is Some && sb <= a0_opt->Some_0 && a0_opt->Some_0 + 16 <= sb + q.slot_bytes(plan)
        &&& half == tma_swizzle_addr(sb + (full_row * (lay.tile_k as int) + full_kk) * 2, sw)
        &&& (if q.is_b { wg_tile_b_loaded(ctx, plan, q.k_iter, st) } else { wg_tile_a_loaded(ctx, plan, q.k_iter, st) })
        &&& tma_has_acquired(vc_acq.1, lay.full_bar_addr(&ctx.l, ctx.place(), q.slot(plan)), q.lap(plan))
        &&& spec_mem_well_formed(ctx.mem) && spec_bytes_initialized(ctx.mem, ga, 2)
        &&& element::load(Storage::Bf16, ctx.mem, ga) == bits
        &&& Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
    }),
    ensures
        wg_wgmma_half_ok(ctx, plan, st, q, coord.0, coord.1),
        ({
            let a0 = general_wgmma_row(&ctx.l, ctx.place(), q.word, q.rows(plan), coord.0, coord.1)->Some_0;
            forall|a: int| a0 <= a < a0 + 16 ==> #[trigger] smem_byte_readable(vc_acq.0, vc_acq.1, st, a, true)
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    hide(Cut::point);
    hide(real_dy);
    hide(abs);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(tma_swizzle_addr);
    let lay = plan.layout;
    let si = q.slot(plan);
    let lap = q.lap(plan);
    let sb = q.slot_base(ctx, plan);
    let sbytes = q.slot_bytes(plan);
    let full_row = if q.is_b { coord.0 } else { 64 * q.cwg + coord.0 };
    let full_kk = 16 * q.ks + coord.1;
    let a0 = general_wgmma_row(&ctx.l, ctx.place(), q.word, q.rows(plan), coord.0, coord.1)->Some_0;
    let half = general_wgmma_half_addr(&ctx.l, ctx.place(), q.word, q.rows(plan), coord.0, coord.1);
    let buf_id = if q.is_b { lay.rhs_buf as int } else { lay.lhs_buf as int };
    let outer = if q.is_b { (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + coord.0 }
        else { (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + full_row };
    let pos = seq![outer, (q.k_iter as int) * (lay.tile_k as int) + full_kk];
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf_id as u32, pos);
    let bits = old_bits(&ctx.inp, buf_id, pos);
    let mb = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(ctx.mem.dom().contains(ga) && 0 <= ctx.mem[ga] < 256
        && ctx.mem.dom().contains(ga + 1) && 0 <= ctx.mem[ga + 1] < 256);
    if q.is_b {
        reveal(wg_tile_b_loaded);
        let phys = tma_swizzle_addr(lay.slot_b_addr(&ctx.l, ctx.place(), si) + (full_row * (lay.tile_k as int) + full_kk) * 2, lay.swizzle_b);
        assert(phys == half);
        assert(pos =~= seq![(ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + full_row, (q.k_iter as int) * (lay.tile_k as int) + full_kk]);
        assert(st.smem.get(half) == Some(ctx.mem[ga]) && st.smem.get(half + 1) == Some(ctx.mem[ga + 1])
            && smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) == Some(Cut::point(Storage::Bf16.decode(bits)))
            && 0 <= half && half % 2 == 0 && half + 2 <= 4294967296);
        assert forall|a: int| a0 <= a < a0 + 16 implies #[trigger] smem_byte_readable(vc_acq.0, vc_acq.1, st, a, true) by {
            let base_b = lay.slot_b_addr(&ctx.l, ctx.place(), q.k_iter % (lay.stages as nat));
            assert(base_b == sb && base_b <= a < base_b + (lay.b_bytes as int));
            assert(st.smem.dom().contains(a));
            assert(!st.smem_unpublished_generic.dom().contains(a) && !st.smem_last_write.dom().contains(a));
            assert(st.smem_tma_sync.get(a) == Some((mb, lap)));
        }
    } else {
        reveal(wg_tile_a_loaded);
        let phys = tma_swizzle_addr(lay.slot_a_addr(&ctx.l, ctx.place(), si) + (full_row * (lay.tile_k as int) + full_kk) * 2, lay.swizzle_a);
        assert(phys == half);
        assert(pos =~= seq![(ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + full_row, (q.k_iter as int) * (lay.tile_k as int) + full_kk]);
        assert(st.smem.get(half) == Some(ctx.mem[ga]) && st.smem.get(half + 1) == Some(ctx.mem[ga + 1])
            && smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) == Some(Cut::point(Storage::Bf16.decode(bits)))
            && 0 <= half && half % 2 == 0 && half + 2 <= 4294967296);
        assert forall|a: int| a0 <= a < a0 + 16 implies #[trigger] smem_byte_readable(vc_acq.0, vc_acq.1, st, a, true) by {
            let base_a = lay.slot_a_addr(&ctx.l, ctx.place(), q.k_iter % (lay.stages as nat));
            assert(base_a == sb && base_a <= a < base_a + (lay.a_bytes as int));
            assert(st.smem.dom().contains(a));
            assert(!st.smem_unpublished_generic.dom().contains(a) && !st.smem_last_write.dom().contains(a));
            assert(st.smem_tma_sync.get(a) == Some((mb, lap)));
        }
    }
    assert(smem_halves(st.smem).dom().contains(half) && smem_halves(st.smem)[half] as int == bits) by {
        assert(element::load(Storage::Bf16, ctx.mem, ga) == ctx.mem[ga] + 256 * ctx.mem[ga + 1]);
    }
    reveal(wg_wgmma_half_ok);
}

/// Isolated descriptor-register equality across all 128 threads of Consumer WG `1 + cwg`.
proof fn lemma_wg_tile_desc_ok(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, q: WgTileQuery, desc: Reg64)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_prologue_inv(ctx, plan, st, g), wg_cons_inv(ctx, plan, st, g), g.bar_done,
        0 <= q.cwg < plan.layout.cons_wgs as int && q.k_iter == g.cons_iter[128 * q.cwg] && q.k_iter < plan.layout.trips(),
        q.ks == g.wgmma_k[q.cwg] as int && 0 <= q.ks < plan.layout.k_steps as int,
        ({
            let spc = plan.pcs.cons_wgmma_pcs@[q.ks];
            let sw = if q.is_b { plan.layout.swizzle_b } else { plan.layout.swizzle_a };
            &&& q.word == encode_general_wgmma_desc(q.tile_base(ctx, plan) + 32 * q.ks, 16, 8 * (2 * (plan.layout.tile_k as int)), sw)
            &&& (forall|lt: int| 0 <= lt < 128 ==> (#[trigger] st.threads[128 * (1 + q.cwg) + lt]).pc == spc)
            &&& (desc.id as int) < plan.sym_at@[spc as int].rd.len()
            &&& plan.sym_at@[spc as int].rd[desc.id as int] == WgSymU64::GmmaDesc { is_b: q.is_b, byte_delta: (32 * q.ks) as u32 }
        }),
    ensures
        forall|lt: int| 0 <= lt < 128 ==> #[trigger] spec_current_rd(st.threads.subrange(128 * (1 + q.cwg), 128 * (1 + q.cwg) + 128)[lt], desc) == Ok(q.word),
{
    lemma_cons_wg_pc_order(ctx, plan);
    assert(cta_state_shapes(st, ctx.n_threads())) by { reveal(wg_prologue_inv); }
    let spc = plan.pcs.cons_wgmma_pcs@[q.ks];
    let leader = 128 * (1 + q.cwg);
    let wg_pre = st.threads.subrange(leader, leader + 128);
    assert(st.threads[leader].pc == spc) by { assert(st.threads[leader + 0].pc == spc); }
    lemma_wg_cons_wg_elim(ctx, plan, st, g, q.cwg);
    assert forall|lt: int| 0 <= lt < 128 implies #[trigger] spec_current_rd(wg_pre[lt], desc) == Ok(q.word) by {
        let t = leader + lt;
        assert(wg_pre[lt] == st.threads[t] && 128 + (128 * q.cwg + lt) == t && g.cons_iter[128 * q.cwg + lt] == q.k_iter);
        lemma_wg_plan_env_valid(ctx, plan, t, q.k_iter);
        reveal(wg_cons_inv); reveal(WgSymFile::matches_thread); reveal(wg_plan_valid); reveal(wg_layout_valid);
        let env = wg_eval_env(ctx, plan, t, q.k_iter);
        assert(env.cons_wg() == q.cwg && env.cur_slot() == q.slot(plan) && env.slot_gmma_addr(q.is_b) == q.tile_base(ctx, plan));
        let _ = plan.sym_at@[spc as int].rd[desc.id as int].eval(env);
    }
}

/// Complete WGMMA operand tile readability and `wg_wgmma_half_ok` for Consumer WG `1 + cwg`.
pub proof fn lemma_wg_wgmma_tile_ok(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, cwg: int, is_b: bool) -> (q: WgTileQuery)
    requires
        ctx.wf(), wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan), wg_cta_inv(ctx, plan, st, g),
        g.bar_done, 0 <= cwg < plan.layout.cons_wgs as int, (g.wgmma_k[cwg] as int) < plan.layout.k_steps as int,
        ({
            let spc = plan.pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int];
            forall|lt: int| 0 <= lt < 128 ==> (#[trigger] st.threads[128 * (1 + cwg) + lt]).pc == spc
        }),
    ensures ({
        let ks = g.wgmma_k[cwg] as int;
        let spc = plan.pcs.cons_wgmma_pcs@[ks];
        let leader = 128 * (1 + cwg);
        let wg_pre = st.threads.subrange(leader, leader + 128);
        let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
        let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
        let (desc_a, desc_b) = match ctx.lines()[spc as int] {
            FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, desc_b, .. } } => (desc_a, desc_b),
            _ => (Reg64 { id: 0 }, Reg64 { id: 0 }),
        };
        let desc = if is_b { desc_b } else { desc_a };
        &&& q.cwg == cwg && q.k_iter == g.cons_iter[128 * cwg] && q.ks == ks && q.is_b == is_b && q.k_iter < plan.layout.trips()
        &&& spec_current_rd(st.threads[leader], desc) == Ok(q.word)
        &&& (forall|lt: int| 0 <= lt < 128 ==> #[trigger] spec_current_rd(wg_pre[lt], desc) == Ok(q.word))
        &&& general_wgmma_tile_readable(&ctx.l, ctx.place(), wg_pre, vc_wg, acq_wg, st, smem_halves(st.smem), desc, q.rows(plan))
        &&& (forall|line: int, kk: int| wgmma_desc::coordinate(q.rows(plan), line, kk)
            ==> #[trigger] wg_wgmma_half_ok(ctx, plan, st, q, line, kk))
    }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    hide(Cut::point);
    hide(real_dy);
    hide(abs);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(tma_swizzle_addr);
    lemma_cons_wg_pc_order(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ks = g.wgmma_k[cwg] as int;
    let spc = pcs.cons_wgmma_pcs@[ks];
    let leader = 128 * (1 + cwg);
    let k_iter = g.cons_iter[128 * cwg];
    let si = k_iter % stgs;
    let lap = k_iter / stgs;
    assert(wg_prologue_inv(ctx, plan, st, g) && wg_slots_inv(ctx, plan, st, g)
        && wg_cons_inv(ctx, plan, st, g) && wg_epi_inv(ctx, plan, st, g)) by { reveal(wg_cta_inv); }
    let (desc_a, desc_b) = match ctx.lines()[spc as int] {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, desc_b, .. } } => (desc_a, desc_b),
        _ => (Reg64 { id: 0 }, Reg64 { id: 0 }),
    };
    let desc = if is_b { desc_b } else { desc_a };
    assert((desc.id as int) < plan.sym_at@[spc as int].rd.len()
        && plan.sym_at@[spc as int].rd[desc.id as int] == WgSymU64::GmmaDesc { is_b, byte_delta: (32 * ks) as u32 }) by {
        reveal(wg_plan_valid); reveal(wg_cons_epi_valid);
        let _ = pcs.cons_wgmma_pcs@[ks];
    }
    assert(cta_state_shapes(st, ctx.n_threads()) && st.threads[leader].pc == spc) by {
        reveal(wg_prologue_inv);
        assert(st.threads[leader + 0].pc == spc);
    }
    assert(k_iter < lay.trips() && tma_has_acquired(st.tma_acquired[leader], lay.full_bar_addr(&ctx.l, ctx.place(), si), lap)
        && match g.slots[si as int] { SlotPhase::Readable { epoch, .. } => epoch == lap, _ => false }) by {
        reveal(wg_cons_inv);
        assert(128 + (128 * cwg) == leader);
        let _ = st.threads[128 + (128 * cwg)];
    }
    lemma_mod_bound(k_iter as int, stgs as int);
    lemma_fundamental_div_mod(k_iter as int, stgs as int);
    assert(if is_b { wg_tile_b_loaded(ctx, plan, k_iter, st) } else { wg_tile_a_loaded(ctx, plan, k_iter, st) }) by {
        reveal(wg_slots_inv);
        let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        assert(lap * stgs + si == k_iter);
    }
    let sw = if is_b { lay.swizzle_b } else { lay.swizzle_a };
    let q0 = WgTileQuery { cwg, k_iter, ks, is_b, word: 0 };
    let q = WgTileQuery { word: encode_general_wgmma_desc(q0.tile_base(ctx, plan) + 32 * ks, 16, 8 * (2 * (lay.tile_k as int)), sw), ..q0 };
    let range = lemma_wg_tile_base_geom(ctx, plan, q);
    lemma_wg_tile_input_facts(ctx, plan, is_b);
    lemma_wg_slot_free_of_pending(ctx, plan, st, g, si);
    lemma_wg_tile_desc_ok(ctx, plan, st, g, q, desc);
    assert(st.threads.subrange(leader, leader + 128)[0] == st.threads[leader]
        && spec_current_rd(st.threads[leader], desc) == Ok(q.word));
    let vc_wg = vclock_join_range(st.vclock, leader, leader + 128, ctx.n_threads());
    let acq_wg = tma_acq_join_range(st.tma_acquired, leader, leader + 128);
    lemma_tma_acq_join_ge(st.tma_acquired, leader, leader + 128, leader, lay.full_bar_addr(&ctx.l, ctx.place(), si), lap);
    assert forall|line: int, kk: int| wgmma_desc::coordinate(q.rows(plan), line, kk) implies ({
        let a0_opt = general_wgmma_row(&ctx.l, ctx.place(), q.word, q.rows(plan), line, kk);
        let half = a0_opt->Some_0 + 2 * (kk % 8);
        &&& wg_wgmma_half_ok(ctx, plan, st, q, line, kk) && a0_opt is Some
        &&& smem_free_of_pending_loads(st.pending_loads, a0_opt->Some_0, 16)
        &&& smem_free_of_unread_stores(st.pending_stores, a0_opt->Some_0, 16)
        &&& (forall|a: int| a0_opt->Some_0 <= a < a0_opt->Some_0 + 16 ==> #[trigger] smem_byte_readable(vc_wg, acq_wg, st, a, true))
        &&& smem_halves(st.smem).dom().contains(half) && smem_ideal_typed(Storage::Bf16, st.smem_ideal, half) is Some
    }) by {
        lemma_wg_wgmma_addr_eq(ctx, plan, q, range, line, kk);
        let full_row = if is_b { line } else { 64 * cwg + line };
        let full_kk = 16 * ks + kk;
        let outer = if is_b { (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + line }
            else { (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + full_row };
        let k_g = (k_iter as int) * (lay.tile_k as int) + full_kk;
        assert(0 <= full_row < (if is_b { lay.tile_n as int } else { lay.tile_m as int }) && 0 <= full_kk < (lay.tile_k as int)
            && 0 <= outer < (if is_b { lay.n_val as int } else { lay.m_val as int }) && 0 <= k_g < (lay.k_val as int)) by {
            assert((k_iter as int) * (lay.tile_k as int) + (lay.tile_k as int) == ((k_iter as int) + 1) * (lay.tile_k as int)) by (nonlinear_arith);
        }
        let buf_id = if is_b { lay.rhs_buf as int } else { lay.lhs_buf as int };
        assert(wg_inp_bits(&ctx.inp, buf_id, outer, k_g) == old_bits(&ctx.inp, buf_id, seq![outer, k_g]));
        assert(seq![outer, k_g] =~= seq![outer, (q.k_iter as int) * (lay.tile_k as int) + full_kk]);
        assert(0 <= q.slot_base(ctx, plan) && q.slot_base(ctx, plan) + q.slot_bytes(plan) <= 4294967296);
        let a0 = general_wgmma_row(&ctx.l, ctx.place(), q.word, q.rows(plan), line, kk)->Some_0;
        assert(smem_free_of_pending_loads(st.pending_loads, a0, 16)
            && smem_free_of_unread_stores(st.pending_stores, a0, 16)) by {
            let sb = q.slot_base(ctx, plan);
            let sbytes = q.slot_bytes(plan);
            assert forall|i: int| 0 <= i < st.pending_loads.len() implies
                !spans_overlap((#[trigger] st.pending_loads[i]).smem_addr, st.pending_loads[i].total_bytes, a0, 16) by {
                assert(!spans_overlap(st.pending_loads[i].smem_addr, st.pending_loads[i].total_bytes, sb, sbytes as nat));
            }
            assert forall|i: int| 0 <= i < st.pending_stores.len() && !st.pending_stores[i].smem_read_done implies
                !spans_overlap((#[trigger] st.pending_stores[i]).smem_addr, st.pending_stores[i].total_bytes, a0, 16) by {
                assert(!spans_overlap(st.pending_stores[i].smem_addr, st.pending_stores[i].total_bytes, sb, sbytes as nat));
            }
        }
        lemma_wg_wgmma_one_coord(ctx, plan, st, q, (vc_wg, acq_wg, range), (line, kk));
        reveal(wg_wgmma_half_ok);
    }
    q
}

} // verus!
