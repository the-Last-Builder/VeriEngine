//! Consumer WGMMA shared-memory tile geometry, alignment, input-cell facts, and
//! pending-transfer disjointness (`<= 6` args/fn, zero `Storage`/`Cut` noise in address proof).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_helpers::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline::sym_val::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::launch::{placement, SwizzleKind};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::warp::matrix::SharedRange;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Bundled coordinates for one WGMMA operand tile (`A` when `!is_b`, `B` when `is_b`).
pub ghost struct WgTileQuery {
    pub cwg: int,
    pub k_iter: nat,
    pub ks: int,
    pub is_b: bool,
    pub word: int,
}

impl WgTileQuery {
    pub open spec fn rows(self, plan: WgPlan) -> int {
        if self.is_b {
            plan.layout.tile_n as int
        } else {
            64int
        }
    }

    pub open spec fn slot(self, plan: WgPlan) -> nat {
        self.k_iter % (plan.layout.stages as nat)
    }

    pub open spec fn lap(self, plan: WgPlan) -> nat {
        self.k_iter / (plan.layout.stages as nat)
    }

    pub open spec fn slot_base(self, ctx: WgCtx, plan: WgPlan) -> int {
        let lay = plan.layout;
        let si = self.slot(plan);
        if self.is_b {
            lay.slot_b_addr(&ctx.l, ctx.place(), si)
        } else {
            lay.slot_a_addr(&ctx.l, ctx.place(), si)
        }
    }

    pub open spec fn tile_base(self, ctx: WgCtx, plan: WgPlan) -> int {
        if self.is_b {
            self.slot_base(ctx, plan)
        } else {
            self.slot_base(ctx, plan) + self.cwg * (plan.layout.wg_a_bytes() as int)
        }
    }

    pub open spec fn slot_bytes(self, plan: WgPlan) -> int {
        if self.is_b {
            plan.layout.b_bytes as int
        } else {
            plan.layout.a_bytes as int
        }
    }
}

/// A `Readable` slot `si` has no overlapping pending TMA loads or unread TMA stores.
pub proof fn lemma_wg_slot_free_of_pending(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    si: nat,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_slots_inv(ctx, plan, st, g),
        wg_epi_inv(ctx, plan, st, g),
        g.bar_done && si < plan.layout.stages as nat && g.slots[si as int] is Readable,
    ensures
        ({
            let lay = plan.layout;
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& smem_free_of_pending_loads(st.pending_loads, sa, lay.a_bytes as nat)
            &&& smem_free_of_pending_loads(st.pending_loads, sb, lay.b_bytes as nat)
            &&& smem_free_of_unread_stores(st.pending_stores, sa, lay.a_bytes as nat)
            &&& smem_free_of_unread_stores(st.pending_stores, sb, lay.b_bytes as nat)
        }),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    assert(smem_free_of_pending_loads(st.pending_loads, sa, lay.a_bytes as nat)
        && smem_free_of_pending_loads(st.pending_loads, sb, lay.b_bytes as nat)) by {
        reveal(wg_slots_inv);
        assert forall|i: int| 0 <= i < st.pending_loads.len() implies {
            let ld = #[trigger] st.pending_loads[i];
            !spans_overlap(ld.smem_addr, ld.total_bytes, sa, lay.a_bytes as nat) && !spans_overlap(
                ld.smem_addr,
                ld.total_bytes,
                sb,
                lay.b_bytes as nat,
            )
        } by {
            let ld = st.pending_loads[i];
            let si2 = choose|si2: nat|
                #![trigger g.slots[si2 as int]]
                si2 < stgs && match g.slots[si2 as int] {
                    SlotPhase::Filling { a_issued, b_issued, a_done, b_done, .. } => (a_issued
                        && !a_done && ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si2)
                        && ld.total_bytes == lay.a_bytes as nat) || (b_issued && !b_done
                        && ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), si2)
                        && ld.total_bytes == lay.b_bytes as nat),
                    _ => false,
                };
            assert(si2 != si);
            let _ = lay.slot_a_addr(&ctx.l, ctx.place(), si2);
            let _ = lay.slot_b_addr(&ctx.l, ctx.place(), si2);
        }
    }
    assert(smem_free_of_unread_stores(st.pending_stores, sa, lay.a_bytes as nat)
        && smem_free_of_unread_stores(st.pending_stores, sb, lay.b_bytes as nat)) by {
        reveal(wg_epi_inv);
        if let WgEpiloguePlan::TmaStoreS2g { epi_off, epi_bytes, .. } = plan.epilogue {
            let eaddr = region_base_addr(&ctx.l, ctx.place(), lay.arena_region)->Some_0 + (
            epi_off as int);
            assert(!spans_overlap(eaddr, epi_bytes as nat, sa, lay.a_bytes as nat));
            assert(!spans_overlap(eaddr, epi_bytes as nat, sb, lay.b_bytes as nat));
        }
    }
}

/// Fetch one input cell without embedding operand selection in a trigger.
pub proof fn lemma_wg_tile_input_facts(ctx: WgCtx, plan: WgPlan, is_b: bool, outer: int, k_g: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= outer < (if is_b {
            plan.layout.n_val as int
        } else {
            plan.layout.m_val as int
        }),
        0 <= k_g < plan.layout.k_val as int,
    ensures
        ({
            let lay = plan.layout;
            let buf_id = if is_b {
                lay.rhs_buf as int
            } else {
                lay.lhs_buf as int
            };
            let bound = if is_b {
                plan.cs.bound_rhs
            } else {
                plan.cs.bound_lhs
            };
            let pos = seq![outer, k_g];
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf_id as u32, pos);
            let bits = old_bits(&ctx.inp, buf_id, pos);
            &&& spec_mem_well_formed(ctx.mem)
            &&& spec_bytes_initialized(ctx.mem, ga, 2) && element::load(Storage::Bf16, ctx.mem, ga)
                == bits
            &&& Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    hide(real_dy);
    hide(abs);
    reveal(WgCtx::wf);
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(wg_layout_valid);
    reveal(binding);
    reveal(ContractionSpec::valid);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    let lay = plan.layout;
    let buf_id = if is_b {
        lay.rhs_buf as int
    } else {
        lay.lhs_buf as int
    };
    let sh = seq![
        if is_b {
            lay.n_val as int
        } else {
            lay.m_val as int
        },
        lay.k_val as int,
    ];
    assert(eval_dims(plan.cs.batch_dims@, &ctx.inp) =~= Seq::<int>::empty());
    assert(buffer_shape(&ctx.s, &ctx.inp, buf_id) =~= sh && buffer_dtype_at(&ctx.s, buf_id)
        == Storage::Bf16 && readable_buffer(&ctx.s, buf_id) && ctx.ctx0().params_u64
        == ctx.base.params_u64);
    let pos = seq![outer, k_g];
    assert(inside(sh, pos) && cell(&ctx.s, &ctx.inp, buf_id as u32, pos));
    assert(cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf_id as u32, pos) == cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.base,
        buf_id as u32,
        pos,
    ));
    assert(spec_mem_well_formed(ctx.mem));
    let _ = tensor_bits(&ctx.inp, buf_id, pos);
}

/// Alignment & arena-bounds check for operand tile base (`A` sub-tile for `cwg`, or `B` tile).
pub proof fn lemma_wg_tile_base_geom(ctx: WgCtx, plan: WgPlan, q: WgTileQuery) -> (range:
    SharedRange)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= q.cwg < plan.layout.cons_wgs as int && q.k_iter < plan.layout.trips() && 0 <= q.ks
            < plan.layout.k_steps as int,
    ensures
        ({
            let lay = plan.layout;
            let sw = if q.is_b {
                lay.swizzle_b
            } else {
                lay.swizzle_a
            };
            let sw_p = 2 * (lay.tile_k as int);
            let tb = q.tile_base(ctx, plan);
            let sb = q.slot_base(ctx, plan);
            &&& placement::general_binding(&ctx.l, ctx.place(), lay.arena_region) == Some(range)
            &&& lay.stages >= 2 && lay.tile_m == 64 * lay.cons_wgs && lay.tile_k == 16 * lay.k_steps
            &&& (sw is Xor32B || sw is Xor64B || sw is Xor128B) && swizzle_period_bytes(sw) == sw_p
                && range.base % 128 == 0
            &&& 0 <= range.base && range.base + range.bytes <= 4294967296
            &&& tb % tma_base_align(sw) == 0 && sb <= tb && tb + q.rows(plan) * sw_p <= sb
                + q.slot_bytes(plan)
            &&& range.base <= sb && sb + q.slot_bytes(plan) <= range.base + range.bytes
            &&& range.base <= tb && tb + q.rows(plan) * sw_p <= range.base + range.bytes
            &&& 0 <= 32 * q.ks && (32 * q.ks) % 16 == 0 && 32 * q.ks + 32 <= sw_p
            &&& 0 <= (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + (lay.tile_m as int)
                <= (lay.m_val as int)
            &&& 0 <= (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + (lay.tile_n as int)
                <= (lay.n_val as int)
            &&& ((q.k_iter as int) + 1) * (lay.tile_k as int) <= (lay.k_val as int)
        }),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, q.k_iter);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let lay = plan.layout;
    let si = q.slot(plan);
    let sw = if q.is_b {
        lay.swizzle_b
    } else {
        lay.swizzle_a
    };
    let sw_p = 2 * (lay.tile_k as int);
    lemma_mod_bound(q.k_iter as int, lay.stages as int);
    assert((sw is Xor32B || sw is Xor64B || sw is Xor128B) && swizzle_period_bytes(sw) == sw_p
        && tma_base_align(sw) == (tma_swizzle_align(sw) as int) && lay.tile_m == 64 * lay.cons_wgs
        && lay.tile_k == 16 * lay.k_steps && lay.stages >= 2 && (lay.a_bytes as int) == 2 * (
    lay.tile_m as int) * (lay.tile_k as int) && (lay.b_bytes as int) == 2 * (lay.tile_n as int) * (
    lay.tile_k as int) && (lay.stages as nat) * (lay.slot_stride as nat) > 0) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        assert(lay.a_bytes > 0 && lay.slot_stride > 0 && (lay.stages as nat) * (
        lay.slot_stride as nat) > 0) by (nonlinear_arith)
            requires
                lay.a_bytes == 2 * lay.tile_m * lay.tile_k,
                lay.tile_m >= 64,
                lay.tile_k >= 16,
                lay.a_bytes <= lay.b_off,
                lay.b_off + lay.b_bytes <= lay.slot_stride,
                lay.stages >= 2,
        ;
    }
    assert(0 <= 32 * q.ks && (32 * q.ks) % 16 == 0 && 32 * q.ks + 32 <= sw_p) by (nonlinear_arith)
        requires
            0 <= q.ks < lay.k_steps as int,
            lay.tile_k == 16 * lay.k_steps,
            sw_p == 2 * (lay.tile_k as int),
    ;
    assert(0 <= (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + (lay.tile_m as int) <= (
    lay.m_val as int) && 0 <= (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + (
    lay.tile_n as int) <= (lay.n_val as int) && ((q.k_iter as int) + 1) * (lay.tile_k as int) <= (
    lay.k_val as int)) by {
        reveal(WgEvalEnv::valid);
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        let cy = ctx.ctx0().coords.cta_y as int;
        let cx = ctx.ctx0().coords.cta_x as int;
        assert((cy + 1) * (lay.tile_m as int) == cy * (lay.tile_m as int) + (lay.tile_m as int) && (
        cx + 1) * (lay.tile_n as int) == cx * (lay.tile_n as int) + (lay.tile_n as int))
            by (nonlinear_arith);
        lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
        assert(((q.k_iter as int) + 1) * (lay.tile_k as int) <= (lay.k_val as int))
            by (nonlinear_arith)
            requires
                (q.k_iter as int) < (lay.k_val as int) / (lay.tile_k as int),
                (lay.k_val as int) == (lay.tile_k as int) * ((lay.k_val as int) / (
                lay.tile_k as int)),
                lay.tile_k > 0,
        ;
    }
    let range = placement::general_binding(&ctx.l, ctx.place(), lay.arena_region)->Some_0;
    assert(range.base % 128 == 0 && 0 <= range.base && range.base + range.bytes <= 4294967296 && (
    lay.stages as int) * (lay.slot_stride as int) <= (range.bytes as int) && (si as int) * (
    lay.slot_stride as int) + (lay.slot_stride as int) <= (lay.stages as int) * (
    lay.slot_stride as int) && lay.a_off == 0 && lay.a_bytes <= lay.b_off && (lay.b_off as int) + (
    lay.b_bytes as int) <= (lay.slot_stride as int)) by {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        lemma_wg_shared_binding(
            &ctx.l,
            ctx.place(),
            lay.arena_region,
            128,
            (lay.stages as nat) * (lay.slot_stride as nat),
            1048576,
        );
        assert((si as int) * (lay.slot_stride as int) + (lay.slot_stride as int) <= (
        lay.stages as int) * (lay.slot_stride as int)) by (nonlinear_arith)
            requires
                0 <= (si as int) < (lay.stages as int),
                lay.slot_stride >= 0,
        ;
    }
    let sb = q.slot_base(ctx, plan);
    let tb = q.tile_base(ctx, plan);
    let _ = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let _ = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    assert(sb % tma_base_align(sw) == 0 && range.base <= sb && sb + q.slot_bytes(plan) <= range.base
        + range.bytes);
    if !q.is_b {
        let ba = tma_base_align(sw);
        let wga = lay.wg_a_bytes() as int;
        assert(wga == 64 * sw_p && tb + 64 * sw_p <= sb + (lay.a_bytes as int) && wga % ba == 0)
            by (nonlinear_arith)
            requires
                wga == 128 * (lay.tile_k as int),
                sw_p == 2 * (lay.tile_k as int),
                (lay.a_bytes as int) == 2 * (lay.tile_m as int) * (lay.tile_k as int),
                lay.tile_m == 64 * lay.cons_wgs,
                0 <= q.cwg < lay.cons_wgs as int,
                tb == sb + q.cwg * wga,
                (sw == SwizzleKind::Xor32B && sw_p == 32 && ba == 256) || (sw == SwizzleKind::Xor64B
                    && sw_p == 64 && ba == 512) || (sw == SwizzleKind::Xor128B && sw_p == 128 && ba
                    == 1024),
        ;
        lemma_fundamental_div_mod(sb, ba);
        lemma_fundamental_div_mod(wga, ba);
        assert(tb == (sb / ba + q.cwg * (wga / ba)) * ba) by (nonlinear_arith)
            requires
                tb == sb + q.cwg * wga,
                sb == ba * (sb / ba),
                wga == ba * (wga / ba),
        ;
        lemma_mod_multiples_basic(sb / ba + q.cwg * (wga / ba), ba);
    } else {
        assert(q.slot_bytes(plan) == q.rows(plan) * sw_p) by (nonlinear_arith)
            requires
                q.slot_bytes(plan) == 2 * (lay.tile_n as int) * (lay.tile_k as int),
                q.rows(plan) == lay.tile_n as int,
                sw_p == 2 * (lay.tile_k as int),
        ;
    }
    range
}

/// Isolated pure-geometry address bridge (`general_wgmma_row` -> `tma_swizzle_addr`,
/// ZERO `smem`/`Storage`/`Cut`/`wg_tile_*_loaded` in context).
pub proof fn lemma_wg_wgmma_addr_eq(
    ctx: WgCtx,
    plan: WgPlan,
    q: WgTileQuery,
    range: SharedRange,
    line: int,
    kk: int,
)
    requires
        ({
            let lay = plan.layout;
            let sw = if q.is_b {
                lay.swizzle_b
            } else {
                lay.swizzle_a
            };
            let sw_p = 2 * (lay.tile_k as int);
            let tb = q.tile_base(ctx, plan);
            let sb = q.slot_base(ctx, plan);
            &&& lay.stages >= 2 && lay.tile_m == 64 * lay.cons_wgs && lay.tile_k == 16 * lay.k_steps
            &&& 0 <= q.cwg < lay.cons_wgs as int && 0 <= q.ks < lay.k_steps as int
            &&& wgmma_desc::coordinate(q.rows(plan), line, kk)
            &&& placement::general_binding(&ctx.l, ctx.place(), lay.arena_region) == Some(range)
            &&& (sw is Xor32B || sw is Xor64B || sw is Xor128B) && swizzle_period_bytes(sw) == sw_p
                && range.base % 128 == 0
            &&& tb % tma_base_align(sw) == 0 && sb <= tb && tb + q.rows(plan) * sw_p <= sb
                + q.slot_bytes(plan)
            &&& range.base <= tb && tb + q.rows(plan) * sw_p <= range.base + range.bytes
            &&& 0 <= 32 * q.ks && (32 * q.ks) % 16 == 0 && 32 * q.ks + 32 <= sw_p
            &&& q.word == encode_general_wgmma_desc(tb + 32 * q.ks, 16, 8 * sw_p, sw)
        }),
    ensures
        ({
            let lay = plan.layout;
            let sw = if q.is_b {
                lay.swizzle_b
            } else {
                lay.swizzle_a
            };
            let sb = q.slot_base(ctx, plan);
            let full_row = if q.is_b {
                line
            } else {
                64 * q.cwg + line
            };
            let full_kk = 16 * q.ks + kk;
            let a0_opt = general_wgmma_row(&ctx.l, ctx.place(), q.word, q.rows(plan), line, kk);
            let half = general_wgmma_half_addr(&ctx.l, ctx.place(), q.word, q.rows(plan), line, kk);
            &&& a0_opt is Some && sb <= a0_opt->Some_0 && a0_opt->Some_0 + 16 <= sb + q.slot_bytes(
                plan,
            )
            &&& half == a0_opt->Some_0 + 2 * (kk % 8)
            &&& half == tma_swizzle_addr(sb + (full_row * (lay.tile_k as int) + full_kk) * 2, sw)
        }),
{
    let lay = plan.layout;
    let sw = if q.is_b {
        lay.swizzle_b
    } else {
        lay.swizzle_a
    };
    let sw_p = 2 * (lay.tile_k as int);
    let tb = q.tile_base(ctx, plan);
    let sb = q.slot_base(ctx, plan);
    lemma_general_wgmma_row_swizzled(
        &ctx.l,
        ctx.place(),
        lay.arena_region,
        range,
        tb,
        32 * q.ks,
        sw,
        q.rows(plan),
        line,
        kk,
    );
    let lin_row = tb + line * sw_p + 32 * q.ks + 16 * (kk / 8);
    let full_row = if q.is_b {
        line
    } else {
        64 * q.cwg + line
    };
    let full_kk = 16 * q.ks + kk;
    lemma_fundamental_div_mod(kk, 8);
    assert(lin_row + 2 * (kk % 8) == sb + (full_row * (lay.tile_k as int) + full_kk) * 2)
        by (nonlinear_arith)
        requires
            lin_row == tb + line * sw_p + 32 * q.ks + 16 * (kk / 8),
            kk == 8 * (kk / 8) + kk % 8,
            sw_p == 2 * (lay.tile_k as int),
            full_kk == 16 * q.ks + kk,
            q.is_b ==> tb == sb && full_row == line,
            !q.is_b ==> tb == sb + q.cwg * (128 * (lay.tile_k as int)) && full_row == 64 * q.cwg
                + line,
    ;
}

} // verus!
