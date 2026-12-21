//! Reusable geometry, evaluation-environment, loop-entry/backedge, and shared
//! span disjointness lemmas derived from `wg_plan_valid` (`<= 6` args/fn).
use super::plan_valid::*;
use super::sym::*;
use super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::swizzle::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Build the canonical `WgEvalEnv` for thread `t` at ring iteration `iter`.
pub open spec fn wg_eval_env(ctx: WgCtx, plan: WgPlan, t: int, iter: nat) -> WgEvalEnv {
    WgEvalEnv {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        ctx: ctx.members[t],
        layout: plan.layout,
        iter,
        is_producer: t < 128,
        epi_off: wg_plan_epi_off(plan),
    }
}

proof fn lemma_div_chain(base: int, big: int, small: int)
    requires
        big > 0,
        small > 0,
        base % big == 0,
        big % small == 0,
    ensures
        base % small == 0,
{
    lemma_fundamental_div_mod(base, big);
    lemma_fundamental_div_mod(big, small);
    let (q, k) = (base / big, big / small);
    assert(base == (q * k) * small) by (nonlinear_arith)
        requires
            base == big * q,
            big == small * k,
    ;
    lemma_mod_multiples_basic(q * k, small);
}

/// Extract exact `general_binding` properties for any declared `wg_shared_region_ok` region.
pub proof fn lemma_wg_shared_binding(
    l: &CoreLaunch,
    place: Placement,
    region_id: u32,
    min_align: nat,
    min_bytes: nat,
    max_bytes: nat,
)
    requires
        placement::general_admissible(l, place),
        wg_shared_region_ok(l, region_id, false, min_align, min_bytes, max_bytes),
        min_bytes > 0,
        min_align == 0 || min_align == 8 || min_align == 16 || min_align == 128 || min_align == 256
            || min_align == 512 || min_align == 1024,
    ensures
        placement::general_binding(l, place, region_id) is Some,
        ({
            let r = placement::general_binding(l, place, region_id)->Some_0;
            &&& (r.base as int) + (r.bytes as int) <= 4294967296
            &&& min_bytes <= r.bytes <= max_bytes
            &&& (min_align > 0 && (r.base as int) % (min_align as int) == 0 || min_align == 0)
        }),
{
    reveal(placement::general_shared);
    let idx = choose|i: int|
        0 <= i < l.shared_regions@.len() && placement::names(l.shared_regions@, region_id, i) && (
        l.shared_regions@[i].align_bytes as nat) >= min_align && placement::region_bytes(
            l,
            l.shared_regions@[i],
        ) >= min_bytes && placement::region_bytes(l, l.shared_regions@[i]) <= max_bytes;
    let c = choose|i: int| placement::names(l.shared_regions@, region_id, i);
    assert(c == idx) by {
        if c != idx {
            let (lo, hi) = if c < idx {
                (c, idx)
            } else {
                (idx, c)
            };
            let _ = l.shared_regions@[lo];
            let _ = l.shared_regions@[hi];
            assert(l.shared_regions@[lo].region_id != l.shared_regions@[hi].region_id);
        }
    };
    let a = place.offsets[idx];
    let al = l.shared_regions@[idx].align_bytes as int;
    let base = (place.origin as int) + (a as int);
    assert(0 <= base < 4294967296 && base % al == 0);
    if min_align > 0 {
        let m = min_align as int;
        assert(al == 16 || al == 32 || al == 64 || al == 128 || al == 256 || al == 512 || al
            == 1024);
        assert(al % m == 0) by (nonlinear_arith)
            requires
                m <= al,
                m == 8 || m == 16 || m == 128 || m == 256 || m == 512 || m == 1024,
                al == 16 || al == 32 || al == 64 || al == 128 || al == 256 || al == 512 || al
                    == 1024,
        ;
        lemma_div_chain(base, al, m);
    }
}

/// Two distinct valid shared regions in an admissible placement have non-overlapping spans.
pub proof fn lemma_wg_distinct_regions_disjoint(l: &CoreLaunch, place: Placement, r1: u32, r2: u32)
    requires
        placement::general_admissible(l, place),
        r1 != r2,
        placement::general_binding(l, place, r1) is Some,
        placement::general_binding(l, place, r2) is Some,
    ensures
        ({
            let a = placement::general_binding(l, place, r1)->Some_0;
            let b = placement::general_binding(l, place, r2)->Some_0;
            !spans_overlap(a.base as int, a.bytes, b.base as int, b.bytes)
        }),
{
    reveal(placement::general_shared);
    let i1 = choose|i: int| placement::names(l.shared_regions@, r1, i);
    let i2 = choose|i: int| placement::names(l.shared_regions@, r2, i);
    assert(i1 != i2);
    let (lo, hi) = if i1 < i2 {
        (i1, i2)
    } else {
        (i2, i1)
    };
    let (d1, d2) = (l.shared_regions@[i1], l.shared_regions@[i2]);
    let (o1, o2) = (place.offsets[i1], place.offsets[i2]);
    assert(placement::region_bytes(l, d1) > 0 && placement::region_bytes(l, d2) > 0) by {
        assert((d1.elem_bytes as nat) >= 1 && (d2.elem_bytes as nat) >= 1);
        if !d1.is_extern {
            assert((d1.elem_bytes as nat) * (d1.count as nat) >= 1) by (nonlinear_arith)
                requires
                    d1.count >= 1,
                    d1.elem_bytes >= 1,
            ;
        }
        if !d2.is_extern {
            assert((d2.elem_bytes as nat) * (d2.count as nat) >= 1) by (nonlinear_arith)
                requires
                    d2.count >= 1,
                    d2.elem_bytes >= 1,
            ;
        }
    };
    let _ = (place.offsets[lo], place.offsets[hi]);
    assert(place.origin + o1 < 4294967296 && place.origin + o2 < 4294967296);
    assert(place.offsets[lo] + placement::region_bytes(l, l.shared_regions@[lo])
        <= place.offsets[hi] || place.offsets[hi] + placement::region_bytes(
        l,
        l.shared_regions@[hi],
    ) <= place.offsets[lo]);
}

/// Derive `wg_eval_env(ctx, plan, t, iter).valid()` and thread-coordinate facts
/// from `ctx.wf()` and `wg_plan_valid`.
pub proof fn lemma_wg_plan_env_valid(ctx: WgCtx, plan: WgPlan, t: int, iter: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= t < plan.layout.num_threads as int,
        iter <= plan.layout.trips(),
    ensures
        ctx.n_threads() == plan.layout.num_threads as nat,
        placement::general_admissible(&ctx.l, ctx.place()),
        ctx.members[t].coords.tid_x == t as u32,
        ctx.members[t].coords.lane_id == (t % 32) as u32,
        ctx.members[t].coords.cta_x == ctx.members[0].coords.cta_x,
        ctx.members[t].coords.cta_y == ctx.members[0].coords.cta_y,
        ctx.members[t].params_u64 == ctx.base.params_u64,
        wg_eval_env(ctx, plan, t, iter).valid(),
{
    reveal(WgCtx::wf);
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(wg_layout_valid);
    reveal(WgEvalEnv::valid);
    let lay = plan.layout;
    let gx = (lay.n_val / (lay.tile_n as u64)) as nat;
    let gy = (lay.m_val / (lay.tile_m as u64)) as nat;
    assert(grid_extent_at(&ctx.l, &ctx.inp, 0) == gx && grid_extent_at(&ctx.l, &ctx.inp, 1) == gy
        && grid_extent_at(&ctx.l, &ctx.inp, 2) == 1nat);
    assert(block_threads(&ctx.l) == lay.num_threads as nat);
    let ctas = grid_ctas(&ctx.l, &ctx.inp);
    assert(ctas == gx * gy) by (nonlinear_arith)
        requires
            ctas == gx * gy * 1nat,
    ;
    let choices = choose|ch: spec_fn(nat, nat) -> int|
        ctx.members == cta_members(&ctx.l, grid_contexts(&ctx.l, &ctx.inp, ctx.base, ch), ctx.c);
    let gctxs = grid_contexts(&ctx.l, &ctx.inp, ctx.base, choices);
    let b = lay.num_threads as int;
    assert(gctxs.len() == (ctas as int) * b) by {
        assert(grid_threads(&ctx.l, &ctx.inp) == ctas * (b as nat));
    };
    assert(0 <= ctx.c * b && ctx.c * b + b <= gctxs.len() && 0 <= ctx.c * b + t < gctxs.len())
        by (nonlinear_arith)
        requires
            0 <= ctx.c < ctas,
            0 <= t < b,
            gctxs.len() == (ctas as int) * b,
    ;
    assert(ctx.members.len() == b && ctx.members[t] == gctxs[ctx.c * b + t] && ctx.members[0]
        == gctxs[ctx.c * b]);
    lemma_fundamental_div_mod_converse(ctx.c * b + t, b, ctx.c, t);
    lemma_fundamental_div_mod_converse(ctx.c * b, b, ctx.c, 0);
    lemma_small_mod(t as nat, b as nat);
    lemma_small_mod(0nat, b as nat);
    lemma_basic_div(t, b);
    lemma_basic_div(0, b);
    assert(ctx.members[t].coords.tid_x == t as u32 && ctx.members[t].coords.lane_id == (t
        % 32) as u32);
    lemma_mod_bound(ctx.c, gx as int);
    lemma_div_pos_is_pos(ctx.c, gx as int);
    assert(ctx.c / (gx as int) < gy as int) by {
        lemma_fundamental_div_mod(ctx.c, gx as int);
        assert((ctx.c / (gx as int)) * (gx as int) <= ctx.c && ctx.c < (gy as int) * (gx as int))
            by (nonlinear_arith)
            requires
                ctx.c == (gx as int) * (ctx.c / (gx as int)) + ctx.c % (gx as int),
                0 <= ctx.c % (gx as int),
                ctx.c < (gx as int) * (gy as int),
        ;
        assert(ctx.c / (gx as int) < gy as int) by (nonlinear_arith)
            requires
                (ctx.c / (gx as int)) * (gx as int) < (gy as int) * (gx as int),
                gx > 0,
        ;
    };
    lemma_small_mod((ctx.c / (gx as int)) as nat, gy);
    let cx = ctx.members[t].coords.cta_x as int;
    let cy = ctx.members[t].coords.cta_y as int;
    assert(cx == ctx.c % (gx as int) && cy == (ctx.c / (gx as int)) % (gy as int));
    lemma_fundamental_div_mod(lay.m_val as int, lay.tile_m as int);
    lemma_fundamental_div_mod(lay.n_val as int, lay.tile_n as int);
    assert((cy + 1) * (lay.tile_m as int) <= (lay.m_val as int) && (cx + 1) * (lay.tile_n as int)
        <= (lay.n_val as int)) by (nonlinear_arith)
        requires
            0 <= cy < (gy as int),
            (gy as int) * (lay.tile_m as int) == (lay.m_val as int),
            0 <= cx < (gx as int),
            (gx as int) * (lay.tile_n as int) == (lay.n_val as int),
            lay.tile_m > 0,
            lay.tile_n > 0,
    ;
    // Parameter bindings & output buffer interval bound (`<= 2^64`).
    reveal(binding);
    let _ = ctx.l.params@[lay.out_param_id as int];
    let _ = ctx.l.params@[lay.a_param_id as int];
    let _ = ctx.l.params@[lay.b_param_id as int];
    assert(buffer_interval(&ctx.s, &ctx.l, &ctx.inp, ctx.base, lay.out_buf));
    assert((ctx.base.params_u64[lay.out_param_id] as int) + (lay.m_val as int) * (lay.n_val as int)
        * (lay.elem_bytes() as int) <= 18446744073709551616) by {
        reveal(crate::tiled::contraction_eval::ContractionSpec::valid);
        assert(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int) =~= seq![
            lay.m_val as int,
            lay.n_val as int,
        ]);
        assert(size(buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int)) == (lay.m_val as nat) * (
        lay.n_val as nat)) by {
            reveal_with_fuel(verimath_model::opspec::tensor::size, 3);
            assert(seq![lay.m_val as int, lay.n_val as int].skip(1) =~= seq![lay.n_val as int]);
            assert(seq![lay.n_val as int].skip(1) =~= Seq::<int>::empty());
            assert((lay.m_val as int) * ((lay.n_val as int) * 1int) == (lay.m_val as int) * (
            lay.n_val as int)) by (nonlinear_arith);
        };
    };
    // Shared region bindings & alignment.
    let place = ctx.place();
    assert(placement::general_admissible(&ctx.l, place));
    assert(lay.a_bytes > 0 && lay.slot_stride > 0 && (lay.stages as nat) * (lay.slot_stride as nat)
        > 0 && (lay.wg_a_bytes() as int) % 128 == 0 && (lay.tile_k as int) % 16 == 0)
        by (nonlinear_arith)
        requires
            lay.a_bytes == 2 * lay.tile_m * lay.tile_k,
            lay.tile_m >= 64,
            lay.tile_k == 16 * lay.k_steps,
            1 <= lay.k_steps <= 4,
            lay.a_bytes <= lay.b_off,
            lay.b_off + lay.b_bytes <= lay.slot_stride,
            lay.stages >= 2,
    ;
    lemma_wg_shared_binding(&ctx.l, place, lay.full_region, 8, (lay.stages as nat) * 8, 1048576);
    lemma_wg_shared_binding(&ctx.l, place, lay.empty_region, 8, (lay.stages as nat) * 8, 1048576);
    lemma_wg_shared_binding(
        &ctx.l,
        place,
        lay.arena_region,
        128,
        (lay.stages as nat) * (lay.slot_stride as nat),
        1048576,
    );
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {
            assert(2 * (lay.tile_m as int) * (lay.tile_n as int) <= 1048576) by (nonlinear_arith)
                requires
                    lay.tile_m == 64 * lay.cons_wgs,
                    lay.cons_wgs <= 16,
                    lay.tile_n <= 64,
            ;
        },
        WgEpiloguePlan::TmaStoreS2g { epi_off, epi_bytes, .. } => {
            assert(epi_bytes > 0) by (nonlinear_arith)
                requires
                    epi_bytes == 2 * lay.tile_m * lay.tile_n,
                    lay.tile_m >= 64,
                    lay.tile_n >= 32,
            ;
            lemma_wg_shared_binding(
                &ctx.l,
                place,
                lay.arena_region,
                128,
                (epi_off as nat) + (epi_bytes as nat),
                1048576,
            );
        },
    }
}

/// Loop-entry symbolic transfer at `iter == 0`.
pub proof fn lemma_wg_loop_entry_matches(
    pre: WgSymFile,
    hdr: WgSymFile,
    env0: WgEvalEnv,
    th: ThreadState,
)
    requires
        env0.valid(),
        env0.iter == 0,
        wg_loop_entry_ok(pre, hdr, env0.is_producer),
        pre.matches_thread(env0, th),
    ensures
        hdr.matches_thread(env0, th),
{
    reveal(WgEvalEnv::valid);
    reveal(WgSymFile::matches_thread);
    lemma_small_mod(0nat, env0.layout.stages as nat);
    lemma_basic_div(0int, env0.layout.stages as int);
    assert forall|i: int| 0 <= i < hdr.r.len() implies match #[trigger] hdr.r[i].eval(env0) {
        Some(v) => th.r[i] == Some(v),
        None => true,
    } by {
        let _ = pre.r[i].eval(env0);
    };
    assert forall|i: int| 0 <= i < hdr.rd.len() implies match #[trigger] hdr.rd[i].eval(env0) {
        Some(v) => th.rd[i] == Some(v),
        None => true,
    } by {
        let _ = pre.rd[i].eval(env0);
    };
    assert forall|i: int| 0 <= i < hdr.p.len() implies match #[trigger] hdr.p[i].eval(env0) {
        Some(v) => th.p[i] == Some(v),
        None => true,
    } by {
        let _ = pre.p[i].eval(env0);
    };
}

/// Loop-backedge symbolic transfer from `iter` to `iter + 1`.
pub proof fn lemma_wg_loop_backedge_matches(
    back: WgSymFile,
    hdr: WgSymFile,
    env_i: WgEvalEnv,
    env_next: WgEvalEnv,
    th: ThreadState,
)
    requires
        env_i.valid(),
        env_next == (WgEvalEnv { iter: env_i.iter + 1, ..env_i }),
        wg_loop_backedge_ok(back, hdr),
        back.matches_thread(env_i, th),
    ensures
        hdr.matches_thread(env_next, th),
{
    reveal(WgEvalEnv::valid);
    reveal(WgSymFile::matches_thread);
    let (stgs, it) = (env_i.layout.stages as int, env_i.iter as int);
    lemma_fundamental_div_mod(it, stgs);
    let (q, rem) = (it / stgs, it % stgs);
    if rem + 1 == stgs {
        assert(it + 1 == (q + 1) * stgs + 0) by (nonlinear_arith)
            requires
                it == stgs * q + rem,
                rem + 1 == stgs,
        ;
        lemma_fundamental_div_mod_converse(it + 1, stgs, q + 1, 0);
    } else {
        assert(it + 1 == q * stgs + (rem + 1)) by (nonlinear_arith)
            requires
                it == stgs * q + rem,
        ;
        lemma_fundamental_div_mod_converse(it + 1, stgs, q, rem + 1);
    }
    assert(env_next.cur_slot() == if env_i.cur_slot() + 1 == env_i.layout.stages {
        0nat
    } else {
        env_i.cur_slot() + 1
    });
    assert(env_next.cur_parity() == if env_i.cur_slot() + 1 == env_i.layout.stages {
        if env_i.cur_parity() == 0 {
            1nat
        } else {
            0nat
        }
    } else {
        env_i.cur_parity()
    });
    assert forall|i: int| 0 <= i < hdr.r.len() implies match #[trigger] hdr.r[i].eval(env_next) {
        Some(v) => th.r[i] == Some(v),
        None => true,
    } by {
        if !(hdr.r[i] is Unknown) {
            if let WgSymU32::SmemAddr { slot_stride, .. } = hdr.r[i] {
                assert(slot_stride == 0);
                assert(env_i.cur_slot() * slot_stride == 0 && env_next.cur_slot() * slot_stride
                    == 0);
            }
            assert(back.r[i].eval(env_i) == hdr.r[i].eval(env_next));
        }
    };
    assert forall|i: int| 0 <= i < hdr.rd.len() implies match #[trigger] hdr.rd[i].eval(env_next) {
        Some(v) => th.rd[i] == Some(v),
        None => true,
    } by {
        let _ = back.rd[i].eval(env_i);
    };
    assert forall|i: int| 0 <= i < hdr.p.len() implies match #[trigger] hdr.p[i].eval(env_next) {
        Some(v) => th.p[i] == Some(v),
        None => true,
    } by {
        let _ = back.p[i].eval(env_i);
    };
}

/// Disjointness of all barrier addresses (`full[s]`, `empty[s]`, optional `epi_bar`)
/// and arena spans (`slot_a[s]`, `slot_b[s]`, optional `epi_span`) within `place`.
pub proof fn lemma_wg_slot_spans_disjoint(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    place: Placement,
    plan: WgPlan,
)
    requires
        wg_plan_valid(s, p, l, plan),
        placement::general_admissible(l, place),
    ensures
        ({
            let lay = plan.layout;
            let stgs = lay.stages as nat;
            &&& placement::general_binding(l, place, lay.full_region) is Some
            &&& placement::general_binding(l, place, lay.empty_region) is Some
            &&& placement::general_binding(l, place, lay.arena_region) is Some
            &&& (forall|s1: nat, s2: nat|
                #![trigger lay.full_bar_addr(l, place, s1), lay.empty_bar_addr(l, place, s2)]
                #![trigger lay.full_bar_addr(l, place, s1), lay.full_bar_addr(l, place, s2)]
                #![trigger lay.empty_bar_addr(l, place, s1), lay.empty_bar_addr(l, place, s2)]
                s1 < stgs && s2 < stgs ==> {
                    let fa1 = lay.full_bar_addr(l, place, s1);
                    let ea1 = lay.empty_bar_addr(l, place, s1);
                    let fa2 = lay.full_bar_addr(l, place, s2);
                    let ea2 = lay.empty_bar_addr(l, place, s2);
                    &&& !spans_overlap(fa1, 8, ea2, 8)
                    &&& (s1 != s2 ==> !spans_overlap(fa1, 8, fa2, 8) && !spans_overlap(
                        ea1,
                        8,
                        ea2,
                        8,
                    ))
                })
            &&& (forall|si: nat|
                #![trigger lay.slot_a_addr(l, place, si)]
                #![trigger lay.slot_b_addr(l, place, si)]
                si < stgs ==> {
                    let a = lay.slot_a_addr(l, place, si);
                    let b = lay.slot_b_addr(l, place, si);
                    &&& smem_span_bound(l, place, a, lay.a_bytes as nat)
                    &&& smem_span_bound(l, place, b, lay.b_bytes as nat)
                    &&& !spans_overlap(a, lay.a_bytes as nat, b, lay.b_bytes as nat)
                    &&& a % (tma_swizzle_align(lay.swizzle_a) as int) == 0
                    &&& b % (tma_swizzle_align(lay.swizzle_b) as int) == 0
                })
            &&& (forall|s1: nat, s2: nat|
                #![trigger lay.slot_a_addr(l, place, s1), lay.slot_a_addr(l, place, s2)]
                #![trigger lay.slot_a_addr(l, place, s1), lay.slot_b_addr(l, place, s2)]
                #![trigger lay.slot_b_addr(l, place, s1), lay.slot_a_addr(l, place, s2)]
                #![trigger lay.slot_b_addr(l, place, s1), lay.slot_b_addr(l, place, s2)]
                s1 < stgs && s2 < stgs && s1 != s2 ==> {
                    let a1 = lay.slot_a_addr(l, place, s1);
                    let b1 = lay.slot_b_addr(l, place, s1);
                    let a2 = lay.slot_a_addr(l, place, s2);
                    let b2 = lay.slot_b_addr(l, place, s2);
                    &&& !spans_overlap(a1, lay.a_bytes as nat, a2, lay.a_bytes as nat)
                    &&& !spans_overlap(a1, lay.a_bytes as nat, b2, lay.b_bytes as nat)
                    &&& !spans_overlap(b1, lay.b_bytes as nat, a2, lay.a_bytes as nat)
                    &&& !spans_overlap(b1, lay.b_bytes as nat, b2, lay.b_bytes as nat)
                })
            &&& match plan.epilogue {
                WgEpiloguePlan::GlobalStore { .. } => true,
                WgEpiloguePlan::TmaStoreS2g {
                    epi_bar_region,
                    epi_off,
                    epi_bytes,
                    epi_swizzle,
                    ..
                } => {
                    let abase = region_base_addr(l, place, lay.arena_region)->Some_0;
                    let eaddr = abase + (epi_off as int);
                    &&& placement::general_binding(l, place, epi_bar_region) is Some
                    &&& smem_span_bound(l, place, eaddr, epi_bytes as nat)
                    &&& eaddr % (tma_swizzle_align(epi_swizzle) as int) == 0
                    &&& eaddr % tma_base_align(epi_swizzle) == 0
                    &&& (forall|si: nat|
                        #![trigger lay.full_bar_addr(l, place, si)]
                        #![trigger lay.empty_bar_addr(l, place, si)]
                        #![trigger lay.slot_a_addr(l, place, si)]
                        #![trigger lay.slot_b_addr(l, place, si)]
                        si < stgs ==> {
                            let eb = region_base_addr(l, place, epi_bar_region)->Some_0;
                            &&& !spans_overlap(eb, 8, lay.full_bar_addr(l, place, si), 8)
                            &&& !spans_overlap(eb, 8, lay.empty_bar_addr(l, place, si), 8)
                            &&& !spans_overlap(
                                eaddr,
                                epi_bytes as nat,
                                lay.slot_a_addr(l, place, si),
                                lay.a_bytes as nat,
                            )
                            &&& !spans_overlap(
                                eaddr,
                                epi_bytes as nat,
                                lay.slot_b_addr(l, place, si),
                                lay.b_bytes as nat,
                            )
                        })
                },
            }
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let max_sw = if tma_swizzle_align(lay.swizzle_a) >= tma_swizzle_align(lay.swizzle_b) {
        tma_swizzle_align(lay.swizzle_a)
    } else {
        tma_swizzle_align(lay.swizzle_b)
    };
    assert(lay.a_bytes > 0 && lay.slot_stride > 0 && stgs * (lay.slot_stride as nat) > 0)
        by (nonlinear_arith)
        requires
            lay.a_bytes == 2 * lay.tile_m * lay.tile_k,
            lay.tile_m >= 64,
            lay.tile_k >= 16,
            lay.a_bytes <= lay.b_off,
            lay.b_off + lay.b_bytes <= lay.slot_stride,
            stgs >= 2,
    ;
    lemma_wg_shared_binding(l, place, lay.full_region, 8, stgs * 8, 1048576);
    lemma_wg_shared_binding(l, place, lay.empty_region, 8, stgs * 8, 1048576);
    lemma_wg_shared_binding(
        l,
        place,
        lay.arena_region,
        max_sw,
        stgs * (lay.slot_stride as nat),
        1048576,
    );
    lemma_wg_distinct_regions_disjoint(l, place, lay.full_region, lay.empty_region);
    lemma_wg_distinct_regions_disjoint(l, place, lay.full_region, lay.arena_region);
    lemma_wg_distinct_regions_disjoint(l, place, lay.empty_region, lay.arena_region);
    let arena = placement::general_binding(l, place, lay.arena_region)->Some_0;
    let base = arena.base as int;
    let stride = lay.slot_stride as int;
    assert forall|si: nat|
        #![trigger lay.slot_a_addr(l, place, si)]
        #![trigger lay.slot_b_addr(l, place, si)]
        si < stgs implies {
        let a = lay.slot_a_addr(l, place, si);
        let b = lay.slot_b_addr(l, place, si);
        &&& smem_span_bound(l, place, a, lay.a_bytes as nat)
        &&& smem_span_bound(l, place, b, lay.b_bytes as nat)
        &&& !spans_overlap(a, lay.a_bytes as nat, b, lay.b_bytes as nat)
        &&& a % (tma_swizzle_align(lay.swizzle_a) as int) == 0
        &&& b % (tma_swizzle_align(lay.swizzle_b) as int) == 0
    } by {
        assert((si as int) * stride + stride <= (stgs as int) * stride) by (nonlinear_arith)
            requires
                0 <= (si as int) < (stgs as int),
                stride >= 0,
        ;
        let (swa, swb, m) = (
            tma_swizzle_align(lay.swizzle_a) as int,
            tma_swizzle_align(lay.swizzle_b) as int,
            max_sw as int,
        );
        assert(m % swa == 0 && m % swb == 0) by (nonlinear_arith)
            requires
                m == swa || m == swb,
                m >= swa,
                m >= swb,
                swa == 256 || swa == 512 || swa == 1024,
                swb == 256 || swb == 512 || swb == 1024,
        ;
        lemma_div_chain(base, m, swa);
        lemma_div_chain(base, m, swb);
        lemma_fundamental_div_mod(base, swa);
        lemma_fundamental_div_mod(stride, swa);
        let (qb_a, qs_a) = (base / swa, stride / swa);
        assert(base + (si as int) * stride == (qb_a + (si as int) * qs_a) * swa)
            by (nonlinear_arith)
            requires
                base == qb_a * swa,
                stride == qs_a * swa,
        ;
        lemma_mod_multiples_basic(qb_a + (si as int) * qs_a, swa);
        lemma_fundamental_div_mod(base, swb);
        lemma_fundamental_div_mod(stride, swb);
        lemma_fundamental_div_mod(lay.b_off as int, swb);
        let (qb_b, qs_b, qbo) = (base / swb, stride / swb, (lay.b_off as int) / swb);
        assert(base + (si as int) * stride + (lay.b_off as int) == (qb_b + (si as int) * qs_b + qbo)
            * swb) by (nonlinear_arith)
            requires
                base == qb_b * swb,
                stride == qs_b * swb,
                (lay.b_off as int) == qbo * swb,
        ;
        lemma_mod_multiples_basic(qb_b + (si as int) * qs_b + qbo, swb);
    };
    assert forall|s1: nat, s2: nat|
        #![trigger lay.slot_a_addr(l, place, s1), lay.slot_a_addr(l, place, s2)]
        #![trigger lay.slot_a_addr(l, place, s1), lay.slot_b_addr(l, place, s2)]
        #![trigger lay.slot_b_addr(l, place, s1), lay.slot_a_addr(l, place, s2)]
        #![trigger lay.slot_b_addr(l, place, s1), lay.slot_b_addr(l, place, s2)]
        s1 < stgs && s2 < stgs && s1 != s2 implies {
        let a1 = lay.slot_a_addr(l, place, s1);
        let b1 = lay.slot_b_addr(l, place, s1);
        let a2 = lay.slot_a_addr(l, place, s2);
        let b2 = lay.slot_b_addr(l, place, s2);
        &&& !spans_overlap(a1, lay.a_bytes as nat, a2, lay.a_bytes as nat)
        &&& !spans_overlap(a1, lay.a_bytes as nat, b2, lay.b_bytes as nat)
        &&& !spans_overlap(b1, lay.b_bytes as nat, a2, lay.a_bytes as nat)
        &&& !spans_overlap(b1, lay.b_bytes as nat, b2, lay.b_bytes as nat)
    } by {
        if s1 < s2 {
            assert((s1 as int) * stride + stride <= (s2 as int) * stride) by (nonlinear_arith)
                requires
                    (s1 as int) + 1 <= (s2 as int),
                    stride >= 0,
            ;
        } else {
            assert((s2 as int) * stride + stride <= (s1 as int) * stride) by (nonlinear_arith)
                requires
                    (s2 as int) + 1 <= (s1 as int),
                    stride >= 0,
            ;
        }
    };
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {},
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_off, epi_bytes, epi_swizzle, .. } => {
            lemma_wg_shared_binding(l, place, epi_bar_region, 8, 8, 1048576);
            lemma_wg_distinct_regions_disjoint(l, place, epi_bar_region, lay.full_region);
            lemma_wg_distinct_regions_disjoint(l, place, epi_bar_region, lay.empty_region);
            let (swe, ba) = (tma_swizzle_align(epi_swizzle) as int, tma_base_align(epi_swizzle));
            let req_align = if tma_swizzle_align(epi_swizzle) >= (ba as nat) {
                tma_swizzle_align(epi_swizzle)
            } else {
                ba as nat
            };
            assert(epi_bytes > 0) by (nonlinear_arith)
                requires
                    epi_bytes == 2 * lay.tile_m * lay.tile_n,
                    lay.tile_m >= 64,
                    lay.tile_n >= 32,
            ;
            lemma_wg_shared_binding(
                l,
                place,
                lay.arena_region,
                req_align,
                (epi_off as nat) + (epi_bytes as nat),
                1048576,
            );
            let m = req_align as int;
            assert(m % swe == 0 && m % ba == 0) by (nonlinear_arith)
                requires
                    m == swe || m == ba,
                    m >= swe,
                    m >= ba,
                    swe == 16 || swe == 256 || swe == 512 || swe == 1024,
                    ba == 128 || ba == 256 || ba == 512 || ba == 1024,
            ;
            lemma_div_chain(base, m, swe);
            lemma_div_chain(base, m, ba);
            lemma_fundamental_div_mod(base, swe);
            lemma_fundamental_div_mod(epi_off as int, swe);
            let (qb, qe) = (base / swe, (epi_off as int) / swe);
            assert(base + (epi_off as int) == (qb + qe) * swe) by (nonlinear_arith)
                requires
                    base == qb * swe,
                    (epi_off as int) == qe * swe,
            ;
            lemma_mod_multiples_basic(qb + qe, swe);
            lemma_fundamental_div_mod(base, ba);
            lemma_fundamental_div_mod(epi_off as int, ba);
            let (qb2, qe2) = (base / ba, (epi_off as int) / ba);
            assert(base + (epi_off as int) == (qb2 + qe2) * ba) by (nonlinear_arith)
                requires
                    base == qb2 * ba,
                    (epi_off as int) == qe2 * ba,
            ;
            lemma_mod_multiples_basic(qb2 + qe2, ba);
            assert forall|si: nat|
                #![trigger lay.full_bar_addr(l, place, si)]
                #![trigger lay.empty_bar_addr(l, place, si)]
                #![trigger lay.slot_a_addr(l, place, si)]
                #![trigger lay.slot_b_addr(l, place, si)]
                si < stgs implies !spans_overlap(
                region_base_addr(l, place, epi_bar_region)->Some_0,
                8,
                lay.full_bar_addr(l, place, si),
                8,
            ) && !spans_overlap(
                region_base_addr(l, place, epi_bar_region)->Some_0,
                8,
                lay.empty_bar_addr(l, place, si),
                8,
            ) && !spans_overlap(
                base + (epi_off as int),
                epi_bytes as nat,
                lay.slot_a_addr(l, place, si),
                lay.a_bytes as nat,
            ) && !spans_overlap(
                base + (epi_off as int),
                epi_bytes as nat,
                lay.slot_b_addr(l, place, si),
                lay.b_bytes as nat,
            ) by {
                assert((si as int) * stride + stride <= (stgs as int) * stride) by (nonlinear_arith)
                    requires
                        0 <= (si as int) < (stgs as int),
                        stride >= 0,
                ;
            };
        },
    }
}

} // verus!
