//! Shared pure helpers for `slot_ownership` and `producer_frame`:
//! `wg_count_false` properties, TMA swizzle pair bounds/involution, 2D TMA box
//! in-bounds facts, and backward wait-loop branch-scope non-interference.
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::{WgCtx, WgPlan};
use crate::swizzle::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::guards;
use verikernel_model::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// `wg_count_false` of an all-`false` sequence of length `k` equals `k`.
pub proof fn lemma_wg_count_false_all_false(k: nat)
    ensures
        wg_count_false(Seq::new(k, |_i: int| false)) == k,
    decreases k,
{
    let bs = Seq::new(k, |_i: int| false);
    if k > 0 {
        let prev = Seq::new((k - 1) as nat, |_i: int| false);
        assert(bs.drop_last() =~= prev);
        lemma_wg_count_false_all_false((k - 1) as nat);
    }
}

/// If `wg_count_false(bs) == 0`, then every entry of `bs` is `true`.
pub proof fn lemma_wg_count_false_zero_all_true(bs: Seq<bool>)
    requires
        wg_count_false(bs) == 0,
    ensures
        forall|i: int| 0 <= i < bs.len() ==> bs[i],
    decreases bs.len(),
{
    if bs.len() > 0 {
        lemma_wg_count_false_zero_all_true(bs.drop_last());
        assert forall|i: int| 0 <= i < bs.len() implies bs[i] by {
            if i < bs.len() - 1 {
                assert(bs.drop_last()[i] == bs[i]);
            }
        };
    }
}

/// Swizzling an aligned BF16 cell `(row, col)` stays strictly within the tile
/// span, preserves 2-byte alignment, and keeps its two bytes contiguous.
pub proof fn lemma_tma_swizzle_bf16_cell(
    sw: SwizzleKind,
    base: int,
    rows: int,
    cols: int,
    row: int,
    col: int,
)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base >= 0 && base % tma_base_align(sw) == 0 && base % 16 == 0,
        rows > 0 && cols > 0,
        tma_box_row_bytes_valid(sw, 2 * cols),
        0 <= row < rows && 0 <= col < cols,
    ensures
        ({
            let lin = base + (row * cols + col) * 2;
            let phys = tma_swizzle_addr(lin, sw);
            &&& base <= phys && phys + 2 <= base + 2 * rows * cols
            &&& phys % 2 == 0
            &&& tma_swizzle_addr(lin + 1, sw) == phys + 1
            &&& tma_swizzle_addr(phys, sw) == lin
        }),
{
    let rb = 2 * cols;
    let lin = base + (row * cols + col) * 2;
    assert(lin == base + row * rb + 2 * col) by (nonlinear_arith)
        requires
            rb == 2 * cols,
            lin == base + (row * cols + col) * 2,
    ;
    assert(rows * rb == 2 * rows * cols) by (nonlinear_arith)
        requires
            rb == 2 * cols,
    ;
    lemma_tma_tile_swizzle_match(sw, base, row, 2 * col, rows, rb);
    lemma_tma_tile_swizzle_match(sw, base, row, 2 * col + 1, rows, rb);
    lemma_tma_swizzle_involution(sw, lin);
    let phys = tma_swizzle_addr(lin, sw);
    let q16 = lin / 16;
    let r16 = lin % 16;
    lemma_fundamental_div_mod(lin, 16);
    lemma_mod_bound(lin, 16);
    assert(r16 % 2 == 0 && r16 + 1 < 16) by {
        let q2 = lin / 2;
        lemma_fundamental_div_mod(lin, 2);
        assert(lin % 2 == 0) by {
            let qb = base / 2;
            lemma_fundamental_div_mod(base, 16);
            assert(base == 2 * (8 * (base / 16)));
            assert(lin == 2 * (8 * (base / 16) + row * cols + col));
            lemma_mod_multiples_basic(8 * (base / 16) + row * cols + col, 2);
        };
        assert(r16 == 2 * (q2 - 8 * q16));
        lemma_mod_multiples_basic(q2 - 8 * q16, 2);
    };
    lemma_fundamental_div_mod_converse(lin + 1, 16, q16, r16 + 1);
    lemma_div_denominator(lin, 16, 8);
    lemma_div_denominator(lin + 1, 16, 8);
    assert(tma_swizzle_addr(lin + 1, sw) == phys + 1);
    assert(phys % 16 == r16) by {
        match sw {
            SwizzleKind::Linear => {},
            SwizzleKind::Xor32B => {
                let c = (q16 / 2) * 2 + xor_bits(q16 % 2, (lin / 128) % 2, 1);
                lemma_fundamental_div_mod_converse(phys, 16, c, r16);
            },
            SwizzleKind::Xor64B => {
                let c = (q16 / 4) * 4 + xor_bits(q16 % 4, (lin / 128) % 4, 2);
                lemma_fundamental_div_mod_converse(phys, 16, c, r16);
            },
            SwizzleKind::Xor128B => {
                let c = (q16 / 8) * 8 + xor_bits(q16 % 8, (lin / 128) % 8, 3);
                lemma_fundamental_div_mod_converse(phys, 16, c, r16);
            },
            SwizzleKind::Pad16B => {},
        }
    };
    lemma_fundamental_div_mod(phys, 16);
    lemma_fundamental_div_mod(r16, 2);
    assert(phys == 2 * (8 * (phys / 16) + r16 / 2));
    lemma_mod_multiples_basic(8 * (phys / 16) + r16 / 2, 2);
}

/// 2D unit-stride TMA box `[box0, box1]` at coordinates `[c0, c1]` is completely
/// in bounds of `[dim0, dim1]` whenever `0 <= c1 && c1 + box1 <= dim0` and
/// `0 <= c0 && c0 + box0 <= dim1`.
pub proof fn lemma_tma_2d_box_in_bounds(
    dim0: int,
    dim1: int,
    c0: int,
    c1: int,
    box0: u32,
    box1: u32,
)
    requires
        box0 >= 1 && box1 >= 1,
        0 <= c1 && c1 + (box1 as int) <= dim0,
        0 <= c0 && c0 + (box0 as int) <= dim1,
    ensures
        ({
            let sh = seq![dim0, dim1];
            let bd = seq![box0, box1];
            let st = seq![1u32, 1u32];
            let coords = seq![c0, c1];
            &&& tma_box_elements(bd, st) == (box1 as nat) * (box0 as nat)
            &&& tma_box_bytes(Storage::Bf16, bd, st) == 2 * (box1 as nat) * (box0 as nat)
            &&& tma_box_in_bounds(sh, coords, bd, st)
            &&& (forall|ei: int|
                0 <= ei < (box1 as int) * (box0 as int) ==> {
                    let pos = #[trigger] tma_global_pos(bd, st, coords, ei);
                    &&& pos == seq![c1 + ei / (box0 as int), c0 + ei % (box0 as int)]
                    &&& inside(sh, pos)
                })
        }),
{
    let sh = seq![dim0, dim1];
    let bd = seq![box0, box1];
    let st = seq![1u32, 1u32];
    let coords = seq![c0, c1];
    lemma_tma_box_2d_3d(false, box1, box0, 0, c1, c0, 0, 0);
    assert(tma_box_in_bounds(sh, coords, bd, st)) by {
        assert forall|d: int| 0 <= d < 2 implies {
            let cnt = tma_axis_count(bd[d], st[d]) as int;
            &&& cnt >= 1
            &&& 0 <= #[trigger] coords[d]
            &&& coords[d] + (cnt - 1) * (st[d] as int) < sh[1 - d]
        } by {
            assert(d == 0 || d == 1);
            assert(st[d] == 1 && tma_axis_count(bd[d], st[d]) == bd[d]);
        }
    }
    assert forall|ei: int| 0 <= ei < (box1 as int) * (box0 as int) implies {
        let pos = #[trigger] tma_global_pos(bd, st, coords, ei);
        &&& pos == seq![c1 + ei / (box0 as int), c0 + ei % (box0 as int)]
        &&& inside(sh, pos)
    } by {
        let r = ei / (box0 as int);
        let c = ei % (box0 as int);
        lemma_fundamental_div_mod(ei, box0 as int);
        lemma_mod_bound(ei, box0 as int);
        assert(0 <= r < box1 as int) by (nonlinear_arith)
            requires
                0 <= ei < (box1 as int) * (box0 as int),
                ei == (box0 as int) * r + c,
                0 <= c < box0 as int,
                box0 > 0,
        ;
        lemma_tma_box_2d_3d(false, box1, box0, 0, c1, c0, r, c);
        vstd::arithmetic::mul::lemma_mul_is_commutative(r, box0 as int);
        assert(tma_global_pos(bd, st, coords, ei) =~= seq![c1 + r, c0 + c]);
        assert(inside(sh, seq![c1 + r, c0 + c]));
    };
}

/// Backward `BranchIf` at `bpc` jumping to a strictly earlier label `target < bpc`
/// has `guards::join(lines, bpc) <= bpc`, so `branch_controls_scope` is always false.
pub proof fn lemma_backward_branch_never_controls_scope(
    lines: Seq<FlatPtxLine>,
    bpc: int,
    target_label: u32,
    target_pc: nat,
    scope: CollectiveScope,
)
    requires
        0 <= bpc < lines.len(),
        lines[bpc] is BranchIf,
        lines[bpc]->BranchIf_target_label == target_label,
        spec_find_label(lines, target_label) == Some(target_pc),
        (target_pc as int) < bpc,
    ensures
        !branch_controls_scope(lines, bpc, scope),
{
    assert(guards::join(lines, bpc) == bpc);
}

/// `vclock_join_range` is coordinate-wise `>=` every constituent thread's vector clock.
pub proof fn lemma_vclock_join_range_ge_elem(vc: Seq<Seq<nat>>, n: nat, t: int, u: int)
    requires
        vc.len() == n,
        forall|i: int| 0 <= i < n ==> (#[trigger] vc[i]).len() == n,
        0 <= t < n,
        0 <= u < n,
    ensures
        vclock_join_range(vc, 0, n as int, n).len() == n,
        vclock_join_range(vc, 0, n as int, n)[u] >= vc[t][u],
{
    lemma_vclock_join_ge(vc, 0, n as int, n, t, u);
}

/// Framing for `wg_tile_a_loaded` and `wg_tile_b_loaded` whenever SMEM maps are unchanged.
pub proof fn lemma_wg_tiles_frame_smem_eq(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState)
    requires
        post.smem == pre.smem,
        post.smem_ideal == pre.smem_ideal,
        post.smem_unpublished_generic == pre.smem_unpublished_generic,
        post.smem_last_write == pre.smem_last_write,
        post.smem_tma_sync == pre.smem_tma_sync,
    ensures
        forall|k: nat| #[trigger]
            wg_tile_a_loaded(ctx, plan, k, post) == wg_tile_a_loaded(ctx, plan, k, pre),
        forall|k: nat| #[trigger]
            wg_tile_b_loaded(ctx, plan, k, post) == wg_tile_b_loaded(ctx, plan, k, pre),
{
    reveal(wg_tile_a_loaded);
    reveal(wg_tile_b_loaded);
}

/// Extract CTA thread-count and warpgroup-count arithmetic from `ctx.wf()` and `wg_plan_valid`.
pub proof fn lemma_wg_n_threads(ctx: WgCtx, plan: WgPlan)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        ({
            let lay = plan.layout;
            let n = ctx.n_threads();
            &&& n == lay.num_threads as nat
            &&& lay.cons_wgs >= 1 && lay.n_wgs() >= 2 && n >= 256
            &&& n == (1 + lay.cons_wgs as nat) * 128
            &&& lay.cons_threads() == (lay.cons_wgs as nat) * 128
            &&& lay.num_threads == (1 + lay.cons_wgs) * 128
            &&& lay.tile_m == 64 * lay.cons_wgs
            &&& (lay.tile_n == 32 || lay.tile_n == 64)
            &&& lay.stages >= 2
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    let lay = plan.layout;
    assert(ctx.n_threads() == (1 + lay.cons_wgs as nat) * 128 && ctx.n_threads() >= 256)
        by (nonlinear_arith)
        requires
            ctx.n_threads() == lay.num_threads as nat,
            lay.num_threads == (1 + lay.cons_wgs) * 128,
            lay.cons_wgs >= 1,
    ;
}

/// Framing for `barrier_visible_to` whenever barrier domain, visibility maps, and `vclock` are unchanged.
pub proof fn lemma_wg_barrier_vis_frame(pre: CtaState, post: CtaState, n: nat)
    requires
        post.barriers.dom() == pre.barriers.dom(),
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        post.vclock == pre.vclock,
        forall|t: int, addr: int|
            0 <= t < n && pre.barriers.dom().contains(addr) ==> #[trigger] barrier_visible_to(
                pre,
                t,
                addr,
            ),
    ensures
        forall|t: int, addr: int|
            0 <= t < n && post.barriers.dom().contains(addr) ==> #[trigger] barrier_visible_to(
                post,
                t,
                addr,
            ),
{
    assert forall|t: int, addr: int|
        0 <= t < n && post.barriers.dom().contains(addr) implies #[trigger] barrier_visible_to(
        post,
        t,
        addr,
    ) by {
        assert(barrier_visible_to(pre, t, addr));
    };
}

/// 2D row-major `offset` reduction for `[d0, d1]` at `[r, c]`.
pub proof fn lemma_offset_2d(d0: int, d1: int, r: int, c: int)
    requires
        d1 >= 0,
    ensures
        offset(seq![d0, d1], seq![r, c]) == r * d1 + c,
{
    let sh = seq![d0, d1];
    let p = seq![r, c];
    reveal_with_fuel(offset, 3);
    reveal_with_fuel(verimath_model::opspec::tensor::size, 3);
    assert(sh.skip(1) =~= seq![d1]);
    assert(sh.skip(1).skip(1) =~= Seq::<int>::empty());
    assert(p.skip(1) =~= seq![c]);
    assert(p.skip(1).skip(1) =~= Seq::<int>::empty());
    assert(verimath_model::opspec::tensor::size(seq![d1]) == d1 as nat) by {
        assert((d1 as nat) * 1nat == d1 as nat) by (nonlinear_arith);
    };
    assert(offset(seq![d1], seq![c]) == c) by {
        assert(c * 1int == c) by (nonlinear_arith);
    };
}

/// Canonical closure-independent equality for 2-element `Seq::new(n, f)` (BF16 byte pairs).
pub broadcast proof fn axiom_seq_new_2(n: nat, f: spec_fn(int) -> int)
    requires
        n == 2nat,
    ensures
        #[trigger] Seq::new(n, f) == seq![f(0), f(1)],
{
    assert(Seq::new(n, f) =~= seq![f(0), f(1)]);
}

} // verus!
