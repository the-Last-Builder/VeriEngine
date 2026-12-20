//! Warpgroup-level (`WgmmaSs`) asynchronous issue step proofs (`WgmmaMmaAsyncSsBf16`),
//! using opaque per-cell unpack/pack helpers from `cta_wgmma_model` and opaque
//! per-element shared-tile facts (`wgmma_half_elem_ok`) for fast SMT solving.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_sync::*;
use super::plan::*;
use super::ring_layout::*;
use super::ring_state::*;
use super::sym_val::*;
use crate::swizzle::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::dot_error::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::global_effects::*;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::warp::matrix::SharedRange;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Opaque per-`(line, k)` BF16 shared-memory tile validity and input correspondence for
/// WGMMA operand A (`is_a == true`, `rows == 64`) or B (`is_a == false`, `rows == tile_n`).
#[verifier::opaque]
pub open spec fn wgmma_half_elem_ok(
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
    w: int,
    is_a: bool,
    line: int,
    k: int,
) -> bool {
    let s_cur = g.k_col % (plan.rl.stages as nat);
    let tile_base = if is_a {
        slot_a_addr(l, place, plan.rl, s_cur)
    } else {
        slot_b_addr(l, place, plan.rl, s_cur)
    };
    let tile_bytes = if is_a {
        plan.rl.a_bytes as int
    } else {
        plan.rl.b_bytes as int
    };
    let rows = if is_a {
        64int
    } else {
        plan.rl.tile_n as int
    };
    let buf_id = if is_a {
        plan.cs.lhs_buf as int
    } else {
        plan.cs.rhs_buf as int
    };
    let bound = if is_a {
        plan.cs.bound_lhs
    } else {
        plan.cs.bound_rhs
    };
    let tile_orig = if is_a {
        plan.rl.m_axis.eval(ctx0) * 64
    } else {
        plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int)
    };
    let k_base = (g.k_col as int) * (plan.rl.tile_k as int) + 16 * ks;
    let halves = smem_halves(pre.smem);
    let a0_opt = general_wgmma_row(l, place, w, rows, line, k);
    let half = general_wgmma_half_addr(l, place, w, rows, line, k);
    let pos = cta_batch_prefix(plan.rl, ctx0).push(tile_orig + line).push(k_base + k);
    let bits = old_bits(inp, buf_id, pos);
    &&& a0_opt is Some
    &&& tile_base <= a0_opt->Some_0 && a0_opt->Some_0 + 16 <= tile_base + tile_bytes
    &&& halves.dom().contains(half)
    &&& halves[half] as int == bits
    &&& Storage::Bf16.finite(bits)
    &&& abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
    &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, half) == Some(
        Cut::point(Storage::Bf16.decode(bits)),
    )
}

/// 16-element BF16 dot-product correspondence with `contraction_exact_real` and `quantity::sum_cuts`.
proof fn lemma_dot16_exact_step(
    inp: &InputState,
    lhs_buf: int,
    rhs_buf: int,
    batch: Shape,
    row: int,
    col: int,
    k_start: nat,
    a_seq: Seq<u16>,
    b_seq: Seq<u16>,
    c_bits: u32,
    terms: spec_fn(int) -> Cut,
    n: nat,
)
    requires
        n <= 16,
        a_seq.len() == 16 && b_seq.len() == 16,
        forall|k: int|
            0 <= k < 16 ==> a_seq[k] as int == old_bits(
                inp,
                lhs_buf,
                batch.push(row).push((k_start as int) + k),
            ) && b_seq[k] as int == old_bits(
                inp,
                rhs_buf,
                batch.push(col).push((k_start as int) + k),
            ) && terms(k) == Cut::point(Storage::Bf16.decode(a_seq[k] as int)).mul(
                Cut::point(Storage::Bf16.decode(b_seq[k] as int)),
            ),
    ensures
        ({
            let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
            let prev = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_start);
            let next = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_start + n);
            &&& dot.decoded(n).x - Storage::F32.decode(c_bits as int) == next - prev
            &&& quantity::sum_cuts(n, terms) == Cut::point(next - prev)
            &&& Cut::point(prev).add(quantity::sum_cuts(n, terms)) == Cut::point(next)
        }),
    decreases n,
{
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let prev = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_start);
    let next = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_start + n);
    if n == 0 {
        addition::lemma_add_points(prev, 0real);
    } else {
        let nm1 = (n - 1) as nat;
        lemma_dot16_exact_step(
            inp,
            lhs_buf,
            rhs_buf,
            batch,
            row,
            col,
            k_start,
            a_seq,
            b_seq,
            c_bits,
            terms,
            nm1,
        );
        let mid = contraction_exact_real(inp, lhs_buf, rhs_buf, batch, row, col, k_start + nm1);
        let kk = nm1 as int;
        let av = Storage::Bf16.decode(a_seq[kk] as int);
        let bv = Storage::Bf16.decode(b_seq[kk] as int);
        assert(next == mid + av * bv);
        ring::lemma_mul_points(av, bv);
        addition::lemma_add_points(mid - prev, av * bv);
        addition::lemma_add_points(prev, next - prev);
    }
}

/// Single-`(line, k)` helper for `lemma_wgmma_tile_elems_ok` (isolates `tile_*_loaded` &
/// `lemma_general_wgmma_row_swizzled` from `general_wgmma_tile_readable`).
proof fn lemma_wgmma_tile_one_coord(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
    is_a: bool,
    w: int,
    range: SharedRange,
    sh: Shape,
    vc_wg: Seq<nat>,
    acq_wg: Map<int, nat>,
    line: int,
    k: int,
)
    requires
        ({
            let rl = plan.rl;
            let stgs = rl.stages as nat;
            let s_cur = g.k_col % stgs;
            let lap_cur = g.k_col / stgs;
            let sw = if is_a {
                rl.swizzle_a
            } else {
                rl.swizzle_b
            };
            let tile_base = if is_a {
                slot_a_addr(l, place, rl, s_cur)
            } else {
                slot_b_addr(l, place, rl, s_cur)
            };
            let tile_bytes = if is_a {
                rl.a_bytes as int
            } else {
                rl.b_bytes as int
            };
            let rows = if is_a {
                64int
            } else {
                rl.tile_n as int
            };
            let sw_period = 2 * (rl.tile_k as int);
            let buf_id = if is_a {
                plan.cs.lhs_buf as int
            } else {
                plan.cs.rhs_buf as int
            };
            let bound = if is_a {
                plan.cs.bound_lhs
            } else {
                plan.cs.bound_rhs
            };
            let tile_orig = if is_a {
                rl.m_axis.eval(ctx0) * 64
            } else {
                rl.n_axis.eval(ctx0) * (rl.tile_n as int)
            };
            let k_base = (g.k_col as int) * (rl.tile_k as int) + 16 * ks;
            let dim_outer = if is_a {
                plan.cs.m_dim.eval(inp)
            } else {
                plan.cs.n_dim.eval(inp)
            };
            let k_total = plan.cs.k_dim.eval(inp);
            &&& rl.stages >= 2 && rl.tile_m == 64 && rl.tile_k > 0 && rl.lhs_buf == plan.cs.lhs_buf
                && rl.rhs_buf == plan.cs.rhs_buf
            &&& placement::general_binding(l, place, rl.arena_region) == Some(range)
            &&& range.base % 128 == 0 && (sw is Xor32B || sw is Xor64B || sw is Xor128B)
            &&& swizzle_period_bytes(sw) == sw_period
            &&& w == encode_general_wgmma_desc(tile_base + 32 * ks, 16, 8 * sw_period, sw)
            &&& tile_base % tma_base_align(sw) == 0 && range.base <= tile_base && tile_base + rows
                * sw_period <= range.base + range.bytes && tile_bytes == rows * sw_period && 0 <= 32
                * ks && (32 * ks) % 16 == 0 && 32 * ks + 32 <= sw_period
            &&& pre.pending_loads.len() == 0 && spec_mem_well_formed(mem)
            &&& (is_a ==> tile_a_loaded(s, l, inp, place, ctx0, mem, rl, g.k_col, pre))
            &&& (!is_a ==> tile_b_loaded(s, l, inp, place, ctx0, mem, rl, g.k_col, pre))
            &&& tma_has_acquired(acq_wg, full_bar_addr(l, place, rl, s_cur), lap_cur)
            &&& (match rl.batch_dim {
                None => sh =~= seq![dim_outer, k_total],
                Some((ba, bd)) => sh =~= seq![bd.eval(inp), dim_outer, k_total] && 0 <= ba.eval(
                    ctx0,
                ) < bd.eval(inp),
            })
            &&& 0 <= tile_orig && tile_orig + rows <= dim_outer && 0 <= k_base && k_base + 16
                <= k_total
            &&& (forall|pos: Shape| #[trigger]
                inside(sh, pos) ==> {
                    let ga = cell_address(s, inp, ctx0, buf_id as u32, pos);
                    let bits = old_bits(inp, buf_id, pos);
                    &&& spec_bytes_initialized(mem, ga, 2)
                    &&& element::load(Storage::Bf16, mem, ga) == bits
                    &&& Storage::Bf16.finite(bits)
                    &&& abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
                })
            &&& wgmma_desc::coordinate(rows, line, k)
        }),
    ensures
        ({
            let rows = if is_a {
                64int
            } else {
                plan.rl.tile_n as int
            };
            let halves = smem_halves(pre.smem);
            let a0_opt = general_wgmma_row(l, place, w, rows, line, k);
            let half = general_wgmma_half_addr(l, place, w, rows, line, k);
            &&& a0_opt is Some
            &&& half == a0_opt->Some_0 + 2 * (k % 8)
            &&& smem_free_of_pending_loads(pre.pending_loads, a0_opt->Some_0, 16)
            &&& halves.dom().contains(half)
            &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, half) is Some
            &&& (forall|a: int|
                a0_opt->Some_0 <= a < a0_opt->Some_0 + 16 ==> #[trigger] smem_byte_readable(
                    vc_wg,
                    acq_wg,
                    pre,
                    a,
                    true,
                ))
            &&& wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, w, is_a, line, k)
        }),
{
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(tma_swizzle_addr);
    hide(smem_ideal_typed);
    hide(real_dy);
    let rl = plan.rl;
    let stgs = rl.stages as nat;
    let s_cur = g.k_col % stgs;
    let lap_cur = g.k_col / stgs;
    let sw = if is_a {
        rl.swizzle_a
    } else {
        rl.swizzle_b
    };
    let tile_base = if is_a {
        slot_a_addr(l, place, rl, s_cur)
    } else {
        slot_b_addr(l, place, rl, s_cur)
    };
    let tile_bytes = if is_a {
        rl.a_bytes as int
    } else {
        rl.b_bytes as int
    };
    let rows = if is_a {
        64int
    } else {
        rl.tile_n as int
    };
    let sw_period = 2 * (rl.tile_k as int);
    let buf_id = if is_a {
        plan.cs.lhs_buf as int
    } else {
        plan.cs.rhs_buf as int
    };
    let tile_orig = if is_a {
        rl.m_axis.eval(ctx0) * 64
    } else {
        rl.n_axis.eval(ctx0) * (rl.tile_n as int)
    };
    let k_base = (g.k_col as int) * (rl.tile_k as int) + 16 * ks;
    let halves = smem_halves(pre.smem);
    lemma_general_wgmma_row_swizzled(
        l,
        place,
        rl.arena_region,
        range,
        tile_base,
        32 * ks,
        sw,
        rows,
        line,
        k,
    );
    let a0 = general_wgmma_row(l, place, w, rows, line, k)->Some_0;
    let kk = 16 * ks + k;
    assert(0 <= line < rows && 0 <= kk < rl.tile_k as int);
    assert(tile_base + line * sw_period + 32 * ks + 16 * (k / 8) + 2 * (k % 8) == tile_base + (line
        * (rl.tile_k as int) + kk) * 2) by (nonlinear_arith)
        requires
            sw_period == 2 * (rl.tile_k as int),
            kk == 16 * ks + k,
            0 <= k < 16,
            k == 8 * (k / 8) + (k % 8),
    ;
    let half = general_wgmma_half_addr(l, place, w, rows, line, k);
    assert(half == a0 + 2 * (k % 8)) by {
        reveal(general_wgmma_half_addr);
    }
    let phys = tma_swizzle_addr(tile_base + (line * (rl.tile_k as int) + kk) * 2, sw);
    assert(half == phys);
    let pos = cta_batch_prefix(rl, ctx0).push(tile_orig + line).push(k_base + k);
    if is_a {
        assert(lhs_global_pos(ctx0, rl, g.k_col, line, kk) =~= pos);
    } else {
        assert(rhs_global_pos(ctx0, rl, g.k_col, line, kk) =~= pos);
    }
    assert(inside(sh, pos)) by {
        match rl.batch_dim {
            None => assert(pos =~= seq![tile_orig + line, k_base + k]),
            Some((ba, _)) => assert(pos =~= seq![ba.eval(ctx0), tile_orig + line, k_base + k]),
        }
    }
    let ga = cell_address(s, inp, ctx0, buf_id as u32, pos);
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(spec_bytes_initialized(mem, ga, 2));
    assert(mem.dom().contains(ga) && 0 <= mem[ga] < 256 && mem.dom().contains(ga + 1) && 0 <= mem[ga
        + 1] < 256);
    assert(element::load(Storage::Bf16, mem, ga) == mem[ga] + 256 * mem[ga + 1]);
    assert(pre.smem.dom().contains(half) && pre.smem.dom().contains(half + 1));
    assert(0 <= half && half % 2 == 0 && half + 2 <= 4294967296);
    assert(halves.dom().contains(half) && halves[half] as int == old_bits(inp, buf_id, pos));
    assert(smem_ideal_typed(Storage::Bf16, pre.smem_ideal, half) == Some(
        Cut::point(Storage::Bf16.decode(old_bits(inp, buf_id, pos))),
    )) by {
        reveal(smem_ideal_typed);
    }
    assert forall|a: int| a0 <= a < a0 + 16 implies #[trigger] smem_byte_readable(
        vc_wg,
        acq_wg,
        pre,
        a,
        true,
    ) by {
        assert(tile_base <= a < tile_base + tile_bytes);
        assert(pre.smem.dom().contains(a));
        assert(!pre.smem_last_write.dom().contains(a));
        assert(!pre.smem_unpublished_generic.dom().contains(a));
        assert(pre.smem_tma_sync.get(a) == Some((full_bar_addr(l, place, rl, s_cur), lap_cur)));
    }
    reveal(wgmma_half_elem_ok);
}

/// Isolated per-`(line, k)` readability + `wgmma_half_elem_ok` proof (zero `plan.valid`/`binding`).
proof fn lemma_wgmma_tile_elems_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    plan: &PipelinePlan,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
    reg: Reg64,
    is_a: bool,
    w: int,
    range: SharedRange,
    sh: Shape,
)
    requires
        ({
            let rl = plan.rl;
            let stgs = rl.stages as nat;
            let s_cur = g.k_col % stgs;
            let lap_cur = g.k_col / stgs;
            let sw = if is_a {
                rl.swizzle_a
            } else {
                rl.swizzle_b
            };
            let tile_base = if is_a {
                slot_a_addr(l, place, rl, s_cur)
            } else {
                slot_b_addr(l, place, rl, s_cur)
            };
            let tile_bytes = if is_a {
                rl.a_bytes as int
            } else {
                rl.b_bytes as int
            };
            let rows = if is_a {
                64int
            } else {
                rl.tile_n as int
            };
            let sw_period = 2 * (rl.tile_k as int);
            let buf_id = if is_a {
                plan.cs.lhs_buf as int
            } else {
                plan.cs.rhs_buf as int
            };
            let bound = if is_a {
                plan.cs.bound_lhs
            } else {
                plan.cs.bound_rhs
            };
            let tile_orig = if is_a {
                rl.m_axis.eval(ctx0) * 64
            } else {
                rl.n_axis.eval(ctx0) * (rl.tile_n as int)
            };
            let k_base = (g.k_col as int) * (rl.tile_k as int) + 16 * ks;
            let dim_outer = if is_a {
                plan.cs.m_dim.eval(inp)
            } else {
                plan.cs.n_dim.eval(inp)
            };
            let k_total = plan.cs.k_dim.eval(inp);
            let wg_pre = pre.threads.subrange(0, 128);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
            &&& rl.stages >= 2 && rl.tile_m == 64 && rl.tile_k > 0 && rl.lhs_buf == plan.cs.lhs_buf
                && rl.rhs_buf == plan.cs.rhs_buf
            &&& placement::general_binding(l, place, rl.arena_region) == Some(range)
            &&& range.base % 128 == 0 && (sw is Xor32B || sw is Xor64B || sw is Xor128B)
            &&& swizzle_period_bytes(sw) == sw_period
            &&& w == encode_general_wgmma_desc(tile_base + 32 * ks, 16, 8 * sw_period, sw)
            &&& tile_base % tma_base_align(sw) == 0 && range.base <= tile_base && tile_base + rows
                * sw_period <= range.base + range.bytes && tile_bytes == rows * sw_period && 0 <= 32
                * ks && (32 * ks) % 16 == 0 && 32 * ks + 32 <= sw_period
            &&& pre.threads.len() == 128 && pre.pending_loads.len() == 0 && spec_mem_well_formed(
                mem,
            )
            &&& (forall|t: int|
                0 <= t < 128 ==> #[trigger] spec_current_rd(wg_pre[t], reg) == Ok(w))
            &&& (is_a ==> tile_a_loaded(s, l, inp, place, ctx0, mem, rl, g.k_col, pre))
            &&& (!is_a ==> tile_b_loaded(s, l, inp, place, ctx0, mem, rl, g.k_col, pre))
            &&& tma_has_acquired(acq_wg, full_bar_addr(l, place, rl, s_cur), lap_cur)
            &&& (match rl.batch_dim {
                None => sh =~= seq![dim_outer, k_total],
                Some((ba, bd)) => sh =~= seq![bd.eval(inp), dim_outer, k_total] && 0 <= ba.eval(
                    ctx0,
                ) < bd.eval(inp),
            })
            &&& 0 <= tile_orig && tile_orig + rows <= dim_outer && 0 <= k_base && k_base + 16
                <= k_total
            &&& (forall|pos: Shape| #[trigger]
                inside(sh, pos) ==> {
                    let ga = cell_address(s, inp, ctx0, buf_id as u32, pos);
                    let bits = old_bits(inp, buf_id, pos);
                    &&& spec_bytes_initialized(mem, ga, 2)
                    &&& element::load(Storage::Bf16, mem, ga) == bits
                    &&& Storage::Bf16.finite(bits)
                    &&& abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
                })
        }),
    ensures
        ({
            let rows = if is_a {
                64int
            } else {
                plan.rl.tile_n as int
            };
            let wg_pre = pre.threads.subrange(0, 128);
            let halves = smem_halves(pre.smem);
            let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
            &&& general_wgmma_tile_readable(l, place, wg_pre, vc_wg, acq_wg, pre, halves, reg, rows)
            &&& spec_current_rd(wg_pre[0], reg) == Ok(w)
            &&& (forall|line: int, k: int|
                wgmma_desc::coordinate(rows, line, k) ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    w,
                    is_a,
                    line,
                    k,
                ))
        }),
{
    hide(vclock_join_range);
    hide(tma_acq_join_range);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(smem_ideal_typed);
    hide(tile_a_loaded);
    hide(tile_b_loaded);
    let rows = if is_a {
        64int
    } else {
        plan.rl.tile_n as int
    };
    let wg_pre = pre.threads.subrange(0, 128);
    let halves = smem_halves(pre.smem);
    let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
    assert(wg_pre.len() == 128 && spec_current_rd(wg_pre[0], reg) == Ok(w));
    assert forall|line: int, k: int| wgmma_desc::coordinate(rows, line, k) implies {
        let a0_opt = #[trigger] general_wgmma_row(l, place, w, rows, line, k);
        let half = general_wgmma_half_addr(l, place, w, rows, line, k);
        &&& a0_opt is Some
        &&& half == a0_opt->Some_0 + 2 * (k % 8)
        &&& smem_free_of_pending_loads(pre.pending_loads, a0_opt->Some_0, 16)
        &&& halves.dom().contains(half)
        &&& smem_ideal_typed(Storage::Bf16, pre.smem_ideal, half) is Some
        &&& (forall|a: int|
            a0_opt->Some_0 <= a < a0_opt->Some_0 + 16 ==> #[trigger] smem_byte_readable(
                vc_wg,
                acq_wg,
                pre,
                a,
                true,
            ))
        &&& wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, w, is_a, line, k)
    } by {
        lemma_wgmma_tile_one_coord(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            plan,
            pre,
            g,
            ks,
            is_a,
            w,
            range,
            sh,
            vc_wg,
            acq_wg,
            line,
            k,
        );
    }
    assert forall|line: int, k: int|
        wgmma_desc::coordinate(rows, line, k) implies #[trigger] wgmma_half_elem_ok(
        l,
        inp,
        place,
        ctx0,
        plan,
        pre,
        g,
        ks,
        w,
        is_a,
        line,
        k,
    ) by {
        let _ = general_wgmma_row(l, place, w, rows, line, k);
    }
}

/// Resolve `general_wgmma_tile_readable` + opaque `wgmma_half_elem_ok` for
/// either the A tile (`is_a == true`, `rows == 64`) or the B tile (`is_a == false`, `rows == n_dim`).
proof fn lemma_wgmma_tile_readable_one(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
    reg: Reg64,
    is_a: bool,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& g.phase == 1 && g.k_col < num_iters && tma_active_done(g.ta)
            &&& match (plan.kind, &plan.compute) {
                (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                    &&& 0 <= ks < k_steps as int
                    &&& (forall|t: int|
                        0 <= t < 128 ==> pre.threads[t].pc == step_pcs@[ks] as nat && g.t_iter[t]
                            == g.k_col)
                    &&& (reg.id as int) < plan.sym_at@[step_pcs@[ks] as int].rd@.len()
                    &&& plan.sym_at@[step_pcs@[ks] as int].rd@[reg.id as int] == (SymU64::GmmaDesc {
                        region: plan.rl.arena_region,
                        slot_stride: plan.rl.slot_stride,
                        tile_off: if is_a {
                            plan.rl.a_off
                        } else {
                            plan.rl.b_off
                        },
                        sub_off: (32 * ks) as u32,
                        swizzle: if is_a {
                            plan.rl.swizzle_a
                        } else {
                            plan.rl.swizzle_b
                        },
                    })
                },
                _ => false,
            }
        }),
    ensures
        ({
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let rows = if is_a {
                64int
            } else {
                plan.rl.tile_n as int
            };
            let wg_pre = pre.threads.subrange(0, 128);
            let halves = smem_halves(pre.smem);
            let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
            let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
            &&& general_wgmma_tile_readable(l, place, wg_pre, vc_wg, acq_wg, pre, halves, reg, rows)
            &&& spec_current_rd(wg_pre[0], reg) is Ok
            &&& ({
                let w = spec_current_rd(wg_pre[0], reg)->Ok_0;
                forall|line: int, k: int|
                    wgmma_desc::coordinate(rows, line, k) ==> #[trigger] wgmma_half_elem_ok(
                        l,
                        inp,
                        place,
                        members[0],
                        plan,
                        pre,
                        g,
                        ks,
                        w,
                        is_a,
                        line,
                        k,
                    )
            })
        }),
{
    hide(smem_halves);
    hide(general_wgmma_tile_readable);
    hide(vclock_join_range);
    hide(tma_acq_join_range);
    hide(tile_a_loaded);
    hide(tile_b_loaded);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let ctx0 = members[0];
    let rl = plan.rl;
    let stgs = rl.stages as nat;
    let s_cur = g.k_col % stgs;
    let lap_cur = g.k_col / stgs;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    assert(rl.valid(s, l, &plan.cs) && stgs >= 2 && plan.cs.valid(s) && rl.tile_m == 64 && rl.tile_k
        > 0) by {
        reveal(PipelinePlan::geo_valid);
    }
    lemma_mod_bound(g.k_col as int, stgs as int);
    lemma_ring_regions_disjoint(s, l, &plan.cs, place, rl);
    let (_, _, spc) = match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { n_dim, k_steps }, ComputeSites::Wgmma { step_pcs, .. }) => (
            n_dim,
            k_steps,
            step_pcs@[ks],
        ),
        _ => (0u32, 0u32, 0usize),
    };
    let sw = if is_a {
        rl.swizzle_a
    } else {
        rl.swizzle_b
    };
    let tile_off = if is_a {
        rl.a_off
    } else {
        rl.b_off
    };
    let tile_base = if is_a {
        slot_a_addr(l, place, rl, s_cur)
    } else {
        slot_b_addr(l, place, rl, s_cur)
    };
    let tile_bytes = if is_a {
        rl.a_bytes as int
    } else {
        rl.b_bytes as int
    };
    let rows = if is_a {
        64int
    } else {
        rl.tile_n as int
    };
    assert(pre.threads.len() == 128) by {
        reveal(pipe_ghost_ok);
    }
    let wg_pre = pre.threads.subrange(0, 128);
    let halves = smem_halves(pre.smem);
    let vc_wg = vclock_join_range(pre.vclock, 0, 128, 128);
    let acq_wg = tma_acq_join_range(pre.tma_acquired, 0, 128);
    let range = placement::general_binding(l, place, rl.arena_region)->Some_0;
    let sw_period = 2 * (rl.tile_k as int);
    let w = encode_general_wgmma_desc(tile_base + 32 * ks, 16, 8 * sw_period, sw);
    assert(range.base % 128 == 0 && (sw is Xor32B || sw is Xor64B || sw is Xor128B)) by {
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::compute_valid);
        lemma_ring_regions_disjoint(s, l, &plan.cs, place, rl);
    }
    assert(tile_base % tma_base_align(sw) == 0 && range.base <= tile_base && tile_base + rows
        * sw_period <= range.base + range.bytes && tile_bytes == rows * sw_period && 0 <= 32 * ks
        && (32 * ks) % 16 == 0 && 32 * ks + 32 <= sw_period) by {
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::compute_valid);
        lemma_ring_bytes_bound(s, l, &plan.cs, place, rl);
        lemma_slot_spans_disjoint(s, l, &plan.cs, place, rl, s_cur, s_cur);
        assert(tile_bytes == rows * sw_period) by (nonlinear_arith)
            requires
                sw_period == 2 * (rl.tile_k as int),
                is_a ==> tile_bytes == 2 * (rl.tile_m as int) * (rl.tile_k as int) && rows == 64
                    && rl.tile_m == 64,
                !is_a ==> tile_bytes == 2 * (rl.tile_n as int) * (rl.tile_k as int) && rows
                    == rl.tile_n as int,
        ;
    }
    assert forall|t: int| 0 <= t < 128 implies #[trigger] spec_current_rd(wg_pre[t], reg) == Ok(
        w,
    ) by {
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, t);
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
        let ec = thread_eval_ctx(l, inp, plan, g, t);
        let sym = plan.sym_at@[spc as int];
        assert(eval_sym_u64(l, inp, place, members[t], ec, sym.rd@[reg.id as int]) == Some(w)) by {
            assert(ec.iter == g.k_col && ec.stages == stgs);
            assert(region_base_addr(l, place, rl.arena_region) == Some(range.base as int));
            assert((range.base as int) + (s_cur as int) * (rl.slot_stride as int) + (
            tile_off as int) == tile_base);
            assert(swizzle_period_bytes(sw) == sw_period) by {
                reveal(PipelinePlan::compute_valid);
            }
        }
        lemma_agrees_rd(
            &sym,
            s,
            l,
            inp,
            place,
            members[t],
            ec,
            pre.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
            reg,
            w,
        );
        assert(wg_pre[t] == pre.threads[t]);
    }
    assert(pre.pending_loads.len() == 0 && (is_a ==> tile_a_loaded(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        rl,
        g.k_col,
        pre,
    )) && (!is_a ==> tile_b_loaded(s, l, inp, place, ctx0, mem, rl, g.k_col, pre))
        && tma_has_acquired(acq_wg, full_bar_addr(l, place, rl, s_cur), lap_cur)) by {
        reveal(pipe_phase1_ok);
        reveal(ring_active_tiles);
        let _ = pre.threads[0];
        assert(thread_passed_wait_full(lines, plan, pre, 0)) by {
            reveal(PipelinePlan::compute_valid);
            reveal(PipelinePlan::sites_valid);
            reveal(wgmma_pcs_sorted);
            let _ = pre.threads[0];
            assert(plan.wait_full_pc + 1 < spc && spc <= plan.loop_back_pc);
        }
        assert(tma_has_acquired(pre.tma_acquired[0], full_bar_addr(l, place, rl, s_cur), lap_cur));
        lemma_tma_acq_join_ge(
            pre.tma_acquired,
            0,
            128,
            0,
            full_bar_addr(l, place, rl, s_cur),
            lap_cur,
        );
    }
    let buf_id = if is_a {
        plan.cs.lhs_buf as int
    } else {
        plan.cs.rhs_buf as int
    };
    let bound = if is_a {
        plan.cs.bound_lhs
    } else {
        plan.cs.bound_rhs
    };
    let tile_orig = if is_a {
        rl.m_axis.eval(ctx0) * 64
    } else {
        rl.n_axis.eval(ctx0) * (rl.tile_n as int)
    };
    let k_base = (g.k_col as int) * (rl.tile_k as int) + 16 * ks;
    let sh = buffer_shape(s, inp, buf_id);
    let dim_outer = if is_a {
        plan.cs.m_dim.eval(inp)
    } else {
        plan.cs.n_dim.eval(inp)
    };
    let k_total = plan.cs.k_dim.eval(inp);
    assert(readable_buffer(s, buf_id) && buffer_dtype_at(s, buf_id) == Storage::Bf16 && (
    match rl.batch_dim {
        None => sh =~= seq![dim_outer, k_total],
        Some((ba, bd)) => sh =~= seq![bd.eval(inp), dim_outer, k_total] && 0 <= ba.eval(ctx0)
            < bd.eval(inp),
    }) && (forall|pos: Shape| #[trigger]
        inside(sh, pos) ==> {
            let ga = cell_address(s, inp, ctx0, buf_id as u32, pos);
            let bits = old_bits(inp, buf_id, pos);
            &&& cell(s, inp, buf_id as u32, pos)
            &&& spec_bytes_initialized(mem, ga, 2)
            &&& element::load(Storage::Bf16, mem, ga) == bits
            &&& Storage::Bf16.finite(bits)
            &&& abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
        })) by {
        reveal(binding);
        reveal(PipelinePlan::geo_valid);
        assert(input_valid(s, inp) && plan.cs.valid(s));
        match rl.batch_dim {
            None => {
                assert(eval_dims(plan.cs.batch_dims@, inp) =~= Seq::<int>::empty());
                assert(sh =~= seq![dim_outer, k_total]);
            },
            Some((ba, bd)) => {
                assert(eval_dims(plan.cs.batch_dims@, inp) =~= seq![bd.eval(inp)]);
                assert(sh =~= seq![bd.eval(inp), dim_outer, k_total]);
            },
        }
        assert forall|pos: Shape| #[trigger] inside(sh, pos) implies {
            let ga = cell_address(s, inp, ctx0, buf_id as u32, pos);
            let bits = old_bits(inp, buf_id, pos);
            &&& cell(s, inp, buf_id as u32, pos)
            &&& spec_bytes_initialized(mem, ga, 2)
            &&& element::load(Storage::Bf16, mem, ga) == bits
            &&& Storage::Bf16.finite(bits)
            &&& abs(Storage::Bf16.decode(bits)) <= real_dy(bound)
        } by {
            assert(cell(s, inp, buf_id as u32, pos));
            let _ = tensor_bits(inp, buf_id, pos);
        }
    }
    lemma_fundamental_div_mod(k_total, rl.tile_k as int);
    assert(0 <= k_total && spec_mem_well_formed(mem)) by {
        reveal(binding);
    }
    assert(0 <= g.k_col < (k_total / (rl.tile_k as int)));
    assert((k_total / (rl.tile_k as int)) * (rl.tile_k as int) <= k_total) by (nonlinear_arith)
        requires
            rl.tile_k > 0,
            k_total == (rl.tile_k as int) * (k_total / (rl.tile_k as int)) + (k_total % (
            rl.tile_k as int)),
            0 <= k_total % (rl.tile_k as int),
    ;
    assert(0 <= tile_orig && tile_orig + rows <= dim_outer && 0 <= k_base && k_base + 16 <= k_total)
        by (nonlinear_arith)
        requires
            is_a ==> 0 <= rl.m_axis.eval(ctx0) && (rl.m_axis.eval(ctx0) + 1) * 64 <= dim_outer
                && tile_orig == rl.m_axis.eval(ctx0) * 64 && rows == 64,
            !is_a ==> 0 <= rl.n_axis.eval(ctx0) && (rl.n_axis.eval(ctx0) + 1) * (rl.tile_n as int)
                <= dim_outer && tile_orig == rl.n_axis.eval(ctx0) * (rl.tile_n as int) && rows
                == rl.tile_n as int,
            0 <= g.k_col < (k_total / (rl.tile_k as int)),
            rl.tile_k > 0,
            (k_total / (rl.tile_k as int)) * (rl.tile_k as int) <= k_total,
            k_base == (g.k_col as int) * (rl.tile_k as int) + 16 * ks,
            0 <= ks && 16 * ks + 16 <= rl.tile_k as int,
    ;
    assert(swizzle_period_bytes(sw) == sw_period) by {
        reveal(PipelinePlan::compute_valid);
    }
    lemma_wgmma_tile_elems_ok(
        s,
        l,
        inp,
        place,
        ctx0,
        mem,
        plan,
        pre,
        g,
        ks,
        reg,
        is_a,
        w,
        range,
        sh,
    );
}

/// Resolve `wgmma_latest_pending` for accumulator `ai` at step `ks`: from thread `%f` register
/// when `ks == 0` (`f_slots_exact_acc`), or from `pre.pending_wgmmas.last()` when `ks > 0`.
proof fn lemma_wgmma_latest_pending_elem(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    members: Seq<ThreadContext>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
    lt: int,
    ai: int,
) -> (res: (u32, Cut, real, nat))
    requires
        0 <= lt < 128,
        plan.kind is WgmmaSs,
        match (plan.kind, &plan.compute) {
            (
                PipelineKind::WgmmaSs { n_dim, k_steps },
                ComputeSites::Wgmma { step_pcs, wait_pc, .. },
            ) => {
                &&& 0 <= ks < k_steps as int
                &&& 0 <= ai < (n_dim / 2) as int
                &&& plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim
                &&& step_pcs@[0] <= *wait_pc
                &&& pre.pending_wgmmas.len() == ks as nat
                &&& plan.acc_regs@.len() == (n_dim / 2) as nat
                &&& pre.threads.len() == 128 && pre.ideal_regs.len() == 128
                &&& members.len() == 128 && members[0] == ctx0
                &&& g.t_iter.len() == 128 && g.t_iter[lt] == g.k_col
                &&& g.acc_words.len() == 128 && g.acc_ideals.len() == 128 && g.acc_steps.len()
                    == 128
                &&& g.acc_words[lt].len() == (n_dim / 2) as nat && g.acc_ideals[lt].len() == (n_dim
                    / 2) as nat && g.acc_steps[lt].len() == (n_dim / 2) as nat
                &&& pre.threads[lt].pc == step_pcs@[ks] as nat
                &&& f_slots_exact_acc(plan.sym_at@[step_pcs@[0] as int], plan.acc_regs@)
                &&& plan.sym_at@[step_pcs@[ks] as int].agrees(
                    s,
                    l,
                    inp,
                    place,
                    members[lt],
                    thread_eval_ctx(l, inp, plan, g, lt),
                    pre.threads[lt],
                    IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
                )
                &&& acc_elem_ok(plan, inp, ctx0, g, lt, ai)
                &&& wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, pre, g)
            },
            _ => false,
        },
    ensures
        ({
            let (c_bits, c_ideal, prev_exact, stp) = res;
            let k_steps = plan.kind.k_steps();
            let d_reg = plan.acc_regs@[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
            let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai as nat);
            let row = plan.rl.m_axis.eval(ctx0) * 64 + r_loc;
            let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
            &&& stp == g.k_col * k_steps + (ks as nat)
            &&& prev_exact == contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                cta_batch_prefix(plan.rl, ctx0),
                row,
                col,
                16 * stp,
            )
            &&& Storage::F32.finite(c_bits as int)
            &&& abs(prev_exact) <= (stp as real) * real_dy(plan.err.block_mag)
            &&& abs(Storage::F32.decode(c_bits as int) - prev_exact) <= (stp as real) * real_dy(
                plan.err.eps_step,
            )
            &&& c_ideal == Cut::point(prev_exact)
            &&& match wgmma_latest_pending(pre.pending_wgmmas, 0, d_reg.id) {
                Some(prev_pw) => prev_pw.result_words[lt].dom().contains(d_reg.id)
                    && prev_pw.result_ideals[lt].dom().contains(d_reg.id)
                    && prev_pw.result_words[lt][d_reg.id] == c_bits as int
                    && prev_pw.result_ideals[lt].get(d_reg.id) == Some(c_ideal),
                None => spec_current_f(pre.threads[lt], d_reg) == Ok(c_bits as int) && ideal_reg(
                    pre.threads[lt],
                    pre_iv,
                    d_reg,
                ) == Some(c_ideal),
            }
        }),
{
    reveal(wgmma_extra_inv);
    let (n_dim, k_steps, spc0) = match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { n_dim, k_steps }, ComputeSites::Wgmma { step_pcs, .. }) => (
            n_dim,
            k_steps,
            step_pcs@[0],
        ),
        _ => (0u32, 0u32, 0usize),
    };
    let d_reg = plan.acc_regs@[ai];
    let pre_iv = IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal };
    let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai as nat);
    let row = plan.rl.m_axis.eval(ctx0) * 64 + r_loc;
    let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
    if ks == 0 {
        let stp = g.k_col * (k_steps as nat);
        assert(g.acc_steps[lt][ai] == stp) by {
            let _ = pre.threads[lt];
        }
        let w = g.acc_words[lt][ai];
        let idl = g.acc_ideals[lt][ai];
        let ec = thread_eval_ctx(l, inp, plan, g, lt);
        let sym = plan.sym_at@[spc0 as int];
        assert(sym.f@[d_reg.id as int] == SymF32::Acc(ai as u32));
        lemma_agrees_f(
            &sym,
            s,
            l,
            inp,
            place,
            members[lt],
            ec,
            pre.threads[lt],
            pre_iv,
            d_reg,
            w,
            idl,
        );
        let exact = contraction_exact_real(
            inp,
            plan.cs.lhs_buf as int,
            plan.cs.rhs_buf as int,
            cta_batch_prefix(plan.rl, ctx0),
            row,
            col,
            16 * stp,
        );
        (w as u32, idl, exact, stp)
    } else {
        let pi = ks - 1;
        assert(wgmma_pending_entry_ok(
            l,
            inp,
            place,
            ctx0,
            plan,
            g,
            n_dim,
            k_steps,
            false,
            pre,
            pi,
        ));
        let prev_pw = pre.pending_wgmmas.last();
        assert(prev_pw == pre.pending_wgmmas[pi]);
        lemma_regf32_seq_set_contains(plan.acc_regs@, ai);
        assert(prev_pw.d_reg_ids.contains(d_reg.id));
        assert(wgmma_latest_pending(pre.pending_wgmmas, 0, d_reg.id) == Some(prev_pw));
        let w = prev_pw.result_words[lt][d_reg.id];
        let idl = prev_pw.result_ideals[lt][d_reg.id];
        let stp = (g.k_col * (k_steps as nat) + (ks as nat)) as nat;
        let exact = contraction_exact_real(
            inp,
            plan.cs.lhs_buf as int,
            plan.cs.rhs_buf as int,
            cta_batch_prefix(plan.rl, ctx0),
            row,
            col,
            16 * stp,
        );
        (w as u32, idl, exact, stp)
    }
}

/// Named per-`k` operand-agreement predicate for `lemma_wgmma_dot_cell_ok` (eliminates
/// trigger/closure mismatch between `assert forall` and precondition checking).
pub open spec fn wgmma_dot_k_ok(
    inp: &InputState,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    dot: Bf16Dot,
    terms: spec_fn(int) -> Cut,
    stp: nat,
    row_loc: int,
    col_loc: int,
    k: int,
) -> bool {
    let row = plan.rl.m_axis.eval(ctx0) * 64 + row_loc;
    let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + col_loc;
    let av = old_bits(
        inp,
        plan.cs.lhs_buf as int,
        cta_batch_prefix(plan.rl, ctx0).push(row).push((16 * stp) as int + k),
    );
    let bv = old_bits(
        inp,
        plan.cs.rhs_buf as int,
        cta_batch_prefix(plan.rl, ctx0).push(col).push((16 * stp) as int + k),
    );
    &&& dot.a[k] as int == av && Storage::Bf16.finite(av)
    &&& abs(Storage::Bf16.decode(av)) <= real_dy(plan.cs.bound_lhs)
    &&& dot.b[k] as int == bv && Storage::Bf16.finite(bv)
    &&& abs(Storage::Bf16.decode(bv)) <= real_dy(plan.cs.bound_rhs)
    &&& terms(k) == Cut::point(Storage::Bf16.decode(av)).mul(Cut::point(Storage::Bf16.decode(bv)))
}

/// Per-cell BF16 WGMMA numerical bound and ideal Cut proof for `(row_loc, col_loc)`.
proof fn lemma_wgmma_dot_cell_ok(
    l: &CoreLaunch,
    inp: &InputState,
    ctx0: ThreadContext,
    plan: &PipelinePlan,
    dot: Bf16Dot,
    terms: spec_fn(int) -> Cut,
    stp: nat,
    row_loc: int,
    col_loc: int,
    choice: u32,
)
    requires
        plan.kind is WgmmaSs,
        ({
            let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match plan.cs.epilogue {
                EpilogueOp::Identity => verimath_model::CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => verimath_model::CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            plan.err.sound(
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                has_scale,
                scale_abs,
            )
        }),
        stp < plan.err.steps_max,
        0 <= row_loc < 64 && 0 <= col_loc < plan.rl.tile_n as int,
        dot.a.len() == 16 && dot.b.len() == 16,
        Storage::F32.finite(dot.c as int),
        abs(
            contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                cta_batch_prefix(plan.rl, ctx0),
                plan.rl.m_axis.eval(ctx0) * 64 + row_loc,
                plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + col_loc,
                16 * stp,
            ),
        ) <= (stp as real) * real_dy(plan.err.block_mag),
        abs(
            Storage::F32.decode(dot.c as int) - contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                cta_batch_prefix(plan.rl, ctx0),
                plan.rl.m_axis.eval(ctx0) * 64 + row_loc,
                plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + col_loc,
                16 * stp,
            ),
        ) <= (stp as real) * real_dy(plan.err.eps_step),
        forall|k: int|
            0 <= k < 16 ==> #[trigger] wgmma_dot_k_ok(
                inp,
                ctx0,
                plan,
                dot,
                terms,
                stp,
                row_loc,
                col_loc,
                k,
            ),
    ensures
        ({
            let row = plan.rl.m_axis.eval(ctx0) * 64 + row_loc;
            let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + col_loc;
            let prev = contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                cta_batch_prefix(plan.rl, ctx0),
                row,
                col,
                16 * stp,
            );
            let next = contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                cta_batch_prefix(plan.rl, ctx0),
                row,
                col,
                16 * (stp + 1),
            );
            let resolved = resolve_bf16_dot(dot, l.target_arch, choice);
            &&& resolved is Some
            &&& Storage::F32.finite(resolved->Some_0 as int)
            &&& abs(next) <= ((stp + 1) as real) * real_dy(plan.err.block_mag)
            &&& abs(Storage::F32.decode(resolved->Some_0 as int) - next) <= ((stp + 1) as real)
                * real_dy(plan.err.eps_step)
            &&& Cut::point(prev).add(quantity::sum_cuts(16, terms)) == Cut::point(next)
        }),
{
    let row = plan.rl.m_axis.eval(ctx0) * 64 + row_loc;
    let col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + col_loc;
    let batch = cta_batch_prefix(plan.rl, ctx0);
    let prev = contraction_exact_real(
        inp,
        plan.cs.lhs_buf as int,
        plan.cs.rhs_buf as int,
        batch,
        row,
        col,
        16 * stp,
    );
    let next = contraction_exact_real(
        inp,
        plan.cs.lhs_buf as int,
        plan.cs.rhs_buf as int,
        batch,
        row,
        col,
        16 * (stp + 1),
    );
    assert forall|k: int| 0 <= k < 16 implies {
        let av = old_bits(inp, plan.cs.lhs_buf as int, batch.push(row).push((16 * stp) as int + k));
        let bv = old_bits(inp, plan.cs.rhs_buf as int, batch.push(col).push((16 * stp) as int + k));
        &&& (#[trigger] dot.a[k]) as int == av && Storage::Bf16.finite(av)
        &&& abs(Storage::Bf16.decode(av)) <= real_dy(plan.cs.bound_lhs)
        &&& dot.b[k] as int == bv && Storage::Bf16.finite(bv)
        &&& abs(Storage::Bf16.decode(bv)) <= real_dy(plan.cs.bound_rhs)
        &&& terms(k) == Cut::point(Storage::Bf16.decode(av)).mul(
            Cut::point(Storage::Bf16.decode(bv)),
        )
    } by {
        assert(wgmma_dot_k_ok(inp, ctx0, plan, dot, terms, stp, row_loc, col_loc, k));
    }
    assert forall|k: int| 0 <= k < 16 implies {
        &&& Storage::Bf16.finite((#[trigger] dot.b[k]) as int)
        &&& abs(Storage::Bf16.decode(dot.b[k] as int)) <= real_dy(plan.cs.bound_rhs)
    } by {
        assert(wgmma_dot_k_ok(inp, ctx0, plan, dot, terms, stp, row_loc, col_loc, k));
    }
    lemma_dot16_exact_step(
        inp,
        plan.cs.lhs_buf as int,
        plan.cs.rhs_buf as int,
        batch,
        row,
        col,
        16 * stp,
        dot.a,
        dot.b,
        dot.c,
        terms,
        16,
    );
    let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
    let scale_abs = match plan.cs.epilogue {
        EpilogueOp::Identity => verimath_model::CoreDy { m: 1, e: 0 },
        EpilogueOp::Scale { factor } => verimath_model::CoreDy {
            m: if factor.m < 0 {
                (-factor.m) as i128
            } else {
                factor.m
            },
            e: factor.e,
        },
    };
    lemma_dot_loop_step(
        &plan.err,
        l.target_arch,
        plan.cs.bound_lhs,
        plan.cs.bound_rhs,
        plan.cs.out_dtype,
        plan.cs.k_dim.max_val(),
        plan.cs.abs_tol,
        has_scale,
        scale_abs,
        dot,
        stp,
        prev,
        next,
    );
}

/// Isolated per-`(lt, ai)` cell proof turning opaque `wgmma_cell_dot_ok` + `wgmma_half_elem_ok`
/// into the exact word/ideal/error bounds needed by `wgmma_pending_entry_ok`.
proof fn lemma_wgmma_issue_cell_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    ctx0: ThreadContext,
    members: Seq<ThreadContext>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    pw: PendingWgmma,
    g: PipeGhost,
    ks: int,
    n_dim: u32,
    k_steps: u32,
    desc_a: Reg64,
    desc_b: Reg64,
    spc: usize,
    lt: int,
    ai: int,
)
    requires
        plan.kind == (PipelineKind::WgmmaSs { n_dim, k_steps }),
        0 <= ks < k_steps as int,
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, wait_pc, .. } => step_pcs@.len() == k_steps as nat
                && step_pcs@[ks] == spc && step_pcs@[0] <= *wait_pc,
            _ => false,
        },
        (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
        plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim && plan.rl.tile_k as int == 16 * (
        k_steps as int),
        plan.acc_regs@.len() == (n_dim / 2) as nat,
        pre.pending_wgmmas.len() == ks as nat,
        pre.threads.len() == 128 && pre.ideal_regs.len() == 128 && members.len() == 128
            && members[0] == ctx0,
        0 <= lt < 128 && 0 <= ai < (n_dim / 2) as int,
        g.t_iter.len() == 128 && g.acc_words.len() == 128 && g.acc_ideals.len() == 128
            && g.acc_steps.len() == 128,
        g.t_iter[lt] == g.k_col && pre.threads[lt].pc == spc as nat,
        g.acc_words[lt].len() == (n_dim / 2) as nat && g.acc_ideals[lt].len() == (n_dim / 2) as nat
            && g.acc_steps[lt].len() == (n_dim / 2) as nat,
        (g.k_col * (k_steps as nat) + (ks as nat)) < plan.err.steps_max,
        f_slots_exact_acc(
            plan.sym_at@[match &plan.compute {
                ComputeSites::Wgmma { step_pcs, .. } => step_pcs@[0] as int,
                _ => 0int,
            }],
            plan.acc_regs@,
        ),
        plan.sym_at@[spc as int].agrees(
            s,
            l,
            inp,
            place,
            members[lt],
            thread_eval_ctx(l, inp, plan, g, lt),
            pre.threads[lt],
            IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
        ),
        acc_elem_ok(plan, inp, ctx0, g, lt, ai),
        wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, pre, g),
        ({
            let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match plan.cs.epilogue {
                EpilogueOp::Identity => verimath_model::CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => verimath_model::CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            plan.err.sound(
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                has_scale,
                scale_abs,
            )
        }),
        spec_current_rd(pre.threads[0], desc_a) is Ok,
        spec_current_rd(pre.threads[0], desc_b) is Ok,
        ({
            let (r_loc, c_loc) = wg::d_coord(lt, ai);
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& wgmma_cell_dot_ok(
                l,
                svc,
                c,
                place,
                pre,
                pw,
                plan.acc_regs@,
                desc_a,
                desc_b,
                n_dim,
                r_loc,
                c_loc,
            )
            &&& (forall|k: int|
                0 <= k < 16 ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wa,
                    true,
                    r_loc,
                    k,
                ))
            &&& (forall|k: int|
                0 <= k < 16 ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wb,
                    false,
                    c_loc,
                    k,
                ))
        }),
    ensures
        ({
            let rid = plan.acc_regs@[ai].id;
            let w = pw.result_words[lt][rid];
            let idl = pw.result_ideals[lt][rid];
            let stp1 = (g.k_col * (k_steps as nat) + (ks as nat) + 1) as nat;
            let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai as nat);
            let row = plan.rl.m_axis.eval(ctx0) * 64 + r_loc;
            let col = plan.rl.n_axis.eval(ctx0) * (n_dim as int) + c_loc;
            let exact = contraction_exact_real(
                inp,
                plan.cs.lhs_buf as int,
                plan.cs.rhs_buf as int,
                cta_batch_prefix(plan.rl, ctx0),
                row,
                col,
                16 * stp1,
            );
            &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
            &&& abs(exact) <= (stp1 as real) * real_dy(plan.err.block_mag)
            &&& abs(Storage::F32.decode(w) - exact) <= (stp1 as real) * real_dy(plan.err.eps_step)
            &&& idl == Cut::point(exact)
        }),
{
    hide(contraction_exact_real);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(resolve_bf16_dot);
    hide(smem_ideal_typed);
    hide(f_slots_exact_acc);
    hide(real_dy);
    let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai as nat);
    assert(wg::d_coord(lt, ai) == (r_loc, c_loc));
    assert(0 <= r_loc < 64 && 0 <= c_loc < n_dim as int);
    assert(wg::d_slot(r_loc, c_loc) == (lt, ai));
    let (c_bits, c_ideal, _, stp) = lemma_wgmma_latest_pending_elem(
        s,
        l,
        inp,
        place,
        ctx0,
        members,
        plan,
        num_iters,
        pre,
        g,
        ks,
        lt,
        ai,
    );
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[0];
    let a_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(l, place, wa, 64, r_loc, k)]);
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, c_loc, k)],
    );
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let terms = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(l, place, wa, 64, r_loc, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(l, place, wb, n_dim as int, c_loc, k),
            )->Some_0,
        );
    assert((16 * stp) as int == (g.k_col as int) * (plan.rl.tile_k as int) + 16 * ks)
        by (nonlinear_arith)
        requires
            0 <= ks,
            stp == g.k_col * (k_steps as nat) + (ks as nat),
            plan.rl.tile_k as int == 16 * (k_steps as int),
    ;
    assert forall|k: int| 0 <= k < 16 implies #[trigger] wgmma_dot_k_ok(
        inp,
        ctx0,
        plan,
        dot,
        terms,
        stp,
        r_loc,
        c_loc,
        k,
    ) by {
        assert(wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, wa, true, r_loc, k));
        assert(wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, wb, false, c_loc, k));
        reveal(wgmma_half_elem_ok);
    }
    lemma_wgmma_dot_cell_ok(
        l,
        inp,
        ctx0,
        plan,
        dot,
        terms,
        stp,
        r_loc,
        c_loc,
        (svc.wgmma_choices)(c, 0, ord, r_loc, c_loc),
    );
    let stp1 = (g.k_col * (k_steps as nat) + (ks as nat) + 1) as nat;
    assert(stp + 1 == stp1);
    let resolved = resolve_bf16_dot(
        dot,
        l.target_arch,
        (svc.wgmma_choices)(c, 0, ord, r_loc, c_loc),
    );
    let rid = plan.acc_regs@[ai].id;
    assert(pw.result_words[lt][rid] == resolved->Some_0 as int && pw.result_ideals[lt][rid]
        == c_ideal.add(quantity::sum_cuts(16, terms))) by {
        reveal(wgmma_cell_dot_ok);
        assert forall|f1: spec_fn(int) -> u16, f2: spec_fn(int) -> u16|
            (forall|k: int|
                0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(k)) implies #[trigger] Seq::new(
            16,
            f1,
        ) == #[trigger] Seq::new(16, f2) by {
            assert(Seq::new(16, f1) =~= Seq::new(16, f2));
        }
        assert forall|f1: spec_fn(int) -> Cut, f2: spec_fn(int) -> Cut|
            (forall|k: int|
                0 <= k < 16 ==> #[trigger] f1(k) == #[trigger] f2(
                    k,
                )) implies #[trigger] quantity::sum_cuts(16, f1) == #[trigger] quantity::sum_cuts(
            16,
            f2,
        ) by {
            lemma_sum_cuts_ext(16, f1, f2);
        }
    }
}

/// Isolated per-`(row, col)` proof establishing opaque `wgmma_cell_ready` from opaque
/// `wgmma_half_elem_ok`.
proof fn lemma_wgmma_issue_cell_ready(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    ctx0: ThreadContext,
    members: Seq<ThreadContext>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
    n_dim: u32,
    k_steps: u32,
    desc_a: Reg64,
    desc_b: Reg64,
    spc: usize,
    row: int,
    col: int,
)
    requires
        plan.kind == (PipelineKind::WgmmaSs { n_dim, k_steps }),
        0 <= ks < k_steps as int,
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, wait_pc, .. } => step_pcs@.len() == k_steps as nat
                && step_pcs@[ks] == spc && step_pcs@[0] <= *wait_pc,
            _ => false,
        },
        (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
        plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim && plan.rl.tile_k as int == 16 * (
        k_steps as int),
        plan.acc_regs@.len() == (n_dim / 2) as nat,
        pre.pending_wgmmas.len() == ks as nat,
        pre.threads.len() == 128 && pre.ideal_regs.len() == 128 && members.len() == 128
            && members[0] == ctx0,
        0 <= row < 64 && 0 <= col < n_dim as int,
        g.t_iter.len() == 128 && g.acc_words.len() == 128 && g.acc_ideals.len() == 128
            && g.acc_steps.len() == 128,
        (g.k_col * (k_steps as nat) + (ks as nat)) < plan.err.steps_max,
        f_slots_exact_acc(
            plan.sym_at@[match &plan.compute {
                ComputeSites::Wgmma { step_pcs, .. } => step_pcs@[0] as int,
                _ => 0int,
            }],
            plan.acc_regs@,
        ),
        wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, pre, g),
        ({
            let (lt, ai) = wg::d_slot(row, col);
            &&& g.t_iter[lt] == g.k_col && pre.threads[lt].pc == spc as nat
            &&& g.acc_words[lt].len() == (n_dim / 2) as nat
            &&& g.acc_ideals[lt].len() == (n_dim / 2) as nat
            &&& g.acc_steps[lt].len() == (n_dim / 2) as nat
            &&& plan.sym_at@[spc as int].agrees(
                s,
                l,
                inp,
                place,
                members[lt],
                thread_eval_ctx(l, inp, plan, g, lt),
                pre.threads[lt],
                IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
            )
            &&& acc_elem_ok(plan, inp, ctx0, g, lt, ai)
        }),
        ({
            let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match plan.cs.epilogue {
                EpilogueOp::Identity => verimath_model::CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => verimath_model::CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            plan.err.sound(
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                has_scale,
                scale_abs,
            )
        }),
        spec_current_rd(pre.threads[0], desc_a) is Ok,
        spec_current_rd(pre.threads[0], desc_b) is Ok,
        ({
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& (forall|k: int|
                0 <= k < 16 ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wa,
                    true,
                    row,
                    k,
                ))
            &&& (forall|k: int|
                0 <= k < 16 ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wb,
                    false,
                    col,
                    k,
                ))
        }),
    ensures
        wgmma_cell_ready(l, svc, c, place, pre, plan.acc_regs@, desc_a, desc_b, n_dim, row, col),
{
    hide(contraction_exact_real);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(resolve_bf16_dot);
    hide(smem_ideal_typed);
    hide(f_slots_exact_acc);
    hide(real_dy);
    hide(wg::d_slot);
    hide(wg::d_coord);
    lemma_d_slot_bounds(row, col, n_dim);
    let (lt, ai) = wg::d_slot(row, col);
    assert(0 <= lt < 128 && 0 <= ai < (n_dim / 2) as int && wg::d_coord(lt, ai) == (row, col));
    assert(acc_local_coord(plan.kind, lt, ai as nat) == wg::d_coord(lt, ai)) by {
        reveal(wg::d_coord);
    }
    assert(acc_local_coord(plan.kind, lt, ai as nat) == (row, col));
    let (c_bits, _, _, stp) = lemma_wgmma_latest_pending_elem(
        s,
        l,
        inp,
        place,
        ctx0,
        members,
        plan,
        num_iters,
        pre,
        g,
        ks,
        lt,
        ai,
    );
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[0];
    let a_seq = Seq::new(16, |k: int| halves[general_wgmma_half_addr(l, place, wa, 64, row, k)]);
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim as int, col, k)],
    );
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let terms = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(l, place, wa, 64, row, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(l, place, wb, n_dim as int, col, k),
            )->Some_0,
        );
    assert((16 * stp) as int == (g.k_col as int) * (plan.rl.tile_k as int) + 16 * ks)
        by (nonlinear_arith)
        requires
            0 <= ks,
            stp == g.k_col * (k_steps as nat) + (ks as nat),
            plan.rl.tile_k as int == 16 * (k_steps as int),
    ;
    assert forall|k: int| 0 <= k < 16 implies #[trigger] wgmma_dot_k_ok(
        inp,
        ctx0,
        plan,
        dot,
        terms,
        stp,
        row,
        col,
        k,
    ) by {
        assert(wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, wa, true, row, k));
        assert(wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, wb, false, col, k));
        reveal(wgmma_half_elem_ok);
    }
    lemma_wgmma_dot_cell_ok(
        l,
        inp,
        ctx0,
        plan,
        dot,
        terms,
        stp,
        row,
        col,
        (svc.wgmma_choices)(c, 0, ord, row, col),
    );
    assert(wgmma_cell_ready(l, svc, c, place, pre, plan.acc_regs@, desc_a, desc_b, n_dim, row, col))
        by {
        reveal(wgmma_cell_ready);
        assert forall|f: spec_fn(int) -> u16|
            (forall|k: int| 0 <= k < 16 ==> #[trigger] f(k) == a_seq[k]) implies (
        #[trigger] Seq::new(16, f)) == a_seq by {
            assert(Seq::new(16, f) =~= a_seq);
        }
        assert forall|f: spec_fn(int) -> u16|
            (forall|k: int| 0 <= k < 16 ==> #[trigger] f(k) == b_seq[k]) implies (
        #[trigger] Seq::new(16, f)) == b_seq by {
            assert(Seq::new(16, f) =~= b_seq);
        }
    }
}

/// Assemble `wgmma_pending_entry_ok` for the newly appended record from `lemma_wgmma_issue_cell_ok`.
proof fn lemma_wgmma_issue_entry_ok(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    ctx0: ThreadContext,
    members: Seq<ThreadContext>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    ks: int,
    n_dim: u32,
    k_steps: u32,
    desc_a: Reg64,
    desc_b: Reg64,
    spc: usize,
)
    requires
        plan.kind == (PipelineKind::WgmmaSs { n_dim, k_steps }),
        0 <= ks < k_steps as int,
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, wait_pc, .. } => step_pcs@.len() == k_steps as nat
                && step_pcs@[ks] == spc && step_pcs@[0] <= *wait_pc,
            _ => false,
        },
        (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
        plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim && plan.rl.tile_k as int == 16 * (
        k_steps as int),
        plan.acc_regs@.len() == (n_dim / 2) as nat,
        pre.pending_wgmmas.len() == ks as nat,
        post.pending_wgmmas.len() == ks + 1,
        pre.threads.len() == 128 && pre.ideal_regs.len() == 128 && members.len() == 128
            && members[0] == ctx0,
        g.t_iter.len() == 128 && g.acc_words.len() == 128 && g.acc_ideals.len() == 128
            && g.acc_steps.len() == 128,
        (g.k_col * (k_steps as nat) + (ks as nat)) < plan.err.steps_max,
        f_slots_exact_acc(
            plan.sym_at@[match &plan.compute {
                ComputeSites::Wgmma { step_pcs, .. } => step_pcs@[0] as int,
                _ => 0int,
            }],
            plan.acc_regs@,
        ),
        wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, pre, g),
        ({
            let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match plan.cs.epilogue {
                EpilogueOp::Identity => verimath_model::CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => verimath_model::CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            plan.err.sound(
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                has_scale,
                scale_abs,
            )
        }),
        forall|lt: int|
            0 <= lt < 128 ==> {
                &&& (#[trigger] pre.threads[lt]).pc == spc as nat && g.t_iter[lt] == g.k_col
                &&& g.acc_words[lt].len() == (n_dim / 2) as nat
                &&& g.acc_ideals[lt].len() == (n_dim / 2) as nat
                &&& g.acc_steps[lt].len() == (n_dim / 2) as nat
                &&& plan.sym_at@[spc as int].agrees(
                    s,
                    l,
                    inp,
                    place,
                    members[lt],
                    thread_eval_ctx(l, inp, plan, g, lt),
                    pre.threads[lt],
                    IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
                )
                &&& (forall|ai: int|
                    0 <= ai < (n_dim / 2) as int ==> #[trigger] acc_elem_ok(
                        plan,
                        inp,
                        ctx0,
                        g,
                        lt,
                        ai,
                    ))
            },
        spec_current_rd(pre.threads[0], desc_a) is Ok,
        spec_current_rd(pre.threads[0], desc_b) is Ok,
        ({
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& (forall|line: int, k: int|
                wgmma_desc::coordinate(64, line, k) ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wa,
                    true,
                    line,
                    k,
                ))
            &&& (forall|line: int, k: int|
                wgmma_desc::coordinate(n_dim as int, line, k) ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wb,
                    false,
                    line,
                    k,
                ))
        }),
        ({
            let pw = post.pending_wgmmas.last();
            let d_id_set = regf32_seq_set(plan.acc_regs@);
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& pw.warpgroup == 0nat && pw.n_dim == n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(r)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                        l,
                        place,
                        wb,
                        n_dim as int,
                        col,
                        k,
                    ) == Some(r)))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < n_dim as int ==> #[trigger] wgmma_cell_dot_ok(
                    l,
                    svc,
                    c,
                    place,
                    pre,
                    pw,
                    plan.acc_regs@,
                    desc_a,
                    desc_b,
                    n_dim,
                    row,
                    col,
                ))
        }),
    ensures
        wgmma_pending_entry_ok(l, inp, place, ctx0, plan, g, n_dim, k_steps, false, post, ks),
{
    hide(contraction_exact_real);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    let pw = post.pending_wgmmas.last();
    let s_cur = g.k_col % (plan.rl.stages as nat);
    let sa = slot_a_addr(l, place, plan.rl, s_cur);
    let sb = slot_b_addr(l, place, plan.rl, s_cur);
    let num_acc = (n_dim / 2) as nat;
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    assert(post.pending_wgmmas[ks] == pw);
    assert forall|r: int| #[trigger] pw.smem_rows.contains(r) implies (sa <= r && r + 16 <= sa + (
    plan.rl.a_bytes as int)) || (sb <= r && r + 16 <= sb + (plan.rl.b_bytes as int)) by {
        if exists|row: int, k: int|
            wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                l,
                place,
                wa,
                64,
                row,
                k,
            ) == Some(r) {
            let (row, k) = choose|row: int, k: int|
                wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                    l,
                    place,
                    wa,
                    64,
                    row,
                    k,
                ) == Some(r);
            assert(wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, wa, true, row, k));
            reveal(wgmma_half_elem_ok);
        } else {
            let (col, k) = choose|col: int, k: int|
                wgmma_desc::coordinate(n_dim as int, col, k) && #[trigger] general_wgmma_row(
                    l,
                    place,
                    wb,
                    n_dim as int,
                    col,
                    k,
                ) == Some(r);
            assert(wgmma_half_elem_ok(l, inp, place, ctx0, plan, pre, g, ks, wb, false, col, k));
            reveal(wgmma_half_elem_ok);
        }
    }
    assert forall|lt: int, ai: int| 0 <= lt < 128 && 0 <= ai < num_acc implies {
        let rid = (#[trigger] plan.acc_regs@[ai]).id;
        let w = (#[trigger] pw.result_words[lt])[rid];
        let idl = pw.result_ideals[lt][rid];
        let stp1 = (g.k_col * (k_steps as nat) + (ks as nat) + 1) as nat;
        let (r_loc, c_loc) = acc_local_coord(plan.kind, lt, ai as nat);
        let row = plan.rl.m_axis.eval(ctx0) * 64 + r_loc;
        let col = plan.rl.n_axis.eval(ctx0) * (n_dim as int) + c_loc;
        let exact = contraction_exact_real(
            inp,
            plan.cs.lhs_buf as int,
            plan.cs.rhs_buf as int,
            cta_batch_prefix(plan.rl, ctx0),
            row,
            col,
            16 * stp1,
        );
        &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
        &&& abs(exact) <= (stp1 as real) * real_dy(plan.err.block_mag)
        &&& abs(Storage::F32.decode(w) - exact) <= (stp1 as real) * real_dy(plan.err.eps_step)
        &&& idl == Cut::point(exact)
    } by {
        let _ = pre.threads[lt];
        let (r_loc, c_loc) = wg::d_coord(lt, ai);
        assert(0 <= r_loc < 64 && 0 <= c_loc < n_dim as int);
        assert forall|k: int| 0 <= k < 16 implies #[trigger] wgmma_half_elem_ok(
            l,
            inp,
            place,
            ctx0,
            plan,
            pre,
            g,
            ks,
            wa,
            true,
            r_loc,
            k,
        ) by {
            assert(wgmma_desc::coordinate(64, r_loc, k));
        }
        assert forall|k: int| 0 <= k < 16 implies #[trigger] wgmma_half_elem_ok(
            l,
            inp,
            place,
            ctx0,
            plan,
            pre,
            g,
            ks,
            wb,
            false,
            c_loc,
            k,
        ) by {
            assert(wgmma_desc::coordinate(n_dim as int, c_loc, k));
        }
        lemma_wgmma_issue_cell_ok(
            s,
            l,
            inp,
            svc,
            c,
            place,
            ctx0,
            members,
            plan,
            num_iters,
            pre,
            pw,
            g,
            ks,
            n_dim,
            k_steps,
            desc_a,
            desc_b,
            spc,
            lt,
            ai,
        );
    }
}

/// Any `post` produced by `cta_step_warpgroup` at `step_pcs[ks]` preserves `pipe_common_inv`
/// and `wgmma_extra_inv`.
pub proof fn lemma_wgmma_step_issue_post(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    ks: int,
)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
            &&& match (plan.kind, &plan.compute) {
                (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                    &&& 0 <= ks < k_steps as int
                    &&& pre.pending_wgmmas.len() == ks as nat
                    &&& (forall|t: int|
                        0 <= t < 128 ==> (#[trigger] pre.threads[t]).pc == step_pcs@[ks] as nat)
                    &&& cta_step_warpgroup(
                        l,
                        svc,
                        c,
                        place,
                        lines,
                        pre,
                        post,
                        0,
                        step_pcs@[ks] as nat,
                    )
                },
                _ => false,
            }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g)
        }),
{
    hide(contraction_exact_real);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(general_wgmma_tile_readable);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let ctx0 = members[0];
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::geo_valid);
    let (n_dim, k_steps, step_pcs) = match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { n_dim, k_steps }, ComputeSites::Wgmma { step_pcs, .. }) => (
            n_dim,
            k_steps,
            step_pcs@,
        ),
        _ => (0u32, 0u32, Seq::empty()),
    };
    let spc = step_pcs[ks];
    assert(plan.wait_full_pc + 1 < spc && spc < col_advance_pc(plan) && spc < lines.len()
        && sym_subsumes(plan.sym_at@[spc as int], plan.sym_at@[(spc + 1) as int])) by {
        reveal(wgmma_pcs_sorted);
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs: sp, .. } => {
                let _ = sp@[0];
                let _ = sp@[ks];
                let _ = sp@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    let (desc_a, desc_b) = match lines[spc as int] {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, desc_b, .. } } => (
            desc_a,
            desc_b,
        ),
        _ => (Reg64 { id: 0 }, Reg64 { id: 0 }),
    };
    assert(cta_state_shapes(pre, 128) && g.phase == 1 && g.k_col < num_iters && tma_active_done(
        g.ta,
    ) && (forall|t: int| 0 <= t < 128 ==> g.t_iter[t] == g.k_col)) by {
        reveal(pipe_ghost_ok);
        reveal(wgmma_extra_inv);
        let _ = pre.threads[0];
        assert forall|t: int| 0 <= t < 128 implies g.t_iter[t] == g.k_col by {
            let _ = pre.threads[t];
        }
    }
    lemma_wgmma_tile_readable_one(
        s,
        p,
        l,
        inp,
        base,
        mem,
        choices,
        svc,
        plan,
        c,
        pre,
        g,
        ks,
        desc_a,
        true,
    );
    lemma_wgmma_tile_readable_one(
        s,
        p,
        l,
        inp,
        base,
        mem,
        choices,
        svc,
        plan,
        c,
        pre,
        g,
        ks,
        desc_b,
        false,
    );
    lemma_wgmma_issue_unpack(
        l,
        svc,
        c,
        place,
        lines,
        pre,
        post,
        spc as nat,
        plan.acc_regs@,
        desc_a,
        desc_b,
        n_dim,
    );
    lemma_wgmma_adv_common_inv(
        s,
        p,
        l,
        inp,
        base,
        place,
        lines,
        members,
        mem,
        plan,
        num_iters,
        pre,
        post,
        g,
        spc,
    );
    let stp = (g.k_col * (k_steps as nat) + (ks as nat)) as nat;
    assert(stp < plan.err.steps_max) by {
        let k_total = plan.cs.k_dim.eval(inp);
        lemma_fundamental_div_mod(k_total, plan.rl.tile_k as int);
        assert(16 * (plan.err.steps_max as int) == plan.cs.k_dim.max_val() as int);
        assert(0 <= k_total && k_total <= plan.cs.k_dim.max_val() as int) by {
            reveal(binding);
        }
        assert(0 <= k_total / (plan.rl.tile_k as int) && num_iters as int == k_total / (
        plan.rl.tile_k as int));
        assert(16 * (stp as int) < 16 * (plan.err.steps_max as int)) by (nonlinear_arith)
            requires
                0 <= g.k_col < (k_total / (plan.rl.tile_k as int)),
                plan.rl.tile_k > 0 && plan.rl.tile_k as int == 16 * (k_steps as int),
                k_total == (plan.rl.tile_k as int) * (k_total / (plan.rl.tile_k as int)) + (k_total
                    % (plan.rl.tile_k as int)),
                0 <= k_total % (plan.rl.tile_k as int),
                k_total <= 16 * (plan.err.steps_max as int),
                stp == g.k_col * (k_steps as nat) + (ks as nat),
                0 <= ks < k_steps,
        ;
    }
    assert(g.t_iter.len() == 128 && g.acc_words.len() == 128 && g.acc_ideals.len() == 128
        && g.acc_steps.len() == 128 && forall|lt: int|
        0 <= lt < 128 ==> {
            &&& (#[trigger] pre.threads[lt]).pc == spc as nat && g.t_iter[lt] == g.k_col
            &&& g.acc_words[lt].len() == (n_dim / 2) as nat
            &&& g.acc_ideals[lt].len() == (n_dim / 2) as nat
            &&& g.acc_steps[lt].len() == (n_dim / 2) as nat
            &&& plan.sym_at@[spc as int].agrees(
                s,
                l,
                inp,
                place,
                members[lt],
                thread_eval_ctx(l, inp, plan, g, lt),
                pre.threads[lt],
                IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
            )
            &&& (forall|ai: int|
                0 <= ai < (n_dim / 2) as int ==> #[trigger] acc_elem_ok(plan, inp, ctx0, g, lt, ai))
        }) by {
        reveal(pipe_ghost_ok);
        assert forall|lt: int| 0 <= lt < 128 implies {
            &&& (#[trigger] pre.threads[lt]).pc == spc as nat && g.t_iter[lt] == g.k_col
            &&& g.acc_words[lt].len() == (n_dim / 2) as nat
            &&& g.acc_ideals[lt].len() == (n_dim / 2) as nat
            &&& g.acc_steps[lt].len() == (n_dim / 2) as nat
            &&& plan.sym_at@[spc as int].agrees(
                s,
                l,
                inp,
                place,
                members[lt],
                thread_eval_ctx(l, inp, plan, g, lt),
                pre.threads[lt],
                IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
            )
            &&& (forall|ai: int|
                0 <= ai < (n_dim / 2) as int ==> #[trigger] acc_elem_ok(plan, inp, ctx0, g, lt, ai))
        } by {
            let _ = pre.threads[lt];
        }
    }
    lemma_wgmma_issue_entry_ok(
        s,
        l,
        inp,
        svc,
        c,
        place,
        ctx0,
        members,
        plan,
        num_iters,
        pre,
        post,
        g,
        ks,
        n_dim,
        k_steps,
        desc_a,
        desc_b,
        spc,
    );
    assert(wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, post, g)) by {
        reveal(wgmma_extra_inv);
        reveal(wgmma_pcs_sorted);
        assert forall|pi: int| 0 <= pi < ks + 1 implies #[trigger] wgmma_pending_entry_ok(
            l,
            inp,
            place,
            ctx0,
            plan,
            g,
            n_dim,
            k_steps,
            false,
            post,
            pi,
        ) by {
            if pi < ks {
                assert(post.pending_wgmmas[pi] == pre.pending_wgmmas[pi]);
                assert(wgmma_pending_entry_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    g,
                    n_dim,
                    k_steps,
                    false,
                    pre,
                    pi,
                ));
            }
        }
    }
}

/// Isolated all-cell `wgmma_cell_ready` assembly (zero `plan.valid`/`binding`/`grid_geometry`).
proof fn lemma_wgmma_issue_all_ready(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    ctx0: ThreadContext,
    members: Seq<ThreadContext>,
    plan: &PipelinePlan,
    num_iters: nat,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
    n_dim: u32,
    k_steps: u32,
    desc_a: Reg64,
    desc_b: Reg64,
    spc: usize,
)
    requires
        plan.kind == (PipelineKind::WgmmaSs { n_dim, k_steps }),
        0 <= ks < k_steps as int,
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, wait_pc, .. } => step_pcs@.len() == k_steps as nat
                && step_pcs@[ks] == spc && step_pcs@[0] <= *wait_pc,
            _ => false,
        },
        (n_dim == 8 || n_dim == 16 || n_dim == 32 || n_dim == 64),
        plan.rl.tile_m == 64 && plan.rl.tile_n == n_dim && plan.rl.tile_k as int == 16 * (
        k_steps as int),
        plan.acc_regs@.len() == (n_dim / 2) as nat,
        pre.pending_wgmmas.len() == ks as nat,
        pre.threads.len() == 128 && pre.ideal_regs.len() == 128 && members.len() == 128
            && members[0] == ctx0,
        g.t_iter.len() == 128 && g.acc_words.len() == 128 && g.acc_ideals.len() == 128
            && g.acc_steps.len() == 128,
        (g.k_col * (k_steps as nat) + (ks as nat)) < plan.err.steps_max,
        f_slots_exact_acc(
            plan.sym_at@[match &plan.compute {
                ComputeSites::Wgmma { step_pcs, .. } => step_pcs@[0] as int,
                _ => 0int,
            }],
            plan.acc_regs@,
        ),
        wgmma_extra_inv(l, inp, place, ctx0, plan, num_iters, pre, g),
        ({
            let has_scale = matches!(plan.cs.epilogue, EpilogueOp::Scale { .. });
            let scale_abs = match plan.cs.epilogue {
                EpilogueOp::Identity => verimath_model::CoreDy { m: 1, e: 0 },
                EpilogueOp::Scale { factor } => verimath_model::CoreDy {
                    m: if factor.m < 0 {
                        (-factor.m) as i128
                    } else {
                        factor.m
                    },
                    e: factor.e,
                },
            };
            plan.err.sound(
                l.target_arch,
                plan.cs.bound_lhs,
                plan.cs.bound_rhs,
                plan.cs.out_dtype,
                plan.cs.k_dim.max_val(),
                plan.cs.abs_tol,
                has_scale,
                scale_abs,
            )
        }),
        forall|lt: int|
            0 <= lt < 128 ==> {
                &&& (#[trigger] pre.threads[lt]).pc == spc as nat && g.t_iter[lt] == g.k_col
                &&& g.acc_words[lt].len() == (n_dim / 2) as nat
                &&& g.acc_ideals[lt].len() == (n_dim / 2) as nat
                &&& g.acc_steps[lt].len() == (n_dim / 2) as nat
                &&& plan.sym_at@[spc as int].agrees(
                    s,
                    l,
                    inp,
                    place,
                    members[lt],
                    thread_eval_ctx(l, inp, plan, g, lt),
                    pre.threads[lt],
                    IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
                )
                &&& (forall|ai: int|
                    0 <= ai < (n_dim / 2) as int ==> #[trigger] acc_elem_ok(
                        plan,
                        inp,
                        ctx0,
                        g,
                        lt,
                        ai,
                    ))
            },
        spec_current_rd(pre.threads[0], desc_a) is Ok,
        spec_current_rd(pre.threads[0], desc_b) is Ok,
        ({
            let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
            &&& (forall|line: int, k: int|
                wgmma_desc::coordinate(64, line, k) ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wa,
                    true,
                    line,
                    k,
                ))
            &&& (forall|line: int, k: int|
                wgmma_desc::coordinate(n_dim as int, line, k) ==> #[trigger] wgmma_half_elem_ok(
                    l,
                    inp,
                    place,
                    ctx0,
                    plan,
                    pre,
                    g,
                    ks,
                    wb,
                    false,
                    line,
                    k,
                ))
        }),
    ensures
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < n_dim as int ==> #[trigger] wgmma_cell_ready(
                l,
                svc,
                c,
                place,
                pre,
                plan.acc_regs@,
                desc_a,
                desc_b,
                n_dim,
                row,
                col,
            ),
{
    hide(contraction_exact_real);
    let wa = spec_current_rd(pre.threads[0], desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[0], desc_b)->Ok_0;
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < n_dim as int implies #[trigger] wgmma_cell_ready(
        l,
        svc,
        c,
        place,
        pre,
        plan.acc_regs@,
        desc_a,
        desc_b,
        n_dim,
        row,
        col,
    ) by {
        let (lt, ai) = wg::d_slot(row, col);
        assert(0 <= lt < 128 && 0 <= ai < (n_dim / 2) as int);
        let _ = pre.threads[lt];
        assert forall|k: int| 0 <= k < 16 implies #[trigger] wgmma_half_elem_ok(
            l,
            inp,
            place,
            ctx0,
            plan,
            pre,
            g,
            ks,
            wa,
            true,
            row,
            k,
        ) by {
            assert(wgmma_desc::coordinate(64, row, k));
        }
        assert forall|k: int| 0 <= k < 16 implies #[trigger] wgmma_half_elem_ok(
            l,
            inp,
            place,
            ctx0,
            plan,
            pre,
            g,
            ks,
            wb,
            false,
            col,
            k,
        ) by {
            assert(wgmma_desc::coordinate(n_dim as int, col, k));
        }
        lemma_wgmma_issue_cell_ready(
            s,
            l,
            inp,
            svc,
            c,
            place,
            ctx0,
            members,
            plan,
            num_iters,
            pre,
            g,
            ks,
            n_dim,
            k_steps,
            desc_a,
            desc_b,
            spc,
            row,
            col,
        );
    }
}

/// Constructive existence of a `cta_step_warpgroup` step at `step_pcs[ks]`.
pub proof fn lemma_wgmma_step_issue_exists(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    ks: int,
) -> (post: CtaState)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        plan.kind is WgmmaSs,
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                pre,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, pre, g)
            &&& match (plan.kind, &plan.compute) {
                (PipelineKind::WgmmaSs { k_steps, .. }, ComputeSites::Wgmma { step_pcs, .. }) => {
                    &&& 0 <= ks < k_steps as int
                    &&& pre.pending_wgmmas.len() == ks as nat
                    &&& (forall|t: int|
                        0 <= t < 128 ==> (#[trigger] pre.threads[t]).pc == step_pcs@[ks] as nat)
                },
                _ => false,
            }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
            let place = (svc.placements)(c);
            let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
            let spc = match &plan.compute {
                ComputeSites::Wgmma { step_pcs, .. } => step_pcs@[ks],
                _ => 0usize,
            };
            &&& cta_step_warpgroup(l, svc, c, place, lines, pre, post, 0, spc as nat)
            &&& pipe_common_inv(
                s,
                l,
                inp,
                base,
                place,
                lines,
                members,
                mem,
                plan,
                num_iters,
                post,
                g,
            )
            &&& wgmma_extra_inv(l, inp, place, members[0], plan, num_iters, post, g)
        }),
{
    hide(contraction_exact_real);
    hide(general_wgmma_row);
    hide(general_wgmma_half_addr);
    hide(smem_halves);
    hide(general_wgmma_tile_readable);
    let lines = kernel_lines(p);
    let members = cta_members(l, grid_contexts(l, inp, base, choices), c);
    let place = (svc.placements)(c);
    let ctx0 = members[0];
    let num_iters = (plan.cs.k_dim.eval(inp) / (plan.rl.tile_k as int)) as nat;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    reveal(PipelinePlan::compute_valid);
    reveal(PipelinePlan::sites_valid);
    reveal(PipelinePlan::geo_valid);
    let (n_dim, k_steps, spc) = match (plan.kind, &plan.compute) {
        (PipelineKind::WgmmaSs { n_dim, k_steps }, ComputeSites::Wgmma { step_pcs, .. }) => (
            n_dim,
            k_steps,
            step_pcs@[ks],
        ),
        _ => (0u32, 0u32, 0usize),
    };
    assert(plan.wait_full_pc + 1 < spc && spc < col_advance_pc(plan) && spc < lines.len()) by {
        reveal(wgmma_pcs_sorted);
        match &plan.compute {
            ComputeSites::Wgmma { step_pcs, .. } => {
                let _ = step_pcs@[0];
                let _ = step_pcs@[(k_steps - 1) as int];
            },
            _ => {},
        }
    }
    let (desc_a, desc_b) = match lines[spc as int] {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, desc_b, .. } } => (
            desc_a,
            desc_b,
        ),
        _ => (Reg64 { id: 0 }, Reg64 { id: 0 }),
    };
    assert(cta_state_shapes(pre, 128) && g.phase == 1 && g.k_col < num_iters && tma_active_done(
        g.ta,
    ) && pre.wgmma_seen_fence[0] && pre.wgmma_unfenced_f[0] == Set::<u32>::empty() && (forall|
        t: int,
    |
        0 <= t < 128 ==> g.t_iter[t] == g.k_col) && (forall|t: int|
        0 <= t < 128 ==> #[trigger] pre.wg_branch_history[t] == pre.wg_branch_history[0])) by {
        reveal(pipe_ghost_ok);
        reveal(wgmma_extra_inv);
        reveal(pipe_phase1_ok);
        reveal(wgmma_pcs_sorted);
        let _ = pre.threads[0];
        assert(plan.loop_br_pc < spc && spc < plan.loop_back_pc && plan.loop_back_pc
            < plan.loop_exit_pc);
        assert forall|t: int| 0 <= t < 128 implies g.t_iter[t] == g.k_col by {
            let _ = pre.threads[t];
        }
        assert forall|t: int| 0 <= t < 128 implies #[trigger] pre.wg_branch_history[t]
            == pre.wg_branch_history[0] by {
            let _ = pre.threads[t];
            assert(g.t_iter[t] == g.k_col && g.t_iter[0] == g.k_col);
        }
    }
    lemma_wgmma_tile_readable_one(
        s,
        p,
        l,
        inp,
        base,
        mem,
        choices,
        svc,
        plan,
        c,
        pre,
        g,
        ks,
        desc_a,
        true,
    );
    lemma_wgmma_tile_readable_one(
        s,
        p,
        l,
        inp,
        base,
        mem,
        choices,
        svc,
        plan,
        c,
        pre,
        g,
        ks,
        desc_b,
        false,
    );
    let d_regs = plan.acc_regs@;
    assert forall|i: int, j: int| 0 <= i < j < d_regs.len() implies (#[trigger] d_regs[i]).id != (
    #[trigger] d_regs[j]).id by {
        reveal(acc_regs_distinct);
    }
    assert forall|t: int, i: int| 0 <= t < 128 && 0 <= i < d_regs.len() implies (
    #[trigger] d_regs[i]).id < (#[trigger] pre.threads[t]).f.len() by {
        reveal(pipe_ghost_ok);
        let _ = pre.threads[t];
        lemma_agrees_shapes(
            &plan.sym_at@[spc as int],
            s,
            l,
            inp,
            place,
            members[t],
            thread_eval_ctx(l, inp, plan, g, t),
            pre.threads[t],
            IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal },
        );
    }
    assert forall|pi: int|
        0 <= pi < pre.pending_wgmmas.len() && (#[trigger] pre.pending_wgmmas[pi]).warpgroup
            == 0nat implies pre.pending_wgmmas[pi].n_dim == n_dim by {
        reveal(wgmma_extra_inv);
        assert(wgmma_pending_entry_ok(
            l,
            inp,
            place,
            ctx0,
            plan,
            g,
            n_dim,
            k_steps,
            false,
            pre,
            pi,
        ));
    }
    let stp = (g.k_col * (k_steps as nat) + (ks as nat)) as nat;
    assert(stp < plan.err.steps_max) by {
        let k_total = plan.cs.k_dim.eval(inp);
        lemma_fundamental_div_mod(k_total, plan.rl.tile_k as int);
        assert(16 * (plan.err.steps_max as int) == plan.cs.k_dim.max_val() as int);
        assert(0 <= k_total && k_total <= plan.cs.k_dim.max_val() as int) by {
            reveal(binding);
        }
        assert(0 <= k_total / (plan.rl.tile_k as int) && num_iters as int == k_total / (
        plan.rl.tile_k as int));
        assert(16 * (stp as int) < 16 * (plan.err.steps_max as int)) by (nonlinear_arith)
            requires
                0 <= g.k_col < (k_total / (plan.rl.tile_k as int)),
                plan.rl.tile_k > 0 && plan.rl.tile_k as int == 16 * (k_steps as int),
                k_total == (plan.rl.tile_k as int) * (k_total / (plan.rl.tile_k as int)) + (k_total
                    % (plan.rl.tile_k as int)),
                0 <= k_total % (plan.rl.tile_k as int),
                k_total <= 16 * (plan.err.steps_max as int),
                stp == g.k_col * (k_steps as nat) + (ks as nat),
                0 <= ks < k_steps,
        ;
    }
    assert(g.t_iter.len() == 128 && g.acc_words.len() == 128 && g.acc_ideals.len() == 128
        && g.acc_steps.len() == 128 && forall|lt: int|
        0 <= lt < 128 ==> {
            &&& (#[trigger] pre.threads[lt]).pc == spc as nat && g.t_iter[lt] == g.k_col
            &&& g.acc_words[lt].len() == (n_dim / 2) as nat
            &&& g.acc_ideals[lt].len() == (n_dim / 2) as nat
            &&& g.acc_steps[lt].len() == (n_dim / 2) as nat
            &&& plan.sym_at@[spc as int].agrees(
                s,
                l,
                inp,
                place,
                members[lt],
                thread_eval_ctx(l, inp, plan, g, lt),
                pre.threads[lt],
                IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
            )
            &&& (forall|ai: int|
                0 <= ai < (n_dim / 2) as int ==> #[trigger] acc_elem_ok(plan, inp, ctx0, g, lt, ai))
        }) by {
        reveal(pipe_ghost_ok);
        assert forall|lt: int| 0 <= lt < 128 implies {
            &&& (#[trigger] pre.threads[lt]).pc == spc as nat && g.t_iter[lt] == g.k_col
            &&& g.acc_words[lt].len() == (n_dim / 2) as nat
            &&& g.acc_ideals[lt].len() == (n_dim / 2) as nat
            &&& g.acc_steps[lt].len() == (n_dim / 2) as nat
            &&& plan.sym_at@[spc as int].agrees(
                s,
                l,
                inp,
                place,
                members[lt],
                thread_eval_ctx(l, inp, plan, g, lt),
                pre.threads[lt],
                IdealValues { regs: pre.ideal_regs[lt], words: pre.global_ideal },
            )
            &&& (forall|ai: int|
                0 <= ai < (n_dim / 2) as int ==> #[trigger] acc_elem_ok(plan, inp, ctx0, g, lt, ai))
        } by {
            let _ = pre.threads[lt];
        }
    }
    lemma_wgmma_issue_all_ready(
        s,
        l,
        inp,
        svc,
        c,
        place,
        ctx0,
        members,
        plan,
        num_iters,
        pre,
        g,
        ks,
        n_dim,
        k_steps,
        desc_a,
        desc_b,
        spc,
    );
    let post = lemma_wgmma_issue_pack(
        l,
        svc,
        c,
        place,
        lines,
        pre,
        spc as nat,
        d_regs,
        desc_a,
        desc_b,
        n_dim,
    );
    lemma_wgmma_step_issue_post(s, p, l, inp, base, mem, choices, svc, plan, c, pre, post, g, ks);
    post
}

} // verus!
