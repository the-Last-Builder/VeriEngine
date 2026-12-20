//! Pure TMA G2S swizzle bijection, pending-load fact extraction, and input/output
//! `global_ideal` disjointness helpers (`<= 6` args/fn).
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::producer_frame::pcs_facts::lemma_wg_pcs_order;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::tma_helpers::*;
use crate::tiled::contraction_eval::ContractionSpec;
use crate::tiled::pipeline::ring_layout::slot_laps_done;
use crate::tiled::pipeline_ring::lemma_tma_swizzle_involution;
use verikernel_model::effects::element;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::launch::SwizzleKind;
use verikernel_model::operational::spec_bytes_initialized;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::{buffer_dtype_at, readable_buffer};
use verimath_model::opspec::semantics::buffer_shape;
use verimath_model::opspec::tensor::{inside, offset, size, Shape};
use verimath_model::opspec::Storage;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Range bound for `xor_bits(a, b, bits)` (`bits in 1..=3`).
proof fn lemma_xor_bits_bound(a: int, b: int, bits: nat)
    requires
        1 <= bits <= 3,
        0 <= a && 0 <= b,
    ensures
        0 <= xor_bits(a, b, bits) < (if bits == 1 {
            2int
        } else if bits == 2 {
            4int
        } else {
            8int
        }),
{
    reveal_with_fuel(xor_bits, 4);
}

/// Swizzled 16B chunk stays inside the same 128B row `[8 * row, 8 * (row + 1))`.
proof fn lemma_swizzle_chunk_in_row(sw: SwizzleKind, chunk: int, row: int) -> (nc: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        chunk >= 0,
        row == chunk / 8,
    ensures
        8 * row <= nc < 8 * (row + 1),
        forall|off: int|
            0 <= off < 16 ==> #[trigger] tma_swizzle_addr(16 * chunk + off, sw) == 16 * nc + off,
{
    lemma_fundamental_div_mod(chunk, 8);
    lemma_mod_bound(chunk, 8);
    let nc: int = match sw {
        SwizzleKind::Linear => chunk,
        SwizzleKind::Xor32B => {
            lemma_xor_bits_bound(chunk % 2, row % 2, 1);
            lemma_fundamental_div_mod(chunk, 2);
            lemma_mod_bound(chunk, 2);
            (chunk / 2) * 2 + xor_bits(chunk % 2, row % 2, 1)
        },
        SwizzleKind::Xor64B => {
            lemma_xor_bits_bound(chunk % 4, row % 4, 2);
            lemma_fundamental_div_mod(chunk, 4);
            lemma_mod_bound(chunk, 4);
            (chunk / 4) * 4 + xor_bits(chunk % 4, row % 4, 2)
        },
        SwizzleKind::Xor128B => {
            lemma_xor_bits_bound(chunk % 8, row % 8, 3);
            (chunk / 8) * 8 + xor_bits(chunk % 8, row % 8, 3)
        },
        SwizzleKind::Pad16B => chunk,
    };
    assert forall|off: int| 0 <= off < 16 implies #[trigger] tma_swizzle_addr(16 * chunk + off, sw)
        == 16 * nc + off by {
        lemma_fundamental_div_mod_converse(16 * chunk + off, 16, chunk, off);
        lemma_div_denominator(16 * chunk + off, 16, 8);
    };
    nc
}

/// Any 128B-aligned interval `[base, base + len)` with `len % 128 == 0` is strictly
/// closed under `tma_swizzle_addr` (`Linear | Xor32B | Xor64B | Xor128B`), preserving
/// byte-within-16B offset, 2B pair contiguity, and involution.
pub proof fn lemma_tma_swizzle_block128_bijection(sw: SwizzleKind, base: int, len: int, x: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base >= 0 && base % 128 == 0,
        len > 0 && len % 128 == 0,
        base <= x < base + len,
    ensures
        ({
            let y = tma_swizzle_addr(x, sw);
            &&& base <= y < base + len
            &&& y % 16 == x % 16
            &&& tma_swizzle_addr(y, sw) == x
            &&& (x % 2 == 0 ==> y % 2 == 0 && tma_swizzle_addr(x + 1, sw) == y + 1 && y + 2 <= base
                + len)
        }),
{
    lemma_tma_swizzle_involution(sw, x);
    let off = x % 16;
    let chunk = x / 16;
    let row = x / 128;
    lemma_fundamental_div_mod(x, 16);
    lemma_mod_bound(x, 16);
    lemma_fundamental_div_mod(x, 128);
    lemma_mod_bound(x, 128);
    lemma_div_denominator(x, 16, 8);
    lemma_fundamental_div_mod(base, 128);
    lemma_fundamental_div_mod(len, 128);
    assert(base <= 128 * row && 128 * (row + 1) <= base + len) by (nonlinear_arith)
        requires
            base == 128 * (base / 128),
            len == 128 * (len / 128),
            x == 128 * row + (x % 128),
            0 <= x % 128 < 128,
            base <= x < base + len,
    ;
    let nc = lemma_swizzle_chunk_in_row(sw, chunk, row);
    let y = tma_swizzle_addr(16 * chunk + off, sw);
    assert(y == 16 * nc + off);
    lemma_fundamental_div_mod_converse(y, 16, nc, off);
    if x % 2 == 0 {
        lemma_fundamental_div_mod(x, 2);
        assert(off == 2 * ((x / 2) - 8 * chunk));
        lemma_mod_multiples_basic((x / 2) - 8 * chunk, 2);
        assert(off % 2 == 0 && off + 1 < 16);
        let y1 = tma_swizzle_addr(16 * chunk + (off + 1), sw);
        assert(y1 == y + 1);
        lemma_fundamental_div_mod(off, 2);
        assert(y == 2 * (8 * nc + off / 2));
        lemma_mod_multiples_basic(8 * nc + off / 2, 2);
    }
}

/// Isolated static tensor-map, buffer, and tile-byte alignment facts for tile A or B.
pub(crate) proof fn lemma_g2s_static_facts(ctx: WgCtx, plan: WgPlan, is_a: bool)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        ({
            let lay = plan.layout;
            let map_id: u32 = if is_a {
                lay.a_map_id
            } else {
                lay.b_map_id
            };
            let rows: u32 = if is_a {
                lay.tile_m
            } else {
                lay.tile_n
            };
            let sw = if is_a {
                lay.swizzle_a
            } else {
                lay.swizzle_b
            };
            let buf = if is_a {
                lay.lhs_buf
            } else {
                lay.rhs_buf
            };
            let dim0: int = if is_a {
                lay.m_val as int
            } else {
                lay.n_val as int
            };
            let bytes: int = if is_a {
                lay.a_bytes as int
            } else {
                lay.b_bytes as int
            };
            let row_c: int = if is_a {
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int)
            } else {
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int)
            };
            &&& (map_id as int) < ctx.l.tensor_maps@.len()
            &&& ctx.l.tensor_maps@[map_id as int].buf_id == buf
            &&& ctx.l.tensor_maps@[map_id as int].swizzle == sw
            &&& ctx.l.tensor_maps@[map_id as int].box_dims@ == seq![lay.tile_k, rows]
            &&& ctx.l.tensor_maps@[map_id as int].elem_strides@ == seq![1u32, 1u32]
            &&& buf != lay.out_buf && readable_buffer(&ctx.s, buf as int)
            &&& buffer_dtype_at(&ctx.s, buf as int) == Storage::Bf16
            &&& buffer_shape(&ctx.s, &ctx.inp, buf as int) == seq![dim0, lay.k_val as int]
            &&& 0 <= row_c && row_c + (rows as int) <= dim0
            &&& bytes == 2 * (rows as int) * (lay.tile_k as int) && bytes % 128 == 0
            &&& !matches!(sw, SwizzleKind::Pad16B)
            &&& (tma_swizzle_align(sw) as int == 256 || tma_swizzle_align(sw) as int == 512
                || tma_swizzle_align(sw) as int == 1024)
            &&& (lay.a_bytes as int) + (lay.b_bytes as int) <= 1048575
            &&& lay.tile_k >= 16 && rows >= 32 && lay.stages >= 2
            &&& (lay.trips() as int) * (lay.tile_k as int) == lay.k_val as int
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(wg_layout_valid);
    reveal(ContractionSpec::valid);
    reveal(super::super::sym::WgEvalEnv::valid);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    let lay = plan.layout;
    let buf = if is_a {
        lay.lhs_buf
    } else {
        lay.rhs_buf
    };
    let dim0: int = if is_a {
        lay.m_val as int
    } else {
        lay.n_val as int
    };
    assert(buffer_shape(&ctx.s, &ctx.inp, buf as int) =~= seq![dim0, lay.k_val as int]);
    assert(ctx.s.effects.access@[buf as int] == verimath_model::opspec::Access::In);
    lemma_fundamental_div_mod(lay.k_val as int, lay.tile_k as int);
    assert((lay.trips() as int) * (lay.tile_k as int) == lay.k_val as int) by (nonlinear_arith)
        requires
            lay.tile_k > 0,
            lay.trips() == (lay.k_val as nat) / (lay.tile_k as nat),
            (lay.k_val as int) % (lay.tile_k as int) == 0,
            (lay.k_val as int) == (lay.tile_k as int) * ((lay.k_val as int) / (lay.tile_k as int))
                + ((lay.k_val as int) % (lay.tile_k as int)),
    ;
    assert(0 <= (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) && (
    ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + (lay.tile_m as int) <= lay.m_val as int
        && 0 <= (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) && (
    ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + (lay.tile_n as int) <= lay.n_val as int)
        by (nonlinear_arith)
        requires
            ctx.ctx0().coords.cta_y >= 0 && ctx.ctx0().coords.cta_x >= 0,
            lay.tile_m >= 64 && lay.tile_n >= 32,
            ((ctx.ctx0().coords.cta_y as int) + 1) * (lay.tile_m as int) <= lay.m_val as int,
            ((ctx.ctx0().coords.cta_x as int) + 1) * (lay.tile_n as int) <= lay.n_val as int,
    ;
    let rows: int = if is_a {
        lay.tile_m as int
    } else {
        lay.tile_n as int
    };
    let bytes: int = if is_a {
        lay.a_bytes as int
    } else {
        lay.b_bytes as int
    };
    let qr: int = if is_a {
        2 * (lay.cons_wgs as int)
    } else if rows == 32 {
        1int
    } else {
        2int
    };
    let qk: int = lay.k_steps as int;
    assert(bytes % 128 == 0) by {
        assert(bytes == 128 * (8 * qr * qk)) by (nonlinear_arith)
            requires
                bytes == 2 * rows * (lay.tile_k as int),
                rows == 32 * qr,
                lay.tile_k as int == 16 * qk,
        ;
        lemma_mod_multiples_basic(8 * qr * qk, 128);
    };
}

/// Isolated slot-address distinctness and 128B alignment for a single slot `si`.
proof fn lemma_g2s_slot_align(ctx: WgCtx, plan: WgPlan, si: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        si < plan.layout.stages as nat,
    ensures
        ({
            let lay = plan.layout;
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& sa != sb
            &&& sa >= 0 && sa % 128 == 0
            &&& sb >= 0 && sb % 128 == 0
        }),
{
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    assert(verikernel_model::launch::placement::general_admissible(&ctx.l, ctx.place())) by {
        reveal(WgCtx::wf);
    };
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    lemma_g2s_static_facts(ctx, plan, true);
    lemma_g2s_static_facts(ctx, plan, false);
    super::super::sym_eq::lemma_env_bounds(wg_eval_env(ctx, plan, 0, 0));
    let lay = plan.layout;
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let _ = (sa, sb);
    assert((si as int) * (lay.slot_stride as int) >= 0) by (nonlinear_arith)
        requires
            lay.slot_stride >= 0,
    ;
    assert(sa >= 0 && sb >= 0 && sa != sb);
    let swa = tma_swizzle_align(lay.swizzle_a) as int;
    let swb = tma_swizzle_align(lay.swizzle_b) as int;
    lemma_fundamental_div_mod(sa, swa);
    lemma_fundamental_div_mod(sb, swb);
    assert(sa == 128 * ((sa / swa) * (swa / 128)) && sb == 128 * ((sb / swb) * (swb / 128)))
        by (nonlinear_arith)
        requires
            sa == (sa / swa) * swa,
            sb == (sb / swb) * swb,
            swa == 256 || swa == 512 || swa == 1024,
            swb == 256 || swb == 512 || swb == 1024,
    ;
    lemma_mod_multiples_basic((sa / swa) * (swa / 128), 128);
    lemma_mod_multiples_basic((sb / swb) * (swb / 128), 128);
}

/// Extract slot index, tile selector (`is_a`), epoch, tensor map, and bounds for `pre.pending_loads[idx]`.
pub proof fn lemma_g2s_load_facts(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (nat, bool, nat))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
    ensures
        ({
            let (si, is_a, ep) = res;
            let lay = plan.layout;
            let stgs = lay.stages as nat;
            let ld = pre.pending_loads[idx];
            let k = ep * stgs + si;
            let rows: u32 = if is_a {
                lay.tile_m
            } else {
                lay.tile_n
            };
            let sw = if is_a {
                lay.swizzle_a
            } else {
                lay.swizzle_b
            };
            let buf = if is_a {
                lay.lhs_buf
            } else {
                lay.rhs_buf
            };
            let dim0: int = if is_a {
                lay.m_val as int
            } else {
                lay.n_val as int
            };
            let row_c: int = if is_a {
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int)
            } else {
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int)
            };
            &&& g.bar_done && si < stgs && k < lay.trips()
            &&& g.slots[si as int] is Filling
            &&& g.slots[si as int]->Filling_epoch == ep
            &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
            &&& ld.generation == ep && 0 < ld.remaining_bytes <= ld.total_bytes
            &&& (if is_a {
                g.slots[si as int]->Filling_a_issued && !g.slots[si as int]->Filling_a_done
                    && ld.map_id == lay.a_map_id && ld.smem_addr == lay.slot_a_addr(
                    &ctx.l,
                    ctx.place(),
                    si,
                ) && ld.total_bytes == lay.a_bytes as nat
            } else {
                g.slots[si as int]->Filling_b_issued && !g.slots[si as int]->Filling_b_done
                    && ld.map_id == lay.b_map_id && ld.smem_addr == lay.slot_b_addr(
                    &ctx.l,
                    ctx.place(),
                    si,
                ) && ld.total_bytes == lay.b_bytes as nat
            })
            &&& ld.coords == seq![(k as int) * (lay.tile_k as int), row_c]
            &&& (ld.map_id as int) < ctx.l.tensor_maps@.len()
            &&& ctx.l.tensor_maps@[ld.map_id as int].buf_id == buf
            &&& ctx.l.tensor_maps@[ld.map_id as int].swizzle == sw
            &&& ctx.l.tensor_maps@[ld.map_id as int].box_dims@ == seq![lay.tile_k, rows]
            &&& ctx.l.tensor_maps@[ld.map_id as int].elem_strides@ == seq![1u32, 1u32]
            &&& buf != lay.out_buf && readable_buffer(&ctx.s, buf as int)
            &&& buffer_dtype_at(&ctx.s, buf as int) == Storage::Bf16
            &&& buffer_shape(&ctx.s, &ctx.inp, buf as int) == seq![dim0, lay.k_val as int]
            &&& 0 <= (k as int) * (lay.tile_k as int)
            &&& (k as int) * (lay.tile_k as int) + (lay.tile_k as int) <= lay.k_val as int
            &&& 0 <= row_c && row_c + (rows as int) <= dim0
            &&& ld.smem_addr >= 0 && ld.smem_addr % 128 == 0
            &&& (ld.total_bytes as int) == 2 * (rows as int) * (lay.tile_k as int)
            &&& (ld.total_bytes as int) % 128 == 0
            &&& !matches!(sw, SwizzleKind::Pad16B)
            &&& (lay.a_bytes as int) + (lay.b_bytes as int) <= 1048575
            &&& lay.tile_k >= 16 && rows >= 32
        }),
{
    hide(buffer_shape);
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let ld = pre.pending_loads[idx];
    assert(g.bar_done && g.slots.len() == stgs) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
        reveal(wg_slots_inv);
    };
    let si = choose|si: nat|
        #![trigger g.slots[si as int]]
        si < stgs && match g.slots[si as int] {
            SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                let k = epoch * stgs + si;
                &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                    == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                    == lay.a_bytes as nat && ld.coords == seq![
                    (k as int) * (lay.tile_k as int),
                    (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                    == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                    == lay.b_bytes as nat && ld.coords == seq![
                    (k as int) * (lay.tile_k as int),
                    (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                ]))
            },
            _ => false,
        };
    assert(si < stgs && match g.slots[si as int] {
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
            let k = epoch * stgs + si;
            &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
            &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
            &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes == lay.a_bytes as nat
                && ld.coords == seq![
                (k as int) * (lay.tile_k as int),
                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
            ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes == lay.b_bytes as nat
                && ld.coords == seq![
                (k as int) * (lay.tile_k as int),
                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
            ]))
        },
        _ => false,
    }) by {
        reveal(wg_cta_inv);
        reveal(wg_slots_inv);
    };
    lemma_g2s_slot_align(ctx, plan, si);
    let is_a = ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si);
    lemma_g2s_static_facts(ctx, plan, is_a);
    let (ep, tx_funded) = match g.slots[si as int] {
        SlotPhase::Filling { epoch, tx_funded, .. } => (epoch, tx_funded),
        _ => (0nat, false),
    };
    let k = ep * stgs + si;
    assert(k < lay.trips()) by {
        let issued = wg_prod_issued_k(plan.pcs, g, pre, 0);
        assert(issued <= lay.trips()) by {
            reveal(wg_cta_inv);
            reveal(wg_prod_inv);
            let _ = pre.threads[0];
        };
        assert(slot_laps_done(issued, stgs, si) == (if tx_funded {
            ep + 1
        } else {
            ep
        }) && (!tx_funded ==> g.prod_iter[0] < lay.trips() && si == g.prod_iter[0] % stgs && (
        pre.threads[0].pc == plan.pcs.prod_tma_b_pc || pre.threads[0].pc == plan.pcs.prod_tx_pc)))
            by {
            reveal(wg_cta_inv);
            reveal(wg_slots_inv);
            let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        };
        if !tx_funded {
            lemma_fundamental_div_mod(issued as int, stgs as int);
            lemma_mod_bound(issued as int, stgs as int);
            assert(issued == g.prod_iter[0] && issued < lay.trips() && si == issued % stgs);
            if issued > si {
                let q = issued / stgs;
                assert((issued - 1 - si) as int == (stgs as int) * (q - 1) + ((stgs as int) - 1))
                    by (nonlinear_arith)
                    requires
                        issued == stgs * q + si,
                        issued > si,
                        stgs >= 2,
                ;
                lemma_fundamental_div_mod_converse(
                    (issued - 1 - si) as int,
                    stgs as int,
                    (q - 1) as int,
                    (stgs - 1) as int,
                );
                assert(ep == q);
            } else {
                assert(issued == si && ep == 0);
            }
        } else {
            assert(slot_laps_done(issued, stgs, si) == ep + 1 && issued > si);
            lemma_fundamental_div_mod((issued - 1 - si) as int, stgs as int);
            lemma_mod_bound((issued - 1 - si) as int, stgs as int);
            assert(k < issued) by (nonlinear_arith)
                requires
                    issued > si,
                    ((issued - 1 - si) as int) == (stgs as int) * (ep as int) + (((issued - 1
                        - si) as int) % (stgs as int)),
                    0 <= ((issued - 1 - si) as int) % (stgs as int),
                    k == ep * stgs + si,
            ;
        }
    };
    assert((k as int) * (lay.tile_k as int) + (lay.tile_k as int) <= lay.k_val as int)
        by (nonlinear_arith)
        requires
            0 <= (k as int) < (lay.trips() as int),
            (lay.trips() as int) * (lay.tile_k as int) == lay.k_val as int,
            lay.tile_k >= 16,
    ;
    (si, is_a, ep)
}

/// Any address in `st.global_ideal` corresponds to an in-bounds `out_buf` cell `[0..m_val, 0..n_val]`.
proof fn lemma_global_ideal_in_out_buf(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    ga: int,
) -> (res: (int, int))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        st.global_ideal.dom().contains(ga),
    ensures
        ({
            let lay = plan.layout;
            let (orow, ocol) = res;
            &&& 0 <= orow < lay.m_val as int && 0 <= ocol < lay.n_val as int
            &&& ga == cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), lay.out_buf, seq![orow, ocol])
        }),
{
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    reveal(wg_cta_inv);
    reveal(wg_epi_inv);
    reveal(super::super::sym::WgEvalEnv::valid);
    let lay = plan.layout;
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => {
            let (ct, k) = choose|ct: int, k: nat|
                0 <= ct < lay.cons_threads() && k < g.epi.stores_done[ct] && ga == cell_address(
                    &ctx.s,
                    &ctx.inp,
                    ctx.ctx0(),
                    lay.out_buf,
                    seq![
                        wg_cell_coord(ctx, plan, ct, k as int).0,
                        wg_cell_coord(ctx, plan, ct, k as int).1,
                    ],
                );
            let _ = g.epi.stores_done[ct];
            let (r, c) = wg_cell_coord(ctx, plan, ct, k as int);
            let (cwg, lt) = (ct / 128, ct % 128);
            let (dr, dc) = wg::d_coord(lt, k as int);
            lemma_fundamental_div_mod(ct, 128);
            lemma_mod_bound(ct, 128);
            assert(0 <= cwg < lay.cons_wgs as int && 0 <= dr < 64 && 0 <= dc < lay.tile_n as int)
                by (nonlinear_arith)
                requires
                    0 <= ct < (lay.cons_wgs as int) * 128,
                    ct == 128 * cwg + lt,
                    0 <= lt < 128,
                    0 <= (k as int) < (lay.tile_n as int) / 2,
                    lay.tile_n == 32 || lay.tile_n == 64,
                    dr == (lt / 32) * 16 + ((lt % 32) / 4) + 8 * (((k as int) % 4) / 2),
                    dc == 2 * ((lt % 32) % 4) + ((k as int) % 2) + 8 * ((k as int) / 4),
            ;
            assert(0 <= r < lay.m_val as int && 0 <= c < lay.n_val as int) by (nonlinear_arith)
                requires
                    r == (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + cwg * 64 + dr,
                    c == (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + dc,
                    0 <= cwg < lay.cons_wgs as int,
                    0 <= dr < 64,
                    0 <= dc < lay.tile_n as int,
                    lay.tile_m == 64 * lay.cons_wgs,
                    ((ctx.ctx0().coords.cta_y as int) + 1) * (lay.tile_m as int)
                        <= lay.m_val as int,
                    ((ctx.ctx0().coords.cta_x as int) + 1) * (lay.tile_n as int)
                        <= lay.n_val as int,
            ;
            (r, c)
        },
        WgEpiloguePlan::TmaStoreS2g { .. } => {
            let (rl, cl) = choose|rl: int, cl: int|
                0 <= rl < (lay.tile_m as int) && 0 <= cl < (lay.tile_n as int) && ga
                    == wg_out_cell_addr(ctx, plan, rl, cl);
            let r = (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + rl;
            let c = (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + cl;
            assert(0 <= r < lay.m_val as int && 0 <= c < lay.n_val as int) by (nonlinear_arith)
                requires
                    r == (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int) + rl,
                    c == (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int) + cl,
                    ctx.ctx0().coords.cta_y >= 0,
                    ctx.ctx0().coords.cta_x >= 0,
                    0 <= rl < lay.tile_m as int,
                    0 <= cl < lay.tile_n as int,
                    ((ctx.ctx0().coords.cta_y as int) + 1) * (lay.tile_m as int)
                        <= lay.m_val as int,
                    ((ctx.ctx0().coords.cta_x as int) + 1) * (lay.tile_n as int)
                        <= lay.n_val as int,
            ;
            (r, c)
        },
    }
}

/// Any in-bounds input cell of `lhs_buf` or `rhs_buf` is strictly disjoint from
/// `st.global_ideal` (which only holds `out_buf` cells), so `cell_ideal_value`
/// reduces to the initial memory point cut.
pub proof fn lemma_buf_disjoint_from_global_ideal(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    buf: u32,
    pos: Shape,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        buf == plan.layout.lhs_buf || buf == plan.layout.rhs_buf,
        inside(buffer_shape(&ctx.s, &ctx.inp, buf as int), pos),
    ensures
        ({
            let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos);
            &&& !st.global_ideal.dom().contains(ga)
            &&& cell_ideal_value(&ctx.s, &ctx.inp, ctx.ctx0(), ctx.mem, st.global_ideal, buf, pos)
                == Cut::point(Storage::Bf16.decode(element::load(Storage::Bf16, ctx.mem, ga)))
            &&& spec_bytes_initialized(ctx.mem, ga, 2)
            &&& 0 <= ga && ga + 2 <= 18446744073709551616
        }),
{
    lemma_wg_n_threads(ctx, plan);
    lemma_wg_plan_env_valid(ctx, plan, 0, 0);
    reveal(WgCtx::wf);
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(wg_layout_valid);
    reveal(ContractionSpec::valid);
    reveal(binding);
    let lay = plan.layout;
    let sh = buffer_shape(&ctx.s, &ctx.inp, buf as int);
    let ga = cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos);
    assert(cell(&ctx.s, &ctx.inp, buf, pos) && readable_buffer(&ctx.s, buf as int));
    assert(buffer_interval(&ctx.s, &ctx.l, &ctx.inp, ctx.base, buf));
    assert(buffer_interval(&ctx.s, &ctx.l, &ctx.inp, ctx.base, lay.out_buf));
    assert(ctx.ctx0().params_u64 == ctx.base.params_u64);
    assert(cell_address(&ctx.s, &ctx.inp, ctx.ctx0(), buf, pos) == cell_address(
        &ctx.s,
        &ctx.inp,
        ctx.base,
        buf,
        pos,
    ));
    let off_in = offset(sh, pos);
    assert(0 <= off_in < size(sh) as int) by {
        assert(sh =~= seq![
            if buf == lay.lhs_buf {
                lay.m_val as int
            } else {
                lay.n_val as int
            },
            lay.k_val as int,
        ]);
        assert(sh =~= seq![sh[0], sh[1]] && pos =~= seq![pos[0], pos[1]]);
        lemma_offset_2d(sh[0], sh[1], pos[0], pos[1]);
        reveal_with_fuel(size, 3);
        assert(sh.skip(1) =~= seq![sh[1]] && sh.skip(1).skip(1) =~= Seq::<int>::empty());
        assert(size(sh) == (sh[0] as nat) * (sh[1] as nat)) by (nonlinear_arith)
            requires
                size(sh) == (sh[0] as nat) * ((sh[1] as nat) * 1nat),
        ;
        assert(0 <= pos[0] * sh[1] + pos[1] < sh[0] * sh[1]) by (nonlinear_arith)
            requires
                0 <= pos[0] < sh[0],
                0 <= pos[1] < sh[1],
        ;
    };
    assert((ctx.ctx0().params_u64[buf] as int) <= ga && ga + 2 <= buffer_end(
        &ctx.s,
        &ctx.inp,
        ctx.ctx0(),
        buf,
    ));
    assert(!st.global_ideal.dom().contains(ga)) by {
        if st.global_ideal.dom().contains(ga) {
            let (orow, ocol) = lemma_global_ideal_in_out_buf(ctx, plan, st, g, ga);
            let out_sh = buffer_shape(&ctx.s, &ctx.inp, lay.out_buf as int);
            assert(out_sh =~= seq![lay.m_val as int, lay.n_val as int]);
            lemma_offset_2d(lay.m_val as int, lay.n_val as int, orow, ocol);
            reveal_with_fuel(size, 3);
            assert(out_sh.skip(1) =~= seq![lay.n_val as int] && out_sh.skip(1).skip(1) =~= Seq::<
                int,
            >::empty());
            assert(size(out_sh) == (lay.m_val as nat) * (lay.n_val as nat)) by (nonlinear_arith)
                requires
                    size(out_sh) == (lay.m_val as nat) * ((lay.n_val as nat) * 1nat),
            ;
            assert(0 <= orow * (lay.n_val as int) + ocol < (lay.m_val as int) * (lay.n_val as int))
                by (nonlinear_arith)
                requires
                    0 <= orow < lay.m_val as int,
                    0 <= ocol < lay.n_val as int,
            ;
            let _ = (ctx.base.params_u64[buf], ctx.base.params_u64[lay.out_buf]);
            assert(false);
        }
    };
}

} // verus!
