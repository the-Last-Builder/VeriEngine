//! Verified structural equality, subsumption, and lightweight register-frame
//! arithmetic helpers for `WgSymU32` / `WgSymFile` (`<= 12` pfs, `< 1s` SMT).
use super::sym::*;
use crate::swizzle::*;
use crate::tiled::pipeline::sym_arith::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::launch::SwizzleKind;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Structural equality on `SwizzleKind`.
pub fn swizzle_eq(a: SwizzleKind, b: SwizzleKind) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (SwizzleKind::Linear, SwizzleKind::Linear)
            | (SwizzleKind::Pad16B, SwizzleKind::Pad16B)
            | (SwizzleKind::Xor32B, SwizzleKind::Xor32B)
            | (SwizzleKind::Xor64B, SwizzleKind::Xor64B)
            | (SwizzleKind::Xor128B, SwizzleKind::Xor128B)
    )
}

/// Structural equality on `WgSymU32`.
pub fn sym_u32_eq(a: WgSymU32, b: WgSymU32) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (WgSymU32::Unknown, WgSymU32::Unknown)
        | (WgSymU32::TidX, WgSymU32::TidX)
        | (WgSymU32::LaneId, WgSymU32::LaneId)
        | (WgSymU32::CtaX, WgSymU32::CtaX)
        | (WgSymU32::CtaY, WgSymU32::CtaY)
        | (WgSymU32::WgId, WgSymU32::WgId)
        | (WgSymU32::ConsWg, WgSymU32::ConsWg)
        | (WgSymU32::WgTid, WgSymU32::WgTid)
        | (WgSymU32::WgWarp, WgSymU32::WgWarp)
        | (WgSymU32::QuadId, WgSymU32::QuadId)
        | (WgSymU32::LaneMod4, WgSymU32::LaneMod4)
        | (WgSymU32::PairCol, WgSymU32::PairCol)
        | (WgSymU32::LaneMod16, WgSymU32::LaneMod16)
        | (WgSymU32::LaneHi16, WgSymU32::LaneHi16)
        | (WgSymU32::MBase, WgSymU32::MBase)
        | (WgSymU32::NBase, WgSymU32::NBase)
        | (WgSymU32::WgMOff, WgSymU32::WgMOff)
        | (WgSymU32::WgMBase, WgSymU32::WgMBase)
        | (WgSymU32::AWgOff, WgSymU32::AWgOff)
        | (WgSymU32::LocalRow, WgSymU32::LocalRow)
        | (WgSymU32::WarpStRow, WgSymU32::WarpStRow)
        | (WgSymU32::StRow, WgSymU32::StRow)
        | (WgSymU32::LoopK, WgSymU32::LoopK)
        | (WgSymU32::LoopKNext, WgSymU32::LoopKNext)
        | (WgSymU32::RingSlot, WgSymU32::RingSlot)
        | (WgSymU32::RingSlotOff8, WgSymU32::RingSlotOff8)
        | (WgSymU32::RingSlotPlus1, WgSymU32::RingSlotPlus1)
        | (WgSymU32::RingSlotAdv, WgSymU32::RingSlotAdv)
        | (WgSymU32::RingParity, WgSymU32::RingParity)
        | (WgSymU32::RingParityFlip, WgSymU32::RingParityFlip)
        | (WgSymU32::RingParityAdv, WgSymU32::RingParityAdv) => true,
        (WgSymU32::Const(x), WgSymU32::Const(y))
        | (WgSymU32::LaneColBytes(x), WgSymU32::LaneColBytes(y))
        | (WgSymU32::GlobalRow(x), WgSymU32::GlobalRow(y))
        | (WgSymU32::GlobalCol(x), WgSymU32::GlobalCol(y))
        | (WgSymU32::EpiLinOff(x), WgSymU32::EpiLinOff(y))
        | (WgSymU32::EpiSwzShr7(x), WgSymU32::EpiSwzShr7(y)) => x == y,
        (
            WgSymU32::FlatOut { row_off: r1, col_off: c1 },
            WgSymU32::FlatOut { row_off: r2, col_off: c2 },
        ) => r1 == r2 && c1 == c2,
        (
            WgSymU32::EpiSwzMask { col_off: c1, mask: m1 },
            WgSymU32::EpiSwzMask { col_off: c2, mask: m2 },
        ) => c1 == c2 && m1 == m2,
        (
            WgSymU32::EpiSwzShift { col_off: c1, swizzle: s1 },
            WgSymU32::EpiSwzShift { col_off: c2, swizzle: s2 },
        )
        | (
            WgSymU32::EpiSwzOff { col_off: c1, swizzle: s1 },
            WgSymU32::EpiSwzOff { col_off: c2, swizzle: s2 },
        )
        | (
            WgSymU32::EpiSwzAddr { col_off: c1, swizzle: s1 },
            WgSymU32::EpiSwzAddr { col_off: c2, swizzle: s2 },
        ) => c1 == c2 && swizzle_eq(s1, s2),
        (WgSymU32::GmmaAddrShr4 { is_b: x }, WgSymU32::GmmaAddrShr4 { is_b: y })
        | (WgSymU32::GmmaAddrLo14 { is_b: x }, WgSymU32::GmmaAddrLo14 { is_b: y }) => x == y,
        (
            WgSymU32::PackedBf16 { lo_acc: l1, hi_acc: h1 },
            WgSymU32::PackedBf16 { lo_acc: l2, hi_acc: h2 },
        ) => l1 == l2 && h1 == h2,
        (
            WgSymU32::SmemAddr { region: r1, slot_stride: s1, wg_a_off: w1, const_off: c1 },
            WgSymU32::SmemAddr { region: r2, slot_stride: s2, wg_a_off: w2, const_off: c2 },
        ) => r1 == r2 && s1 == s2 && w1 == w2 && c1 == c2,
        _ => false,
    }
}

/// Structural equality on `WgSymU64`.
pub fn sym_u64_eq(a: WgSymU64, b: WgSymU64) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (WgSymU64::Unknown, WgSymU64::Unknown) | (WgSymU64::OutPtr, WgSymU64::OutPtr) => true,
        (WgSymU64::TensorMap(x), WgSymU64::TensorMap(y)) => x == y,
        (
            WgSymU64::ByteOff { row_off: r1, col_off: c1, elem_bytes: e1 },
            WgSymU64::ByteOff { row_off: r2, col_off: c2, elem_bytes: e2 },
        )
        | (
            WgSymU64::OutAddr { row_off: r1, col_off: c1, elem_bytes: e1 },
            WgSymU64::OutAddr { row_off: r2, col_off: c2, elem_bytes: e2 },
        ) => r1 == r2 && c1 == c2 && e1 == e2,
        (WgSymU64::GmmaDescLo { is_b: x }, WgSymU64::GmmaDescLo { is_b: y }) => x == y,
        (
            WgSymU64::GmmaDesc { is_b: b1, byte_delta: d1 },
            WgSymU64::GmmaDesc { is_b: b2, byte_delta: d2 },
        ) => b1 == b2 && d1 == d2,
        _ => false,
    }
}

/// Structural equality on `WgSymPred`.
pub fn sym_pred_eq(a: WgSymPred, b: WgSymPred) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (WgSymPred::Unknown, WgSymPred::Unknown)
            | (WgSymPred::IsLeader, WgSymPred::IsLeader)
            | (WgSymPred::IsProd, WgSymPred::IsProd)
            | (WgSymPred::IsConsLeader, WgSymPred::IsConsLeader)
            | (WgSymPred::KCond, WgSymPred::KCond)
            | (WgSymPred::WrapCond, WgSymPred::WrapCond)
            | (WgSymPred::WaitReady, WgSymPred::WaitReady)
    )
}

/// Executable subsumption check (`strong` refines `weak`).
pub fn exec_sym_subsumes(strong: &ExecWgSymFile, weak: &ExecWgSymFile) -> (ok: bool)
    ensures
        ok == wg_sym_subsumes(strong@, weak@),
{
    if strong.r.len() != weak.r.len() || strong.rd.len() != weak.rd.len() || strong.p.len()
        != weak.p.len() {
        return false;
    }
    let mut i = 0usize;
    while i < weak.r.len()
        invariant
            0 <= i <= weak.r@.len(),
            strong.r@.len() == weak.r@.len(),
            forall|j: int| 0 <= j < i ==> weak.r@[j] is Unknown || strong.r@[j] == weak.r@[j],
        decreases weak.r@.len() - i,
    {
        if !matches!(weak.r[i], WgSymU32::Unknown) && !sym_u32_eq(strong.r[i], weak.r[i]) {
            return false;
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < weak.rd.len()
        invariant
            0 <= j <= weak.rd@.len(),
            strong.rd@.len() == weak.rd@.len(),
            forall|m: int| 0 <= m < j ==> weak.rd@[m] is Unknown || strong.rd@[m] == weak.rd@[m],
        decreases weak.rd@.len() - j,
    {
        if !matches!(weak.rd[j], WgSymU64::Unknown) && !sym_u64_eq(strong.rd[j], weak.rd[j]) {
            return false;
        }
        j += 1;
    }
    let mut k = 0usize;
    while k < weak.p.len()
        invariant
            0 <= k <= weak.p@.len(),
            strong.p@.len() == weak.p@.len(),
            forall|m: int| 0 <= m < k ==> weak.p@[m] is Unknown || strong.p@[m] == weak.p@[m],
        decreases weak.p@.len() - k,
    {
        if !matches!(weak.p[k], WgSymPred::Unknown) && !sym_pred_eq(strong.p[k], weak.p[k]) {
            return false;
        }
        k += 1;
    }
    true
}

/// Pure coordinate/scalar bounds extracted from `WgEvalEnv::valid()` (zero `placement`).
pub proof fn lemma_env_coord_bounds(env: WgEvalEnv)
    requires
        env.valid(),
    ensures
        ({
            let lay = env.layout;
            &&& 1 <= lay.cons_wgs <= 16 && 2 <= lay.stages < 4096 && lay.tile_k >= 16
            &&& lay.num_threads == (1 + lay.cons_wgs) * 128 && lay.tile_m == 64 * lay.cons_wgs
            &&& (lay.tile_n == 32 || lay.tile_n == 64)
            &&& 0 <= env.tid() < (lay.num_threads as int) && env.lane() == env.tid() % 32
            &&& env.is_producer == (env.wg() == 0) && env.iter <= lay.trips()
            &&& (lay.k_val as int) + (lay.tile_k as int) < 4294967296
            &&& (lay.m_val as int) < 4294967296 && (lay.n_val as int) < 4294967296
            &&& (lay.m_val as int) * (lay.n_val as int) * (lay.elem_bytes() as int) < 4294967296
            &&& 0 <= (env.ctx.coords.cta_y as int) && ((env.ctx.coords.cta_y as int) + 1) * (
            lay.tile_m as int) <= (lay.m_val as int)
            &&& 0 <= (env.ctx.coords.cta_x as int) && ((env.ctx.coords.cta_x as int) + 1) * (
            lay.tile_n as int) <= (lay.n_val as int)
            &&& 2 * (lay.tile_m as int) * (lay.tile_n as int) >= 128
            &&& (env.epi_off as int) + 2 * (lay.tile_m as int) * (lay.tile_n as int) <= 1048576
            &&& 0 <= (env.cur_slot() as int) < (lay.stages as int)
            &&& 0 <= (env.cur_parity() as int) < 2
        }),
{
    reveal(WgEvalEnv::valid);
    lemma_mod_bound(env.iter as int, env.layout.stages as int);
    let (tm, tn) = (env.layout.tile_m as int, env.layout.tile_n as int);
    assert(2 * tm * tn >= 128) by (nonlinear_arith)
        requires
            tm >= 64,
            tn >= 32,
    ;
}

/// Pure scalar + shared-region bounds extracted from `WgEvalEnv::valid()`.
pub proof fn lemma_env_bounds(env: WgEvalEnv)
    requires
        env.valid(),
    ensures
        ({
            let lay = env.layout;
            let fb = region_base_addr(&env.l, env.place, lay.full_region);
            let eb = region_base_addr(&env.l, env.place, lay.empty_region);
            let ab = region_base_addr(&env.l, env.place, lay.arena_region);
            let fbytes = placement::general_binding(
                &env.l,
                env.place,
                lay.full_region,
            )->Some_0.bytes as int;
            let ebytes = placement::general_binding(
                &env.l,
                env.place,
                lay.empty_region,
            )->Some_0.bytes as int;
            let abytes = placement::general_binding(
                &env.l,
                env.place,
                lay.arena_region,
            )->Some_0.bytes as int;
            &&& 1 <= lay.cons_wgs <= 16 && 2 <= lay.stages < 4096 && lay.tile_k >= 16
            &&& lay.num_threads == (1 + lay.cons_wgs) * 128 && lay.tile_m == 64 * lay.cons_wgs
            &&& (lay.tile_n == 32 || lay.tile_n == 64)
            &&& 0 <= env.tid() < (lay.num_threads as int) && env.lane() == env.tid() % 32
            &&& env.is_producer == (env.wg() == 0) && env.iter <= lay.trips()
            &&& lay.full_region != lay.empty_region && lay.full_region != lay.arena_region
                && lay.empty_region != lay.arena_region
            &&& fb is Some && eb is Some && ab is Some
            &&& fb->Some_0 >= 0 && fb->Some_0 + fbytes <= 4294967296 && (lay.stages as int) * 8
                <= fbytes
            &&& eb->Some_0 >= 0 && eb->Some_0 + ebytes <= 4294967296 && (lay.stages as int) * 8
                <= ebytes
            &&& ab->Some_0 >= 0 && ab->Some_0 + abytes <= 4294967296 && abytes <= 1048576
            &&& (lay.stages as int) * (lay.slot_stride as int) <= abytes
            &&& (env.epi_off > 0 ==> (env.epi_off as int) + 2 * (lay.tile_m as int) * (
            lay.tile_n as int) <= abytes)
            &&& 2 * (lay.tile_m as int) * (lay.tile_n as int) >= 128
            &&& lay.a_off == 0 && (lay.a_bytes as int) >= 128 && (lay.a_bytes as int) <= (
            lay.b_off as int)
            &&& (lay.b_off as int) + 128 <= (lay.slot_stride as int)
            &&& (lay.swizzle_a is Xor32B || lay.swizzle_a is Xor64B || lay.swizzle_a is Xor128B)
            &&& (lay.swizzle_b is Xor32B || lay.swizzle_b is Xor64B || lay.swizzle_b is Xor128B)
            &&& 0 <= (env.cur_slot() as int) < (lay.stages as int)
        }),
{
    reveal(WgEvalEnv::valid);
    lemma_mod_bound(env.iter as int, env.layout.stages as int);
    let (tm, tn, tk, ab, bb) = (
        env.layout.tile_m as int,
        env.layout.tile_n as int,
        env.layout.tile_k as int,
        env.layout.a_bytes as int,
        env.layout.b_bytes as int,
    );
    assert(2 * tm * tn >= 128 && ab >= 128 && bb >= 128) by (nonlinear_arith)
        requires
            tm >= 64,
            tn >= 32,
            tk >= 16,
            ab == 2 * tm * tk,
            bb == 2 * tn * tk,
    ;
}

/// Shared bounds for arena slot, warpgroup A-offset, and GMMA shared address.
pub proof fn lemma_gmma_addr_bounds(env: WgEvalEnv)
    requires
        env.valid(),
    ensures
        ({
            let lay = env.layout;
            let slot = env.cur_slot() as int;
            let stride = lay.slot_stride as int;
            let ab = lay.a_bytes as int;
            let wga = lay.wg_a_bytes() as int;
            let abytes = placement::general_binding(
                &env.l,
                env.place,
                lay.arena_region,
            )->Some_0.bytes as int;
            let base = placement::general_binding(
                &env.l,
                env.place,
                lay.arena_region,
            )->Some_0.base as int;
            &&& (lay.cons_wgs as int) * wga == ab && 0 <= env.cons_wg() * wga <= ab
            &&& 0 <= slot * stride <= (lay.stages as int) * stride
            &&& slot * stride + (lay.b_off as int) + 128 <= (lay.stages as int) * stride
            &&& slot * stride + env.cons_wg() * wga + 128 <= abytes
            &&& 0 <= env.slot_gmma_addr(true) && env.slot_gmma_addr(true) + 128 <= 4294967296
            &&& 0 <= env.slot_gmma_addr(false) && env.slot_gmma_addr(false) + 128 <= 4294967296
            &&& env.slot_gmma_addr(true) % 128 == 0 && env.slot_gmma_addr(false) % 128 == 0
            &&& base <= env.slot_gmma_addr(true) && base <= env.slot_gmma_addr(false)
        }),
{
    reveal(WgEvalEnv::valid);
    let lay = env.layout;
    let (stgs, slot, stride, cwg, cwgs) = (
        lay.stages as int,
        env.cur_slot() as int,
        lay.slot_stride as int,
        env.cons_wg(),
        lay.cons_wgs as int,
    );
    let (tm, tn, tk, wga, ab, bb) = (
        lay.tile_m as int,
        lay.tile_n as int,
        lay.tile_k as int,
        lay.wg_a_bytes() as int,
        lay.a_bytes as int,
        lay.b_bytes as int,
    );
    let (aoff, boff) = (lay.a_off as int, lay.b_off as int);
    let abytes = placement::general_binding(
        &env.l,
        env.place,
        lay.arena_region,
    )->Some_0.bytes as int;
    let base = placement::general_binding(&env.l, env.place, lay.arena_region)->Some_0.base as int;
    assert(cwgs * wga == ab && wga >= 128 && bb >= 128) by (nonlinear_arith)
        requires
            tm == 64 * cwgs,
            ab == 2 * tm * tk,
            bb == 2 * tn * tk,
            wga == 64 * tk * 2,
            tk >= 16,
            tn >= 32,
    ;
    assert(0 <= cwg * wga <= ab && cwg * wga + wga <= ab) by (nonlinear_arith)
        requires
            0 <= cwg < cwgs,
            cwgs * wga == ab,
            wga >= 128,
    ;
    assert(0 <= slot * stride <= stgs * stride && slot * stride + stride <= stgs * stride)
        by (nonlinear_arith)
        requires
            0 <= slot < stgs,
            stride >= 128,
    ;
    assert(slot * stride + cwg * wga + 128 <= abytes && slot * stride + boff + 128 <= abytes)
        by (nonlinear_arith)
        requires
            slot * stride + stride <= stgs * stride,
            stgs * stride <= abytes,
            cwg * wga + wga <= ab,
            aoff + ab <= stride,
            boff + bb <= stride,
            wga >= 128,
            bb >= 128,
            aoff >= 0,
            boff >= 0,
    ;
    let (qb, qs, qa, qbo, qw) = (base / 128, stride / 128, aoff / 128, boff / 128, wga / 128);
    assert(base + slot * stride + boff == (qb + slot * qs + qbo) * 128 && base + slot * stride
        + aoff + cwg * wga == (qb + slot * qs + qa + cwg * qw) * 128) by (nonlinear_arith)
        requires
            base == qb * 128,
            stride == qs * 128,
            aoff == qa * 128,
            boff == qbo * 128,
            wga == qw * 128,
    ;
    lemma_mod_multiples_basic(qb + slot * qs + qbo, 128);
    lemma_mod_multiples_basic(qb + slot * qs + qa + cwg * qw, 128);
}

/// Bitmask equivalence for `u & 127`, `x & {1,3,7}`, and `sv << 6`.
pub proof fn lemma_shl6_and_mask_lt8(sv: int, x: u32, mask: u32)
    requires
        0 <= sv && 64 * sv < 4294967296,
    ensures
        spec_shl_b32(sv, 6) == 64 * sv,
        (x & 127u32) == (x % 128u32),
        (mask == 1u32 || mask == 3u32 || mask == 7u32) ==> (x & mask) < 8u32,
{
    reveal_with_fuel(spec_shl_iter, 8);
    lemma_small_mod((2 * sv) as nat, 4294967296nat);
    lemma_small_mod((4 * sv) as nat, 4294967296nat);
    lemma_small_mod((8 * sv) as nat, 4294967296nat);
    lemma_small_mod((16 * sv) as nat, 4294967296nat);
    lemma_small_mod((32 * sv) as nat, 4294967296nat);
    lemma_small_mod((64 * sv) as nat, 4294967296nat);
    assert((x & 127u32) == (x % 128u32)) by (bit_vector);
    assert((mask == 1u32 || mask == 3u32 || mask == 7u32) ==> (x & mask) < 8u32) by (bit_vector);
}

pub proof fn lemma_and_gmma_lo14(a: int)
    requires
        0 <= a < 4294967296,
    ensures
        spec_and_b32(a / 16, 0x3fffu32) == (a % 262144) / 16,
{
    lemma_and_b32((a / 16) as u32, 0x3fffu32);
    lemma_and_mask_props((a / 16) as u32);
    lemma_fundamental_div_mod(a, 16);
    lemma_fundamental_div_mod(a, 262144);
}

/// Exact right-shift values for `shift in {2, 4, 5, 7}` on 32-bit unsigned ints.
pub proof fn lemma_shr_small(sv: int)
    requires
        0 <= sv < 4294967296,
    ensures
        spec_shr_u32(sv, 2) == sv / 4,
        spec_shr_u32(sv, 4) == sv / 16,
        spec_shr_u32(sv, 5) == sv / 32,
        spec_shr_u32(sv, 7) == sv / 128,
{
    reveal_with_fuel(spec_shr_iter, 9);
    lemma_div_denominator(sv, 2, 2);
    lemma_div_denominator(sv, 4, 2);
    lemma_div_denominator(sv, 8, 2);
    lemma_div_denominator(sv, 16, 2);
    lemma_div_denominator(sv, 32, 2);
    lemma_div_denominator(sv, 64, 2);
    lemma_small_mod((sv / 4) as nat, 4294967296nat);
    lemma_small_mod((sv / 16) as nat, 4294967296nat);
    lemma_small_mod((sv / 32) as nat, 4294967296nat);
    lemma_small_mod((sv / 128) as nat, 4294967296nat);
}

/// Swizzling stays strictly within any 128B-aligned upper bound `limit`.
pub proof fn lemma_swizzle_within_128_limit(off: int, limit: int, swizzle: SwizzleKind)
    requires
        0 <= off < limit,
        limit % 128 == 0,
        swizzle is Xor32B || swizzle is Xor64B || swizzle is Xor128B,
    ensures
        0 <= tma_swizzle_addr(off, swizzle) < limit,
{
    reveal_with_fuel(xor_bits, 4);
    let (chunk, row, rem) = (off / 16, off / 128, off % 16);
    let q = limit / 128;
    assert(row < q && (row + 1) * 128 <= limit) by (nonlinear_arith)
        requires
            0 <= off < limit,
            limit == q * 128,
            row == off / 128,
    ;
    match swizzle {
        SwizzleKind::Xor32B => {
            assert(0 <= xor_bits(chunk % 2, row % 2, 1) < 2);
            assert((chunk / 2) * 32 + 32 <= (row + 1) * 128);
        },
        SwizzleKind::Xor64B => {
            assert(0 <= xor_bits(chunk % 4, row % 4, 2) < 4);
            assert((chunk / 4) * 64 + 64 <= (row + 1) * 128);
        },
        SwizzleKind::Xor128B => {
            assert(0 <= xor_bits(chunk % 8, row % 8, 3) < 8);
            assert((chunk / 8) * 128 + 128 <= (row + 1) * 128);
        },
        _ => {},
    }
}

/// Evaluate a `Reg32` against `pre_sym.matches_thread` without opening its quantifier.
pub proof fn lemma_matches_get_r(pre_sym: WgSymFile, env: WgEvalEnv, th: ThreadState, reg: Reg32)
    requires
        pre_sym.matches_thread(env, th),
        (reg.id as int) < pre_sym.r.len(),
        pre_sym.r[reg.id as int].eval(env) is Some,
    ensures
        pre_sym.r.len() == th.r.len(),
        pre_sym.rd.len() == th.rd.len(),
        pre_sym.p.len() == th.p.len(),
        spec_current_r(th, reg) == Ok(pre_sym.r[reg.id as int].eval(env)->Some_0),
{
    reveal(WgSymFile::matches_thread);
}

/// Evaluate a `U32Operand` on a `ThreadState` matching `pre_sym`.
pub proof fn lemma_u32_operand_eval(
    pre_sym: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
    op: U32Operand,
    val: int,
)
    requires
        pre_sym.matches_thread(env, th),
        match op {
            U32Operand::Imm { val: v } => val == v as int,
            U32Operand::Reg { reg } => (reg.id as int) < pre_sym.r.len()
                && pre_sym.r[reg.id as int].eval(env) == Some(val),
        },
    ensures
        spec_read_u32_operand(op, th.r) == Ok(val),
{
    reveal(WgSymFile::matches_thread);
}

/// Frame update: modifying `r[dst]` preserves `matches_thread`.
pub proof fn lemma_matches_update_r(
    pre_sym: WgSymFile,
    env: WgEvalEnv,
    th: ThreadState,
    dst: u32,
    sym_v: WgSymU32,
    val: int,
)
    requires
        pre_sym.matches_thread(env, th),
        (dst as int) < pre_sym.r.len(),
        match sym_v.eval(env) {
            Some(v) => v == val,
            None => true,
        },
    ensures
        (WgSymFile { r: pre_sym.r.update(dst as int, sym_v), ..pre_sym }).matches_thread(
            env,
            spec_with_pc(spec_set_r(th, dst, val), th.pc + 1),
        ),
{
    reveal(WgSymFile::matches_thread);
}

/// Isolated `spec_exec_inst` bridge for 32-bit ALU/bitwise/select instructions
/// (zero `WgSym*` or `wg_step_*` symbols in scope -> `< 50k` rlimit).
pub proof fn lemma_exec_u32_alu_commit(
    ctx: ThreadContext,
    th: ThreadState,
    inst: KernelInst,
    dst: u32,
    val: int,
)
    requires
        (dst as int) < th.r.len(),
        match inst {
            KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 } => dst_r.id == dst && spec_current_r(
                th,
                lhs_r,
            ) is Ok && spec_read_u32_operand(rhs_u32, th.r) is Ok && spec_wrap32(
                spec_current_r(th, lhs_r)->Ok_0 + spec_read_u32_operand(rhs_u32, th.r)->Ok_0,
            ) == val,
            KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 } => dst_r.id == dst && spec_current_r(
                th,
                lhs_r,
            ) is Ok && spec_read_u32_operand(rhs_u32, th.r) is Ok && spec_wrap32(
                spec_current_r(th, lhs_r)->Ok_0 - spec_read_u32_operand(rhs_u32, th.r)->Ok_0,
            ) == val,
            KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 } => dst_r.id == dst && spec_current_r(
                th,
                lhs_r,
            ) is Ok && spec_read_u32_operand(rhs_u32, th.r) is Ok && spec_wrap32(
                spec_current_r(th, lhs_r)->Ok_0 * spec_read_u32_operand(rhs_u32, th.r)->Ok_0,
            ) == val,
            KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => dst_r.id == dst && spec_current_r(
                th,
                a_r,
            ) is Ok && spec_read_u32_operand(b_u32, th.r) is Ok && spec_current_r(th, c_r) is Ok
                && spec_wrap32(
                spec_current_r(th, a_r)->Ok_0 * spec_read_u32_operand(b_u32, th.r)->Ok_0
                    + spec_current_r(th, c_r)->Ok_0,
            ) == val,
            KernelInst::ShlB32 { dst_r, src_r, shift } => dst_r.id == dst && spec_current_r(
                th,
                src_r,
            ) is Ok && spec_shl_b32(spec_current_r(th, src_r)->Ok_0, shift) == val,
            KernelInst::ShrU32 { dst_r, src_r, shift } => dst_r.id == dst && spec_current_r(
                th,
                src_r,
            ) is Ok && spec_shr_u32(spec_current_r(th, src_r)->Ok_0, shift) == val,
            KernelInst::AndB32 { dst_r, src_r, mask } => dst_r.id == dst && spec_current_r(
                th,
                src_r,
            ) is Ok && spec_and_b32(spec_current_r(th, src_r)->Ok_0, mask) == val,
            KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => dst_r.id == dst && spec_current_r(
                th,
                lhs_r,
            ) is Ok && spec_read_u32_operand(rhs_u32, th.r) is Ok && spec_xor_b32(
                spec_current_r(th, lhs_r)->Ok_0,
                spec_read_u32_operand(rhs_u32, th.r)->Ok_0,
            ) == val,
            KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => dst_r.id == dst && spec_current_p(
                th,
                pred,
            ) is Ok && spec_read_u32_operand(a_u32, th.r) is Ok && spec_read_u32_operand(
                b_u32,
                th.r,
            ) is Ok && (if spec_current_p(th, pred)->Ok_0 {
                spec_read_u32_operand(a_u32, th.r)->Ok_0
            } else {
                spec_read_u32_operand(b_u32, th.r)->Ok_0
            }) == val,
            _ => false,
        },
    ensures
        spec_exec_inst(inst, ctx, th) == Ok::<ThreadState, StepFault>(spec_set_r(th, dst, val)),
{
}

} // verus!
