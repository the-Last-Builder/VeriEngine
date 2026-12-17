//! Inductive interval certificates for a numerical CFG. The theorem concerns this IR, not a
//! PTX decoder: lifting must preserve all paths, predicates, types, constants, integer bounds
//! and the clamped integer exponent idiom. Registers describe all participating lanes. Memory
//! initialization, synchronization and shuffle participation are separate obligations; lower
//! asynchronous copies to a load and a shared store (including any zero fill).
//!
//! The transfer relations below specify the required hardware envelopes. The sealed profile
//! supplies scalar, BF16, reciprocal and exponential margins. Directed FMA uses twice the RN
//! relative allowance. For operations without separate calibration, this IR requires the same
//! magnitude-based step model for E4M3 as for BF16, reciprocal margins for reciprocal roots,
//! scalar RN margins for square root and conservative SFU margins for logarithm and trig.
//! These are explicit numerical contracts, not additional silicon calibration theorems.
#[cfg(verus_only)]
use crate::attn_num::{combine, lemma_bfly4_reduction};
use crate::numerics::*;
use crate::profile::hw_profile;
use crate::types::{
    reject, CheckDomain, CheckRejection, CoreValueRange, RejectCode, RejectVerdict, TargetArch,
};
use verikernel_hardware_numerics::HwNumericProfile;
#[cfg(verus_only)]
use verikernel_hardware_numerics::{spec_hw_f32_finite, spec_hw_f32_round_axiom, spec_hw_profile};
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FiniteInterval {
    pub lo: CoreDy,
    pub hi: CoreDy,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NumDType {
    F32,
    BF16,
    F16,
    E4M3,
    U32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NumInst {
    ConstF32 { dst: u32, val: CoreDy },
    ConstNegInf { dst: u32 },
    LoadGlobal { dst: u32, buf_id: u32, dtype: NumDType },
    StoreGlobal { src: u32, buf_id: u32, dtype: NumDType },
    LoadShared { dst: u32, region_id: u32 },
    StoreShared { src: u32, region_id: u32 },
    Mov { dst: u32, src: u32 },
    CvtSat01 { dst: u32, src: u32 },
    CvtToBf16 { dst: u32, src: u32 },
    CvtToE4m3Sat { dst: u32, src: u32 },
    CvtU32ToF32 { dst: u32, lo: u32, hi: u32 },
    Add { dst: u32, a: u32, b: u32 },
    Sub { dst: u32, a: u32, b: u32 },
    Mul { dst: u32, a: u32, b: u32 },
    Fma { dst: u32, a: u32, b: u32, c: u32 },
    Neg { dst: u32, src: u32 },
    Abs { dst: u32, src: u32 },
    Min { dst: u32, a: u32, b: u32 },
    Max { dst: u32, a: u32, b: u32 },
    Selp { dst: u32, a: u32, b: u32 },
    Rcp { dst: u32, src: u32 },
    Div { dst: u32, num: u32, den: u32 },
    Rsqrt { dst: u32, src: u32 },
    Sqrt { dst: u32, src: u32 },
    Ex2 { dst: u32, src: u32, ftz: bool },
    Lg2 { dst: u32, src: u32 },
    Cos { dst: u32, src: u32 },
    Sin { dst: u32, src: u32 },
    BitCastExp2Scale { dst: u32, clamped_exp_src: u32, min_exp: i32, max_exp: i32 },
    ShflBfly { dst: u32, src: u32 },
    /// Unpredicated butterfly with a full warp mask and clamp 31.
    ShflXor { dst: u32, src: u32, offset: u32 },
    MmaBf16Step { dst: u32, a_iv_reg: u32, b_iv_reg: u32, acc: u32, k_len: u32 },
    MmaE4m3Step { dst: u32, a_iv_reg: u32, b_iv_reg: u32, acc: u32, k_len: u32 },
    /// Optional assertion at block entry. Never changes a register. Every incoming edge must
    /// carry a matching or stronger comparison, and the entry interval must imply it too.
    AssumeLowerBound { reg: u32, lo: CoreDy },
}

/// The comparison on the taken edge, against the register at the end of the source block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EdgeGuard {
    None,
    RegGe { reg: u32, bound: CoreDy },
    RegLe { reg: u32, bound: CoreDy },
}

/// A single-entry body executed for counter = 0, stride, ... while counter < limit.
/// The limit is taken from an immutable U32 input (including dimension parameters).
#[derive(Copy, Clone, Debug)]
pub struct LoopBound {
    pub limit_buf: u32,
    pub stride: u32,
    pub max_iters: u32,
}

#[derive(Debug)]
pub struct NumBlock {
    pub loop_bound: Option<LoopBound>,
    pub id: u32,
    pub insts: Vec<NumInst>,
    pub succs: Vec<(u32, EdgeGuard)>,
}

/// Block IDs are indices. The first block is the unique clean entry.
#[derive(Debug)]
pub struct NumCfgProgram {
    pub blocks: Vec<NumBlock>,
}

/// Each row ends in one write hull per sorted buffer, then one per shared region.
/// `None` forgets a dead register but means *no writes* in this suffix. Edge checks
/// must therefore never forget a write, even on a loop back edge.
#[derive(Debug)]
pub struct CfgNumericsCert {
    pub register_count: usize,
    pub block_entry_regs: Vec<Vec<Option<ExtendedInterval>>>,
    pub smem_invariants: Vec<Option<ExtendedInterval>>,
}

/// The endpoints describe only the finite part. Neither infinity is a dyadic endpoint;
/// in particular even a singleton sentinel has a (conservative) finite hull. No NaN.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExtendedInterval {
    pub lo: CoreDy,
    pub hi: CoreDy,
    pub allow_pos_inf: bool,
    pub allow_neg_inf: bool,
}

type Slot = Option<ExtendedInterval>;

pub open spec fn hull(x: ExtendedInterval) -> FiniteInterval {
    FiniteInterval { lo: x.lo, hi: x.hi }
}

pub open spec fn strict(x: ExtendedInterval) -> bool {
    !x.allow_pos_inf && !x.allow_neg_inf
}

pub fn extend(x: FiniteInterval) -> (r: ExtendedInterval)
    ensures
        strict(r),
        hull(r) == x,
{
    ExtendedInterval { lo: x.lo, hi: x.hi, allow_pos_inf: false, allow_neg_inf: false }
}

pub open spec fn spec_extended_subset(a: ExtendedInterval, b: ExtendedInterval) -> bool {
    &&& spec_interval_subset(hull(a), hull(b))
    &&& a.allow_pos_inf ==> b.allow_pos_inf
    &&& a.allow_neg_inf ==> b.allow_neg_inf
}

pub fn extended_subset(a: ExtendedInterval, b: ExtendedInterval) -> (ok: bool)
    ensures
        ok <==> spec_extended_subset(a, b),
{
    (!a.allow_pos_inf || b.allow_pos_inf) && (!a.allow_neg_inf || b.allow_neg_inf) && dy_le(
        b.lo,
        a.lo,
    ) && dy_le(a.hi, b.hi)
}

pub fn extended_join(a: ExtendedInterval, b: ExtendedInterval) -> (out: ExtendedInterval)
    ensures
        spec_extended_subset(a, out),
        spec_extended_subset(b, out),
{
    ExtendedInterval {
        lo: dy_min(a.lo, b.lo),
        hi: dy_max(a.hi, b.hi),
        allow_pos_inf: a.allow_pos_inf || b.allow_pos_inf,
        allow_neg_inf: a.allow_neg_inf || b.allow_neg_inf,
    }
}

type Buffer = (u32, Option<CoreValueRange>, bool);

pub open spec fn dy_wf(d: CoreDy) -> bool {
    CORE_DY_MIN_EXP <= d.e <= CORE_DY_MAX_EXP && rat_wf(dy_to_rat(d))
}

pub open spec fn spec_interval_wf(hw: HwNumericProfile, iv: FiniteInterval) -> bool {
    &&& dy_wf(iv.lo) && dy_wf(iv.hi)
    &&& rat_le(dy_to_rat(iv.lo), dy_to_rat(iv.hi))
    &&& rat_le(rat_abs(dy_to_rat(iv.lo)), dy_to_rat(hw.f32_max_finite))
    &&& rat_le(rat_abs(dy_to_rat(iv.hi)), dy_to_rat(hw.f32_max_finite))
}

pub open spec fn spec_interval_contains(iv: FiniteInterval, r: SpecRat) -> bool {
    rat_le(dy_to_rat(iv.lo), r) && rat_le(r, dy_to_rat(iv.hi))
}

pub open spec fn spec_interval_subset(a: FiniteInterval, b: FiniteInterval) -> bool {
    rat_le(dy_to_rat(b.lo), dy_to_rat(a.lo)) && rat_le(dy_to_rat(a.hi), dy_to_rat(b.hi))
}

pub proof fn lemma_interval_subset(a: FiniteInterval, b: FiniteInterval, r: SpecRat)
    requires
        rat_wf(r),
        spec_interval_subset(a, b),
        spec_interval_contains(a, r),
    ensures
        spec_interval_contains(b, r),
{
    broadcast use group_dy_wf;

    lemma_rat_le_trans(dy_to_rat(b.lo), dy_to_rat(a.lo), r);
    lemma_rat_le_trans(r, dy_to_rat(a.hi), dy_to_rat(b.hi));
}

/// No interior value can exceed the hardware limit, even when the interval crosses zero.
pub proof fn lemma_interval_finite(hw: HwNumericProfile, iv: FiniteInterval, x: SpecRat)
    requires
        spec_interval_wf(hw, iv),
        rat_wf(x),
        spec_interval_contains(iv, x),
    ensures
        spec_hw_f32_finite(hw, x),
{
    broadcast use group_dy_wf, group_rat_wf;

    let cap = dy_to_rat(hw.f32_max_finite);
    lemma_rat_abs_props(dy_to_rat(iv.lo), cap);
    lemma_rat_abs_props(dy_to_rat(iv.hi), cap);
    lemma_rat_le_trans(rat_neg(cap), dy_to_rat(iv.lo), x);
    lemma_rat_le_trans(x, dy_to_rat(iv.hi), cap);
    lemma_rat_abs_props(x, cap);
}

fn within(d: CoreDy, limit: CoreDy) -> (ok: bool)
    ensures
        ok ==> dy_wf(d) && rat_le(rat_abs(dy_to_rat(d)), dy_to_rat(limit)),
{
    broadcast use group_rat_wf, group_dy_wf;

    if d.e < CORE_DY_MIN_EXP || d.e > CORE_DY_MAX_EXP {
        return false;
    }
    let mag = match dy_abs(d) {
        Some(x) => x,
        None => return false,
    };
    proof {
        lemma_rat_eq_le_congr(
            dy_to_rat(mag),
            rat_abs(dy_to_rat(d)),
            dy_to_rat(limit),
            dy_to_rat(limit),
        );
    }
    dy_le(mag, limit)
}

fn finite(hw: HwNumericProfile, iv: FiniteInterval) -> (ok: bool)
    ensures
        ok ==> spec_interval_wf(hw, iv),
{
    within(iv.lo, hw.f32_max_finite) && within(iv.hi, hw.f32_max_finite) && dy_le(iv.lo, iv.hi)
}

pub fn interval_subset(a: FiniteInterval, b: FiniteInterval) -> (ok: bool)
    ensures
        ok <==> spec_interval_subset(a, b),
{
    dy_le(b.lo, a.lo) && dy_le(a.hi, b.hi)
}

pub fn interval_join(a: FiniteInterval, b: FiniteInterval) -> (out: FiniteInterval)
    ensures
        spec_interval_subset(a, out),
        spec_interval_subset(b, out),
{
    FiniteInterval { lo: dy_min(a.lo, b.lo), hi: dy_max(a.hi, b.hi) }
}

pub open spec fn spec_dtype_bounds(hw: HwNumericProfile, ty: NumDType, iv: FiniteInterval) -> bool {
    let cap = match ty {
        NumDType::F32 => hw.f32_max_finite,
        NumDType::BF16 => CoreDy { m: 255, e: 120 },
        NumDType::F16 => CoreDy { m: 65504, e: 0 },
        NumDType::E4M3 => CoreDy { m: 448, e: 0 },
        NumDType::U32 => CoreDy { m: 4294967295, e: 0 },
    };
    &&& rat_le(rat_abs(dy_to_rat(iv.lo)), dy_to_rat(cap))
    &&& rat_le(rat_abs(dy_to_rat(iv.hi)), dy_to_rat(cap))
    &&& ty is U32 ==> iv.lo.m >= 0
}

fn fits(hw: HwNumericProfile, ty: NumDType, iv: FiniteInterval) -> (ok: bool)
    ensures
        ok ==> spec_dtype_bounds(hw, ty, iv),
{
    let cap = match ty {
        NumDType::F32 => hw.f32_max_finite,
        NumDType::BF16 => CoreDy { m: 255, e: 120 },
        NumDType::F16 => core_dy_from_int(65504),
        NumDType::E4M3 => core_dy_from_int(448),
        NumDType::U32 => {
            if iv.lo.m < 0 {
                return false;
            }
            core_dy_from_int(u32::MAX as i64)
        },
    };
    within(iv.lo, cap) && within(iv.hi, cap)
}

pub open spec fn spec_error(x: CoreDy, rel: CoreDy, abs: CoreDy) -> SpecRat {
    rat_add(rat_mul(dy_to_rat(rel), rat_abs(dy_to_rat(x))), dy_to_rat(abs))
}

fn error_bound(x: CoreDy, rel: CoreDy, abs: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> rat_le(spec_error(x, rel, abs), dy_to_rat(r->Some_0)),
{
    broadcast use group_rat_wf, group_dy_wf;

    let mag = dy_abs(x)?;
    let scaled = dy_mul_up(rel, mag)?;
    let err = dy_add_up(scaled, abs)?;
    proof {
        let a = dy_to_rat(rel);
        let b = rat_abs(dy_to_rat(x));
        lemma_rat_mul_congr(a, a, dy_to_rat(mag), b);
        lemma_rat_le_trans(rat_mul(a, b), rat_mul(a, dy_to_rat(mag)), dy_to_rat(scaled));
        lemma_rat_add_le_compat(rat_mul(a, b), dy_to_rat(scaled), dy_to_rat(abs), dy_to_rat(abs));
        lemma_rat_le_trans(
            spec_error(x, rel, abs),
            rat_add(dy_to_rat(scaled), dy_to_rat(abs)),
            dy_to_rat(err),
        );
    }
    Some(err)
}

/// Endpoint-dependent padding avoids losing a tiny positive lower bound on a wide interval.
pub open spec fn spec_round(
    x: FiniteInterval,
    rel: CoreDy,
    abs: CoreDy,
    out: FiniteInterval,
) -> bool {
    &&& rat_le(rat_zero(), dy_to_rat(rel)) && rat_le(dy_to_rat(rel), rat_one())
    &&& rat_le(dy_to_rat(out.lo), rat_sub(dy_to_rat(x.lo), spec_error(x.lo, rel, abs)))
    &&& rat_le(rat_add(dy_to_rat(x.hi), spec_error(x.hi, rel, abs)), dy_to_rat(out.hi))
}

proof fn lemma_lower_shift(x: SpecRat, p: SpecRat, d: SpecRat, y: SpecRat)
    requires
        rat_wf(x),
        rat_wf(p),
        rat_wf(d),
        rat_wf(y),
    ensures
        rat_le(rat_sub(x, rat_add(p, d)), y) <==> rat_le(rat_sub(x, p), rat_add(d, y)),
{
    broadcast use group_rat_wf;

    lemma_rat_le_add_shift(x, rat_add(p, d), y);
    lemma_rat_le_add_shift(x, p, rat_add(d, y));
    lemma_rat_add_assoc(p, d, y);
    lemma_rat_eq_le_congr(x, x, rat_add(rat_add(p, d), y), rat_add(p, rat_add(d, y)));
}

/// The endpoint test bounds every rounded interior value, not only the two endpoints.
pub proof fn lemma_round_contains(
    raw: FiniteInterval,
    rel: CoreDy,
    abs: CoreDy,
    out: FiniteInterval,
    x: SpecRat,
    y: SpecRat,
)
    requires
        spec_round(raw, rel, abs, out),
        rat_wf(x),
        spec_interval_contains(raw, x),
        spec_hw_f32_round_axiom(y, x, rel, abs),
    ensures
        spec_interval_contains(out, y),
{
    broadcast use group_rat_wf, group_dy_wf;

    let l = dy_to_rat(raw.lo);
    let h = dy_to_rat(raw.hi);
    let u = dy_to_rat(rel);
    let d = dy_to_rat(abs);
    let p = rat_mul(u, rat_abs(x));
    let pl = rat_mul(u, rat_abs(l));
    let ph = rat_mul(u, rat_abs(h));
    lemma_rat_abs_le_band_iff(y, x, rat_add(p, d));
    lemma_rat_f_lo_hi_monotone(u, l, x);
    lemma_rat_f_lo_hi_monotone(u, x, h);
    lemma_lower_shift(x, p, d, y);
    lemma_rat_le_trans(rat_sub(l, pl), rat_sub(x, p), rat_add(d, y));
    lemma_lower_shift(l, pl, d, y);
    lemma_rat_le_trans(dy_to_rat(out.lo), rat_sub(l, rat_add(pl, d)), y);
    lemma_rat_add_le_compat(rat_add(x, p), rat_add(h, ph), d, d);
    lemma_rat_add_assoc(x, p, d);
    lemma_rat_add_assoc(h, ph, d);
    lemma_rat_eq_le_congr(
        rat_add(rat_add(x, p), d),
        rat_add(x, rat_add(p, d)),
        rat_add(rat_add(h, ph), d),
        rat_add(h, rat_add(ph, d)),
    );
    lemma_rat_le_trans(y, rat_add(x, rat_add(p, d)), rat_add(h, rat_add(ph, d)));
    lemma_rat_le_trans(y, rat_add(h, rat_add(ph, d)), dy_to_rat(out.hi));
}

fn rounded(x: FiniteInterval, rel: CoreDy, abs: CoreDy) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_round(x, rel, abs, r->Some_0),
{
    broadcast use group_rat_wf, group_dy_wf;

    if !dy_le(core_dy_zero(), rel) || !dy_le(rel, core_dy_one()) {
        return None;
    }
    let l = error_bound(x.lo, rel, abs)?;
    let h = error_bound(x.hi, rel, abs)?;
    let lo = dy_sub_down(x.lo, l)?;
    let hi = dy_add_up(x.hi, h)?;
    proof {
        let a = dy_to_rat(x.lo);
        let b = dy_to_rat(x.hi);
        lemma_rat_sub_le_compat(a, a, dy_to_rat(l), spec_error(x.lo, rel, abs));
        lemma_rat_add_le_compat(b, b, spec_error(x.hi, rel, abs), dy_to_rat(h));
        lemma_rat_le_trans(
            dy_to_rat(lo),
            rat_sub(a, dy_to_rat(l)),
            rat_sub(a, spec_error(x.lo, rel, abs)),
        );
        lemma_rat_le_trans(
            rat_add(b, spec_error(x.hi, rel, abs)),
            rat_add(b, dy_to_rat(h)),
            dy_to_rat(hi),
        );
    }
    Some(FiniteInterval { lo, hi })
}

pub open spec fn spec_sum(
    a: FiniteInterval,
    b: FiniteInterval,
    sub: bool,
    out: FiniteInterval,
) -> bool {
    if sub {
        rat_le(dy_to_rat(out.lo), rat_sub(dy_to_rat(a.lo), dy_to_rat(b.hi))) && rat_le(
            rat_sub(dy_to_rat(a.hi), dy_to_rat(b.lo)),
            dy_to_rat(out.hi),
        )
    } else {
        rat_le(dy_to_rat(out.lo), rat_add(dy_to_rat(a.lo), dy_to_rat(b.lo))) && rat_le(
            rat_add(dy_to_rat(a.hi), dy_to_rat(b.hi)),
            dy_to_rat(out.hi),
        )
    }
}

pub proof fn lemma_sum_contains(
    a: FiniteInterval,
    b: FiniteInterval,
    sub: bool,
    out: FiniteInterval,
    x: SpecRat,
    y: SpecRat,
)
    requires
        spec_sum(a, b, sub, out),
        rat_wf(x),
        rat_wf(y),
        spec_interval_contains(a, x),
        spec_interval_contains(b, y),
    ensures
        spec_interval_contains(
            out,
            if sub {
                rat_sub(x, y)
            } else {
                rat_add(x, y)
            },
        ),
{
    broadcast use group_dy_wf, group_rat_wf;

    let l = dy_to_rat(a.lo);
    let h = dy_to_rat(a.hi);
    let m = dy_to_rat(b.lo);
    let n = dy_to_rat(b.hi);
    if sub {
        lemma_rat_sub_le_compat(l, x, n, y);
        lemma_rat_sub_le_compat(x, h, y, m);
        lemma_rat_le_trans(dy_to_rat(out.lo), rat_sub(l, n), rat_sub(x, y));
        lemma_rat_le_trans(rat_sub(x, y), rat_sub(h, m), dy_to_rat(out.hi));
    } else {
        lemma_rat_add_le_compat(l, x, m, y);
        lemma_rat_add_le_compat(x, h, y, n);
        lemma_rat_le_trans(dy_to_rat(out.lo), rat_add(l, m), rat_add(x, y));
        lemma_rat_le_trans(rat_add(x, y), rat_add(h, n), dy_to_rat(out.hi));
    }
}

fn sum(a: FiniteInterval, b: FiniteInterval, sub: bool) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_sum(a, b, sub, r->Some_0),
{
    if sub {
        Some(FiniteInterval { lo: dy_sub_down(a.lo, b.hi)?, hi: dy_sub_up(a.hi, b.lo)? })
    } else {
        Some(FiniteInterval { lo: dy_add_down(a.lo, b.lo)?, hi: dy_add_up(a.hi, b.hi)? })
    }
}

pub open spec fn spec_product(
    a: FiniteInterval,
    b: FiniteInterval,
    square: bool,
    out: FiniteInterval,
) -> bool {
    let ll = rat_mul(dy_to_rat(a.lo), dy_to_rat(b.lo));
    let hh = rat_mul(dy_to_rat(a.hi), dy_to_rat(b.hi));
    let lh = rat_mul(dy_to_rat(a.lo), dy_to_rat(b.hi));
    let hl = rat_mul(dy_to_rat(a.hi), dy_to_rat(b.lo));
    &&& spec_interval_contains(out, ll) && spec_interval_contains(out, hh)
    &&& if square && a.lo.m <= 0 <= a.hi.m {
        a == b && spec_interval_contains(out, rat_zero())
    } else {
        spec_interval_contains(out, lh) && spec_interval_contains(out, hl)
    }
}

proof fn lemma_scaled_segment(a: FiniteInterval, x: SpecRat, c: SpecRat, out: FiniteInterval)
    requires
        rat_wf(x),
        rat_wf(c),
        spec_interval_contains(a, x),
        spec_interval_contains(out, rat_mul(dy_to_rat(a.lo), c)),
        spec_interval_contains(out, rat_mul(dy_to_rat(a.hi), c)),
    ensures
        spec_interval_contains(out, rat_mul(x, c)),
        spec_interval_contains(out, rat_mul(c, x)),
{
    broadcast use group_dy_wf, group_rat_wf;

    let l = dy_to_rat(a.lo);
    let h = dy_to_rat(a.hi);
    lemma_rat_order_props(c, rat_zero());
    if rat_le(rat_zero(), c) {
        lemma_rat_mul_le_nonneg(c, l, x);
        lemma_rat_mul_le_nonneg(c, x, h);
        lemma_rat_le_trans(dy_to_rat(out.lo), rat_mul(l, c), rat_mul(x, c));
        lemma_rat_le_trans(rat_mul(x, c), rat_mul(h, c), dy_to_rat(out.hi));
    } else {
        lemma_rat_mul_le_nonpos(c, l, x);
        lemma_rat_mul_le_nonpos(c, x, h);
        lemma_rat_le_trans(dy_to_rat(out.lo), rat_mul(h, c), rat_mul(x, c));
        lemma_rat_le_trans(rat_mul(x, c), rat_mul(l, c), dy_to_rat(out.hi));
    }
    lemma_rat_mul_comm(x, c);
    lemma_rat_le_trans(dy_to_rat(out.lo), rat_mul(x, c), rat_mul(c, x));
    lemma_rat_le_trans(rat_mul(c, x), rat_mul(x, c), dy_to_rat(out.hi));
}

/// Four corners suffice for independent operands. For a square crossing zero the two
/// diagonal corners and zero suffice, keeping the lower bound useful for normalization.
pub proof fn lemma_product_contains(
    a: FiniteInterval,
    b: FiniteInterval,
    square: bool,
    out: FiniteInterval,
    x: SpecRat,
    y: SpecRat,
)
    requires
        spec_product(a, b, square, out),
        rat_wf(x),
        rat_wf(y),
        spec_interval_contains(a, x),
        spec_interval_contains(b, y),
        square ==> x == y,
    ensures
        spec_interval_contains(out, rat_mul(x, y)),
{
    broadcast use group_dy_wf, group_rat_wf;

    if square && a.lo.m <= 0 <= a.hi.m {
        let l = dy_to_rat(a.lo);
        let h = dy_to_rat(a.hi);
        let p = rat_mul(x, x);
        lemma_rat_order_props(x, rat_zero());
        if rat_le(rat_zero(), x) {
            lemma_rat_mul_le_compat_nonneg(x, h, x, h);
            lemma_rat_le_trans(p, rat_mul(h, h), dy_to_rat(out.hi));
        } else {
            lemma_dy_nonneg_iff(a.lo);
            lemma_rat_mul_le_nonpos(x, x, rat_zero());
            lemma_rat_mul_one_zero(x);
            lemma_rat_le_trans(rat_zero(), rat_mul(x, rat_zero()), p);
            lemma_rat_mul_le_nonpos(x, l, x);
            lemma_rat_mul_le_nonpos(l, l, x);
            lemma_rat_le_trans(p, rat_mul(l, x), rat_mul(l, l));
            lemma_rat_le_trans(p, rat_mul(l, l), dy_to_rat(out.hi));
        }
        lemma_rat_le_trans(dy_to_rat(out.lo), rat_zero(), p);
    } else {
        lemma_scaled_segment(a, x, dy_to_rat(b.lo), out);
        lemma_scaled_segment(a, x, dy_to_rat(b.hi), out);
        lemma_scaled_segment(b, y, x, out);
    }
}

fn corner(a: CoreDy, b: CoreDy) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_interval_contains(r->Some_0, rat_mul(dy_to_rat(a), dy_to_rat(b))),
{
    Some(FiniteInterval { lo: dy_mul_down(a, b)?, hi: dy_mul_up(a, b)? })
}

fn product(a: FiniteInterval, b: FiniteInterval, square: bool) -> (r: Option<FiniteInterval>)
    requires
        square ==> a == b,
    ensures
        r is Some ==> spec_product(a, b, square, r->Some_0),
{
    broadcast use group_rat_wf, group_dy_wf;

    let ll = corner(a.lo, b.lo)?;
    let hh = corner(a.hi, b.hi)?;
    let diag = interval_join(ll, hh);
    let out = if square && a.lo.m <= 0 && a.hi.m >= 0 {
        let zero = FiniteInterval { lo: core_dy_zero(), hi: core_dy_zero() };
        interval_join(diag, zero)
    } else {
        let lh = corner(a.lo, b.hi)?;
        let hl = corner(a.hi, b.lo)?;
        let cross = interval_join(lh, hl);
        let both = interval_join(diag, cross);
        proof {
            let p = rat_mul(dy_to_rat(a.lo), dy_to_rat(b.hi));
            let q = rat_mul(dy_to_rat(a.hi), dy_to_rat(b.lo));
            lemma_interval_subset(lh, cross, p);
            lemma_interval_subset(hl, cross, q);
            lemma_interval_subset(cross, both, p);
            lemma_interval_subset(cross, both, q);
        }
        both
    };
    proof {
        let p = rat_mul(dy_to_rat(a.lo), dy_to_rat(b.lo));
        let q = rat_mul(dy_to_rat(a.hi), dy_to_rat(b.hi));
        lemma_interval_subset(ll, diag, p);
        lemma_interval_subset(hh, diag, q);
        lemma_interval_subset(diag, out, p);
        lemma_interval_subset(diag, out, q);
    }
    Some(out)
}

pub open spec fn spec_multiply(
    hw: HwNumericProfile,
    a: FiniteInterval,
    b: FiniteInterval,
    square: bool,
    out: FiniteInterval,
) -> bool {
    exists|p: FiniteInterval| #[trigger]
        spec_product(a, b, square, p) && spec_round(p, hw.f32_mul_rel, hw.f32_subnormal_abs, out)
}

fn multiply(hw: HwNumericProfile, a: FiniteInterval, b: FiniteInterval, square: bool) -> (r: Option<
    FiniteInterval,
>)
    requires
        square ==> a == b,
    ensures
        r is Some ==> spec_multiply(hw, a, b, square, r->Some_0),
{
    let p = product(a, b, square)?;
    rounded(p, hw.f32_mul_rel, hw.f32_subnormal_abs)
}

pub open spec fn spec_fma(
    hw: HwNumericProfile,
    a: FiniteInterval,
    b: FiniteInterval,
    c: FiniteInterval,
    square: bool,
    out: FiniteInterval,
) -> bool {
    let rel = dy_to_rat(hw.f32_fma_rel);
    exists|p: FiniteInterval, s: FiniteInterval, margin: CoreDy| #[trigger]
        spec_sum(p, c, false, s) && #[trigger] spec_round(s, margin, hw.f32_subnormal_abs, out)
            && spec_product(a, b, square, p) && rat_le(rat_add(rel, rel), dy_to_rat(margin))
}

fn fma(
    hw: HwNumericProfile,
    a: FiniteInterval,
    b: FiniteInterval,
    c: FiniteInterval,
    square: bool,
) -> (r: Option<FiniteInterval>)
    requires
        square ==> a == b,
    ensures
        r is Some ==> spec_fma(hw, a, b, c, square, r->Some_0),
{
    let p = product(a, b, square)?;
    let s = sum(p, c, false)?;
    let rel = dy_add_up(hw.f32_fma_rel, hw.f32_fma_rel)?;
    rounded(s, rel, hw.f32_subnormal_abs)
}

pub open spec fn spec_upper(u: CoreDy, rel: CoreDy, abs: CoreDy, upper: CoreDy) -> bool {
    rat_le(rat_add(dy_to_rat(u), spec_error(u, rel, abs)), dy_to_rat(upper))
}

fn padded_upper(u: CoreDy, rel: CoreDy, abs: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> spec_upper(u, rel, abs, r->Some_0),
{
    let padded = rounded(FiniteInterval { lo: u, hi: u }, rel, abs)?;
    Some(padded.hi)
}

/// Cross multiplication at the nearest endpoint avoids division in the rational proof.
pub open spec fn spec_reciprocal(
    hw: HwNumericProfile,
    x: FiniteInterval,
    infinite: bool,
    out: FiniteInterval,
) -> bool {
    &&& infinite ==> x.lo.m > 0 && out.lo.m == 0
    &&& rat_lt(rat_zero(), dy_to_rat(x.lo)) || rat_lt(dy_to_rat(x.hi), rat_zero())
    &&& spec_interval_wf(hw, out)
    &&& exists|d: CoreDy, u: CoreDy, upper: CoreDy| #[trigger]
        spec_upper(u, hw.rcp_approx_rel, hw.rcp_approx_abs, upper) && rat_le(
            rat_one(),
            #[trigger] rat_mul(dy_to_rat(u), dy_to_rat(d)),
        ) && d.m > 0 && u.m >= 0 && if x.lo.m > 0 {
            d == x.lo && out.hi == upper && (out.lo.m == 0 || exists|l: CoreDy|
                l.m > 0 && rat_le(#[trigger] rat_mul(dy_to_rat(l), dy_to_rat(x.hi)), rat_one())
                    && spec_positive_floor(l, hw.rcp_approx_rel, hw.rcp_approx_abs, out.lo))
        } else {
            rat_eq(dy_to_rat(d), rat_neg(dy_to_rat(x.hi))) && out.hi.m == 0 && rat_eq(
                dy_to_rat(out.lo),
                rat_neg(dy_to_rat(upper)),
            )
        }
}

fn reciprocal(hw: HwNumericProfile, x: FiniteInterval, infinite: bool) -> (r: Option<
    FiniteInterval,
>)
    ensures
        r is Some ==> spec_reciprocal(hw, x, infinite, r->Some_0),
{
    proof {
        lemma_dy_nonneg_iff(x.lo);
        lemma_dy_nonneg_iff(x.hi);
    }
    let d = if x.lo.m > 0 {
        x.lo
    } else if !infinite && x.hi.m < 0 {
        dy_neg(x.hi)?
    } else {
        return None;
    };
    let u = dy_div_up(core_dy_one(), d)?;
    let upper = padded_upper(u, hw.rcp_approx_rel, hw.rcp_approx_abs)?;
    let out = if x.lo.m > 0 {
        let mut lo = core_dy_zero();
        if !infinite {
            // An upward quotient is not a lower bound. Step down one unit, verify
            // the direction by cross multiplication, and pay both rounding margins.
            let q = dy_div_up(core_dy_one(), x.hi)?;
            if q.m > 1 {
                let l = CoreDy { m: q.m - 1, e: q.e };
                let p = dy_mul_up(l, x.hi)?;
                if dy_le(p, core_dy_one()) {
                    proof {
                        broadcast use group_dy_wf, group_rat_wf;

                        lemma_rat_le_trans(
                            rat_mul(dy_to_rat(l), dy_to_rat(x.hi)),
                            dy_to_rat(p),
                            rat_one(),
                        );
                    }
                    lo = positive_floor(l, hw.rcp_approx_rel, hw.rcp_approx_abs)?;
                }
            }
        }
        FiniteInterval { lo, hi: upper }
    } else {
        FiniteInterval { lo: dy_neg(upper)?, hi: core_dy_zero() }
    };
    if finite(hw, out) {
        Some(out)
    } else {
        None
    }
}

pub open spec fn spec_root_ceiling(x: FiniteInterval, inverse: bool, u: CoreDy) -> bool {
    &&& u.m == 1 && -75 <= u.e <= 75
    &&& if inverse {
        rat_le(dy_int_to_rat(1, -2 * u.e), dy_to_rat(x.lo))
    } else {
        rat_le(dy_to_rat(x.hi), dy_int_to_rat(1, 2 * u.e))
    }
}

/// Search the fixed binary32 exponent range for a power whose square encloses the endpoint.
fn root_ceiling(x: FiniteInterval, inverse: bool) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> spec_root_ceiling(x, inverse, r->Some_0),
{
    let mut k = -75i64;
    while k <= 75
        invariant
            -75 <= k <= 76,
        decreases 76 - k,
    {
        let enough = if inverse {
            dy_le(CoreDy { m: 1, e: -2 * k }, x.lo)
        } else {
            dy_le(x.hi, CoreDy { m: 1, e: 2 * k })
        };
        if enough {
            proof {
                reveal(dy_to_rat);
            }
            return Some(CoreDy { m: 1, e: k });
        }
        k += 1;
    }
    None
}

/// For roots and exponentials, rounding and FTZ cannot change a nonnegative sign.
pub open spec fn spec_positive_floor(l: CoreDy, rel: CoreDy, abs: CoreDy, lo: CoreDy) -> bool {
    rat_le(rat_zero(), dy_to_rat(lo)) && (lo.m == 0 || rat_le(
        dy_to_rat(lo),
        rat_sub(dy_to_rat(l), spec_error(l, rel, abs)),
    ))
}

fn positive_floor(l: CoreDy, rel: CoreDy, abs: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> spec_positive_floor(l, rel, abs, r->Some_0),
{
    broadcast use group_rat_wf;

    let low = rounded(FiniteInterval { lo: l, hi: l }, rel, abs)?.lo;
    let zero = core_dy_zero();
    if dy_le(zero, low) {
        Some(low)
    } else {
        Some(zero)
    }
}

pub open spec fn spec_root(
    hw: HwNumericProfile,
    x: FiniteInterval,
    inverse: bool,
    out: FiniteInterval,
) -> bool {
    let rel = if inverse {
        hw.rcp_approx_rel
    } else {
        hw.f32_mul_rel
    };
    let abs = if inverse {
        hw.rcp_approx_abs
    } else {
        hw.f32_subnormal_abs
    };
    &&& if inverse {
        rat_lt(rat_zero(), dy_to_rat(x.lo))
    } else {
        rat_le(rat_zero(), dy_to_rat(x.lo))
    }
    &&& rat_le(rat_zero(), dy_to_rat(out.lo))
    &&& exists|u: CoreDy| #[trigger]
        spec_root_ceiling(x, inverse, u) && spec_upper(u, rel, abs, out.hi)
    &&& out.lo.m == 0 || exists|inv: CoreDy|
        #![trigger inv.e]
        spec_root_ceiling(x, !inverse, inv) && spec_positive_floor(
            CoreDy { m: 1, e: (-inv.e) as i64 },
            rel,
            abs,
            out.lo,
        )
}

fn root(hw: HwNumericProfile, x: FiniteInterval, inverse: bool) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_root(hw, x, inverse, r->Some_0),
{
    broadcast use group_rat_wf;

    proof {
        lemma_dy_nonneg_iff(x.lo);
    }
    if x.lo.m < 0 || (inverse && x.lo.m == 0) {
        return None;
    }
    let u = root_ceiling(x, inverse)?;
    let rel = if inverse {
        hw.rcp_approx_rel
    } else {
        hw.f32_mul_rel
    };
    let abs = if inverse {
        hw.rcp_approx_abs
    } else {
        hw.f32_subnormal_abs
    };
    let hi = padded_upper(u, rel, abs)?;
    // A ceiling on the inverse function gives a lower bound without division.
    let lo = match root_ceiling(x, !inverse) {
        Some(inv) => positive_floor(CoreDy { m: 1, e: -inv.e }, rel, abs)?,
        None => core_dy_zero(),
    };
    Some(FiniteInterval { lo, hi })
}

pub open spec fn spec_exp_ceiling(x: CoreDy, u: CoreDy) -> bool {
    u.m == 1 && -126 <= u.e <= 126 && rat_le(dy_to_rat(x), rat_from_int(u.e as int))
}

fn exp_ceiling(x: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> spec_exp_ceiling(x, r->Some_0) && rat_le(dy_to_rat(x), rat_from_int(126)),
{
    if !dy_le(x, core_dy_from_int(126)) {
        return None;
    }
    let mut k = -126i64;
    while k < 126 && !dy_le(x, core_dy_from_int(k))
        invariant
            -126 <= k <= 126,
        decreases 126 - k,
    {
        k += 1;
    }
    Some(CoreDy { m: 1, e: k })
}

pub open spec fn spec_exp_floor(x: CoreDy, l: CoreDy) -> bool {
    l.m == 1 && -126 <= l.e <= 126 && rat_le(rat_from_int(l.e as int), dy_to_rat(x))
}

fn exp_floor(x: CoreDy) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> spec_exp_floor(x, r->Some_0),
{
    let mut k = 126i64;
    while k >= -126
        invariant
            -127 <= k <= 126,
        decreases k + 127,
    {
        if dy_le(core_dy_from_int(k), x) {
            return Some(CoreDy { m: 1, e: k });
        }
        k -= 1;
    }
    None
}

pub open spec fn spec_ex2(hw: HwNumericProfile, x: FiniteInterval, out: FiniteInterval) -> bool {
    &&& rat_le(dy_to_rat(x.hi), rat_from_int(126))
    &&& rat_le(rat_zero(), dy_to_rat(out.lo))
    &&& exists|u: CoreDy| #[trigger]
        spec_exp_ceiling(x.hi, u) && spec_upper(u, hw.ex2_approx_rel, hw.ex2_approx_abs, out.hi)
    &&& out.lo.m == 0 || exists|l: CoreDy| #[trigger]
        spec_exp_floor(x.lo, l) && spec_positive_floor(
            l,
            hw.ex2_approx_rel,
            hw.ex2_approx_abs,
            out.lo,
        )
}

/// Below the normal exponent range use zero; the same error model covers both FTZ modes.
fn ex2(hw: HwNumericProfile, x: FiniteInterval) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_ex2(hw, x, r->Some_0),
{
    broadcast use group_rat_wf;

    let u = exp_ceiling(x.hi)?;
    let hi = padded_upper(u, hw.ex2_approx_rel, hw.ex2_approx_abs)?;
    let lo = match exp_floor(x.lo) {
        Some(l) => positive_floor(l, hw.ex2_approx_rel, hw.ex2_approx_abs)?,
        None => core_dy_zero(),
    };
    Some(FiniteInterval { lo, hi })
}

pub open spec fn spec_scale(
    x: FiniteInterval,
    min_exp: i32,
    max_exp: i32,
    out: FiniteInterval,
) -> bool {
    &&& -126 <= min_exp <= max_exp <= 126
    &&& rat_le(rat_from_int(min_exp as int), dy_to_rat(x.lo))
    &&& rat_le(dy_to_rat(x.hi), rat_from_int(max_exp as int))
    &&& dy_to_rat(out.lo) == dy_int_to_rat(1, min_exp as int)
    &&& dy_to_rat(out.hi) == dy_int_to_rat(1, max_exp as int)
    &&& rat_lt(rat_zero(), dy_to_rat(out.lo))
}

fn scale(x: FiniteInterval, min_exp: i32, max_exp: i32) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_scale(x, min_exp, max_exp, r->Some_0),
{
    if min_exp < -126 || min_exp > max_exp || max_exp > 126 || !dy_le(
        core_dy_from_int(min_exp as i64),
        x.lo,
    ) || !dy_le(x.hi, core_dy_from_int(max_exp as i64)) {
        return None;
    }
    let lo = CoreDy { m: 1, e: min_exp as i64 };
    proof {
        reveal(dy_to_rat);
        lemma_dy_nonneg_iff(lo);
    }
    Some(FiniteInterval { lo, hi: CoreDy { m: 1, e: max_exp as i64 } })
}

/// Positive finite binary32 inputs have exponents in [-149,128). Trig has unit amplitude.
pub open spec fn spec_sfu(
    hw: HwNumericProfile,
    x: FiniteInterval,
    log: bool,
    out: FiniteInterval,
) -> bool {
    let raw = if log {
        FiniteInterval { lo: CoreDy { m: -149i128, e: 0 }, hi: CoreDy { m: 128, e: 0 } }
    } else {
        FiniteInterval { lo: CoreDy { m: -1i128, e: 0 }, hi: CoreDy { m: 1, e: 0 } }
    };
    &&& log ==> rat_lt(rat_zero(), dy_to_rat(x.lo))
    &&& exists|rel: CoreDy|
        spec_round(raw, rel, hw.ex2_approx_abs, out) && rat_le(
            rat_mul(rat_from_int(4), dy_to_rat(hw.ex2_approx_rel)),
            #[trigger] dy_to_rat(rel),
        )
}

fn sfu(hw: HwNumericProfile, x: FiniteInterval, log: bool) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_sfu(hw, x, log, r->Some_0),
{
    if log && !dy_lt(core_dy_zero(), x.lo) {
        return None;
    }
    let raw = if log {
        FiniteInterval { lo: core_dy_from_int(-149), hi: core_dy_from_int(128) }
    } else {
        FiniteInterval { lo: core_dy_from_int(-1), hi: core_dy_one() }
    };
    let rel = dy_mul_up(core_dy_from_int(4), hw.ex2_approx_rel)?;
    rounded(raw, rel, hw.ex2_approx_abs)
}

pub open spec fn spec_magnitude(iv: FiniteInterval) -> SpecRat {
    rat_max(rat_abs(dy_to_rat(iv.lo)), rat_abs(dy_to_rat(iv.hi)))
}

pub open spec fn spec_aligned(hw: HwNumericProfile, iv: FiniteInterval, m: CoreDy) -> bool {
    &&& rat_le(spec_magnitude(iv), dy_to_rat(m))
    &&& rat_le(dy_int_to_rat(1, hw.bf16_subnormal_exp as int), dy_to_rat(m))
}

fn aligned_magnitude(hw: HwNumericProfile, iv: FiniteInterval) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> spec_aligned(hw, iv, r->Some_0),
{
    broadcast use group_rat_wf, group_dy_wf;

    let mag = dy_range_abs_max(iv.lo, iv.hi)?;
    let m = dy_max(mag, CoreDy { m: 1, e: hw.bf16_subnormal_exp });
    proof {
        lemma_rat_le_trans(spec_magnitude(iv), dy_to_rat(mag), dy_to_rat(m));
        reveal(dy_to_rat);
    }
    Some(m)
}

pub open spec fn spec_dot_bound(
    hw: HwNumericProfile,
    a: FiniteInterval,
    b: FiniteInterval,
    acc: FiniteInterval,
    k: u32,
    total: CoreDy,
) -> bool {
    exists|ma: CoreDy, mb: CoreDy, mc: CoreDy, p: CoreDy, dot: CoreDy| #[trigger]
        spec_aligned(hw, a, ma) && #[trigger] spec_aligned(hw, b, mb) && rat_eq(
            dy_to_rat(mc),
            spec_magnitude(acc),
        ) && rat_le(rat_mul(dy_to_rat(ma), dy_to_rat(mb)), #[trigger] dy_to_rat(p)) && rat_le(
            rat_mul(rat_from_int(k + 1), dy_to_rat(p)),
            dy_to_rat(dot),
        ) && rat_le(#[trigger] rat_add(dy_to_rat(dot), dy_to_rat(mc)), dy_to_rat(total))
}

/// One extra aligned product covers the subnormal alignment anchor: each magnitude is at
/// least the normal threshold, and the step relative bound is larger than 2^-24.
fn dot_bound(
    hw: HwNumericProfile,
    a: FiniteInterval,
    b: FiniteInterval,
    acc: FiniteInterval,
    k: u32,
) -> (r: Option<CoreDy>)
    ensures
        r is Some ==> spec_dot_bound(hw, a, b, acc, k, r->Some_0),
{
    let ma = aligned_magnitude(hw, a)?;
    let mb = aligned_magnitude(hw, b)?;
    let mc = dy_range_abs_max(acc.lo, acc.hi)?;
    let p = dy_mul_up(ma, mb)?;
    let dot = dy_mul_up(core_dy_from_int(k as i64 + 1), p)?;
    dy_add_up(dot, mc)
}

pub open spec fn spec_mma(
    hw: HwNumericProfile,
    a: FiniteInterval,
    b: FiniteInterval,
    acc: FiniteInterval,
    k: u32,
    fp8: bool,
    out: FiniteInterval,
) -> bool {
    let ty = if fp8 {
        NumDType::E4M3
    } else {
        NumDType::BF16
    };
    &&& 0 < k <= (if fp8 {
        32int
    } else {
        16int
    })
    &&& spec_dtype_bounds(hw, ty, a) && spec_dtype_bounds(hw, ty, b)
    &&& exists|total: CoreDy| #[trigger]
        spec_dot_bound(hw, a, b, acc, k, total) && spec_upper(
            total,
            hw.mma_bf16_step_rel,
            hw.mma_bf16_step_abs,
            out.hi,
        )
    &&& rat_eq(dy_to_rat(out.lo), rat_neg(dy_to_rat(out.hi)))
}

fn mma(
    hw: HwNumericProfile,
    a: FiniteInterval,
    b: FiniteInterval,
    acc: FiniteInterval,
    k: u32,
    fp8: bool,
) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_mma(hw, a, b, acc, k, fp8, r->Some_0),
{
    let ty = if fp8 {
        NumDType::E4M3
    } else {
        NumDType::BF16
    };
    if k == 0 || k > (if fp8 {
        32
    } else {
        16
    }) || !fits(hw, ty, a) || !fits(hw, ty, b) {
        return None;
    }
    let total = dot_bound(hw, a, b, acc, k)?;
    let hi = padded_upper(total, hw.mma_bf16_step_rel, hw.mma_bf16_step_abs)?;
    Some(FiniteInterval { lo: dy_neg(hi)?, hi })
}

/// Sorted buffer IDs allow bounded lookup without allocating by a caller-supplied ID.
fn lookup(bufs: &Vec<Buffer>, id: u32) -> (r: Option<usize>)
    ensures
        r is Some ==> r->Some_0 < bufs@.len() && bufs@[r->Some_0 as int].0 == id,
{
    let mut lo = 0usize;
    let mut hi = bufs.len();
    while lo < hi
        invariant
            lo <= hi <= bufs.len(),
        decreases hi - lo,
    {
        let m = lo + (hi - lo) / 2;
        if bufs[m].0 == id {
            return Some(m);
        }
        if bufs[m].0 < id {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    None
}

/// Readable inputs are finite in their declared format. Only narrow formats have
/// an implicit range; in particular a missing BF16 or F32 contract fails closed.
pub open spec fn spec_load(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    id: u32,
    ty: NumDType,
    out: FiniteInterval,
) -> bool {
    &&& spec_dtype_bounds(hw, ty, out)
    &&& exists|i: int|
        0 <= i < bufs.len() && #[trigger] bufs[i].0 == id && match bufs[i].1 {
            Some(x) => out.lo == x.lo && out.hi == x.hi,
            None => !bufs[i].2 && (ty is E4M3 || ty is F16) && out.hi == (if ty is E4M3 {
                CoreDy { m: 448, e: 0 }
            } else {
                CoreDy { m: 65504, e: 0 }
            }) && out.lo.m == -out.hi.m && out.lo.e == 0,
        }
}

fn load(hw: HwNumericProfile, bufs: &Vec<Buffer>, id: u32, ty: NumDType) -> (r: Option<
    FiniteInterval,
>)
    ensures
        r is Some ==> spec_load(hw, bufs@, id, ty, r->Some_0),
{
    let i = lookup(bufs, id)?;
    let iv = match bufs[i].1 {
        Some(x) => FiniteInterval { lo: x.lo, hi: x.hi },
        None if bufs[i].2 => return None,
        None => match ty {
            NumDType::E4M3 => FiniteInterval {
                lo: core_dy_from_int(-448),
                hi: core_dy_from_int(448),
            },
            NumDType::F16 => FiniteInterval {
                lo: core_dy_from_int(-65504),
                hi: core_dy_from_int(65504),
            },
            _ => return None,
        },
    };
    if fits(hw, ty, iv) {
        Some(iv)
    } else {
        None
    }
}

/// The input range is not a postcondition. Every subsequent read joins the initial
/// range with all reaching stores, regardless of whether their addresses might alias.
pub open spec fn spec_store(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    id: u32,
    ty: NumDType,
    iv: FiniteInterval,
    i: int,
) -> bool {
    &&& spec_interval_wf(hw, iv) && spec_dtype_bounds(hw, ty, iv)
    &&& 0 <= i < bufs.len() && bufs[i].0 == id && bufs[i].2
}

pub open spec fn defined(regs: Seq<Slot>, i: u32) -> bool {
    i < regs.len() && regs[i as int] is Some
}

pub open spec fn ext(regs: Seq<Slot>, i: u32) -> ExtendedInterval {
    regs[i as int]->Some_0
}

pub open spec fn value(regs: Seq<Slot>, i: u32) -> FiniteInterval {
    hull(ext(regs, i))
}

pub open spec fn bounded(regs: Seq<Slot>, i: u32) -> bool {
    defined(regs, i) && strict(ext(regs, i))
}

fn get(regs: &Vec<Slot>, i: u32) -> (r: Slot)
    ensures
        r is Some ==> defined(regs@, i) && r->Some_0 == ext(regs@, i),
{
    if (i as usize) < regs.len() {
        regs[i as usize]
    } else {
        None
    }
}

fn read(regs: &Vec<Slot>, i: u32) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> bounded(regs@, i) && r->Some_0 == value(regs@, i),
{
    let x = get(regs, i)?;
    if x.allow_pos_inf || x.allow_neg_inf {
        None
    } else {
        Some(FiniteInterval { lo: x.lo, hi: x.hi })
    }
}

pub open spec fn spec_add(
    hw: HwNumericProfile,
    x: FiniteInterval,
    y: FiniteInterval,
    sub: bool,
    out: FiniteInterval,
) -> bool {
    exists|s: FiniteInterval| #[trigger]
        spec_sum(x, y, sub, s) && spec_round(s, hw.f32_add_rel, hw.f32_subnormal_abs, out)
}

fn add(hw: HwNumericProfile, x: FiniteInterval, y: FiniteInterval, sub: bool) -> (r: Option<
    FiniteInterval,
>)
    ensures
        r is Some ==> spec_add(hw, x, y, sub, r->Some_0),
{
    let s = sum(x, y, sub)?;
    rounded(s, hw.f32_add_rel, hw.f32_subnormal_abs)
}

pub open spec fn spec_div(
    hw: HwNumericProfile,
    x: FiniteInterval,
    y: FiniteInterval,
    infinite: bool,
    out: FiniteInterval,
) -> bool {
    exists|inv: FiniteInterval| #[trigger]
        spec_reciprocal(hw, y, infinite, inv) && spec_multiply(hw, x, inv, false, out)
}

fn divide(hw: HwNumericProfile, x: FiniteInterval, y: FiniteInterval, infinite: bool) -> (r: Option<
    FiniteInterval,
>)
    ensures
        r is Some ==> spec_div(hw, x, y, infinite, r->Some_0),
{
    let inv = reciprocal(hw, y, infinite)?;
    multiply(hw, x, inv, false)
}

pub open spec fn spec_absolute(x: FiniteInterval, out: FiniteInterval) -> bool {
    &&& rat_eq(dy_to_rat(out.hi), spec_magnitude(x))
    &&& forall|z: SpecRat| #[trigger]
        rat_wf(z) && spec_interval_contains(x, z) ==> rat_le(dy_to_rat(out.lo), rat_abs(z))
}

fn absolute(x: FiniteInterval) -> (r: Option<FiniteInterval>)
    ensures
        r is Some ==> spec_absolute(x, r->Some_0),
{
    Some(FiniteInterval { lo: dy_range_abs_min(x.lo, x.hi)?, hi: dy_range_abs_max(x.lo, x.hi)? })
}

pub open spec fn spec_finite_eval(
    hw: HwNumericProfile,
    regs: Seq<Slot>,
    ins: NumInst,
    d: u32,
    out: FiniteInterval,
) -> bool {
    match ins {
        NumInst::ConstF32 { dst, val } => d == dst && out.lo == val && out.hi == val,
        NumInst::LoadGlobal { .. } => false,
        NumInst::CvtSat01 { dst, src } => d == dst && bounded(regs, src) && dy_to_rat(out.lo)
            == rat_zero() && dy_to_rat(out.hi) == rat_one(),
        NumInst::CvtToBf16 { dst, src } => d == dst && bounded(regs, src) && spec_round(
            value(regs, src),
            hw.bf16_cast_rel,
            hw.bf16_cast_abs,
            out,
        ) && spec_dtype_bounds(hw, NumDType::BF16, out),
        NumInst::CvtToE4m3Sat { dst, src } => d == dst && bounded(regs, src) && dy_to_rat(out.lo)
            == rat_from_int(-448) && dy_to_rat(out.hi) == rat_from_int(448),
        NumInst::CvtU32ToF32 { dst, lo, hi } => d == dst && lo <= hi && spec_round(
            FiniteInterval {
                lo: CoreDy { m: lo as i128, e: 0 },
                hi: CoreDy { m: hi as i128, e: 0 },
            },
            hw.f32_add_rel,
            hw.f32_subnormal_abs,
            out,
        ),
        NumInst::Add { dst, a, b } => d == dst && bounded(regs, a) && bounded(regs, b) && spec_add(
            hw,
            value(regs, a),
            value(regs, b),
            false,
            out,
        ),
        NumInst::Sub { dst, a, b } => d == dst && bounded(regs, a) && bounded(regs, b) && spec_add(
            hw,
            value(regs, a),
            value(regs, b),
            true,
            out,
        ),
        NumInst::Mul { dst, a, b } => d == dst && bounded(regs, a) && bounded(regs, b)
            && spec_multiply(hw, value(regs, a), value(regs, b), a == b, out),
        NumInst::Fma { dst, a, b, c } => d == dst && bounded(regs, a) && bounded(regs, b)
            && bounded(regs, c) && spec_fma(
            hw,
            value(regs, a),
            value(regs, b),
            value(regs, c),
            a == b,
            out,
        ),
        NumInst::Neg { dst, src } => d == dst && bounded(regs, src) && rat_eq(
            dy_to_rat(out.lo),
            rat_neg(dy_to_rat(value(regs, src).hi)),
        ) && rat_eq(dy_to_rat(out.hi), rat_neg(dy_to_rat(value(regs, src).lo))),
        NumInst::Abs { dst, src } => d == dst && bounded(regs, src) && spec_absolute(
            value(regs, src),
            out,
        ),
        NumInst::Min { dst, a, b } => d == dst && bounded(regs, a) && bounded(regs, b) && rat_eq(
            dy_to_rat(out.lo),
            rat_min(dy_to_rat(value(regs, a).lo), dy_to_rat(value(regs, b).lo)),
        ) && rat_eq(
            dy_to_rat(out.hi),
            rat_min(dy_to_rat(value(regs, a).hi), dy_to_rat(value(regs, b).hi)),
        ),
        NumInst::Rsqrt { dst, src } => d == dst && bounded(regs, src) && spec_root(
            hw,
            value(regs, src),
            true,
            out,
        ),
        NumInst::Sqrt { dst, src } => d == dst && bounded(regs, src) && spec_root(
            hw,
            value(regs, src),
            false,
            out,
        ),
        NumInst::Ex2 { dst, src, .. } => d == dst && bounded(regs, src) && spec_ex2(
            hw,
            value(regs, src),
            out,
        ),
        NumInst::Lg2 { dst, src } => d == dst && bounded(regs, src) && spec_sfu(
            hw,
            value(regs, src),
            true,
            out,
        ),
        NumInst::Cos { dst, src } | NumInst::Sin { dst, src } => d == dst && bounded(regs, src)
            && spec_sfu(hw, value(regs, src), false, out),
        NumInst::BitCastExp2Scale { dst, clamped_exp_src, min_exp, max_exp } => d == dst && bounded(
            regs,
            clamped_exp_src,
        ) && spec_scale(value(regs, clamped_exp_src), min_exp, max_exp, out),
        NumInst::MmaBf16Step { dst, a_iv_reg, b_iv_reg, acc, k_len }
        | NumInst::MmaE4m3Step { dst, a_iv_reg, b_iv_reg, acc, k_len } => d == dst && bounded(
            regs,
            a_iv_reg,
        ) && bounded(regs, b_iv_reg) && bounded(regs, acc) && spec_mma(
            hw,
            value(regs, a_iv_reg),
            value(regs, b_iv_reg),
            value(regs, acc),
            k_len,
            ins is MmaE4m3Step,
            out,
        ),
        NumInst::ConstNegInf { .. }
        | NumInst::LoadShared { .. }
        | NumInst::Mov { .. }
        | NumInst::ShflBfly { .. }
        | NumInst::ShflXor { .. }
        | NumInst::Selp { .. }
        | NumInst::Max { .. }
        | NumInst::Rcp { .. }
        | NumInst::Div { .. }
        | NumInst::StoreGlobal { .. }
        | NumInst::StoreShared { .. }
        | NumInst::AssumeLowerBound { .. } => false,
    }
}

fn finite_eval(hw: HwNumericProfile, regs: &Vec<Slot>, ins: NumInst) -> (r: Option<
    (u32, FiniteInterval),
>)
    ensures
        r is Some ==> spec_finite_eval(hw, regs@, ins, (r->Some_0).0, (r->Some_0).1),
{
    let result = match ins {
        NumInst::ConstF32 { dst, val } => (dst, FiniteInterval { lo: val, hi: val }),
        NumInst::LoadGlobal { .. } => return None,
        NumInst::CvtSat01 { dst, src } => {
            read(regs, src)?;
            (dst, FiniteInterval { lo: core_dy_zero(), hi: core_dy_one() })
        },
        NumInst::CvtToBf16 { dst, src } => {
            let out = rounded(read(regs, src)?, hw.bf16_cast_rel, hw.bf16_cast_abs)?;
            if !fits(hw, NumDType::BF16, out) {
                return None;
            }
            (dst, out)
        },
        NumInst::CvtToE4m3Sat { dst, src } => {
            read(regs, src)?;
            (dst, FiniteInterval { lo: core_dy_from_int(-448), hi: core_dy_from_int(448) })
        },
        NumInst::CvtU32ToF32 { dst, lo, hi } => {
            if lo > hi {
                return None;
            }
            let raw = FiniteInterval {
                lo: core_dy_from_int(lo as i64),
                hi: core_dy_from_int(hi as i64),
            };
            (dst, rounded(raw, hw.f32_add_rel, hw.f32_subnormal_abs)?)
        },
        NumInst::Add { dst, a, b } => (dst, add(hw, read(regs, a)?, read(regs, b)?, false)?),
        NumInst::Sub { dst, a, b } => (dst, add(hw, read(regs, a)?, read(regs, b)?, true)?),
        NumInst::Mul { dst, a, b } => (dst, multiply(hw, read(regs, a)?, read(regs, b)?, a == b)?),
        NumInst::Fma { dst, a, b, c } => (
            dst,
            fma(hw, read(regs, a)?, read(regs, b)?, read(regs, c)?, a == b)?,
        ),
        NumInst::Neg { dst, src } => {
            let x = read(regs, src)?;
            (dst, FiniteInterval { lo: dy_neg(x.hi)?, hi: dy_neg(x.lo)? })
        },
        NumInst::Abs { dst, src } => (dst, absolute(read(regs, src)?)?),
        NumInst::Min { dst, a, b } => {
            let x = read(regs, a)?;
            let y = read(regs, b)?;
            (dst, FiniteInterval { lo: dy_min(x.lo, y.lo), hi: dy_min(x.hi, y.hi) })
        },
        NumInst::Rsqrt { dst, src } => (dst, root(hw, read(regs, src)?, true)?),
        NumInst::Sqrt { dst, src } => (dst, root(hw, read(regs, src)?, false)?),
        NumInst::Ex2 { dst, src, .. } => (dst, ex2(hw, read(regs, src)?)?),
        NumInst::Lg2 { dst, src } => (dst, sfu(hw, read(regs, src)?, true)?),
        NumInst::Cos { dst, src } | NumInst::Sin { dst, src } => (
            dst,
            sfu(hw, read(regs, src)?, false)?,
        ),
        NumInst::BitCastExp2Scale { dst, clamped_exp_src, min_exp, max_exp } => (
            dst,
            scale(read(regs, clamped_exp_src)?, min_exp, max_exp)?,
        ),
        NumInst::MmaBf16Step { dst, a_iv_reg, b_iv_reg, acc, k_len }
        | NumInst::MmaE4m3Step { dst, a_iv_reg, b_iv_reg, acc, k_len } => {
            let fp8 = matches!(ins,NumInst::MmaE4m3Step {..});
            (
                dst,
                mma(
                    hw,
                    read(regs, a_iv_reg)?,
                    read(regs, b_iv_reg)?,
                    read(regs, acc)?,
                    k_len,
                    fp8,
                )?,
            )
        },
        NumInst::ConstNegInf { .. }
        | NumInst::LoadShared { .. }
        | NumInst::Mov { .. }
        | NumInst::ShflBfly { .. }
        | NumInst::ShflXor { .. }
        | NumInst::Selp { .. }
        | NumInst::Max { .. }
        | NumInst::Rcp { .. }
        | NumInst::Div { .. }
        | NumInst::StoreGlobal { .. }
        | NumInst::StoreShared { .. }
        | NumInst::AssumeLowerBound { .. } => return None,
    };
    Some(result)
}

/// Multiplication by a *strictly* positive finite factor cannot form zero times
/// infinity. Rounding a nonnegative product plus a finite, nonnegative F32 addend
/// cannot decrease the addend, including under directed rounding.
pub open spec fn spec_positive_product(x: ExtendedInterval, y: ExtendedInterval) -> bool {
    &&& x.allow_pos_inf && !x.allow_neg_inf && x.lo.m >= 0
    &&& strict(y) && y.lo.m > 0
}

pub open spec fn spec_unbounded(hw: HwNumericProfile, lo: CoreDy, out: ExtendedInterval) -> bool {
    out.allow_pos_inf && !out.allow_neg_inf && out.lo == lo && out.hi == hw.f32_max_finite
}

fn unbounded(hw: HwNumericProfile, lo: CoreDy) -> (out: ExtendedInterval)
    ensures
        spec_unbounded(hw, lo, out),
{
    ExtendedInterval { lo, hi: hw.f32_max_finite, allow_pos_inf: true, allow_neg_inf: false }
}

pub open spec fn spec_extended_max(
    x: ExtendedInterval,
    y: ExtendedInterval,
    out: ExtendedInterval,
) -> bool {
    &&& out.allow_neg_inf == (x.allow_neg_inf && y.allow_neg_inf)
    &&& out.allow_pos_inf == (x.allow_pos_inf || y.allow_pos_inf)
    &&& rat_eq(dy_to_rat(out.hi), rat_max(dy_to_rat(x.hi), dy_to_rat(y.hi)))
    &&& if x.allow_neg_inf && y.allow_neg_inf {
        rat_eq(dy_to_rat(out.lo), rat_min(dy_to_rat(x.lo), dy_to_rat(y.lo)))
    } else if x.allow_neg_inf {
        out.lo == y.lo
    } else if y.allow_neg_inf {
        out.lo == x.lo
    } else {
        rat_eq(dy_to_rat(out.lo), rat_max(dy_to_rat(x.lo), dy_to_rat(y.lo)))
    }
}

pub open spec fn spec_eval(
    hw: HwNumericProfile,
    regs: Seq<Slot>,
    ins: NumInst,
    d: u32,
    out: ExtendedInterval,
) -> bool {
    (strict(out) && spec_finite_eval(hw, regs, ins, d, hull(out))) || match ins {
        NumInst::ConstNegInf { dst } => d == dst && !out.allow_pos_inf && out.allow_neg_inf
            && out.lo.m == 0 && out.hi.m == 0,
        NumInst::LoadShared { .. } => false,
        NumInst::Mov { dst, src }
        | NumInst::ShflBfly { dst, src }
        | NumInst::ShflXor { dst, src, .. } => d == dst && defined(regs, src) && out == ext(
            regs,
            src,
        ),
        NumInst::Selp { dst, a, b } => d == dst && defined(regs, a) && defined(regs, b)
            && spec_extended_subset(ext(regs, a), out) && spec_extended_subset(ext(regs, b), out),
        NumInst::Max { dst, a, b } => d == dst && defined(regs, a) && defined(regs, b)
            && spec_extended_max(ext(regs, a), ext(regs, b), out),
        NumInst::Ex2 { dst, src, .. } => d == dst && bounded(regs, src) && !rat_le(
            dy_to_rat(value(regs, src).hi),
            rat_from_int(126),
        ) && spec_unbounded(hw, CoreDy { m: 0, e: 0 }, out),
        NumInst::Mul { dst, a, b } | NumInst::Fma { dst, a, b, .. } => d == dst && defined(regs, a)
            && defined(regs, b) && (spec_positive_product(ext(regs, a), ext(regs, b))
            || spec_positive_product(ext(regs, b), ext(regs, a))) && match ins {
            NumInst::Fma { c, .. } => bounded(regs, c) && value(regs, c).lo.m >= 0
                && spec_unbounded(hw, value(regs, c).lo, out),
            _ => spec_unbounded(hw, CoreDy { m: 0, e: 0 }, out),
        },
        NumInst::Add { dst, a, b } => d == dst && defined(regs, a) && defined(regs, b) && ((
        spec_positive_product(ext(regs, a), ext(regs, b)) && spec_unbounded(
            hw,
            value(regs, b).lo,
            out,
        )) || (spec_positive_product(ext(regs, b), ext(regs, a)) && spec_unbounded(
            hw,
            value(regs, a).lo,
            out,
        ))),
        NumInst::Rcp { dst, src } => d == dst && defined(regs, src) && !ext(regs, src).allow_neg_inf
            && strict(out) && spec_reciprocal(
            hw,
            value(regs, src),
            ext(regs, src).allow_pos_inf,
            hull(out),
        ),
        NumInst::Div { dst, num, den } => d == dst && bounded(regs, num) && defined(regs, den)
            && !ext(regs, den).allow_neg_inf && strict(out) && spec_div(
            hw,
            value(regs, num),
            value(regs, den),
            ext(regs, den).allow_pos_inf,
            hull(out),
        ),
        _ => false,
    }
}

fn positive_product(x: ExtendedInterval, y: ExtendedInterval) -> (ok: bool)
    ensures
        ok <==> spec_positive_product(x, y),
{
    x.allow_pos_inf && !x.allow_neg_inf && x.lo.m >= 0 && !y.allow_pos_inf && !y.allow_neg_inf
        && y.lo.m > 0
}

/// Candidate generation may reuse this transfer; replay still checks every step independently.
fn eval(hw: HwNumericProfile, regs: &Vec<Slot>, ins: NumInst) -> (r: Option<
    (u32, ExtendedInterval),
>)
    ensures
        r is Some ==> spec_eval(hw, regs@, ins, (r->Some_0).0, (r->Some_0).1),
{
    match ins {
        NumInst::ConstNegInf { dst } => return Some(
            (
                dst,
                ExtendedInterval {
                    lo: core_dy_zero(),
                    hi: core_dy_zero(),
                    allow_neg_inf: true,
                    allow_pos_inf: false,
                },
            ),
        ),
        NumInst::LoadShared { .. } => return None,
        NumInst::Mov { dst, src }
        | NumInst::ShflBfly { dst, src }
        | NumInst::ShflXor { dst, src, .. } => return Some((dst, get(regs, src)?)),
        NumInst::Selp { dst, a, b } => return Some(
            (dst, extended_join(get(regs, a)?, get(regs, b)?)),
        ),
        NumInst::Max { dst, a, b } => {
            let x = get(regs, a)?;
            let y = get(regs, b)?;
            let lo = if x.allow_neg_inf && y.allow_neg_inf {
                dy_min(x.lo, y.lo)
            } else if x.allow_neg_inf {
                y.lo
            } else if y.allow_neg_inf {
                x.lo
            } else {
                dy_max(x.lo, y.lo)
            };
            return Some(
                (
                    dst,
                    ExtendedInterval {
                        lo,
                        hi: dy_max(x.hi, y.hi),
                        allow_neg_inf: x.allow_neg_inf && y.allow_neg_inf,
                        allow_pos_inf: x.allow_pos_inf || y.allow_pos_inf,
                    },
                ),
            );
        },
        NumInst::Ex2 { dst, src, .. } => {
            if !dy_le(read(regs, src)?.hi, core_dy_from_int(126)) {
                return Some((dst, unbounded(hw, core_dy_zero())));
            }
        },
        NumInst::Mul { dst, a, b }
        | NumInst::Fma { dst, a, b, .. }
        | NumInst::Add { dst, a, b } => {
            let x = get(regs, a)?;
            let y = get(regs, b)?;
            if positive_product(x, y) || positive_product(y, x) {
                let lo = match ins {
                    NumInst::Fma { c, .. } => read(regs, c)?.lo,
                    NumInst::Add { .. } => if x.allow_pos_inf {
                        y.lo
                    } else {
                        x.lo
                    },
                    _ => core_dy_zero(),
                };
                if lo.m < 0 {
                    return None;
                }
                return Some((dst, unbounded(hw, lo)));
            }
        },
        NumInst::Rcp { dst, src } => {
            let x = get(regs, src)?;
            if x.allow_neg_inf {
                return None;
            }
            return Some(
                (
                    dst,
                    extend(reciprocal(hw, FiniteInterval { lo: x.lo, hi: x.hi }, x.allow_pos_inf)?),
                ),
            );
        },
        NumInst::Div { dst, num, den } => {
            let x = get(regs, den)?;
            if x.allow_neg_inf {
                return None;
            }
            return Some(
                (
                    dst,
                    extend(
                        divide(
                            hw,
                            read(regs, num)?,
                            FiniteInterval { lo: x.lo, hi: x.hi },
                            x.allow_pos_inf,
                        )?,
                    ),
                ),
            );
        },
        _ => {},
    }
    let (d, x) = finite_eval(hw, regs, ins)?;
    Some((d, extend(x)))
}

pub open spec fn spec_regs_wf(hw: HwNumericProfile, regs: Seq<Slot>) -> bool {
    forall|i: int|
        0 <= i < regs.len() && #[trigger] regs[i] is Some ==> spec_interval_wf(
            hw,
            hull(regs[i]->Some_0),
        )
}

fn check_row(hw: HwNumericProfile, row: &Vec<Slot>, clean: bool) -> (ok: bool)
    ensures
        ok ==> spec_regs_wf(hw, row@) && (clean ==> forall|i: int|
            0 <= i < row.len() ==> #[trigger] row@[i] is None),
{
    let mut i = 0usize;
    while i < row.len()
        invariant
            i <= row.len(),
            forall|j: int|
                0 <= j < i && #[trigger] row@[j] is Some ==> !clean && spec_interval_wf(
                    hw,
                    hull(row@[j]->Some_0),
                ),
        decreases row.len() - i,
    {
        if let Some(iv) = row[i] {
            if clean || !finite(hw, FiniteInterval { lo: iv.lo, hi: iv.hi }) {
                return false;
            }
        }
        i += 1;
    }
    true
}

pub open spec fn spec_dst(i: NumInst) -> Option<u32> {
    match i {
        NumInst::ConstF32 { dst, .. }
        | NumInst::ConstNegInf { dst, .. }
        | NumInst::LoadGlobal { dst, .. }
        | NumInst::LoadShared { dst, .. }
        | NumInst::Mov { dst, .. }
        | NumInst::CvtSat01 { dst, .. }
        | NumInst::CvtToBf16 { dst, .. }
        | NumInst::CvtToE4m3Sat { dst, .. }
        | NumInst::CvtU32ToF32 { dst, .. }
        | NumInst::Add { dst, .. }
        | NumInst::Sub { dst, .. }
        | NumInst::Mul { dst, .. }
        | NumInst::Fma { dst, .. }
        | NumInst::Neg { dst, .. }
        | NumInst::Abs { dst, .. }
        | NumInst::Min { dst, .. }
        | NumInst::Max { dst, .. }
        | NumInst::Selp { dst, .. }
        | NumInst::Rcp { dst, .. }
        | NumInst::Div { dst, .. }
        | NumInst::Rsqrt { dst, .. }
        | NumInst::Sqrt { dst, .. }
        | NumInst::Ex2 { dst, .. }
        | NumInst::Lg2 { dst, .. }
        | NumInst::Cos { dst, .. }
        | NumInst::Sin { dst, .. }
        | NumInst::BitCastExp2Scale { dst, .. }
        | NumInst::ShflBfly { dst, .. }
        | NumInst::ShflXor { dst, .. }
        | NumInst::MmaBf16Step { dst, .. }
        | NumInst::MmaE4m3Step { dst, .. } => Some(dst),
        NumInst::StoreShared { .. }
        | NumInst::StoreGlobal { .. }
        | NumInst::AssumeLowerBound { .. } => None,
    }
}

fn destination(i: NumInst) -> (r: Option<u32>)
    ensures
        r == spec_dst(i),
{
    match i {
        NumInst::ConstF32 { dst, .. }
        | NumInst::ConstNegInf { dst, .. }
        | NumInst::LoadGlobal { dst, .. }
        | NumInst::LoadShared { dst, .. }
        | NumInst::Mov { dst, .. }
        | NumInst::CvtSat01 { dst, .. }
        | NumInst::CvtToBf16 { dst, .. }
        | NumInst::CvtToE4m3Sat { dst, .. }
        | NumInst::CvtU32ToF32 { dst, .. }
        | NumInst::Add { dst, .. }
        | NumInst::Sub { dst, .. }
        | NumInst::Mul { dst, .. }
        | NumInst::Fma { dst, .. }
        | NumInst::Neg { dst, .. }
        | NumInst::Abs { dst, .. }
        | NumInst::Min { dst, .. }
        | NumInst::Max { dst, .. }
        | NumInst::Selp { dst, .. }
        | NumInst::Rcp { dst, .. }
        | NumInst::Div { dst, .. }
        | NumInst::Rsqrt { dst, .. }
        | NumInst::Sqrt { dst, .. }
        | NumInst::Ex2 { dst, .. }
        | NumInst::Lg2 { dst, .. }
        | NumInst::Cos { dst, .. }
        | NumInst::Sin { dst, .. }
        | NumInst::BitCastExp2Scale { dst, .. }
        | NumInst::ShflBfly { dst, .. }
        | NumInst::ShflXor { dst, .. }
        | NumInst::MmaBf16Step { dst, .. }
        | NumInst::MmaE4m3Step { dst, .. } => Some(dst),
        NumInst::StoreShared { .. }
        | NumInst::StoreGlobal { .. }
        | NumInst::AssumeLowerBound { .. } => None,
    }
}

/// Follow reaching definitions, never names alone. A shuffle moves another lane's
/// value, so only the unshuffled arm of max(x, shuffle(x)) proves x <= result.
pub open spec fn spec_dominated(code: Seq<NumInst>, pc: int, a: u32, b: u32, fuel: nat) -> bool
    decreases fuel,
{
    if a == b {
        true
    } else if pc <= 0 || fuel == 0 {
        false
    } else {
        let i = code[pc - 1];
        &&& spec_dst(i) != Some(a)
        &&& if spec_dst(i) == Some(b) {
            match i {
                NumInst::Max { a: x, b: y, .. } => spec_dominated(
                    code,
                    pc - 1,
                    a,
                    x,
                    (fuel - 1) as nat,
                ) || spec_dominated(code, pc - 1, a, y, (fuel - 1) as nat),
                NumInst::Mov { src, .. } => spec_dominated(code, pc - 1, a, src, (fuel - 1) as nat),
                _ => false,
            }
        } else {
            spec_dominated(code, pc - 1, a, b, (fuel - 1) as nat)
        }
    }
}

/// A lane can be ordered in integer units of the smallest binary32 subnormal.
/// The relation needs only the frame rule, copies and maxima; no equality across
/// a shuffle (or between registers that merely have equal intervals) is used.
pub open spec fn lane_order_step(
    i: NumInst,
    before: spec_fn(u32) -> int,
    after: spec_fn(u32) -> int,
) -> bool {
    &&& forall|r: u32| spec_dst(i) != Some(r) ==> #[trigger] after(r) == before(r)
    &&& match i {
        NumInst::Max { dst, a, b } => after(dst) == combine(before(a), before(b), false),
        NumInst::Mov { dst, src } => after(dst) == before(src),
        _ => true,
    }
}

pub proof fn lemma_sub_le_zero(
    code: Seq<NumInst>,
    lane: Seq<spec_fn(u32) -> int>,
    pc: int,
    a: u32,
    b: u32,
    fuel: nat,
)
    requires
        0 <= pc <= code.len(),
        lane.len() == code.len() + 1,
        forall|j: int|
            0 <= j < code.len() ==> lane_order_step(#[trigger] code[j], lane[j], lane[j + 1]),
        spec_dominated(code, pc, a, b, fuel),
    ensures
        (lane[pc])(a) - (lane[pc])(b) <= 0,
    decreases fuel,
{
    if a != b {
        assert(pc > 0 && fuel > 0);
        let i = code[pc - 1];
        assert(lane_order_step(i, lane[pc - 1], lane[pc]));
        if spec_dst(i) != Some(b) {
            lemma_sub_le_zero(code, lane, pc - 1, a, b, (fuel - 1) as nat);
        } else {
            match i {
                NumInst::Max { a: x, b: y, .. } => {
                    if spec_dominated(code, pc - 1, a, x, (fuel - 1) as nat) {
                        lemma_sub_le_zero(code, lane, pc - 1, a, x, (fuel - 1) as nat);
                    } else {
                        lemma_sub_le_zero(code, lane, pc - 1, a, y, (fuel - 1) as nat);
                    }
                },
                NumInst::Mov { src, .. } => lemma_sub_le_zero(
                    code,
                    lane,
                    pc - 1,
                    a,
                    src,
                    (fuel - 1) as nat,
                ),
                _ => {},
            }
        }
    }
}

fn dominated(code: &Vec<NumInst>, pc: usize, a: u32, b: u32, fuel: u32) -> (ok: bool)
    requires
        pc <= code.len(),
    ensures
        ok ==> spec_dominated(code@, pc as int, a, b, fuel as nat),
    decreases fuel,
{
    if a == b {
        return true;
    }
    if pc == 0 || fuel == 0 {
        return false;
    }
    let i = code[pc - 1];
    if let Some(d) = destination(i) {
        if d == a {
            return false;
        }
        if d == b {
            return match i {
                NumInst::Max { a: x, b: y, .. } => dominated(code, pc - 1, a, x, fuel - 1)
                    || dominated(code, pc - 1, a, y, fuel - 1),
                NumInst::Mov { src, .. } => dominated(code, pc - 1, a, src, fuel - 1),
                _ => false,
            };
        }
    }
    dominated(code, pc - 1, a, b, fuel - 1)
}

/// Four scores per lane. The two identical XOR trees first reduce maxima and
/// then weights. All temporaries must be fresh relative to the inputs and sum.
#[derive(Copy, Clone)]
pub struct SoftmaxTile {
    pub base: u32,
    pub scores: [u32; 4],
    pub previous: u32,
}

pub open spec fn spec_tile_op(w: SoftmaxTile, j: int, i: NumInst) -> bool {
    let base = w.base;
    let s = w.scores;
    match j as usize {
        0 => i == NumInst::Max { dst: base, a: s[0], b: s[1] },
        1 => i == NumInst::Max { dst: (base + 1) as u32, a: s[2], b: s[3] },
        2 => i == NumInst::Max { dst: (base + 2) as u32, a: base, b: (base + 1) as u32 },
        3 => i == NumInst::ShflXor { dst: (base + 3) as u32, src: (base + 2) as u32, offset: 2 },
        4 => i == NumInst::Max {
            dst: (base + 4) as u32,
            a: (base + 2) as u32,
            b: (base + 3) as u32,
        },
        5 => i == NumInst::ShflXor { dst: (base + 5) as u32, src: (base + 4) as u32, offset: 1 },
        6 => i == NumInst::Max {
            dst: (base + 6) as u32,
            a: (base + 4) as u32,
            b: (base + 5) as u32,
        },
        7 => i == NumInst::Max { dst: (base + 7) as u32, a: w.previous, b: (base + 6) as u32 },
        8 => i == NumInst::Sub { dst: (base + 8) as u32, a: w.previous, b: (base + 7) as u32 },
        9 => i == NumInst::Ex2 { dst: (base + 9) as u32, src: (base + 8) as u32, ftz: true },
        10 => i == NumInst::Sub { dst: (base + 10) as u32, a: s[0], b: (base + 7) as u32 },
        11 => i == NumInst::Ex2 { dst: (base + 11) as u32, src: (base + 10) as u32, ftz: true },
        12 => i == NumInst::Sub { dst: (base + 12) as u32, a: s[1], b: (base + 7) as u32 },
        13 => i == NumInst::Ex2 { dst: (base + 13) as u32, src: (base + 12) as u32, ftz: true },
        14 => i == NumInst::Sub { dst: (base + 14) as u32, a: s[2], b: (base + 7) as u32 },
        15 => i == NumInst::Ex2 { dst: (base + 15) as u32, src: (base + 14) as u32, ftz: true },
        16 => i == NumInst::Sub { dst: (base + 16) as u32, a: s[3], b: (base + 7) as u32 },
        17 => i == NumInst::Ex2 { dst: (base + 17) as u32, src: (base + 16) as u32, ftz: true },
        18 => i == NumInst::Add {
            dst: (base + 18) as u32,
            a: (base + 11) as u32,
            b: (base + 13) as u32,
        },
        19 => i == NumInst::Add {
            dst: (base + 19) as u32,
            a: (base + 15) as u32,
            b: (base + 17) as u32,
        },
        20 => i == NumInst::Add {
            dst: (base + 20) as u32,
            a: (base + 18) as u32,
            b: (base + 19) as u32,
        },
        21 => i == NumInst::ShflXor { dst: (base + 21) as u32, src: (base + 20) as u32, offset: 2 },
        22 => i == NumInst::Add {
            dst: (base + 22) as u32,
            a: (base + 20) as u32,
            b: (base + 21) as u32,
        },
        23 => i == NumInst::ShflXor { dst: (base + 23) as u32, src: (base + 22) as u32, offset: 1 },
        24 => i == NumInst::Add {
            dst: (base + 24) as u32,
            a: (base + 22) as u32,
            b: (base + 23) as u32,
        },
        _ => false,
    }
}

fn tile_op(w: SoftmaxTile, j: usize, i: NumInst) -> (ok: bool)
    requires
        w.base <= u32::MAX - 24,
    ensures
        ok ==> spec_tile_op(w, j as int, i),
{
    let base = w.base;
    let s = w.scores;
    match j {
        0 => matches!(i,NumInst::Max{dst,a:x,b:y} if dst==base && x==s[0] && y==s[1]),
        1 => matches!(i,NumInst::Max{dst,a:x,b:y} if dst==base+1 && x==s[2] && y==s[3]),
        2 => matches!(i,NumInst::Max{dst,a:x,b:y} if dst==base+2 && x==base && y==base+1),
        3 => matches!(i,NumInst::ShflXor{dst,src:x,offset:y} if dst==base+3 && x==base+2 && y==2),
        4 => matches!(i,NumInst::Max{dst,a:x,b:y} if dst==base+4 && x==base+2 && y==base+3),
        5 => matches!(i,NumInst::ShflXor{dst,src:x,offset:y} if dst==base+5 && x==base+4 && y==1),
        6 => matches!(i,NumInst::Max{dst,a:x,b:y} if dst==base+6 && x==base+4 && y==base+5),
        7 => matches!(i,NumInst::Max{dst,a:x,b:y} if dst==base+7 && x==w.previous && y==base+6),
        8 => matches!(i,NumInst::Sub{dst,a:x,b:y} if dst==base+8 && x==w.previous && y==base+7),
        9 => matches!(i,NumInst::Ex2{dst,src:x,ftz:y} if dst==base+9 && x==base+8 && y),
        10 => matches!(i,NumInst::Sub{dst,a:x,b:y} if dst==base+10 && x==s[0] && y==base+7),
        11 => matches!(i,NumInst::Ex2{dst,src:x,ftz:y} if dst==base+11 && x==base+10 && y),
        12 => matches!(i,NumInst::Sub{dst,a:x,b:y} if dst==base+12 && x==s[1] && y==base+7),
        13 => matches!(i,NumInst::Ex2{dst,src:x,ftz:y} if dst==base+13 && x==base+12 && y),
        14 => matches!(i,NumInst::Sub{dst,a:x,b:y} if dst==base+14 && x==s[2] && y==base+7),
        15 => matches!(i,NumInst::Ex2{dst,src:x,ftz:y} if dst==base+15 && x==base+14 && y),
        16 => matches!(i,NumInst::Sub{dst,a:x,b:y} if dst==base+16 && x==s[3] && y==base+7),
        17 => matches!(i,NumInst::Ex2{dst,src:x,ftz:y} if dst==base+17 && x==base+16 && y),
        18 => matches!(i,NumInst::Add{dst,a:x,b:y} if dst==base+18 && x==base+11 && y==base+13),
        19 => matches!(i,NumInst::Add{dst,a:x,b:y} if dst==base+19 && x==base+15 && y==base+17),
        20 => matches!(i,NumInst::Add{dst,a:x,b:y} if dst==base+20 && x==base+18 && y==base+19),
        21 => matches!(i,NumInst::ShflXor{dst,src:x,offset:y} if dst==base+21 && x==base+20 && y==2),
        22 => matches!(i,NumInst::Add{dst,a:x,b:y} if dst==base+22 && x==base+20 && y==base+21),
        23 => matches!(i,NumInst::ShflXor{dst,src:x,offset:y} if dst==base+23 && x==base+22 && y==1),
        24 => matches!(i,NumInst::Add{dst,a:x,b:y} if dst==base+24 && x==base+22 && y==base+23),
        _ => false,
    }
}

/// A single initial maximum and the final copy of the common reduction result
/// preserve a uniform origin within each four-lane group on every iteration.
pub open spec fn spec_tile(
    code: Seq<NumInst>,
    pc: int,
    origin: Seq<Slot>,
    w: SoftmaxTile,
    sum: u32,
) -> bool {
    let b = w.base;
    &&& 25 <= pc && pc + 1 < code.len() && b <= u32::MAX - 24
    &&& w.previous < b && sum < b && sum != w.previous
    &&& w.scores[0] < b && w.scores[1] < b && w.scores[2] < b && w.scores[3] < b
    &&& bounded(origin, w.previous) && value(origin, w.previous).lo == value(origin, w.previous).hi
    &&& forall|j: int| 0 <= j < 25 ==> #[trigger] spec_tile_op(w, j, code[pc - 25 + j])
    &&& code[pc] == NumInst::Fma { dst: sum, a: sum, b: (b + 9) as u32, c: (b + 24) as u32 }
    &&& code.last() == NumInst::Mov { dst: w.previous, src: (b + 7) as u32 }
    &&& forall|j: int|
        0 <= j < code.len() - 1 ==> #[trigger] spec_dst(code[j]) != Some(w.previous) && (j > pc
            ==> spec_dst(code[j]) != Some((b + 7) as u32))
}

fn tile(code: &Vec<NumInst>, pc: usize, origin: &Vec<Slot>, sum: u32) -> (r: Option<SoftmaxTile>)
    ensures
        r is Some ==> spec_tile(code@, pc as int, origin@, r->Some_0, sum),
{
    if pc < 25 || pc >= code.len() || pc + 1 >= code.len() {
        return None;
    }
    let (base, x, y) = match code[pc - 25] {
        NumInst::Max { dst, a, b } => (dst, a, b),
        _ => return None,
    };
    let (u, v) = match code[pc - 24] {
        NumInst::Max { a, b, .. } => (a, b),
        _ => return None,
    };
    let previous = match code[pc - 18] {
        NumInst::Max { a, .. } => a,
        _ => return None,
    };
    if base > u32::MAX - 24 || x >= base || y >= base || u >= base || v >= base || previous >= base
        || sum >= base || sum == previous {
        return None;
    }
    match code[pc] {
        NumInst::Fma { dst, a, b, c } if dst == sum && a == sum && b == base + 9 && c == base
            + 24 => {},
        _ => return None,
    }
    match code[code.len() - 1] {
        NumInst::Mov { dst, src } if dst == previous && src == base + 7 => {},
        _ => return None,
    }
    let m = read(origin, previous)?;
    if m.lo.m != m.hi.m || m.lo.e != m.hi.e {
        return None;
    }
    let w = SoftmaxTile { base, scores: [x, y, u, v], previous };
    let mut j = 0usize;
    while j < 25
        invariant
            j <= 25,
            25 <= pc < code.len(),
            w.base <= u32::MAX - 24,
            forall|k: int| 0 <= k < j ==> #[trigger] spec_tile_op(w, k, code@[pc - 25 + k]),
        decreases 25 - j,
    {
        if !tile_op(w, j, code[pc - 25 + j]) {
            return None;
        }
        j += 1;
    }
    let mut k = 0usize;
    while k < code.len() - 1
        invariant
            k < code.len(),
            base <= u32::MAX - 24,
            forall|q: int|
                0 <= q < k ==> #[trigger] spec_dst(code@[q]) != Some(previous) && (q > pc
                    ==> spec_dst(code@[q]) != Some((base + 7) as u32)),
        decreases code.len() - k,
    {
        if let Some(d) = destination(code[k]) {
            if d == previous || (k > pc && d == base + 7) {
                return None;
            }
        }
        k += 1;
    }
    Some(w)
}

/// A winning lane contributes exp2(0), irrespective of underflow in all other
/// lanes. Use a max to lower-bound each rounded sum of nonnegative machine terms;
/// associativity of floating addition is not needed. The old origin is uniform.
pub open spec fn butterfly(x: Seq<int>, t: u32) -> int {
    combine(
        combine(x[t as int], x[(t ^ 2u32) as int], false),
        combine(x[(t ^ 1u32) as int], x[((t ^ 1u32) ^ 2u32) as int], false),
        false,
    )
}

pub open spec fn local_max(x: Seq<int>) -> int {
    combine(combine(x[0], x[1], false), combine(x[2], x[3], false), false)
}

/// Each local term at a zero difference has the hardware lower bound. A rounded
/// sum of nonnegative machine values is at least the maximum of its operands.
pub proof fn lemma_matched_butterfly(
    scores: Seq<Seq<int>>,
    weights: Seq<Seq<int>>,
    maxima: Seq<int>,
    mass: Seq<int>,
    t: u32,
    old_max: int,
    zero_weight: int,
)
    requires
        scores.len() == 4,
        weights.len() == 4,
        maxima.len() == 4,
        mass.len() == 4,
        t < 4,
        old_max <= butterfly(maxima, t),
        forall|j: int|
            0 <= j < 4 ==> #[trigger] scores[j].len() == 4 && weights[j].len() == 4 && maxima[j]
                == local_max(scores[j]) && mass[j] >= local_max(weights[j]),
        forall|j: int, k: int|
            0 <= j < 4 && 0 <= k < 4 && #[trigger] scores[j][k] - combine(
                old_max,
                butterfly(maxima, t),
                false,
            ) == 0 ==> weights[j][k] >= zero_weight,
    ensures
        butterfly(mass, t) >= zero_weight,
        forall|lane: u32| lane < 4 ==> #[trigger] butterfly(maxima, lane) == butterfly(maxima, t),
{
    lemma_bfly4_reduction(maxima, t, 2, 1, false);
    lemma_bfly4_reduction(mass, t, 2, 1, false);
    assert forall|lane: u32| lane < 4 implies #[trigger] butterfly(maxima, lane) == butterfly(
        maxima,
        t,
    ) by {
        lemma_bfly4_reduction(maxima, lane, 2, 1, false);
    }
    assert forall|j: int| 0 <= j < 4 && #[trigger] maxima[j] == butterfly(maxima, t) implies mass[j]
        >= zero_weight by {
        assert(scores[j].len() == 4);
    }
}

pub open spec fn spec_mass_floor(
    hw: HwNumericProfile,
    regs: Seq<Slot>,
    w: SoftmaxTile,
    sum: u32,
    lo: CoreDy,
) -> bool {
    let prev = value(regs, sum);
    let one = CoreDy { m: 1, e: 0 };
    let zero = CoreDy { m: 0, e: 0 };
    &&& bounded(regs, sum) && prev.lo.m >= 0 && lo.m > 0
    &&& exists|z: CoreDy| #[trigger]
        spec_positive_floor(one, hw.ex2_approx_rel, hw.ex2_approx_abs, z) && z.m > 0 && rat_le(
            dy_to_rat(lo),
            dy_to_rat(z),
        ) && ((bounded(regs, w.previous) && bounded(regs, w.scores[0]) && rat_le(
            dy_to_rat(value(regs, w.previous).hi),
            dy_to_rat(value(regs, w.scores[0]).lo),
        )) || exists|carry: FiniteInterval| #[trigger]
            spec_fma(
                hw,
                prev,
                FiniteInterval { lo: z, hi: z },
                FiniteInterval { lo: zero, hi: zero },
                false,
                carry,
            ) && rat_le(dy_to_rat(lo), dy_to_rat(carry.lo)))
}

/// On the first tile the old maximum must not exceed a candidate. Later, if the
/// old maximum wins, alpha is exp2(0); charge the full SFU and FMA error again.
fn mass_floor(hw: HwNumericProfile, regs: &Vec<Slot>, w: SoftmaxTile, sum: u32) -> (r: Option<
    CoreDy,
>)
    ensures
        r is Some ==> spec_mass_floor(hw, regs@, w, sum, r->Some_0),
{
    broadcast use group_rat_wf;

    let prev = read(regs, sum)?;
    let z = positive_floor(core_dy_one(), hw.ex2_approx_rel, hw.ex2_approx_abs)?;
    if prev.lo.m < 0 || z.m <= 0 {
        return None;
    }
    if dy_le(read(regs, w.previous)?.hi, read(regs, w.scores[0])?.lo) {
        return Some(z);
    }
    let zero = core_dy_zero();
    let carry = fma(
        hw,
        prev,
        FiniteInterval { lo: z, hi: z },
        FiniteInterval { lo: zero, hi: zero },
        false,
    )?;
    let lo = dy_min(z, carry.lo);
    if lo.m > 0 {
        Some(lo)
    } else {
        None
    }
}

pub open spec fn spec_refinement(
    hw: HwNumericProfile,
    code: Seq<NumInst>,
    origin: Seq<Slot>,
    pc: int,
    regs: Seq<Slot>,
    raw: ExtendedInterval,
    out: ExtendedInterval,
) -> bool {
    raw == out || (strict(raw) && strict(out) && match code[pc] {
        NumInst::Sub { a, b, .. } => spec_dominated(code, pc, a, b, 20) && out.hi.m == 0 && out.lo
            == raw.lo,
        NumInst::Fma { dst, .. } => out.hi == raw.hi && exists|w: SoftmaxTile| #[trigger]
            spec_tile(code, pc, origin, w, dst) && spec_mass_floor(hw, regs, w, dst, out.lo),
        _ => false,
    })
}

fn refine(
    hw: HwNumericProfile,
    code: &Vec<NumInst>,
    origin: &Vec<Slot>,
    pc: usize,
    regs: &Vec<Slot>,
    raw: ExtendedInterval,
) -> (out: ExtendedInterval)
    requires
        pc < code.len(),
    ensures
        spec_refinement(hw, code@, origin@, pc as int, regs@, raw, out),
{
    if raw.allow_neg_inf || raw.allow_pos_inf {
        return raw;
    }
    match code[pc] {
        NumInst::Sub { a, b, .. } => {
            if dominated(code, pc, a, b, 20) {
                return ExtendedInterval { hi: core_dy_zero(), ..raw };
            }
        },
        NumInst::Fma { dst, a, .. } if dst == a => {
            if let Some(w) = tile(code, pc, origin, dst) {
                if let Some(lo) = mass_floor(hw, regs, w, dst) {
                    return ExtendedInterval { lo, ..raw };
                }
            }
        },
        _ => {},
    }
    raw
}

pub open spec fn spec_write_subset(a: Slot, b: Slot) -> bool {
    a is Some ==> b is Some && spec_extended_subset(a->Some_0, b->Some_0)
}

pub open spec fn spec_write(
    regs: Seq<Slot>,
    next: Seq<Slot>,
    index: int,
    x: ExtendedInterval,
) -> bool {
    &&& 0 <= index < regs.len() && next == regs.update(index, next[index])
    &&& spec_write_subset(regs[index], next[index]) && spec_write_subset(Some(x), next[index])
}

fn record(hw: HwNumericProfile, regs: &mut Vec<Slot>, index: usize, x: ExtendedInterval) -> (r:
    Option<()>)
    ensures
        r is Some ==> spec_write(old(regs)@, final(regs)@, index as int, x) && final(regs).len()
            == old(regs).len() && (spec_regs_wf(hw, old(regs)@) ==> spec_regs_wf(hw, final(regs)@)),
{
    broadcast use group_rat_wf;

    if index >= regs.len() {
        return None;
    }
    let iv = match regs[index] {
        Some(old_iv) => extended_join(old_iv, x),
        None => x,
    };
    if !finite(hw, FiniteInterval { lo: iv.lo, hi: iv.hi }) {
        return None;
    }
    regs.set(index, Some(iv));
    Some(())
}

/// A malformed source index must not alias the write-history suffix.
pub open spec fn spec_sources(i: NumInst, width: int) -> bool {
    match i {
        NumInst::ConstF32 { .. }
        | NumInst::ConstNegInf { .. }
        | NumInst::LoadShared { .. }
        | NumInst::LoadGlobal { .. }
        | NumInst::CvtU32ToF32 { .. } => true,
        NumInst::StoreGlobal { src, .. }
        | NumInst::StoreShared { src, .. }
        | NumInst::Mov { src, .. }
        | NumInst::CvtSat01 { src, .. }
        | NumInst::CvtToBf16 { src, .. }
        | NumInst::CvtToE4m3Sat { src, .. }
        | NumInst::Neg { src, .. }
        | NumInst::Abs { src, .. }
        | NumInst::Rcp { src, .. }
        | NumInst::Rsqrt { src, .. }
        | NumInst::Sqrt { src, .. }
        | NumInst::Ex2 { src, .. }
        | NumInst::Lg2 { src, .. }
        | NumInst::Sin { src, .. }
        | NumInst::Cos { src, .. }
        | NumInst::ShflBfly { src, .. }
        | NumInst::ShflXor { src, .. }
        | NumInst::BitCastExp2Scale { clamped_exp_src: src, .. }
        | NumInst::AssumeLowerBound { reg: src, .. } => src < width,
        NumInst::Min { a, b, .. }
        | NumInst::Max { a, b, .. }
        | NumInst::Add { a, b, .. }
        | NumInst::Sub { a, b, .. }
        | NumInst::Mul { a, b, .. }
        | NumInst::Div { num: a, den: b, .. }
        | NumInst::Selp { a, b, .. } => a < width && b < width,
        NumInst::Fma { a, b, c, .. }
        | NumInst::MmaBf16Step { a_iv_reg: a, b_iv_reg: b, acc: c, .. }
        | NumInst::MmaE4m3Step { a_iv_reg: a, b_iv_reg: b, acc: c, .. } => a < width && b < width
            && c < width,
    }
}

fn check_sources(i: NumInst, width: usize) -> (ok: bool)
    ensures
        ok ==> spec_sources(i, width as int),
{
    match i {
        NumInst::ConstF32 { .. }
        | NumInst::ConstNegInf { .. }
        | NumInst::LoadShared { .. }
        | NumInst::LoadGlobal { .. }
        | NumInst::CvtU32ToF32 { .. } => true,
        NumInst::StoreGlobal { src, .. }
        | NumInst::StoreShared { src, .. }
        | NumInst::Mov { src, .. }
        | NumInst::CvtSat01 { src, .. }
        | NumInst::CvtToBf16 { src, .. }
        | NumInst::CvtToE4m3Sat { src, .. }
        | NumInst::Neg { src, .. }
        | NumInst::Abs { src, .. }
        | NumInst::Rcp { src, .. }
        | NumInst::Rsqrt { src, .. }
        | NumInst::Sqrt { src, .. }
        | NumInst::Ex2 { src, .. }
        | NumInst::Lg2 { src, .. }
        | NumInst::Sin { src, .. }
        | NumInst::Cos { src, .. }
        | NumInst::ShflBfly { src, .. }
        | NumInst::ShflXor { src, .. }
        | NumInst::BitCastExp2Scale { clamped_exp_src: src, .. }
        | NumInst::AssumeLowerBound { reg: src, .. } => (src as usize) < width,
        NumInst::Min { a, b, .. }
        | NumInst::Max { a, b, .. }
        | NumInst::Add { a, b, .. }
        | NumInst::Sub { a, b, .. }
        | NumInst::Mul { a, b, .. }
        | NumInst::Div { num: a, den: b, .. }
        | NumInst::Selp { a, b, .. } => (a as usize) < width && (b as usize) < width,
        NumInst::Fma { a, b, c, .. }
        | NumInst::MmaBf16Step { a_iv_reg: a, b_iv_reg: b, acc: c, .. }
        | NumInst::MmaE4m3Step { a_iv_reg: a, b_iv_reg: b, acc: c, .. } => (a as usize) < width && (
        b as usize) < width && (c as usize) < width,
    }
}

pub open spec fn spec_step(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    smem: Seq<Slot>,
    code: Seq<NumInst>,
    origin: Seq<Slot>,
    ins: NumInst,
    pc: int,
    regs: Seq<Slot>,
    next: Seq<Slot>,
) -> bool {
    let width = regs.len() - bufs.len() - smem.len();
    &&& spec_regs_wf(hw, regs) && spec_regs_wf(hw, next)
    &&& spec_sources(ins, width)
    &&& next.len() == regs.len() && width >= 0 && 0 <= pc < code.len() && code[pc] == ins
    &&& match ins {
        NumInst::StoreGlobal { src, buf_id, dtype } => bounded(regs, src) && exists|i: int|
         #[trigger]
            spec_store(hw, bufs, buf_id, dtype, value(regs, src), i) && (if bufs[i].1 is None {
                next == regs
            } else {
                spec_write(regs, next, width + i, ext(regs, src))
            }),
        NumInst::LoadGlobal { dst, buf_id, dtype } => dst < width && bounded(next, dst) && next
            == regs.update(dst as int, next[dst as int]) && exists|i: int, initial: FiniteInterval|
            0 <= i < bufs.len() && #[trigger] bufs[i].0 == buf_id && #[trigger] spec_load(
                hw,
                bufs,
                buf_id,
                dtype,
                initial,
            ) && spec_interval_subset(initial, value(next, dst)) && spec_write_subset(
                regs[width + i],
                next[dst as int],
            ),
        NumInst::StoreShared { src, region_id } => defined(regs, src) && region_id < smem.len()
            && if defined(smem, region_id) {
            next == regs && spec_extended_subset(ext(regs, src), ext(smem, region_id))
        } else {
            spec_write(regs, next, width + bufs.len() + region_id, ext(regs, src))
        },
        NumInst::LoadShared { dst, region_id } => dst < width && region_id < smem.len() && defined(
            next,
            dst,
        ) && next == regs.update(dst as int, next[dst as int]) && next[dst as int] == (if defined(
            smem,
            region_id,
        ) {
            smem[region_id as int]
        } else {
            regs[width + bufs.len() + region_id]
        }),
        NumInst::AssumeLowerBound { reg, lo } => next == regs && pc == 0 && bounded(regs, reg)
            && rat_le(dy_to_rat(lo), dy_to_rat(value(regs, reg).lo)),
        _ => exists|dst: u32, iv: ExtendedInterval| #[trigger]
            spec_eval(hw, regs, ins, dst, iv) && dst < width && defined(next, dst) && next
                == regs.update(dst as int, next[dst as int]) && spec_refinement(
                hw,
                code,
                origin,
                pc,
                regs,
                iv,
                ext(next, dst),
            ),
    }
}

/// Replayed by the synthesizer as well as the checker. Only stores may modify the
/// memory suffix. A shared region without a static invariant uses its reaching writes;
/// this mode is for synchronized straight-line tiles, not arbitrary divergent writes.
pub fn step(
    hw: HwNumericProfile,
    bufs: &Vec<Buffer>,
    smem: &Vec<Slot>,
    code: &Vec<NumInst>,
    origin: &Vec<Slot>,
    pc: usize,
    regs: &mut Vec<Slot>,
) -> (r: Option<()>)
    ensures
        r is Some && spec_regs_wf(hw, old(regs)@) ==> spec_step(
            hw,
            bufs@,
            smem@,
            code@,
            origin@,
            code@[pc as int],
            pc as int,
            old(regs)@,
            final(regs)@,
        ),
{
    broadcast use group_rat_wf;

    if pc >= code.len() {
        return None;
    }
    let ins = code[pc];
    if bufs.len() > regs.len() || smem.len() > regs.len() - bufs.len() {
        return None;
    }
    let width = regs.len() - bufs.len() - smem.len();
    if !check_sources(ins, width) {
        return None;
    }
    let (dst, iv) = match ins {
        NumInst::StoreGlobal { src, buf_id, dtype } => {
            let i = lookup(bufs, buf_id)?;
            let x = read(regs, src)?;
            if !bufs[i].2 || !finite(hw, x) || !fits(hw, dtype, x) {
                return None;
            }
            let v = get(regs, src)?;
            assert(spec_store(hw, bufs@, buf_id, dtype, value(regs@, src), i as int));
            // Range-less writable buffers cannot be loaded. There is no readback
            // obligation to carry around a back edge for an output-only buffer.
            if bufs[i].1.is_some() {
                record(hw, regs, width + i, v)?;
            }
            return Some(());
        },
        NumInst::LoadGlobal { dst, buf_id, dtype } => {
            let i = lookup(bufs, buf_id)?;
            let initial = load(hw, bufs, buf_id, dtype)?;
            let x = extend(initial);
            let out = match regs[width + i] {
                Some(v) => extended_join(x, v),
                None => x,
            };
            if out.allow_neg_inf || out.allow_pos_inf || !fits(
                hw,
                dtype,
                FiniteInterval { lo: out.lo, hi: out.hi },
            ) {
                return None;
            }
            if dst as usize >= width || !finite(hw, FiniteInterval { lo: out.lo, hi: out.hi }) {
                return None;
            }
            regs.set(dst as usize, Some(out));
            assert(spec_interval_subset(initial, value(regs@, dst)));
            assert(spec_write_subset(old(regs)@[width + i], regs@[dst as int]));
            return Some(());
        },
        NumInst::StoreShared { src, region_id } => {
            if region_id as usize >= smem.len() {
                return None;
            }
            let x = get(regs, src)?;
            match smem[region_id as usize] {
                Some(v) => {
                    if !extended_subset(x, v) {
                        return None;
                    }
                    return Some(());
                },
                None => return record(hw, regs, width + bufs.len() + region_id as usize, x),
            }
        },
        NumInst::LoadShared { dst, region_id } => {
            if region_id as usize >= smem.len() {
                return None;
            }
            let x = match smem[region_id as usize] {
                Some(v) => v,
                None => regs[width + bufs.len() + region_id as usize]?,
            };
            (dst, x)
        },
        NumInst::AssumeLowerBound { reg, lo } => {
            if pc != 0 || !dy_le(lo, read(regs, reg)?.lo) {
                return None;
            }
            return Some(());
        },
        _ => {
            let (d, raw) = eval(hw, regs, ins)?;
            (d, refine(hw, code, origin, pc, regs, raw))
        },
    };
    if dst as usize >= width || !finite(hw, FiniteInterval { lo: iv.lo, hi: iv.hi }) {
        return None;
    }
    regs.set(dst as usize, Some(iv));
    Some(())
}

pub open spec fn spec_in_domain(ins: NumInst, reg: u32, x: SpecRat) -> bool {
    match ins {
        NumInst::Rcp { src, .. } | NumInst::Div { den: src, .. } => reg == src ==> !rat_eq(
            x,
            rat_zero(),
        ),
        NumInst::Rsqrt { src, .. } | NumInst::Lg2 { src, .. } => reg == src ==> rat_lt(
            rat_zero(),
            x,
        ),
        NumInst::Sqrt { src, .. } => reg == src ==> rat_le(rat_zero(), x),
        _ => true,
    }
}

/// Project the safety obligations of a checked step onto an arbitrary concrete lane value.
pub proof fn lemma_step_domain(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    smem: Seq<Slot>,
    code: Seq<NumInst>,
    origin: Seq<Slot>,
    ins: NumInst,
    pc: int,
    regs: Seq<Slot>,
    next: Seq<Slot>,
    reg: u32,
    x: SpecRat,
)
    requires
        spec_step(hw, bufs, smem, code, origin, ins, pc, regs, next),
        defined(regs, reg),
        rat_wf(x),
        spec_interval_contains(value(regs, reg), x),
    ensures
        spec_hw_f32_finite(hw, x),
        spec_in_domain(ins, reg, x),
{
    broadcast use group_dy_wf, group_rat_wf;

    let iv = value(regs, reg);
    lemma_interval_finite(hw, iv, x);
    match ins {
        NumInst::LoadGlobal { .. }
        | NumInst::LoadShared { .. }
        | NumInst::StoreGlobal { .. }
        | NumInst::StoreShared { .. }
        | NumInst::AssumeLowerBound { .. } => {},
        _ => {
            let (dst, out) = choose|dst: u32, out: ExtendedInterval| #[trigger]
                spec_eval(hw, regs, ins, dst, out);
            let l = dy_to_rat(iv.lo);
            let h = dy_to_rat(iv.hi);
            if rat_le(x, rat_zero()) {
                lemma_rat_le_trans(l, x, rat_zero());
            }
            if rat_le(rat_zero(), x) {
                lemma_rat_le_trans(rat_zero(), x, h);
            }
            if rat_le(rat_zero(), l) {
                lemma_rat_le_trans(rat_zero(), l, x);
            }
            if rat_le(h, rat_from_int(126)) {
                lemma_rat_le_trans(x, h, rat_from_int(126));
            }
            if let NumInst::Div { num, den, .. } = ins {
                let inv = choose|inv: FiniteInterval| #[trigger]
                    spec_reciprocal(hw, value(regs, den), ext(regs, den).allow_pos_inf, inv)
                        && spec_multiply(hw, value(regs, num), inv, false, hull(out));
            }
        },
    }
}

pub open spec fn spec_guard_valid(hw: HwNumericProfile, regs: Seq<Slot>, g: EdgeGuard) -> bool {
    match g {
        EdgeGuard::None => true,
        EdgeGuard::RegGe { reg, bound } => defined(regs, reg) && spec_interval_wf(
            hw,
            FiniteInterval { lo: bound, hi: bound },
        ) && rat_le(dy_to_rat(bound), dy_to_rat(value(regs, reg).hi)),
        EdgeGuard::RegLe { reg, bound } => defined(regs, reg) && spec_interval_wf(
            hw,
            FiniteInterval { lo: bound, hi: bound },
        ) && rat_le(dy_to_rat(value(regs, reg).lo), dy_to_rat(bound)),
    }
}

fn check_guard(hw: HwNumericProfile, regs: &Vec<Slot>, g: EdgeGuard) -> (r: Option<()>)
    ensures
        r is Some ==> spec_guard_valid(hw, regs@, g),
{
    let bound = match g {
        EdgeGuard::None => return Some(()),
        EdgeGuard::RegGe { reg, bound } => {
            if !dy_le(bound, get(regs, reg)?.hi) {
                return None;
            }
            bound
        },
        EdgeGuard::RegLe { reg, bound } => {
            if !dy_le(get(regs, reg)?.lo, bound) {
                return None;
            }
            bound
        },
    };
    if finite(hw, FiniteInterval { lo: bound, hi: bound }) {
        Some(())
    } else {
        None
    }
}

pub open spec fn spec_guard_accepts(g: EdgeGuard, i: int, x: SpecRat) -> bool {
    match g {
        EdgeGuard::None => true,
        EdgeGuard::RegGe { reg, bound } => reg == i ==> rat_le(dy_to_rat(bound), x),
        EdgeGuard::RegLe { reg, bound } => reg == i ==> rat_le(x, dy_to_rat(bound)),
    }
}

/// A live successor register must be defined, and must cover every concrete value on this
/// edge. The predicate has no effect on any other register, even if their intervals coincide.
pub open spec fn spec_edge_slot(
    g: EdgeGuard,
    i: int,
    source: Slot,
    target: Slot,
    width: usize,
) -> bool {
    if i >= width {
        spec_write_subset(source, target)
    } else {
        target is Some ==> source is Some && (source->Some_0.allow_neg_inf
            ==> target->Some_0.allow_neg_inf || (g is RegGe && g->RegGe_reg == i)) && (
        source->Some_0.allow_pos_inf ==> target->Some_0.allow_pos_inf || (g is RegLe && g->RegLe_reg
            == i)) && (forall|x: SpecRat|
            rat_wf(x) && #[trigger] spec_interval_contains(hull(source->Some_0), x)
                && spec_guard_accepts(g, i, x) ==> spec_interval_contains(hull(target->Some_0), x))
    }
}

fn check_slot(g: EdgeGuard, i: usize, source: Slot, target: Slot, width: usize) -> (ok: bool)
    ensures
        ok ==> spec_edge_slot(g, i as int, source, target, width),
{
    if i >= width {
        return match source {
            None => true,
            Some(x) => match target {
                None => false,
                Some(y) => extended_subset(x, y),
            },
        };
    }
    let want = match target {
        Some(iv) => iv,
        None => return true,
    };
    let from = match source {
        Some(iv) => iv,
        None => return false,
    };
    let clipped = match g {
        EdgeGuard::RegGe { reg, bound } if reg as usize == i => ExtendedInterval {
            lo: dy_max(from.lo, bound),
            allow_neg_inf: false,
            ..from
        },
        EdgeGuard::RegLe { reg, bound } if reg as usize == i => ExtendedInterval {
            hi: dy_min(from.hi, bound),
            allow_pos_inf: false,
            ..from
        },
        _ => from,
    };
    if !extended_subset(clipped, want) {
        return false;
    }
    proof {
        assert forall|x: SpecRat|
            rat_wf(x) && #[trigger] spec_interval_contains(hull(from), x) && spec_guard_accepts(
                g,
                i as int,
                x,
            ) implies spec_interval_contains(hull(want), x) by {
            lemma_interval_subset(hull(clipped), hull(want), x);
        }
    }
    true
}

pub open spec fn spec_annotation(g: EdgeGuard, insts: Seq<NumInst>) -> bool {
    insts.len() > 0 ==> match insts[0] {
        NumInst::AssumeLowerBound { reg, lo } => match g {
            EdgeGuard::RegGe { reg: r, bound } => reg == r && rat_le(
                dy_to_rat(lo),
                dy_to_rat(bound),
            ),
            _ => false,
        },
        _ => true,
    }
}

pub open spec fn spec_edge(
    hw: HwNumericProfile,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    regs: Seq<Slot>,
    edge: (u32, EdgeGuard),
) -> bool {
    let id = edge.0 as int;
    let g = edge.1;
    let target = cert.block_entry_regs@[id]@;
    &&& id < prog.blocks.len() && id < cert.block_entry_regs.len()
    &&& match g {
        EdgeGuard::None => true,
        EdgeGuard::RegGe { reg, .. } | EdgeGuard::RegLe { reg, .. } => reg < cert.register_count,
    }
    &&& spec_guard_valid(hw, regs, g) && spec_annotation(g, prog.blocks@[id].insts@)
    &&& regs.len() == target.len()
    &&& forall|i: int|
        0 <= i < regs.len() ==> #[trigger] spec_edge_slot(
            g,
            i,
            regs[i],
            target[i],
            cert.register_count,
        )
}

fn check_edge(
    hw: HwNumericProfile,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    regs: &Vec<Slot>,
    edge: (u32, EdgeGuard),
) -> (r: Option<()>)
    ensures
        r is Some ==> spec_edge(hw, prog, cert, regs@, edge),
{
    let id = edge.0 as usize;
    let g = edge.1;
    if id >= prog.blocks.len() || id >= cert.block_entry_regs.len() {
        return None;
    }
    match g {
        EdgeGuard::None => {},
        EdgeGuard::RegGe { reg, .. } | EdgeGuard::RegLe { reg, .. } => if reg as usize
            >= cert.register_count {
            return None;
        },
    }
    check_guard(hw, regs, g)?;
    let insts = &prog.blocks[id].insts;
    if !insts.is_empty() {
        if let NumInst::AssumeLowerBound { reg, lo } = insts[0] {
            match g {
                EdgeGuard::RegGe { reg: r, bound } => {
                    if reg != r || !dy_le(lo, bound) {
                        return None;
                    }
                },
                _ => return None,
            }
        }
    }
    let target = &cert.block_entry_regs[id];
    if regs.len() != target.len() {
        return None;
    }
    let mut i = 0usize;
    while i < regs.len()
        invariant
            i <= regs.len() == target.len(),
            forall|j: int|
                0 <= j < i ==> #[trigger] spec_edge_slot(
                    g,
                    j,
                    regs@[j],
                    target@[j],
                    cert.register_count,
                ),
        decreases regs.len() - i,
    {
        if !check_slot(g, i, regs[i], target[i], cert.register_count) {
            return None;
        }
        i += 1;
    }
    Some(())
}

/// The trace is ghost data: the executable checker needs only one mutable register row.
pub open spec fn spec_trace(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    smem: Seq<Slot>,
    insts: Seq<NumInst>,
    origin: Seq<Slot>,
    entry: Seq<Slot>,
    states: Seq<Seq<Slot>>,
) -> bool {
    &&& states.len() == insts.len() + 1 && states[0] == entry
    &&& forall|j: int|
        0 <= j < insts.len() ==> #[trigger] spec_step(
            hw,
            bufs,
            smem,
            insts,
            origin,
            insts[j],
            j,
            states[j],
            states[j + 1],
        )
}

pub open spec fn spec_successors(
    hw: HwNumericProfile,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    edges: Seq<(u32, EdgeGuard)>,
    regs: Seq<Slot>,
) -> bool {
    forall|j: int| 0 <= j < edges.len() ==> spec_edge(hw, prog, cert, regs, #[trigger] edges[j])
}

fn check_successors(
    hw: HwNumericProfile,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    edges: &Vec<(u32, EdgeGuard)>,
    regs: &Vec<Slot>,
) -> (r: Option<()>)
    ensures
        r is Some ==> spec_successors(hw, prog, cert, edges@, regs@),
{
    let mut j = 0usize;
    while j < edges.len()
        invariant
            j <= edges.len(),
            forall|n: int| 0 <= n < j ==> spec_edge(hw, prog, cert, regs@, #[trigger] edges@[n]),
        decreases edges.len() - j,
    {
        check_edge(hw, prog, cert, regs, edges[j])?;
        j += 1;
    }
    Some(())
}

pub open spec fn spec_iterations(bufs: Seq<Buffer>, bound: Option<LoopBound>, n: u32) -> bool {
    match bound {
        None => n == 1,
        Some(b) => 1 <= n <= 512 && n == b.max_iters && 0 < b.stride && n * b.stride <= u32::MAX
            && exists|i: int|
            0 <= i < bufs.len() && #[trigger] bufs[i].0 == b.limit_buf && !bufs[i].2
                && bufs[i].1 is Some && {
                let x = bufs[i].1->Some_0;
                &&& rat_le(rat_one(), dy_to_rat(x.lo))
                &&& rat_le(dy_to_rat(x.lo), dy_to_rat(x.hi))
                &&& rat_le(dy_to_rat(x.hi), rat_from_int(n * b.stride))
            },
    }
}

fn iterations(bufs: &Vec<Buffer>, bound: Option<LoopBound>) -> (r: Option<u32>)
    ensures
        r is Some ==> spec_iterations(bufs@, bound, r->Some_0),
{
    let b = match bound {
        None => return Some(1),
        Some(b) => b,
    };
    let i = lookup(bufs, b.limit_buf)?;
    let x = bufs[i].1?;
    let end = b.max_iters.checked_mul(b.stride)?;
    if bufs[i].2 || b.stride == 0 || b.max_iters == 0 || b.max_iters > 512 || !dy_le(
        core_dy_one(),
        x.lo,
    ) || !dy_le(x.lo, x.hi) || !dy_le(x.hi, core_dy_from_int(end as i64)) {
        return None;
    }
    Some(b.max_iters)
}

/// Each iteration includes the actual rounded operations and every intermediate
/// store. This is stronger than bounding only an unrounded final sum by n * delta.
pub open spec fn spec_iteration(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    b: &NumBlock,
    entry: Seq<Slot>,
    exit: Seq<Slot>,
) -> bool {
    &&& exists|states: Seq<Seq<Slot>>| #[trigger]
        spec_trace(
            hw,
            bufs,
            cert.smem_invariants@,
            b.insts@,
            cert.block_entry_regs@[b.id as int]@,
            entry,
            states,
        ) && exit == states[b.insts.len() as int]
    &&& spec_successors(hw, prog, cert, b.succs@, exit)
}

pub open spec fn spec_replay(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    b: &NumBlock,
    entry: Seq<Slot>,
    n: u32,
    rows: Seq<Seq<Slot>>,
) -> bool {
    &&& spec_iterations(bufs, b.loop_bound, n)
    &&& rows.len() == n + 1 && rows[0] == entry
    &&& forall|j: int|
        0 <= j < n ==> #[trigger] spec_iteration(hw, bufs, prog, cert, b, rows[j], rows[j + 1])
}

pub open spec fn spec_block(
    hw: HwNumericProfile,
    bufs: Seq<Buffer>,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    i: int,
) -> bool {
    let b = prog.blocks@[i];
    let entry = cert.block_entry_regs@[i]@;
    &&& b.id == i && entry.len() == cert.block_entry_regs@[0].len()
    &&& entry.len() == cert.register_count + bufs.len() + cert.smem_invariants.len()
    &&& spec_regs_wf(hw, entry)
    &&& i == 0 ==> forall|j: int| 0 <= j < entry.len() ==> #[trigger] entry[j] is None
    &&& exists|n: u32, rows: Seq<Seq<Slot>>| #[trigger]
        spec_replay(hw, bufs, prog, cert, &b, entry, n, rows)
}

fn failure(site: u32, code: RejectCode) -> CheckRejection {
    reject(RejectVerdict::Inconclusive, CheckDomain::Numerics, site, code)
}

fn check_block(
    hw: HwNumericProfile,
    bufs: &Vec<Buffer>,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
    i: usize,
) -> (r: Result<(), CheckRejection>)
    requires
        i < prog.blocks.len(),
        i < cert.block_entry_regs.len(),
    ensures
        r is Ok ==> spec_block(hw, bufs@, prog, cert, i as int),
{
    let b = &prog.blocks[i];
    let entry = &cert.block_entry_regs[i];
    if entry.len() < bufs.len() || entry.len() - bufs.len() < cert.smem_invariants.len()
        || entry.len() - bufs.len() - cert.smem_invariants.len() != cert.register_count
        || b.id as usize != i || entry.len() != cert.block_entry_regs[0].len() || !check_row(
        hw,
        entry,
        i == 0,
    ) {
        return Err(failure(b.id, RejectCode::WitnessMismatch));
    }
    let n = match iterations(bufs, b.loop_bound) {
        Some(n) => n,
        None => return Err(failure(b.id, RejectCode::WitnessMismatch)),
    };
    let mut regs = entry.clone();
    let mut k = 0u32;
    let ghost mut rows = seq![regs@];
    while k < n
        invariant
            b.id < cert.block_entry_regs.len(),
            k <= n,
            spec_regs_wf(hw, regs@),
            rows.len() == k + 1,
            rows[0] == entry@,
            rows[k as int] == regs@,
            forall|j: int|
                0 <= j < k ==> #[trigger] spec_iteration(
                    hw,
                    bufs@,
                    prog,
                    cert,
                    b,
                    rows[j],
                    rows[j + 1],
                ),
        decreases n - k,
    {
        replay_body(hw, bufs, cert, b, &mut regs)?;
        // The exit may be taken after any positive count, not just the maximum.
        if check_successors(hw, prog, cert, &b.succs, &regs).is_none() {
            return Err(failure(b.id, RejectCode::WitnessMismatch));
        }
        proof {
            let prior = rows;
            rows = rows.push(regs@);
            assert forall|j: int| 0 <= j < k + 1 implies #[trigger] spec_iteration(
                hw,
                bufs@,
                prog,
                cert,
                b,
                rows[j],
                rows[j + 1],
            ) by {
                if j < k {
                    assert(spec_iteration(hw, bufs@, prog, cert, b, prior[j], prior[j + 1]));
                }
            }
        }
        k += 1;
    }
    assert(spec_replay(hw, bufs@, prog, cert, b, entry@, n, rows));
    Ok(())
}

fn replay_body(
    hw: HwNumericProfile,
    bufs: &Vec<Buffer>,
    cert: &CfgNumericsCert,
    b: &NumBlock,
    regs: &mut Vec<Slot>,
) -> (r: Result<(), CheckRejection>)
    requires
        spec_regs_wf(hw, old(regs)@),
        b.id < cert.block_entry_regs.len(),
    ensures
        r is Ok ==> spec_regs_wf(hw, final(regs)@) && exists|states: Seq<Seq<Slot>>| #[trigger]
            spec_trace(
                hw,
                bufs@,
                cert.smem_invariants@,
                b.insts@,
                cert.block_entry_regs@[b.id as int]@,
                old(regs)@,
                states,
            ) && final(regs)@ == states[b.insts.len() as int],
{
    let mut pc = 0usize;
    let ghost mut states = seq![regs@];
    while pc < b.insts.len()
        invariant
            b.id < cert.block_entry_regs.len(),
            pc <= b.insts.len(),
            states.len() == pc + 1 && states[0] == old(regs)@ && states[pc as int] == regs@,
            spec_regs_wf(hw, regs@),
            forall|j: int|
                0 <= j < pc ==> #[trigger] spec_step(
                    hw,
                    bufs@,
                    cert.smem_invariants@,
                    b.insts@,
                    cert.block_entry_regs@[b.id as int]@,
                    b.insts@[j],
                    j,
                    states[j],
                    states[j + 1],
                ),
        decreases b.insts.len() - pc,
    {
        let ins = b.insts[pc];
        if let NumInst::StoreShared { region_id, .. } = ins {
            if b.loop_bound.is_none() && get(&cert.smem_invariants, region_id).is_none() {
                return Err(failure(b.id, RejectCode::WitnessMismatch));
            }
        }
        if step(
            hw,
            bufs,
            &cert.smem_invariants,
            &b.insts,
            &cert.block_entry_regs[b.id as usize],
            pc,
            regs,
        ).is_none() {
            let code = match ins {
                NumInst::Rcp { .. }
                | NumInst::Div { .. }
                | NumInst::Rsqrt { .. } => RejectCode::DenominatorUnderflowRisk,
                NumInst::AssumeLowerBound { .. }
                | NumInst::StoreShared { .. } => RejectCode::WitnessMismatch,
                _ => RejectCode::OutputNotProvablyFinite,
            };
            return Err(failure(b.id, code));
        }
        proof {
            let old_states = states;
            states = states.push(regs@);
            assert forall|j: int| 0 <= j < pc + 1 implies #[trigger] spec_step(
                hw,
                bufs@,
                cert.smem_invariants@,
                b.insts@,
                cert.block_entry_regs@[b.id as int]@,
                b.insts@[j],
                j,
                states[j],
                states[j + 1],
            ) by {
                if j < pc {
                    assert(spec_step(
                        hw,
                        bufs@,
                        cert.smem_invariants@,
                        b.insts@,
                        cert.block_entry_regs@[b.id as int]@,
                        b.insts@[j],
                        j,
                        old_states[j],
                        old_states[j + 1],
                    ));
                }
            }
        }
        pc += 1;
    }
    assert(spec_trace(
        hw,
        bufs@,
        cert.smem_invariants@,
        b.insts@,
        cert.block_entry_regs@[b.id as int]@,
        old(regs)@,
        states,
    ));
    Ok(())
}

pub open spec fn spec_buffers(bufs: Seq<Buffer>) -> bool {
    forall|i: int| 1 <= i < bufs.len() ==> bufs[i - 1].0 < #[trigger] bufs[i].0
}

fn sorted_buffers(bufs: &Vec<Buffer>) -> (ok: bool)
    ensures
        ok ==> spec_buffers(bufs@),
{
    let mut i = 1usize;
    while i < bufs.len()
        invariant
            1 <= i,
            forall|j: int| 1 <= j < i ==> bufs@[j - 1].0 < #[trigger] bufs@[j].0,
        decreases bufs.len() - i,
    {
        if bufs[i - 1].0 >= bufs[i].0 {
            return false;
        }
        i += 1;
    }
    true
}

/// The clean entry, extended transfer traces and closure on *every* edge are the induction
/// obligations. Back edges are checked against the same rows as forward edges.
pub open spec fn spec_cfg_numerics_valid(
    arch: TargetArch,
    require_finite: bool,
    buf_ranges: Seq<Buffer>,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
) -> bool {
    let hw = spec_hw_profile(arch);
    &&& 0 < prog.blocks.len() == cert.block_entry_regs.len()
    &&& spec_buffers(buf_ranges)
    &&& spec_regs_wf(hw, cert.smem_invariants@)
    &&& forall|i: int|
        0 <= i < prog.blocks.len() ==> #[trigger] spec_block(hw, buf_ranges, prog, cert, i)
}

/// Check inductive edges and replay explicitly bounded bodies. `buf_ranges` is ordered by
/// strictly increasing buffer ID; its last component means writable. Even when finiteness
/// is optional, this checker still requires every global store to be strictly finite.
pub fn check_cfg_numerics_cert(
    arch: TargetArch,
    require_finite: bool,
    buf_ranges: &Vec<(u32, Option<CoreValueRange>, bool)>,
    prog: &NumCfgProgram,
    cert: &CfgNumericsCert,
) -> (res: Result<(), CheckRejection>)
    ensures
        res is Ok ==> spec_cfg_numerics_valid(arch, require_finite, buf_ranges@, prog, cert),
{
    let hw = hw_profile(arch);
    if prog.blocks.is_empty() || prog.blocks.len() != cert.block_entry_regs.len() || !check_row(
        hw,
        &cert.smem_invariants,
        false,
    ) {
        return Err(failure(0, RejectCode::WitnessMismatch));
    }
    if !sorted_buffers(buf_ranges) {
        return Err(failure(0, RejectCode::InvalidBufferSpec));
    }
    let mut i = 0usize;
    while i < prog.blocks.len()
        invariant
            i <= prog.blocks.len() == cert.block_entry_regs.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] spec_block(hw, buf_ranges@, prog, cert, j),
        decreases prog.blocks.len() - i,
    {
        check_block(hw, buf_ranges, prog, cert, i)?;
        i += 1;
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::NumDType::*;
    use super::NumInst::*;
    use super::*;

    fn iv(lo: i64, hi: i64) -> ExtendedInterval {
        ExtendedInterval {
            allow_pos_inf: false,
            allow_neg_inf: false,
            lo: core_dy_from_int(lo),
            hi: core_dy_from_int(hi),
        }
    }

    fn buffers(lo: i64, hi: i64) -> Vec<Buffer> {
        let x = iv(lo, hi);
        vec![
            (3, Some(CoreValueRange { lo: x.lo, hi: x.hi }), false),
            (9, None, true),
        ]
    }

    fn input() -> NumInst {
        LoadGlobal {
            dst: 0,
            buf_id: 3,
            dtype: F32,
        }
    }

    fn output(src: u32) -> NumInst {
        StoreGlobal {
            src,
            buf_id: 9,
            dtype: F32,
        }
    }

    fn constant(dst: u32, val: i64) -> NumInst {
        ConstF32 {
            dst,
            val: core_dy_from_int(val),
        }
    }

    fn check(
        blocks: Vec<NumBlock>,
        rows: Vec<Vec<Slot>>,
        smem: Vec<Slot>,
        bufs: Vec<Buffer>,
    ) -> Result<(), CheckRejection> {
        let prog = NumCfgProgram { blocks };
        let cert = CfgNumericsCert {
            register_count: rows[0].len(),
            block_entry_regs: rows
                .into_iter()
                .map(|mut row| {
                    row.resize(row.len() + bufs.len() + smem.len(), None);
                    row
                })
                .collect(),
            smem_invariants: smem,
        };
        check_cfg_numerics_cert(TargetArch::Sm120a, true, &bufs, &prog, &cert)
    }

    fn single(insts: Vec<NumInst>, lo: i64, hi: i64) -> Result<(), CheckRejection> {
        check(
            vec![NumBlock {
                loop_bound: None,
                id: 0,
                insts,
                succs: vec![],
            }],
            vec![vec![None; 8]],
            vec![],
            buffers(lo, hi),
        )
    }

    #[test]
    fn extended_exp_requires_a_positive_factor_and_a_finite_store() {
        let exp = Ex2 {
            dst: 1,
            src: 0,
            ftz: true,
        };
        let run = |factor, tail: Vec<NumInst>| {
            let mut insts = vec![input(), exp, constant(2, factor), constant(3, 1)];
            insts.extend(tail);
            single(insts, -1024, 1024)
        };
        let fma = Fma {
            dst: 4,
            a: 1,
            b: 2,
            c: 3,
        };
        let product = Mul { dst: 4, a: 2, b: 1 };
        for op in [fma, product] {
            assert!(run(0, vec![op]).is_err());
            assert!(run(1, vec![op, output(4)]).is_err());
        }
        assert_eq!(run(1, vec![fma, Rcp { dst: 5, src: 4 }, output(5)]), Ok(()));
        assert_eq!(
            run(
                1,
                vec![
                    product,
                    Add { dst: 4, a: 4, b: 3 },
                    Div {
                        dst: 5,
                        num: 0,
                        den: 4
                    },
                    output(5)
                ]
            ),
            Ok(())
        );
        assert!(run(1, vec![Rcp { dst: 4, src: 1 }]).is_err());
    }

    #[test]
    fn sentinel_requires_elimination_before_a_finite_store() {
        let sentinel = ConstNegInf { dst: 1 };
        assert!(single(vec![sentinel, output(1)], -4, 4).is_err());
        assert_eq!(
            single(
                vec![input(), sentinel, Max { dst: 1, a: 1, b: 0 }, output(1)],
                -4,
                4
            ),
            Ok(())
        );
        let run = |guard| {
            check(
                vec![
                    NumBlock {
                        id: 0,
                        loop_bound: None,
                        insts: vec![input(), sentinel, Selp { dst: 0, a: 0, b: 1 }],
                        succs: vec![(1, guard)],
                    },
                    NumBlock {
                        id: 1,
                        loop_bound: None,
                        insts: vec![output(0)],
                        succs: vec![],
                    },
                ],
                vec![vec![None; 2], vec![Some(iv(-4, 4)), None]],
                vec![],
                buffers(-4, 4),
            )
        };
        assert!(run(EdgeGuard::None).is_err());
        assert_eq!(
            run(EdgeGuard::RegGe {
                reg: 0,
                bound: core_dy_from_int(-4)
            }),
            Ok(())
        );
    }

    #[test]
    fn only_readable_narrow_inputs_have_intrinsic_bounds() {
        let run = |dtype, writable| {
            check(
                vec![NumBlock {
                    id: 0,
                    loop_bound: None,
                    insts: vec![
                        LoadGlobal {
                            dst: 0,
                            buf_id: 3,
                            dtype,
                        },
                        output(0),
                    ],
                    succs: vec![],
                }],
                vec![vec![None]],
                vec![],
                vec![(3, None, writable), (9, None, true)],
            )
        };
        for ty in [BF16, F32] {
            assert!(run(ty, false).is_err());
        }
        for ty in [F16, E4M3] {
            assert_eq!(run(ty, false), Ok(()));
            assert!(run(ty, true).is_err());
        }
    }

    #[test]
    fn division_floor_pays_for_underflow_before_reciprocation() {
        for (x, ok) in [
            (CoreDy { m: 1, e: -35 }, true),
            (CoreDy { m: 1, e: -149 }, false),
        ] {
            let result = single(
                vec![
                    ConstF32 { dst: 0, val: x },
                    constant(1, 448),
                    Div {
                        dst: 2,
                        num: 0,
                        den: 1,
                    },
                    Rcp { dst: 3, src: 2 },
                    output(3),
                ],
                0,
                1,
            );
            assert_eq!(result.is_ok(), ok);
        }
    }

    #[test]
    fn writable_range_only_describes_initial_memory() {
        let mut bufs = buffers(1, 2);
        bufs[0].2 = true;
        let run = |updated, readback| {
            let mut insts = vec![
                input(),
                constant(1, updated),
                StoreGlobal {
                    src: 1,
                    buf_id: 3,
                    dtype: F32,
                },
            ];
            if readback {
                insts.extend([input(), Rcp { dst: 1, src: 0 }, output(1)]);
            }
            check(
                vec![NumBlock {
                    id: 0,
                    loop_bound: None,
                    insts,
                    succs: vec![],
                }],
                vec![vec![None; 2]],
                vec![],
                bufs.clone(),
            )
        };
        assert_eq!(run(0, false), Ok(()));
        assert!(run(0, true).is_err());
        assert_eq!(run(4, true), Ok(()));
        // Register index one is the memory suffix, not a program register.
        assert!(check(
            vec![NumBlock {
                id: 0,
                loop_bound: None,
                insts: vec![
                    constant(0, 1),
                    StoreGlobal {
                        src: 0,
                        buf_id: 3,
                        dtype: F32
                    },
                    output(1)
                ],
                succs: vec![]
            }],
            vec![vec![None]],
            vec![],
            bufs.clone()
        )
        .is_err());
        // A successor cannot forget a reaching store and recover the initial range.
        assert!(check(
            vec![
                NumBlock {
                    id: 0,
                    loop_bound: None,
                    insts: vec![
                        constant(0, 0),
                        StoreGlobal {
                            src: 0,
                            buf_id: 3,
                            dtype: F32
                        }
                    ],
                    succs: vec![(1, EdgeGuard::None)]
                },
                NumBlock {
                    id: 1,
                    loop_bound: None,
                    insts: vec![input(), Rcp { dst: 1, src: 0 }],
                    succs: vec![]
                },
            ],
            vec![vec![None; 2]; 2],
            vec![],
            bufs
        )
        .is_err());
    }

    #[test]
    fn counted_body_checks_the_input_bound_and_every_possible_exit() {
        let run = |max_iters, exit, lo| {
            check(
                vec![
                    NumBlock {
                        id: 0,
                        loop_bound: None,
                        insts: vec![constant(0, 0), constant(1, 1)],
                        succs: vec![(1, EdgeGuard::None)],
                    },
                    NumBlock {
                        id: 1,
                        loop_bound: Some(LoopBound {
                            limit_buf: 3,
                            stride: 1,
                            max_iters,
                        }),
                        insts: vec![Add { dst: 0, a: 0, b: 1 }],
                        succs: vec![(2, EdgeGuard::None)],
                    },
                    NumBlock {
                        id: 2,
                        loop_bound: None,
                        insts: vec![output(0)],
                        succs: vec![],
                    },
                ],
                vec![
                    vec![None; 2],
                    vec![Some(iv(0, 0)), Some(iv(1, 1))],
                    vec![Some(exit), None],
                ],
                vec![],
                buffers(lo, 3),
            )
        };
        assert_eq!(run(3, iv(0, 4), 1), Ok(()));
        assert!(run(2, iv(0, 4), 1).is_err());
        assert!(run(3, iv(0, 4), 0).is_err());
        assert!(run(3, iv(2, 4), 1).is_err());
        assert!(run(3, iv(0, 2), 1).is_err());
    }

    #[test]
    fn subtraction_follows_live_max_definitions_not_shuffled_values() {
        let run = |change| {
            single(
                vec![
                    input(),
                    constant(1, 0),
                    Max { dst: 2, a: 1, b: 0 },
                    ShflBfly { dst: 3, src: 2 },
                    Max { dst: 4, a: 3, b: 2 },
                    change,
                    Sub { dst: 5, a: 0, b: 4 },
                    Ex2 {
                        dst: 6,
                        src: 5,
                        ftz: true,
                    },
                    output(6),
                ],
                -256,
                256,
            )
        };
        assert_eq!(run(Mov { dst: 4, src: 4 }), Ok(()));
        assert!(run(Mov { dst: 4, src: 3 }).is_err());
        assert!(run(constant(0, 200)).is_err());
    }

    #[test]
    fn silu_with_range_reduced_exp_and_bitcast_scale() {
        let insts = vec![
            input(),
            Neg { dst: 1, src: 0 },
            constant(2, -2),
            constant(3, 2),
            Max { dst: 4, a: 1, b: 2 },
            Min { dst: 4, a: 4, b: 3 },
            BitCastExp2Scale {
                dst: 5,
                clamped_exp_src: 4,
                min_exp: -2,
                max_exp: 2,
            },
            Sub { dst: 6, a: 1, b: 4 },
            CvtSat01 { dst: 6, src: 6 },
            constant(7, 1),
            Fma {
                dst: 6,
                a: 6,
                b: 7,
                c: 7,
            },
            Fma {
                dst: 6,
                a: 6,
                b: 5,
                c: 7,
            },
            Div {
                dst: 6,
                num: 0,
                den: 6,
            },
            output(6),
        ];
        assert_eq!(single(insts, -8, 8), Ok(()));
    }

    #[test]
    fn rms_norm_mean_square_with_epsilon_shuffle_and_shared_memory() {
        let insts = vec![
            input(),
            Mul { dst: 1, a: 0, b: 0 },
            ShflBfly { dst: 2, src: 1 },
            Add { dst: 1, a: 1, b: 2 },
            ConstF32 {
                dst: 2,
                val: CoreDy { m: 1, e: -1 },
            },
            Mul { dst: 1, a: 1, b: 2 },
            ConstF32 {
                dst: 2,
                val: CoreDy { m: 8796093, e: -43 },
            },
            Add { dst: 1, a: 1, b: 2 },
            StoreShared {
                src: 1,
                region_id: 0,
            },
            LoadShared {
                dst: 3,
                region_id: 0,
            },
            Rsqrt { dst: 3, src: 3 },
            Mul { dst: 3, a: 0, b: 3 },
            CvtToBf16 { dst: 3, src: 3 },
            StoreGlobal {
                src: 3,
                buf_id: 9,
                dtype: BF16,
            },
        ];
        let shared = ExtendedInterval {
            allow_pos_inf: false,
            allow_neg_inf: false,
            lo: CoreDy { m: 1, e: -21 },
            hi: core_dy_from_int(17),
        };
        assert_eq!(
            check(
                vec![NumBlock {
                    loop_bound: None,
                    id: 0,
                    insts,
                    succs: vec![]
                }],
                vec![vec![None; 4]],
                vec![Some(shared)],
                buffers(-4, 4)
            ),
            Ok(())
        );
    }

    #[test]
    fn softmax_exponential_with_underflow_and_positive_denominator() {
        let insts = vec![
            input(),
            Ex2 {
                dst: 1,
                src: 0,
                ftz: true,
            },
            constant(2, 0),
            Ex2 {
                dst: 2,
                src: 2,
                ftz: false,
            },
            Add { dst: 2, a: 1, b: 2 },
            Rcp { dst: 2, src: 2 },
            Mul { dst: 3, a: 1, b: 2 },
            output(3),
        ];
        assert_eq!(single(insts, -200, 0), Ok(()));
    }

    #[test]
    fn fp8_mma_step_with_saturated_loop_carried_accumulator() {
        let prologue = NumBlock {
            loop_bound: None,
            id: 0,
            insts: vec![input(), CvtToE4m3Sat { dst: 0, src: 0 }, constant(1, 0)],
            succs: vec![(1, EdgeGuard::None)],
        };
        let body = NumBlock {
            loop_bound: None,
            id: 1,
            insts: vec![
                MmaE4m3Step {
                    dst: 1,
                    a_iv_reg: 0,
                    b_iv_reg: 0,
                    acc: 1,
                    k_len: 32,
                },
                output(1),
                CvtSat01 { dst: 1, src: 1 },
            ],
            succs: vec![(1, EdgeGuard::None)],
        };
        let rows = vec![vec![None; 2], vec![Some(iv(-448, 448)), Some(iv(0, 1))]];
        assert_eq!(
            check(vec![prologue, body], rows, vec![], buffers(-500, 500)),
            Ok(())
        );
    }

    #[test]
    fn bf16_dot_and_scalar_conversions_on_hopper() {
        let insts = vec![
            LoadGlobal {
                dst: 0,
                buf_id: 3,
                dtype: BF16,
            },
            CvtU32ToF32 {
                dst: 1,
                lo: 0,
                hi: u32::MAX,
            },
            MmaBf16Step {
                dst: 2,
                a_iv_reg: 0,
                b_iv_reg: 0,
                acc: 1,
                k_len: 16,
            },
            Abs { dst: 2, src: 2 },
            Sqrt { dst: 2, src: 2 },
            Cos { dst: 3, src: 2 },
            Sin { dst: 4, src: 2 },
            Selp { dst: 5, a: 3, b: 4 },
            Mov { dst: 6, src: 5 },
            StoreGlobal {
                src: 6,
                buf_id: 9,
                dtype: F16,
            },
        ];
        let prog = NumCfgProgram {
            blocks: vec![NumBlock {
                loop_bound: None,
                id: 0,
                insts,
                succs: vec![],
            }],
        };
        let cert = CfgNumericsCert {
            register_count: 7,
            block_entry_regs: vec![vec![None; 9]],
            smem_invariants: vec![],
        };
        assert_eq!(
            check_cfg_numerics_cert(TargetArch::Sm90a, true, &buffers(-2, 2), &prog, &cert),
            Ok(())
        );
    }

    fn guarded_division(
        guard: EdgeGuard,
        range: ExtendedInterval,
        annotation: bool,
    ) -> Result<(), CheckRejection> {
        let entry = NumBlock {
            loop_bound: None,
            id: 0,
            insts: vec![input(), constant(1, 2)],
            succs: vec![(1, guard)],
        };
        let mut insts = vec![];
        if annotation {
            insts.push(AssumeLowerBound {
                reg: 0,
                lo: core_dy_one(),
            });
        }
        insts.push(Div {
            dst: 1,
            num: 1,
            den: 0,
        });
        insts.push(output(1));
        let taken = NumBlock {
            loop_bound: None,
            id: 1,
            insts,
            succs: vec![],
        };
        let rows = vec![vec![None; 2], vec![Some(range), Some(iv(2, 2))]];
        check(vec![entry, taken], rows, vec![], buffers(-8, 8))
    }

    #[test]
    fn positive_and_negative_edge_guards_exclude_zero() {
        assert_eq!(
            guarded_division(
                EdgeGuard::RegGe {
                    reg: 0,
                    bound: core_dy_one()
                },
                iv(1, 8),
                true
            ),
            Ok(())
        );
        assert_eq!(
            guarded_division(
                EdgeGuard::RegLe {
                    reg: 0,
                    bound: core_dy_from_int(-1)
                },
                iv(-8, -1),
                false
            ),
            Ok(())
        );
    }

    #[test]
    fn unguarded_or_unrelated_comparison_cannot_narrow_a_register() {
        for g in [
            EdgeGuard::None,
            EdgeGuard::RegGe {
                reg: 1,
                bound: core_dy_one(),
            },
            EdgeGuard::RegGe {
                reg: 0,
                bound: core_dy_zero(),
            },
        ] {
            assert!(guarded_division(g, iv(1, 8), false).is_err());
            assert!(guarded_division(g, iv(1, 8), true).is_err());
        }
        assert!(single(
            vec![
                input(),
                AssumeLowerBound {
                    reg: 0,
                    lo: core_dy_one()
                }
            ],
            -1,
            1
        )
        .is_err());
    }

    #[test]
    fn rsqrt_and_log_require_strictly_positive_lower_endpoint() {
        for op in [Rsqrt { dst: 1, src: 0 }, Lg2 { dst: 1, src: 0 }] {
            assert!(single(vec![input(), op], 0, 4).is_err());
            assert!(single(vec![input(), op], -1, 4).is_err());
            assert!(single(vec![input(), op], 1, 4).is_ok());
        }
        assert!(single(vec![input(), Sqrt { dst: 1, src: 0 }], -1, 4).is_err());
        assert!(single(vec![input(), Sqrt { dst: 1, src: 0 }], 0, 4).is_ok());
    }

    #[test]
    fn normal_exponentials_and_positive_roots_remain_valid_denominators() {
        for op in [
            Sqrt { dst: 1, src: 0 },
            Rsqrt { dst: 1, src: 0 },
            Ex2 {
                dst: 1,
                src: 0,
                ftz: true,
            },
        ] {
            let lo = if matches!(op, Ex2 { .. }) { -8 } else { 1 };
            assert_eq!(
                single(vec![input(), op, Rcp { dst: 2, src: 1 }, output(2)], lo, 8),
                Ok(())
            );
        }
        assert!(single(
            vec![
                input(),
                Ex2 {
                    dst: 1,
                    src: 0,
                    ftz: true
                },
                Rcp { dst: 2, src: 1 }
            ],
            -200,
            0
        )
        .is_err());
    }

    #[test]
    fn division_and_reciprocal_reject_zero_inside_or_at_an_endpoint() {
        for op in [
            Div {
                dst: 1,
                num: 1,
                den: 0,
            },
            Rcp { dst: 1, src: 0 },
        ] {
            for (lo, hi) in [(-1, 1), (-1, 0), (0, 1)] {
                assert!(single(vec![input(), constant(1, 1), op], lo, hi).is_err());
            }
        }
        assert!(single(
            vec![
                ConstF32 {
                    dst: 0,
                    val: CoreDy { m: 1, e: -149 }
                },
                Rcp { dst: 0, src: 0 }
            ],
            0,
            0
        )
        .is_err());
    }

    #[test]
    fn exponent_and_bitcast_bounds_are_checked_against_source() {
        let exp = Ex2 {
            dst: 1,
            src: 0,
            ftz: false,
        };
        assert!(single(vec![input(), exp, output(1)], -1, 200).is_err());
        assert!(single(vec![input(), exp], -1, 126).is_ok());
        for (min_exp, max_exp) in [(-127, 1), (-1, 127), (1, -1), (-1, 1)] {
            assert!(single(
                vec![
                    input(),
                    BitCastExp2Scale {
                        dst: 1,
                        clamped_exp_src: 0,
                        min_exp,
                        max_exp
                    }
                ],
                -2,
                2
            )
            .is_err());
        }
    }

    #[test]
    fn widening_back_edge_and_undefined_live_in_are_rejected() {
        for init in [vec![constant(0, 0)], vec![]] {
            let entry = NumBlock {
                loop_bound: None,
                id: 0,
                insts: init,
                succs: vec![(1, EdgeGuard::None)],
            };
            let body = NumBlock {
                loop_bound: None,
                id: 1,
                insts: vec![constant(1, 1), Add { dst: 0, a: 0, b: 1 }],
                succs: vec![(1, EdgeGuard::None)],
            };
            assert!(check(
                vec![entry, body],
                vec![vec![None; 2], vec![Some(iv(0, 4)), None]],
                vec![],
                vec![]
            )
            .is_err());
        }
    }

    #[test]
    fn output_overflow_narrow_stores_and_unbounded_loads_are_rejected() {
        let max = hw_profile(TargetArch::Sm120a).f32_max_finite;
        assert!(single(
            vec![
                ConstF32 { dst: 0, val: max },
                constant(1, 2),
                Mul { dst: 0, a: 0, b: 1 },
                output(0)
            ],
            0,
            1
        )
        .is_err());
        assert!(single(
            vec![
                ConstF32 {
                    dst: 0,
                    val: CoreDy { m: 1, e: 128 }
                },
                output(0)
            ],
            0,
            1
        )
        .is_err());
        assert!(single(
            vec![
                constant(0, 449),
                StoreGlobal {
                    src: 0,
                    buf_id: 9,
                    dtype: E4M3
                }
            ],
            0,
            1
        )
        .is_err());
        assert!(single(
            vec![
                constant(0, 1),
                StoreGlobal {
                    src: 0,
                    buf_id: 3,
                    dtype: F32
                }
            ],
            0,
            1
        )
        .is_err());
        assert!(single(
            vec![LoadGlobal {
                dst: 0,
                buf_id: 9,
                dtype: F32
            }],
            0,
            1
        )
        .is_err());
        assert!(single(vec![input()], 3, 1).is_err());
    }

    #[test]
    fn invalid_shared_and_entry_invariants_fail_closed() {
        let block = || NumBlock {
            loop_bound: None,
            id: 0,
            insts: vec![
                input(),
                StoreShared {
                    src: 0,
                    region_id: 0,
                },
            ],
            succs: vec![],
        };
        for bad in [None, Some(iv(-1, 1)), Some(iv(1, -1))] {
            assert!(check(vec![block()], vec![vec![None]], vec![bad], buffers(-2, 2)).is_err());
        }
        assert!(check(
            vec![block()],
            vec![vec![Some(iv(-1, 1))]],
            vec![Some(iv(-2, 2))],
            buffers(-2, 2)
        )
        .is_err());
        assert!(single(
            vec![LoadShared {
                dst: 1,
                region_id: 0
            }],
            0,
            1
        )
        .is_err());
        assert!(single(vec![output(0)], 0, 1).is_err());
    }
}
