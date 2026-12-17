//! Checked unsigned register expressions and exact coordinate recovery.
use crate::ir_aux::{LinearExpr, LinearTerm, VarScope};
#[cfg(verus_only)]
use crate::lifting::eval_linear_expr;
use crate::linear::{
    expr_add_checked, expr_interval_bounds, expr_scale_checked, pow2_u128_exec, VarIntervalBound,
};
#[cfg(verus_only)]
use crate::linear::{lemma_eval_linear_terms_push, vars_within_bounds};
use crate::swizzle::check_swizzle_layout;
#[cfg(verus_only)]
use crate::swizzle::{
    lemma_xor1_bijective, lemma_xor2_bijective, lemma_xor3_bijective, swizzle_geometry_valid,
    swizzle_xor128b_chunk, xor1, xor2, xor3,
};
use verikernel_ptx_semantics::ir::*;
use verikernel_spec_model::{
    opspec::DimBound, CmpOp, CoreLaunch, CoreParamKind, DimExpr, SwizzleKind,
};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{
    lemma_div_is_ordered, lemma_div_nonincreasing, lemma_fundamental_div_mod,
    lemma_fundamental_div_mod_converse, lemma_mod_adds, lemma_mod_bound, lemma_mod_multiples_basic,
    lemma_mod_multiples_vanish, lemma_mod_pos_bound, lemma_mod_self_0, lemma_small_mod,
};
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
};
#[cfg(verus_only)]
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2_pos, lemma_pow2_strictly_increases, pow2};
use vstd::prelude::*;

verus! {

#[derive(PartialEq, Eq, Debug)]
pub enum SymInt {
    Const { val: i64 },
    Special(SpecialReg),
    DimParam { dim_id: u32 },
    LoopIv { loop_id: u32 },
    RingStage { ring_id: u32 },
    RingParity { ring_id: u32 },
    SmemRegionBase { region_id: u32 },
    Add { lhs: Box<SymInt>, rhs: Box<SymInt> },
    Sub { lhs: Box<SymInt>, rhs: Box<SymInt> },
    Mul { lhs: Box<SymInt>, rhs: Box<SymInt> },
    MulConst { base: Box<SymInt>, factor: i64 },
    Min { lhs: Box<SymInt>, rhs: Box<SymInt> },
    ShrPow2 { base: Box<SymInt>, shift: u32 },
    ModPow2 { base: Box<SymInt>, bits: u32 },
    AndMask { base: Box<SymInt>, mask: u32 },
    XorPow2 { lhs: Box<SymInt>, rhs: Box<SymInt> },
    Select { cond: Box<PredFact>, yes: Box<SymInt>, no: Box<SymInt> },
    SwizzledSmem {
        region_id: u32,
        base_offset: i64,
        row: Box<SymInt>,
        col_bytes: Box<SymInt>,
        row_bytes: u32,
        swizzle: SwizzleKind,
    },
    Unknown,
}

#[derive(PartialEq, Eq, Debug)]
pub struct PredFact {
    pub op: CmpOp,
    pub lhs: SymInt,
    pub rhs: SymInt,
}

#[derive(PartialEq, Eq, Debug)]
pub struct IntFact {
    pub expr: SymInt,
    pub lo: i64,
    pub hi: i64,
    pub align_pow2: u32,
}

#[derive(PartialEq, Eq, Debug)]
pub struct GmmaDescFact {
    pub region_id: u32,
    pub smem_offset: SymInt,
    pub swizzle: SwizzleKind,
    pub byte_delta: u32,
}

/// Register expressions are snapshots. In particular, a later write to a source
/// does not change a saved predicate or either arm of a select.
#[derive(PartialEq, Eq, Debug)]
pub enum WideFact {
    Param { param_id: u32, kind: CoreParamKind },
    Converted(IntFact),
    Product(SymInt, SymInt),
    Sum(Box<WideFact>, Box<WideFact>),
    Offset(Box<WideFact>, u64),
    Descriptor { desc: GmmaDescFact, hi_units: u32 },
}

#[derive(PartialEq, Eq, Debug)]
pub struct SymIntEnv {
    pub r: Vec<Option<IntFact>>,
    pub rd: Vec<Option<WideFact>>,
    pub p: Vec<Option<PredFact>>,
}

pub ghost struct IntEvalEnv {
    pub special: spec_fn(SpecialReg) -> int,
    pub dim: spec_fn(u32) -> int,
    pub iv: spec_fn(u32) -> int,
    pub stage: spec_fn(u32) -> int,
    pub parity: spec_fn(u32) -> int,
    pub smem: spec_fn(u32) -> int,
    pub unknown: int,
}

pub open spec fn comparison(op: CmpOp, a: int, b: int) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

pub open spec fn xor_word(a: int, b: int) -> int {
    ((a as u32) ^ (b as u32)) as int
}

pub open spec fn chunks(kind: SwizzleKind) -> int {
    match kind {
        SwizzleKind::Xor32B => 2,
        SwizzleKind::Xor64B => 4,
        SwizzleKind::Xor128B => 8,
        _ => 1,
    }
}

pub open spec fn eval_sym_int(e: SymInt, env: IntEvalEnv) -> int
    decreases e,
{
    match e {
        SymInt::Const { val } => val as int,
        SymInt::Special(s) => (env.special)(s),
        SymInt::DimParam { dim_id } => (env.dim)(dim_id),
        SymInt::LoopIv { loop_id } => (env.iv)(loop_id),
        SymInt::RingStage { ring_id } => (env.stage)(ring_id),
        SymInt::RingParity { ring_id } => (env.parity)(ring_id),
        SymInt::SmemRegionBase { region_id } => (env.smem)(region_id),
        SymInt::Add { lhs, rhs } => eval_sym_int(*lhs, env) + eval_sym_int(*rhs, env),
        SymInt::Sub { lhs, rhs } => eval_sym_int(*lhs, env) - eval_sym_int(*rhs, env),
        SymInt::Mul { lhs, rhs } => eval_sym_int(*lhs, env) * eval_sym_int(*rhs, env),
        SymInt::MulConst { base, factor } => eval_sym_int(*base, env) * factor,
        SymInt::Min { lhs, rhs } => vstd::math::min(
            eval_sym_int(*lhs, env),
            eval_sym_int(*rhs, env),
        ),
        SymInt::ShrPow2 { base, shift } => eval_sym_int(*base, env) / pow2(shift as nat) as int,
        SymInt::ModPow2 { base, bits } => eval_sym_int(*base, env) % pow2(bits as nat) as int,
        SymInt::AndMask { base, mask } => ((eval_sym_int(*base, env) as u32) & mask) as int,
        SymInt::XorPow2 { lhs, rhs } => xor_word(eval_sym_int(*lhs, env), eval_sym_int(*rhs, env)),
        SymInt::Select { cond, yes, no } => if comparison(
            cond.op,
            eval_sym_int(cond.lhs, env),
            eval_sym_int(cond.rhs, env),
        ) {
            eval_sym_int(*yes, env)
        } else {
            eval_sym_int(*no, env)
        },
        SymInt::SwizzledSmem { region_id, base_offset, row, col_bytes, row_bytes, swizzle } => {
            physical_addr(
                swizzle,
                (env.smem)(region_id) + base_offset,
                eval_sym_int(*row, env),
                eval_sym_int(*col_bytes, env),
                row_bytes as int,
            )
        },
        SymInt::Unknown => env.unknown,
    }
}

pub open spec fn eval_pred(p: PredFact, env: IntEvalEnv) -> bool {
    comparison(p.op, eval_sym_int(p.lhs, env), eval_sym_int(p.rhs, env))
}

pub open spec fn spec_int_fact_sound(f: IntFact, env: IntEvalEnv) -> bool {
    let x = eval_sym_int(f.expr, env);
    f.lo <= x <= f.hi && (f.align_pow2 > 0 ==> x % f.align_pow2 as int == 0)
}

pub open spec fn unsigned(f: IntFact) -> bool {
    0 <= f.lo <= f.hi <= u32::MAX
}

pub open spec fn spec_env_sound(s: SymIntEnv, env: IntEvalEnv) -> bool {
    forall|i: int|
        0 <= i < s.r@.len() ==> match #[trigger] s.r@[i] {
            Some(f) => unsigned(f) && spec_int_fact_sound(f, env),
            None => true,
        }
}

/// Limit both depth and total nodes: repeated in-place doubling must not
/// materialize an exponentially large register expression.
fn duplicate(e: &SymInt, depth: u32, left: &mut u32) -> (res: Option<SymInt>)
    ensures
        res is Some ==> res->Some_0 == *e,
    decreases depth,
{
    if depth == 0 || *left == 0 {
        return None;
    }
    *left = *left - 1;
    let d = depth - 1;
    Some(
        match e {
            SymInt::Const { val } => SymInt::Const { val: *val },
            SymInt::Special(s) => SymInt::Special(*s),
            SymInt::DimParam { dim_id } => SymInt::DimParam { dim_id: *dim_id },
            SymInt::LoopIv { loop_id } => SymInt::LoopIv { loop_id: *loop_id },
            SymInt::RingStage { ring_id } => SymInt::RingStage { ring_id: *ring_id },
            SymInt::RingParity { ring_id } => SymInt::RingParity { ring_id: *ring_id },
            SymInt::SmemRegionBase { region_id } => SymInt::SmemRegionBase {
                region_id: *region_id,
            },
            SymInt::Add { lhs, rhs } => SymInt::Add {
                lhs: Box::new(duplicate(lhs, d, left)?),
                rhs: Box::new(duplicate(rhs, d, left)?),
            },
            SymInt::Sub { lhs, rhs } => SymInt::Sub {
                lhs: Box::new(duplicate(lhs, d, left)?),
                rhs: Box::new(duplicate(rhs, d, left)?),
            },
            SymInt::Mul { lhs, rhs } => SymInt::Mul {
                lhs: Box::new(duplicate(lhs, d, left)?),
                rhs: Box::new(duplicate(rhs, d, left)?),
            },
            SymInt::Min { lhs, rhs } => SymInt::Min {
                lhs: Box::new(duplicate(lhs, d, left)?),
                rhs: Box::new(duplicate(rhs, d, left)?),
            },
            SymInt::XorPow2 { lhs, rhs } => SymInt::XorPow2 {
                lhs: Box::new(duplicate(lhs, d, left)?),
                rhs: Box::new(duplicate(rhs, d, left)?),
            },
            SymInt::MulConst { base, factor } => SymInt::MulConst {
                base: Box::new(duplicate(base, d, left)?),
                factor: *factor,
            },
            SymInt::ShrPow2 { base, shift } => SymInt::ShrPow2 {
                base: Box::new(duplicate(base, d, left)?),
                shift: *shift,
            },
            SymInt::ModPow2 { base, bits } => SymInt::ModPow2 {
                base: Box::new(duplicate(base, d, left)?),
                bits: *bits,
            },
            SymInt::AndMask { base, mask } => SymInt::AndMask {
                base: Box::new(duplicate(base, d, left)?),
                mask: *mask,
            },
            SymInt::Select { cond, yes, no } => SymInt::Select {
                cond: Box::new(
                    PredFact {
                        op: cond.op,
                        lhs: duplicate(&cond.lhs, d, left)?,
                        rhs: duplicate(&cond.rhs, d, left)?,
                    },
                ),
                yes: Box::new(duplicate(yes, d, left)?),
                no: Box::new(duplicate(no, d, left)?),
            },
            SymInt::SwizzledSmem {
                region_id,
                base_offset,
                row,
                col_bytes,
                row_bytes,
                swizzle,
            } => SymInt::SwizzledSmem {
                region_id: *region_id,
                base_offset: *base_offset,
                row: Box::new(duplicate(row, d, left)?),
                col_bytes: Box::new(duplicate(col_bytes, d, left)?),
                row_bytes: *row_bytes,
                swizzle: *swizzle,
            },
            SymInt::Unknown => return None,
        },
    )
}

fn copy_expr(e: &SymInt) -> (r: Option<SymInt>)
    ensures
        r is Some ==> r->Some_0 == *e,
{
    let mut left = 4096;
    duplicate(e, 64, &mut left)
}

fn same_coord(a: &SymInt, b: &SymInt, depth: u32) -> (ok: bool)
    ensures
        ok ==> *a == *b,
    decreases depth,
{
    if depth == 0 {
        return false;
    }
    let d = depth - 1;
    match (a, b) {
        (SymInt::Const { val: x }, SymInt::Const { val: y }) => *x == *y,
        (SymInt::Special(x), SymInt::Special(y)) => match x {
            SpecialReg::TidX => matches!(y,SpecialReg::TidX),
            SpecialReg::TidY => matches!(y,SpecialReg::TidY),
            SpecialReg::TidZ => matches!(y,SpecialReg::TidZ),
            SpecialReg::CtaIdX => matches!(y,SpecialReg::CtaIdX),
            SpecialReg::CtaIdY => matches!(y,SpecialReg::CtaIdY),
            SpecialReg::CtaIdZ => matches!(y,SpecialReg::CtaIdZ),
            SpecialReg::NCtaIdX => matches!(y,SpecialReg::NCtaIdX),
            SpecialReg::NCtaIdY => matches!(y,SpecialReg::NCtaIdY),
            SpecialReg::NCtaIdZ => matches!(y,SpecialReg::NCtaIdZ),
            SpecialReg::LaneId => matches!(y,SpecialReg::LaneId),
        },
        (SymInt::SmemRegionBase { region_id: x }, SymInt::SmemRegionBase { region_id: y }) => *x
            == *y,
        (SymInt::LoopIv { loop_id: x }, SymInt::LoopIv { loop_id: y }) => *x == *y,
        (SymInt::RingStage { ring_id: x }, SymInt::RingStage { ring_id: y }) => *x == *y,
        (SymInt::DimParam { dim_id: x }, SymInt::DimParam { dim_id: y }) => *x == *y,
        (SymInt::Add { lhs: x, rhs: y }, SymInt::Add { lhs: u, rhs: v })
        | (SymInt::Sub { lhs: x, rhs: y }, SymInt::Sub { lhs: u, rhs: v })
        | (SymInt::Mul { lhs: x, rhs: y }, SymInt::Mul { lhs: u, rhs: v }) => same_coord(x, u, d)
            && same_coord(y, v, d),
        (SymInt::MulConst { base: x, factor: k }, SymInt::MulConst { base: y, factor: l }) => *k
            == *l && same_coord(x, y, d),
        (SymInt::ModPow2 { base: x, bits: k }, SymInt::ModPow2 { base: y, bits: l })
        | (SymInt::ShrPow2 { base: x, shift: k }, SymInt::ShrPow2 { base: y, shift: l }) => *k == *l
            && same_coord(x, y, d),
        _ => false,
    }
}

pub proof fn lemma_pow2_decompose(x: int, k: nat)
    requires
        x >= 0,
    ensures
        x == (x / pow2(k) as int) * pow2(k) + (x % pow2(k) as int),
        0 <= x % (pow2(k) as int) < pow2(k),
{
    lemma_pow2_pos(k);
    lemma_fundamental_div_mod(x, pow2(k) as int);
    lemma_mul_is_commutative(pow2(k) as int, x / pow2(k) as int);
    lemma_mod_pos_bound(x, pow2(k) as int);
}

pub fn verify_pow2_decompose_bijection(bits_hi: u32, bits_lo: u32, x: u32) -> (ok: bool)
    ensures
        ok ==> bits_hi + bits_lo <= 32 && {
            let m = pow2(bits_lo as nat) as int;
            let hi = x as int / m;
            let lo = x as int % m;
            0 <= hi < pow2(bits_hi as nat) && 0 <= lo < m && hi * m + lo == x
        },
{
    if bits_hi > 32 || bits_lo > 32 - bits_hi {
        return false;
    }
    let m = pow2_u128_exec(bits_lo);
    let h = pow2_u128_exec(bits_hi);
    proof {
        lemma_pow2_decompose(x as int, bits_lo as nat);
    }
    (x as u128) / m < h
}

/// The query tile expression is the byte-independent row origin, not the tile index.
pub fn verify_causal_bound_expr(
    fact: &IntFact,
    seq_dim: u32,
    q_tile_expr: &SymInt,
    tile_q: u32,
) -> (ok: bool)
    ensures
        ok ==> tile_q > 0 && (forall|e: IntEvalEnv| #[trigger]
            eval_sym_int(fact.expr, e) == vstd::math::min(
                (e.dim)(seq_dim),
                eval_sym_int(*q_tile_expr, e) + tile_q,
            )),
{
    if tile_q == 0 {
        return false;
    }
    let SymInt::Min { lhs, rhs } = &fact.expr else {
        return false;
    };
    let SymInt::DimParam { dim_id } = &**lhs else {
        return false;
    };
    let SymInt::Add { lhs: origin, rhs: tile } = &**rhs else {
        return false;
    };
    proof {
        reveal_with_fuel(eval_sym_int, 3);
    }
    *dim_id == seq_dim && matches!(&**tile, SymInt::Const {val} if *val == tile_q as i64)
        && same_coord(origin, q_tile_expr, 64)
}

pub open spec fn stage_next(id: u32, e: IntEvalEnv) -> int {
    (e.stage)(id) + 1
}

fn increment(x: &SymInt, id: u32) -> (ok: bool)
    ensures
        ok ==> forall|e: IntEvalEnv| #[trigger] eval_sym_int(*x, e) == stage_next(id, e),
{
    let SymInt::Add { lhs, rhs } = x else {
        return false;
    };
    proof {
        reveal_with_fuel(eval_sym_int, 2);
    }
    let same_ring = matches!(&**lhs, SymInt::RingStage {ring_id} if *ring_id == id);
    same_ring && matches!(&**rhs, SymInt::Const {val:1})
}

fn wrap(p: &PredFact, n: u32, id: u32) -> (ok: bool)
    ensures
        ok ==> forall|e: IntEvalEnv| #[trigger] eval_pred(*p, e) == (stage_next(id, e) == n),
{
    matches!(p.op,CmpOp::Eq) && increment(&p.lhs, id)
        && matches!(&p.rhs,SymInt::Const {val} if *val == n as i64)
}

fn check_stage(x: &SymInt, n: u32, id: u32) -> (ok: bool)
    ensures
        ok ==> forall|e: IntEvalEnv|
            0 <= (e.stage)(id) < n ==> #[trigger] eval_sym_int(*x, e) == stage_next(id, e)
                % n as int,
{
    let SymInt::Select { cond, yes, no } = x else {
        return false;
    };
    if !wrap(cond, n, id) || !matches!(&**yes,SymInt::Const {val:0}) || !increment(no, id) {
        return false;
    }
    proof {
        assert forall|e: IntEvalEnv| 0 <= (e.stage)(id) < n implies #[trigger] eval_sym_int(*x, e)
            == stage_next(id, e) % n as int by {
            reveal_with_fuel(eval_sym_int, 2);
            assert(eval_pred(**cond, e) == (stage_next(id, e) == n));
            assert(eval_sym_int(**no, e) == stage_next(id, e));
            if eval_pred(**cond, e) {
                lemma_mod_self_0(n as int);
            } else {
                lemma_small_mod(stage_next(id, e) as nat, n as nat);
            }
        }
    }
    true
}

fn check_parity(x: &SymInt, n: u32, id: u32) -> (ok: bool)
    ensures
        ok ==> forall|e: IntEvalEnv|
            0 <= (e.parity)(id) <= 1 ==> #[trigger] eval_sym_int(*x, e) == (if stage_next(id, e)
                == n {
                1 - (e.parity)(id)
            } else {
                (e.parity)(id)
            }),
{
    let SymInt::Select { cond, yes, no } = x else {
        return false;
    };
    let SymInt::XorPow2 { lhs, rhs } = &**yes else {
        return false;
    };
    if !wrap(cond, n, id) || !matches!(&**no,SymInt::RingParity {ring_id} if *ring_id == id)
        || !matches!(&**lhs,SymInt::RingParity {ring_id} if *ring_id == id)
        || !matches!(&**rhs,SymInt::Const {val:1}) {
        return false;
    }
    proof {
        assert(0u32 ^ 1u32 == 1u32) by (bit_vector);
        assert(1u32 ^ 1u32 == 0u32) by (bit_vector);
        assert forall|e: IntEvalEnv| 0 <= (e.parity)(id) <= 1 implies #[trigger] eval_sym_int(*x, e)
            == (if stage_next(id, e) == n {
            1 - (e.parity)(id)
        } else {
            (e.parity)(id)
        }) by {
            reveal_with_fuel(eval_sym_int, 3);
            let p = (e.parity)(id);
            if p == 0 {
            } else {
                assert(p == 1);
            }
            assert(eval_sym_int(**yes, e) == 1 - p);
            assert(eval_pred(**cond, e) == (stage_next(id, e) == n));
        }
    }
    true
}

/// A loop header binds the two incoming register facts to the same ring id.
pub fn verify_ring_advance_update(
    env: &SymIntEnv,
    st_reg: Reg32,
    par_reg: Reg32,
    n_stages: u32,
    loop_id: u32,
) -> (ok: bool)
    ensures
        ok ==> n_stages > 0 && st_reg.id != par_reg.id && st_reg.id < env.r@.len() && par_reg.id
            < env.r@.len() && {
            let st = env.r@[st_reg.id as int];
            let par = env.r@[par_reg.id as int];
            st is Some && par is Some && (forall|e: IntEvalEnv|
                0 <= (e.stage)(loop_id) < n_stages && 0 <= (e.parity)(loop_id) <= 1
                    ==> #[trigger] eval_sym_int(st->Some_0.expr, e) == ((e.stage)(loop_id) + 1)
                    % n_stages as int && eval_sym_int(par->Some_0.expr, e) == (if (e.stage)(loop_id)
                    + 1 == n_stages {
                    1 - (e.parity)(loop_id)
                } else {
                    (e.parity)(loop_id)
                }))
        },
{
    if n_stages == 0 || st_reg.id == par_reg.id || st_reg.id as usize >= env.r.len()
        || par_reg.id as usize >= env.r.len() {
        return false;
    }
    let Some(st) = &env.r[st_reg.id as usize] else {
        return false;
    };
    let Some(par) = &env.r[par_reg.id as usize] else {
        return false;
    };
    check_stage(&st.expr, n_stages, loop_id) && check_parity(&par.expr, n_stages, loop_id)
}

fn empty_bank<T>(n: u32) -> (res: Vec<Option<T>>)
    ensures
        res@.len() == (if n <= 4096 {
            n as int
        } else {
            0
        }),
        forall|i: int| 0 <= i < res@.len() ==> #[trigger] res@[i] is None,
{
    let mut bank = Vec::new();
    if n > 4096 {
        return bank;
    }
    while bank.len() < n as usize
        invariant
            bank@.len() <= n,
            forall|i: int| 0 <= i < bank@.len() ==> #[trigger] bank@[i] is None,
        decreases n - bank@.len(),
    {
        bank.push(None);
    }
    bank
}

/// Invalid register counts produce empty banks, never unbounded allocations.
pub fn sym_env_new(reg_r_count: u32, reg_rd_count: u32, reg_p_count: u32) -> (res: SymIntEnv)
    ensures
        reg_r_count <= 4096 ==> res.r@.len() == reg_r_count,
        reg_rd_count <= 4096 ==> res.rd@.len() == reg_rd_count,
        reg_p_count <= 4096 ==> res.p@.len() == reg_p_count,
        forall|e: IntEvalEnv| #[trigger] spec_env_sound(res, e),
        forall|i: int| 0 <= i < res.r@.len() ==> #[trigger] res.r@[i] is None,
        forall|i: int| 0 <= i < res.rd@.len() ==> #[trigger] res.rd@[i] is None,
        forall|i: int| 0 <= i < res.p@.len() ==> #[trigger] res.p@[i] is None,
{
    SymIntEnv {
        r: empty_bank(reg_r_count),
        rd: empty_bank(reg_rd_count),
        p: empty_bank(reg_p_count),
    }
}

pub open spec fn grid_extent(d: DimExpr, e: IntEvalEnv) -> int {
    match d {
        DimExpr::Const { val } => val as int,
        DimExpr::Dim { dim_id } => (e.dim)(dim_id),
        DimExpr::DivConst { dim_id, divisor } => (e.dim)(dim_id) / divisor as int,
        DimExpr::CdivConst { dim_id, divisor } => ((e.dim)(dim_id) + divisor - 1) / divisor as int,
    }
}

pub open spec fn grid_axis(e: IntEvalEnv, i: SpecialReg, n: SpecialReg, d: DimExpr) -> bool {
    0 <= (e.special)(i) < (e.special)(n) && (e.special)(n) == grid_extent(d, e)
}

/// The valuation represents one thread of the launch. The grid id and extent
/// are correlated even when the symbolic dimension has a non-singleton range.
pub open spec fn launch_valuation(e: IntEvalEnv, l: CoreLaunch, dims: Vec<DimBound>) -> bool {
    &&& 0 <= (e.special)(SpecialReg::TidX) < l.block[0]
    &&& 0 <= (e.special)(SpecialReg::TidY) < l.block[1]
    &&& 0 <= (e.special)(SpecialReg::TidZ) < l.block[2]
    &&& 0 <= (e.special)(SpecialReg::LaneId) < 32
    &&& grid_axis(e, SpecialReg::CtaIdX, SpecialReg::NCtaIdX, l.grid[0])
    &&& grid_axis(e, SpecialReg::CtaIdY, SpecialReg::NCtaIdY, l.grid[1])
    &&& grid_axis(e, SpecialReg::CtaIdZ, SpecialReg::NCtaIdZ, l.grid[2])
    &&& forall|i: int|
        0 <= i < dims@.len() && i <= u32::MAX ==> {
            let d = #[trigger] dims@[i];
            d.min <= (e.dim)(i as u32) <= d.max
        }
    &&& forall|i: int|
        0 <= i < l.shared_regions@.len() ==> {
            let r = #[trigger] l.shared_regions@[i];
            let size = if r.is_extern {
                l.dynamic_smem_bytes as int
            } else {
                r.count * r.elem_bytes
            };
            0 <= (e.smem)(r.region_id) <= l.max_smem_limit - size && r.align_bytes > 0 && (e.smem)(
                r.region_id,
            ) % r.align_bytes as int == 0
        }
}

fn dim_bounds(dims: &Vec<DimBound>, id: u32) -> (res: Option<(i64, i64)>)
    ensures
        match res {
            Some((lo, hi)) => 0 <= lo <= hi <= u32::MAX && (forall|e: IntEvalEnv, l: CoreLaunch|
             #[trigger]
                launch_valuation(e, l, *dims) ==> lo <= (e.dim)(id) <= hi),
            None => true,
        },
{
    if id as usize >= dims.len() {
        return None;
    }
    let d = dims[id as usize];
    if d.min > d.max || d.max > u32::MAX as u64 || d.multiple_of == 0 {
        return None;
    }
    Some((d.min as i64, d.max as i64))
}

fn grid_max(dims: &Vec<DimBound>, d: DimExpr) -> (res: Option<i64>)
    ensures
        res is Some ==> (forall|e: IntEvalEnv, l: CoreLaunch| #[trigger]
            launch_valuation(e, l, *dims) ==> grid_extent(d, e) <= res->Some_0),
{
    match d {
        DimExpr::Const { val } => if val <= u32::MAX as u64 {
            Some(val as i64)
        } else {
            None
        },
        DimExpr::Dim { dim_id } => Some(dim_bounds(dims, dim_id)?.1),
        DimExpr::DivConst { dim_id, divisor } | DimExpr::CdivConst { dim_id, divisor } => {
            if divisor == 0 || divisor > u32::MAX as u64 {
                return None;
            }
            let hi = dim_bounds(dims, dim_id)?.1;
            let div = divisor as i64;
            let bump = if matches!(d,DimExpr::CdivConst {..}) {
                div - 1
            } else {
                0
            };
            proof {
                assert forall|e: IntEvalEnv, l: CoreLaunch| #[trigger]
                    launch_valuation(e, l, *dims) implies grid_extent(d, e) <= (hi + bump)
                    / div as int by {
                    lemma_div_is_ordered((e.dim)(dim_id) + bump, hi + bump, div as int);
                }
            }
            Some((hi + bump) / div)
        },
    }
}

fn source(expr: SymInt, lo: i64, hi: i64, align: u32) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && res->Some_0 == (IntFact {
            expr,
            lo,
            hi,
            align_pow2: align,
        }),
{
    if lo < 0 || hi < lo || hi > u32::MAX as i64 {
        return None;
    }
    Some(IntFact { expr, lo, hi, align_pow2: align })
}

fn special(l: &CoreLaunch, dims: &Vec<DimBound>, s: SpecialReg) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && res->Some_0.expr == SymInt::Special(s) && (forall|
            e: IntEvalEnv,
        |
            launch_valuation(e, *l, *dims) ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    let (lo, extent) = match s {
        SpecialReg::TidX => (0, l.block[0] as i64),
        SpecialReg::TidY => (0, l.block[1] as i64),
        SpecialReg::TidZ => (0, l.block[2] as i64),
        SpecialReg::LaneId => (0, 32),
        SpecialReg::CtaIdX => (0, grid_max(dims, l.grid[0])?),
        SpecialReg::CtaIdY => (0, grid_max(dims, l.grid[1])?),
        SpecialReg::CtaIdZ => (0, grid_max(dims, l.grid[2])?),
        SpecialReg::NCtaIdX => (1, grid_max(dims, l.grid[0])?),
        SpecialReg::NCtaIdY => (1, grid_max(dims, l.grid[1])?),
        SpecialReg::NCtaIdZ => (1, grid_max(dims, l.grid[2])?),
    };
    if extent <= 0 {
        return None;
    }
    source(
        SymInt::Special(s),
        lo,
        if lo == 1 {
            extent
        } else {
            extent - 1
        },
        1,
    )
}

fn binding(l: &CoreLaunch, id: u32) -> (res: Option<CoreParamKind>)
    ensures
        res is Some ==> exists|i: int|
            0 <= i < l.params@.len() && (#[trigger] l.params@[i]).param_id == id
                && l.params@[i].kind == res->Some_0,
{
    let mut i = 0;
    while i < l.params.len()
        invariant
            i <= l.params@.len(),
        decreases l.params@.len() - i,
    {
        if l.params[i].param_id == id {
            return Some(l.params[i].kind);
        }
        i = i + 1;
    }
    None
}

fn smem(l: &CoreLaunch, id: u32) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && res->Some_0.expr == (SymInt::SmemRegionBase {
            region_id: id,
        }) && (forall|e: IntEvalEnv, dims: Vec<DimBound>| #[trigger]
            launch_valuation(e, *l, dims) ==> spec_int_fact_sound(res->Some_0, e)),
{
    let mut i = 0;
    while i < l.shared_regions.len()
        invariant
            i <= l.shared_regions@.len(),
        decreases l.shared_regions@.len() - i,
    {
        let r = &l.shared_regions[i];
        if r.region_id == id {
            if r.align_bytes == 0 {
                return None;
            }
            let size = if r.is_extern {
                l.dynamic_smem_bytes
            } else {
                r.count.checked_mul(r.elem_bytes)?
            };
            return source(
                SymInt::SmemRegionBase { region_id: id },
                0,
                (l.max_smem_limit as i64) - (size as i64),
                r.align_bytes,
            );
        }
        i = i + 1;
    }
    None
}

fn literal(val: u32) -> (f: IntFact)
    ensures
        unsigned(f),
        f.expr == (SymInt::Const { val: val as i64 }),
        forall|e: IntEvalEnv| #[trigger] spec_int_fact_sound(f, e),
{
    let x = val as i64;
    IntFact {
        expr: SymInt::Const { val: x },
        lo: x,
        hi: x,
        align_pow2: if val % 16 == 0 {
            16
        } else {
            1
        },
    }
}

fn read_r(s: &SymIntEnv, reg: Reg32) -> (res: Option<IntFact>)
    ensures
        res is Some ==> reg.id < s.r@.len() && res == s.r@[reg.id as int] && unsigned(res->Some_0)
            && (forall|e: IntEvalEnv|
            spec_env_sound(*s, e) ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    if reg.id as usize >= s.r.len() {
        return None;
    }
    let f = s.r[reg.id as usize].as_ref()?;
    source(copy_expr(&f.expr)?, f.lo, f.hi, f.align_pow2)
}

fn operand(s: &SymIntEnv, op: U32Operand) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_env_sound(*s, e) ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    match op {
        U32Operand::Reg { reg } => read_r(s, reg),
        U32Operand::Imm { val } => Some(literal(val)),
    }
}

/// Treat the two input intervals as independent coordinates in the verified
/// affine solver. This also handles negative coefficients without signed wrap.
fn affine_bounds(a: &IntFact, k: i64, b: &IntFact) -> (res: Option<(i64, i64)>)
    ensures
        match res {
            Some((lo, hi)) => forall|e: IntEvalEnv| #[trigger]
                spec_int_fact_sound(*a, e) && spec_int_fact_sound(*b, e) ==> lo <= eval_sym_int(
                    a.expr,
                    e,
                ) * k + eval_sym_int(b.expr, e) <= hi,
            None => true,
        },
{
    let scope = VarScope::ThreadLocal;
    let left = LinearTerm { var_id: 0, coeff: 1, scope };
    let right = LinearTerm { var_id: 1, coeff: 1, scope };
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    xs.push(left);
    ys.push(right);
    let x = LinearExpr { terms: xs, constant: 0 };
    let y = LinearExpr { terms: ys, constant: 0 };
    let scaled = expr_scale_checked(&x, k)?;
    let sum = expr_add_checked(&scaled, &y)?;
    let mut bounds = Vec::new();
    bounds.push(VarIntervalBound { var_id: 0, scope, lo: a.lo, hi: a.hi });
    bounds.push(VarIntervalBound { var_id: 1, scope, lo: b.lo, hi: b.hi });
    let (lo, hi) = expr_interval_bounds(&sum, &bounds)?;
    proof {
        assert forall|e: IntEvalEnv| #[trigger]
            spec_int_fact_sound(*a, e) && spec_int_fact_sound(*b, e) implies lo <= eval_sym_int(
            a.expr,
            e,
        ) * k + eval_sym_int(b.expr, e) <= hi by {
            let u = eval_sym_int(a.expr, e);
            let v = eval_sym_int(b.expr, e);
            let f = |i: u32|
                if i == 0 {
                    u
                } else {
                    v
                };
            assert forall|i: int| 0 <= i < bounds@.len() implies (#[trigger] bounds@[i]).lo <= f(
                bounds@[i].var_id,
            ) <= bounds@[i].hi by {
                if i == 0 {
                } else {
                    assert(i == 1);
                }
            }
            assert(vars_within_bounds(f, bounds@));
            lemma_eval_linear_terms_push(Seq::empty(), left, f);
            lemma_eval_linear_terms_push(Seq::empty(), right, f);
            assert(x.terms@ =~= Seq::empty().push(left));
            assert(y.terms@ =~= Seq::empty().push(right));
            assert(eval_linear_expr(scaled, f) == u * k);
            assert(eval_linear_expr(sum, f) == u * k + v);
        }
    }
    Some((lo, hi))
}

fn scale(a: IntFact, k: i64) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) ==> #[trigger] spec_int_fact_sound(res->Some_0, e)
                && eval_sym_int(res->Some_0.expr, e) == eval_sym_int(a.expr, e) * k),
{
    let z = literal(0);
    let (lo, hi) = affine_bounds(&a, k, &z)?;
    let align = if k % 16 == 0 {
        16
    } else {
        1
    };
    proof {
        assert forall|e: IntEvalEnv| spec_int_fact_sound(a, e) implies lo
            <= #[trigger] eval_sym_int(a.expr, e) * k <= hi && (eval_sym_int(a.expr, e) * k) % (
        align as int) == 0 by {
            let x = eval_sym_int(a.expr, e);
            assert(spec_int_fact_sound(z, e));
            if align == 16 {
                lemma_mul_is_associative(x, k as int / 16, 16);
                lemma_mod_multiples_basic(x * (k as int / 16), 16);
            }
        }
    }
    source(SymInt::MulConst { base: Box::new(a.expr), factor: k }, lo, hi, align)
}

fn product(a: IntFact, b: IntFact) -> (res: Option<IntFact>)
    requires
        unsigned(a),
        unsigned(b),
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e)
                ==> #[trigger] spec_int_fact_sound(res->Some_0, e) && eval_sym_int(
                res->Some_0.expr,
                e,
            ) == eval_sym_int(a.expr, e) * eval_sym_int(b.expr, e)),
{
    if let SymInt::Const { val } = b.expr {
        return scale(a, val);
    }
    let lo = a.lo.checked_mul(b.lo)?;
    let hi = a.hi.checked_mul(b.hi)?;
    proof {
        assert forall|e: IntEvalEnv| #[trigger]
            spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e) implies lo <= eval_sym_int(
            a.expr,
            e,
        ) * eval_sym_int(b.expr, e) <= hi by {
            let x = eval_sym_int(a.expr, e);
            let y = eval_sym_int(b.expr, e);
            lemma_mul_inequality(a.lo as int, x, b.lo as int);
            lemma_mul_inequality(x, a.hi as int, b.hi as int);
            lemma_mul_inequality(b.lo as int, y, x);
            lemma_mul_inequality(y, b.hi as int, x);
            lemma_mul_is_commutative(x, y);
            lemma_mul_is_commutative(x, b.lo as int);
            lemma_mul_is_commutative(x, b.hi as int);
        }
    }
    source(SymInt::Mul { lhs: Box::new(a.expr), rhs: Box::new(b.expr) }, lo, hi, 1)
}

proof fn lemma_align16(f: IntFact, e: IntEvalEnv)
    requires
        f.align_pow2 > 0,
        f.align_pow2 % 16 == 0,
        spec_int_fact_sound(f, e),
    ensures
        eval_sym_int(f.expr, e) % 16 == 0,
{
    let x = eval_sym_int(f.expr, e);
    let m = f.align_pow2 as int;
    lemma_fundamental_div_mod(x, m);
    lemma_mul_is_commutative(x / m, m);
    lemma_mul_is_associative(x / m, m / 16, 16);
    lemma_mod_multiples_basic((x / m) * (m / 16), 16);
}

fn add(a: IntFact, b: IntFact) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e)
                ==> #[trigger] spec_int_fact_sound(res->Some_0, e) && eval_sym_int(
                res->Some_0.expr,
                e,
            ) == eval_sym_int(a.expr, e) + eval_sym_int(b.expr, e)),
{
    let (lo, hi) = affine_bounds(&a, 1, &b)?;
    let align = if a.align_pow2 > 0 && a.align_pow2 % 16 == 0 && b.align_pow2 > 0 && b.align_pow2
        % 16 == 0 {
        16
    } else {
        1
    };
    proof {
        assert forall|e: IntEvalEnv| #[trigger]
            spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e) implies (eval_sym_int(a.expr, e)
            + eval_sym_int(b.expr, e)) % align as int == 0 by {
            if align == 16 {
                lemma_align16(a, e);
                lemma_align16(b, e);
            }
        }
    }
    source(SymInt::Add { lhs: Box::new(a.expr), rhs: Box::new(b.expr) }, lo, hi, align)
}

fn subtract(a: IntFact, b: IntFact) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|
            e: IntEvalEnv,
            l: CoreLaunch,
            dims: Vec<DimBound>,
        | #[trigger]
            launch_valuation(e, l, dims) && spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e)
                ==> spec_int_fact_sound(res->Some_0, e) && eval_sym_int(res->Some_0.expr, e)
                == eval_sym_int(a.expr, e) - eval_sym_int(b.expr, e)),
{
    let (lo, hi) = affine_bounds(&b, -1, &a)?;
    // A reversed grid id is nonnegative by the launch relation rather than
    // by independent endpoint subtraction.
    if lo < 0 {
        let SymInt::Sub { lhs, rhs } = &a.expr else {
            return None;
        };
        if !matches!(&**rhs,SymInt::Const {val:1})
            || !matches!((&**lhs,&b.expr),
            (SymInt::Special(SpecialReg::NCtaIdX),SymInt::Special(SpecialReg::CtaIdX)) |
            (SymInt::Special(SpecialReg::NCtaIdY),SymInt::Special(SpecialReg::CtaIdY)) |
            (SymInt::Special(SpecialReg::NCtaIdZ),SymInt::Special(SpecialReg::CtaIdZ))) {
            return None;
        }
        proof {
            reveal_with_fuel(eval_sym_int, 2);
        }
    }
    source(
        SymInt::Sub { lhs: Box::new(a.expr), rhs: Box::new(b.expr) },
        if lo < 0 {
            0
        } else {
            lo
        },
        hi,
        1,
    )
}

fn minimum(a: IntFact, b: IntFact) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e)
                ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    let lhs = Box::new(a.expr);
    let rhs = Box::new(b.expr);
    let lo = if a.lo < b.lo {
        a.lo
    } else {
        b.lo
    };
    let hi = if a.hi < b.hi {
        a.hi
    } else {
        b.hi
    };
    let expr = SymInt::Min { lhs, rhs };
    source(expr, lo, hi, 1)
}

fn xor(a: IntFact, b: IntFact) -> (res: Option<IntFact>)
    requires
        unsigned(a),
        unsigned(b),
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e)
                ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    let hi = if a.hi <= 1 && b.hi <= 1 {
        1
    } else {
        u32::MAX as i64
    };
    proof {
        assert forall|x: u32, y: u32| x <= 1 && y <= 1 implies #[trigger] (x ^ y) <= 1 by {
            assert(x <= 1 && y <= 1 ==> x ^ y <= 1) by (bit_vector);
        }
    }
    source(SymInt::XorPow2 { lhs: Box::new(a.expr), rhs: Box::new(b.expr) }, 0, hi, 1)
}

fn power(k: u32) -> (r: i64)
    requires
        k <= 32,
    ensures
        r == pow2(k as nat),
        1 <= r <= 4294967296int,
{
    proof {
        lemma2_to64();
        if k < 32 {
            lemma_pow2_strictly_increases(k as nat, 32);
        }
    }
    pow2_u128_exec(k) as i64
}

fn shift(a: IntFact, k: u32, left: bool) -> (res: Option<IntFact>)
    requires
        unsigned(a),
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    if k > 31 {
        return None;
    }
    let m = power(k);
    if left {
        return scale(a, m);
    }
    proof {
        assert forall|e: IntEvalEnv| #[trigger] spec_int_fact_sound(a, e) implies (a.lo as int) / (
        m as int) <= eval_sym_int(a.expr, e) / (m as int) <= (a.hi as int) / (m as int) by {
            lemma_div_is_ordered(a.lo as int, eval_sym_int(a.expr, e), m as int);
            lemma_div_is_ordered(eval_sym_int(a.expr, e), a.hi as int, m as int);
        }
    }
    if k == 4 && smem_root(&a.expr, 64) && (a.align_pow2 == 0 || a.align_pow2 % 16 != 0 || a.hi
        >= 262144) {
        return None;
    }
    source(SymInt::ShrPow2 { base: Box::new(a.expr), shift: k }, a.lo / m, a.hi / m, 1)
}

fn mask_bits(mask: u32) -> (res: Option<u32>)
    ensures
        res is Some ==> res->Some_0 <= 32 && pow2(res->Some_0 as nat) == mask + 1,
{
    let mut k = 0;
    while k <= 32
        invariant
            k <= 33,
        decreases 33 - k,
    {
        if power(k) == (mask as i64) + 1 {
            return Some(k);
        }
        k = k + 1;
    }
    None
}

fn bit_and(a: IntFact, mask: u32) -> (res: Option<IntFact>)
    requires
        unsigned(a),
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    let Some(bits) = mask_bits(mask) else {
        return source(SymInt::AndMask { base: Box::new(a.expr), mask }, 0, u32::MAX as i64, 1);
    };
    let hi = if a.hi < mask as i64 {
        a.hi
    } else {
        mask as i64
    };
    proof {
        assert forall|e: IntEvalEnv| #[trigger] spec_int_fact_sound(a, e) implies 0 <= eval_sym_int(
            a.expr,
            e,
        ) % (pow2(bits as nat) as int) <= hi by {
            let x = eval_sym_int(a.expr, e);
            lemma_pow2_decompose(x, bits as nat);
            if x <= mask {
                lemma_small_mod(x as nat, pow2(bits as nat));
            }
        }
    }
    source(SymInt::ModPow2 { base: Box::new(a.expr), bits }, 0, hi, 1)
}

fn select(a: IntFact, b: IntFact, p: PredFact) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_int_fact_sound(a, e) && spec_int_fact_sound(b, e)
                ==> #[trigger] spec_int_fact_sound(res->Some_0, e) && eval_sym_int(
                res->Some_0.expr,
                e,
            ) == (if eval_pred(p, e) {
                eval_sym_int(a.expr, e)
            } else {
                eval_sym_int(b.expr, e)
            })),
{
    let lo = if a.lo < b.lo {
        a.lo
    } else {
        b.lo
    };
    let hi = if a.hi > b.hi {
        a.hi
    } else {
        b.hi
    };
    source(
        SymInt::Select { cond: Box::new(p), yes: Box::new(a.expr), no: Box::new(b.expr) },
        lo,
        hi,
        1,
    )
}

fn smem_root(x: &SymInt, depth: u32) -> bool
    decreases depth,
{
    if depth == 0 {
        return false;
    }
    match x {
        SymInt::SmemRegionBase { .. } => true,
        SymInt::Add { lhs, .. } => smem_root(lhs, depth - 1),
        _ => false,
    }
}

fn relative(x: &SymInt, depth: u32) -> (res: Option<(u32, SymInt)>)
    ensures
        match res {
            Some((id, offset)) => forall|e: IntEvalEnv| #[trigger]
                eval_sym_int(*x, e) == (e.smem)(id) + eval_sym_int(offset, e),
            None => true,
        },
    decreases depth,
{
    if depth == 0 {
        return None;
    }
    match x {
        SymInt::SmemRegionBase { region_id } => Some((*region_id, SymInt::Const { val: 0 })),
        SymInt::Add { lhs, rhs } => {
            let (id, prev) = relative(lhs, depth - 1)?;
            let delta = copy_expr(rhs)?;
            let offset = if matches!(prev,SymInt::Const {val:0}) {
                delta
            } else {
                SymInt::Add { lhs: Box::new(prev), rhs: Box::new(delta) }
            };
            proof {
                assert forall|e: IntEvalEnv| #[trigger]
                    eval_sym_int(*x, e) == (e.smem)(id) + eval_sym_int(offset, e) by {
                    assert(eval_sym_int(**lhs, e) == (e.smem)(id) + eval_sym_int(prev, e));
                    assert(eval_sym_int(offset, e) == eval_sym_int(prev, e) + eval_sym_int(
                        delta,
                        e,
                    ));
                }
            }
            Some((id, offset))
        },
        _ => None,
    }
}

/// Exact canonical layout, stride and leading-offset fields. Reserved bits and
/// the 14-bit start field must be clear before the immediate OR.
pub open spec fn descriptor_upper(swizzle: SwizzleKind) -> int {
    match swizzle {
        SwizzleKind::Xor128B => 0x4000_0040_0001_0000,
        SwizzleKind::Xor64B => 0x8000_0020_0001_0000,
        SwizzleKind::Xor32B => 0xc000_0010_0001_0000,
        _ => -1,
    }
}

fn descriptor(src: &WideFact, upper: u64) -> (res: Option<WideFact>)
    ensures
        res is Some ==> match (*src, res->Some_0) {
            (WideFact::Converted(f), WideFact::Descriptor { desc, hi_units }) => desc.byte_delta
                == 0 && hi_units == f.hi && hi_units < 16384 && upper == descriptor_upper(
                desc.swizzle,
            ) && (forall|e: IntEvalEnv| #[trigger]
                eval_sym_int(f.expr, e) == (((e.smem)(desc.region_id) + eval_sym_int(
                    desc.smem_offset,
                    e,
                )) / 16) % 16384),
            _ => false,
        },
{
    let WideFact::Converted(f) = src else {
        return None;
    };
    if f.lo < 0 || f.hi < f.lo || f.hi >= 16384 {
        return None;
    }
    let SymInt::ModPow2 { base, bits: 14 } = &f.expr else {
        return None;
    };
    let SymInt::ShrPow2 { base: address, shift: 4 } = &**base else {
        return None;
    };
    let (region_id, smem_offset) = relative(address, 64)?;
    let swizzle = match upper {
        0x4000_0040_0001_0000 => SwizzleKind::Xor128B,
        0x8000_0020_0001_0000 => SwizzleKind::Xor64B,
        0xc000_0010_0001_0000 => SwizzleKind::Xor32B,
        _ => return None,
    };
    proof {
        lemma2_to64();
        assert forall|e: IntEvalEnv| #[trigger]
            eval_sym_int(f.expr, e) == ((e.smem)(region_id) + eval_sym_int(smem_offset, e)) / 16
                % 16384 by {
            assert(eval_sym_int(**address, e) == (e.smem)(region_id) + eval_sym_int(
                smem_offset,
                e,
            ));
            assert(eval_sym_int(**base, e) == eval_sym_int(**address, e) / 16);
        }
    }
    Some(
        WideFact::Descriptor {
            desc: GmmaDescFact { region_id, smem_offset, swizzle, byte_delta: 0 },
            hi_units: f.hi as u32,
        },
    )
}

fn advance(desc: &GmmaDescFact, hi: u32, units: u64) -> (res: Option<WideFact>)
    ensures
        res is Some ==> match res->Some_0 {
            WideFact::Descriptor { desc: d, hi_units } => d.region_id == desc.region_id
                && d.smem_offset == desc.smem_offset && d.swizzle == desc.swizzle && d.byte_delta
                == desc.byte_delta + units * 16 && hi_units == hi + units && hi_units < 16384,
            _ => false,
        },
{
    if units >= 16384 || hi >= 16384 || hi + units as u32 >= 16384 || desc.byte_delta % 16 != 0
        || desc.byte_delta / 16 > hi {
        return None;
    }
    let byte_delta = desc.byte_delta.checked_add((units as u32) * 16)?;
    Some(
        WideFact::Descriptor {
            desc: GmmaDescFact {
                region_id: desc.region_id,
                smem_offset: copy_expr(&desc.smem_offset)?,
                swizzle: desc.swizzle,
                byte_delta,
            },
            hi_units: hi + units as u32,
        },
    )
}

fn copy_wide(x: &WideFact, depth: u32, left: &mut u32) -> (res: Option<WideFact>)
    ensures
        res is Some ==> res->Some_0 == *x,
    decreases depth,
{
    if *left == 0 || depth == 0 {
        return None;
    }
    *left = *left - 1;
    let d = depth - 1;
    Some(
        match x {
            WideFact::Param { param_id, kind } => WideFact::Param {
                param_id: *param_id,
                kind: *kind,
            },
            WideFact::Converted(f) => WideFact::Converted(
                IntFact {
                    expr: duplicate(&f.expr, d, left)?,
                    lo: f.lo,
                    hi: f.hi,
                    align_pow2: f.align_pow2,
                },
            ),
            WideFact::Product(a, b) => WideFact::Product(
                duplicate(a, d, left)?,
                duplicate(b, d, left)?,
            ),
            WideFact::Sum(a, b) => WideFact::Sum(
                Box::new(copy_wide(a, d, left)?),
                Box::new(copy_wide(b, d, left)?),
            ),
            WideFact::Offset(a, k) => WideFact::Offset(Box::new(copy_wide(a, d, left)?), *k),
            WideFact::Descriptor { .. } => return None,
        },
    )
}

fn read_rd(s: &SymIntEnv, reg: Reg64) -> (res: Option<&WideFact>)
    ensures
        res is Some ==> reg.id < s.rd@.len() && s.rd@[reg.id as int] == Some(*res->Some_0),
{
    if reg.id as usize >= s.rd.len() {
        return None;
    }
    s.rd[reg.id as usize].as_ref()
}

fn wide(s: &SymIntEnv, inst: &KernelInst, l: &CoreLaunch) -> Option<WideFact> {
    let mut left = 4096;
    match inst {
        KernelInst::LoadParamU64 { param_id, .. }
        | KernelInst::LoadParamTensorMap { param_id, .. } => {
            let kind = binding(l, *param_id)?;
            if !matches!((inst,kind),(KernelInst::LoadParamU64 {..},CoreParamKind::Ptr {..}) | (KernelInst::LoadParamTensorMap {..},CoreParamKind::TensorMap {..})) {
                return None;
            }
            Some(WideFact::Param { param_id: *param_id, kind })
        },
        KernelInst::CvtU64U32 { src_r, .. } => Some(WideFact::Converted(read_r(s, *src_r)?)),
        KernelInst::OrB64Imm { src_rd, imm64, .. } => descriptor(read_rd(s, *src_rd)?, *imm64),
        KernelInst::MulWideU32 { lhs_r, rhs_u32, .. } => Some(
            WideFact::Product(read_r(s, *lhs_r)?.expr, operand(s, *rhs_u32)?.expr),
        ),
        KernelInst::AddU64Imm { lhs_rd, imm64, .. } => {
            let a = read_rd(s, *lhs_rd)?;
            if let WideFact::Descriptor { desc, hi_units } = a {
                return advance(desc, *hi_units, *imm64);
            }
            Some(WideFact::Offset(Box::new(copy_wide(a, 64, &mut left)?), *imm64))
        },
        KernelInst::AddU64 { lhs_rd, rhs_rd, .. } => Some(
            WideFact::Sum(
                Box::new(copy_wide(read_rd(s, *lhs_rd)?, 64, &mut left)?),
                Box::new(copy_wide(read_rd(s, *rhs_rd)?, 64, &mut left)?),
            ),
        ),
        _ => None,
    }
}

fn read_p(s: &SymIntEnv, reg: Pred) -> (res: Option<PredFact>)
    ensures
        res is Some ==> reg.id < s.p@.len() && s.p@[reg.id as int] == res,
{
    if reg.id as usize >= s.p.len() {
        return None;
    }
    let p = s.p[reg.id as usize].as_ref()?;
    Some(PredFact { op: p.op, lhs: copy_expr(&p.lhs)?, rhs: copy_expr(&p.rhs)? })
}

fn predicate(s: &SymIntEnv, inst: &KernelInst) -> (res: Option<PredFact>)
    ensures
        res is Some ==> match *inst {
            KernelInst::SetpU32 { op, .. } => res->Some_0.op == op,
            _ => false,
        },
{
    match inst {
        KernelInst::SetpU32 { op, lhs_r, rhs_u32, .. } => Some(
            PredFact { op: *op, lhs: read_r(s, *lhs_r)?.expr, rhs: operand(s, *rhs_u32)?.expr },
        ),
        _ => None,
    }
}

fn scalar(l: &CoreLaunch, dims: &Vec<DimBound>, id: u32) -> (res: Option<IntFact>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            launch_valuation(e, *l, *dims) ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    let CoreParamKind::ScalarDim { dim_id } = binding(l, id)? else {
        return None;
    };
    let (lo, hi) = dim_bounds(dims, dim_id)?;
    source(SymInt::DimParam { dim_id }, lo, hi, 1)
}

fn transfer(s: &SymIntEnv, inst: &KernelInst, l: &CoreLaunch, dims: &Vec<DimBound>) -> (res: Option<
    IntFact,
>)
    ensures
        res is Some ==> unsigned(res->Some_0) && (forall|e: IntEvalEnv|
            spec_env_sound(*s, e) && launch_valuation(e, *l, *dims)
                ==> #[trigger] spec_int_fact_sound(res->Some_0, e)),
{
    hide(spec_env_sound);
    hide(launch_valuation);
    hide(spec_int_fact_sound);
    hide(eval_sym_int);
    match inst {
        KernelInst::ReadSpecial { reg, .. } => special(l, dims, *reg),
        KernelInst::LoadParamU32 { param_id, .. } => scalar(l, dims, *param_id),
        KernelInst::SmemBase { region_id, .. } => smem(l, *region_id),
        KernelInst::MovU32 { src_u32, .. } => operand(s, *src_u32),
        KernelInst::AddU32 { lhs_r, rhs_u32, .. } => add(read_r(s, *lhs_r)?, operand(s, *rhs_u32)?),
        KernelInst::SubU32 { lhs_r, rhs_u32, .. } => subtract(
            read_r(s, *lhs_r)?,
            operand(s, *rhs_u32)?,
        ),
        KernelInst::MulLoU32 { lhs_r, rhs_u32, .. } => product(
            read_r(s, *lhs_r)?,
            operand(s, *rhs_u32)?,
        ),
        KernelInst::MadLoU32 { a_r, b_u32, c_r, .. } => add(
            product(read_r(s, *a_r)?, operand(s, *b_u32)?)?,
            read_r(s, *c_r)?,
        ),
        KernelInst::MinU32 { lhs_r, rhs_r, .. } => minimum(read_r(s, *lhs_r)?, read_r(s, *rhs_r)?),
        KernelInst::ShrU32 { src_r, shift: k, .. }
        | KernelInst::ShlB32 { src_r, shift: k, .. } => shift(
            read_r(s, *src_r)?,
            *k,
            matches!(inst, KernelInst::ShlB32 {..}),
        ),
        KernelInst::AndB32 { src_r, mask, .. } => bit_and(read_r(s, *src_r)?, *mask),
        KernelInst::XorB32 { lhs_r, rhs_u32, .. } => xor(read_r(s, *lhs_r)?, operand(s, *rhs_u32)?),
        KernelInst::SelpU32 { a_u32, b_u32, pred, .. } => select(
            operand(s, *a_u32)?,
            operand(s, *b_u32)?,
            read_p(s, *pred)?,
        ),
        _ => None,
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum TransferError {
    InvalidRegisterIndex,
    UnsupportedInstruction,
}

fn write_r(s: &mut SymIntEnv, dst: Reg32, x: Option<IntFact>) -> (res: Result<(), TransferError>)
    ensures
        final(s).r@.len() == old(s).r@.len(),
        final(s).p@ == old(s).p@,
        final(s).rd@ == old(s).rd@,
        res is Ok ==> dst.id < final(s).r@.len() && final(s).r@ == old(s).r@.update(
            dst.id as int,
            x,
        ),
        forall|e: IntEvalEnv|
            spec_env_sound(*old(s), e) && (x is Some ==> unsigned(x->Some_0) && spec_int_fact_sound(
                x->Some_0,
                e,
            )) ==> #[trigger] spec_env_sound(*final(s), e),
{
    if dst.id as usize >= s.r.len() {
        return Err(TransferError::InvalidRegisterIndex);
    }
    s.r.set(dst.id as usize, x);
    proof {
        assert forall|e: IntEvalEnv|
            spec_env_sound(*old(s), e) && (x is Some ==> unsigned(x->Some_0) && spec_int_fact_sound(
                x->Some_0,
                e,
            )) implies #[trigger] spec_env_sound(*s, e) by {
            assert forall|i: int| 0 <= i < s.r@.len() implies match #[trigger] s.r@[i] {
                Some(f) => unsigned(f) && spec_int_fact_sound(f, e),
                None => true,
            } by {
                if i != dst.id {
                    assert(s.r@[i] == old(s).r@[i]);
                }
            }
        }
    }
    Ok(())
}

/// Non-integer writers invalidate their destinations. A missing source,
/// unsupported descriptor or possible unsigned wrap never yields a new fact.
pub fn step_int_inst(
    env: &mut SymIntEnv,
    inst: &KernelInst,
    launch: &CoreLaunch,
    dims: &Vec<DimBound>,
) -> (res: Result<(), TransferError>)
    ensures
        final(env).r@.len() == old(env).r@.len(),
        final(env).rd@.len() == old(env).rd@.len(),
        final(env).p@.len() == old(env).p@.len(),
        forall|e: IntEvalEnv|
            spec_env_sound(*old(env), e) && launch_valuation(e, *launch, *dims)
                ==> #[trigger] spec_env_sound(*final(env), e),
        res is Ok ==> match *inst {
            KernelInst::SetpU32 { dst_p, op, .. } => dst_p.id < final(env).p@.len()
                && final(env).p@[dst_p.id as int] is Some
                && final(env).p@[dst_p.id as int]->Some_0.op == op,
            _ => true,
        },
{
    match inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::MovU32 { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. }
        | KernelInst::AddU32 { dst_r, .. }
        | KernelInst::SubU32 { dst_r, .. }
        | KernelInst::MulLoU32 { dst_r, .. }
        | KernelInst::MadLoU32 { dst_r, .. }
        | KernelInst::MinU32 { dst_r, .. }
        | KernelInst::ShlB32 { dst_r, .. }
        | KernelInst::ShrU32 { dst_r, .. }
        | KernelInst::AndB32 { dst_r, .. }
        | KernelInst::XorB32 { dst_r, .. }
        | KernelInst::SelpU32 { dst_r, .. } => {
            let Some(x) = transfer(env, inst, launch, dims) else {
                return Err(TransferError::UnsupportedInstruction);
            };
            write_r(env, *dst_r, Some(x))
        },
        KernelInst::LoadParamU64 { dst_rd, .. }
        | KernelInst::LoadParamTensorMap { dst_rd, .. }
        | KernelInst::CvtU64U32 { dst_rd, .. }
        | KernelInst::OrB64Imm { dst_rd, .. }
        | KernelInst::AddU64 { dst_rd, .. }
        | KernelInst::AddU64Imm { dst_rd, .. }
        | KernelInst::MulWideU32 { dst_rd, .. } => {
            if dst_rd.id as usize >= env.rd.len() {
                return Err(TransferError::InvalidRegisterIndex);
            }
            let Some(x) = wide(env, inst, launch) else {
                return Err(TransferError::UnsupportedInstruction);
            };
            env.rd.set(dst_rd.id as usize, Some(x));
            Ok(())
        },
        KernelInst::SetpU32 { dst_p, .. } | KernelInst::MbarrierWaitParity { pred: dst_p, .. } => {
            if dst_p.id as usize >= env.p.len() {
                return Err(TransferError::InvalidRegisterIndex);
            }
            let x = predicate(env, inst);
            if x.is_none() && !matches!(inst,KernelInst::MbarrierWaitParity {..}) {
                return Err(TransferError::UnsupportedInstruction);
            }
            env.p.set(dst_p.id as usize, x);
            Ok(())
        },
        KernelInst::CvtRnBf16x2F32 { dst_r, .. } => write_r(env, *dst_r, None),
        KernelInst::LdMatrixX4B16 { dst_r4, .. } => {
            write_r(env, dst_r4[0], None)?;
            write_r(env, dst_r4[1], None)?;
            write_r(env, dst_r4[2], None)?;
            write_r(env, dst_r4[3], None)
        },
        _ => Ok(()),
    }
}

proof fn lemma_small_xor(a: u32, b: u32)
    requires
        a < 8,
        b < 8,
    ensures
        (a ^ b) == xor3(a as int, b as int),
        (a ^ b) % 4 == xor2(a as int % 4, b as int),
        (a ^ b) % 2 == xor1(a as int % 2, b as int),
{
    let u = ((a % 2 + b % 2) as u32) % 2;
    let v = ((a / 2 % 2 + b / 2 % 2) as u32) % 2;
    let w = ((a / 4 % 2 + b / 4 % 2) as u32) % 2;
    assert((a ^ b) == ((u + 2 * v + 4 * w) as u32)) by (bit_vector)
        requires
            a < 8,
            b < 8,
            u == ((a % 2 + b % 2) as u32) % 2,
            v == ((a / 2 % 2 + b / 2 % 2) as u32) % 2,
            w == ((a / 4 % 2 + b / 4 % 2) as u32) % 2,
    ;
    assert((a ^ b) == u + 2 * v + 4 * w);
    assert((a ^ b) % 4 == u + 2 * v);
    assert((a ^ b) % 2 == u);
    assert(a % 4 % 2 == a % 2);
    assert(a % 4 / 2 == a / 2 % 2);
    reveal(xor1);
    reveal(xor2);
    reveal(xor3);
}

/// The layout operates only on the 16-byte chunk field. Relate native XOR
/// to the arithmetic chunk permutations used by the shared layout proofs.
proof fn lemma_xor_field(x: u32, m: u32)
    requires
        m < 8,
    ensures
        ({
            let y = xor_word(x as int, m * 16);
            &&& y % 16 == x % 16
            &&& y / 128 == x / 128
            &&& y / 16 % 8 == xor3(x as int / 16 % 8, m as int)
            &&& m < 4 ==> y / 64 == x / 64 && y / 16 % 4 == xor2(x as int / 16 % 4, m as int)
            &&& m < 2 ==> y / 32 == x / 32 && y / 16 % 2 == xor1(x as int / 16 % 2, m as int)
            &&& xor_word(y, m * 16) == x
        }),
{
    let mask = (m * 16) as u32;
    assert((m * 16) as u32 == m << 4) by (bit_vector);
    let y = x ^ mask;
    assert(y ^ mask == x) by (bit_vector)
        requires
            y == x ^ mask,
    ;
    assert(y % 16 == x % 16 && y / 128 == x / 128 && (m < 4 ==> y / 64 == x / 64) && (m < 2 ==> y
        / 32 == x / 32)) by (bit_vector)
        requires
            m < 8,
            y == x ^ (m << 4),
    ;
    let a = (x / 16 % 8) as u32;
    assert(y / 16 % 8 == a ^ m && y / 16 % 4 == (a ^ m) % 4 && y / 16 % 2 == (a ^ m) % 2 && x / 16
        % 4 == a % 4 && x / 16 % 2 == a % 2) by (bit_vector)
        requires
            m < 8,
            y == x ^ (m << 4),
            a == x / 16 % 8,
    ;
    lemma_small_xor(a, m);
}

spec fn spec_tma_align(kind: SwizzleKind) -> u32 {
    match kind {
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
        _ => 16,
    }
}

fn tma_align(kind: SwizzleKind) -> (align: u32)
    ensures
        align > 0,
    returns
        spec_tma_align(kind),
{
    match kind {
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
        _ => 16,
    }
}

pub open spec fn layout_aligned(kind: SwizzleKind, x: int) -> bool {
    match kind {
        SwizzleKind::Xor32B => x % 256 == 0,
        SwizzleKind::Xor64B => x % 512 == 0,
        SwizzleKind::Xor128B => x % 1024 == 0,
        _ => false,
    }
}

/// TMA takes its mask from address bits starting at bit seven, even for narrow rows.
pub open spec fn atom_mask(kind: SwizzleKind, addr: int) -> int {
    addr / 128 % chunks(kind) * 16
}

pub open spec fn physical_addr(
    kind: SwizzleKind,
    base: int,
    row: int,
    col: int,
    pitch: int,
) -> int {
    let addr = base + row * pitch + col;
    xor_word(addr, atom_mask(kind, addr))
}

proof fn lemma_aligned_product(row: int, pitch: int, n: int)
    requires
        n > 0,
        pitch % n == 0,
    ensures
        (row * pitch) % n == 0,
{
    lemma_fundamental_div_mod(pitch, n);
    lemma_mul_is_commutative(n, pitch / n);
    lemma_mul_is_associative(row, pitch / n, n);
    lemma_mod_multiples_basic(row * (pitch / n), n);
}

proof fn lemma_row_32(start: int, col: int, pitch: int, y: int)
    requires
        start % 32 == 0,
        pitch % 32 == 0,
        0 <= col < pitch,
        y / 32 == (start + col) / 32,
    ensures
        start <= y < start + pitch,
        (start + col) / 16 % 2 == col / 16 % 2,
{
    assert((start + col) / 16 == start / 16 + col / 16);
    assert((start + col) / 32 == start / 32 + col / 32);
}

proof fn lemma_row_64(start: int, col: int, pitch: int, y: int)
    requires
        start % 64 == 0,
        pitch % 64 == 0,
        0 <= col < pitch,
        y / 64 == (start + col) / 64,
    ensures
        start <= y < start + pitch,
        (start + col) / 16 % 4 == col / 16 % 4,
{
    assert((start + col) / 16 == start / 16 + col / 16);
    assert((start + col) / 64 == start / 64 + col / 64);
}

proof fn lemma_row_128(start: int, col: int, pitch: int, y: int)
    requires
        start % 128 == 0,
        pitch % 128 == 0,
        0 <= col < pitch,
        y / 128 == (start + col) / 128,
    ensures
        start <= y < start + pitch,
        (start + col) / 16 % 8 == col / 16 % 8,
        (y - start) / 16 == col / 16 / 8 * 8 + y / 16 % 8,
{
    assert((start + col) / 16 == start / 16 + col / 16);
    assert((start + col) / 128 == start / 128 + col / 128);
    assert(start / 16 == start / 128 * 8);
    assert(col / 16 / 8 == col / 128);
    assert(y / 16 / 8 == y / 128);
    assert((y - start) / 16 == y / 16 - start / 16);
    assert(y / 16 == y / 128 * 8 + y / 16 % 8);
}

proof fn lemma_xor_row(start: int, col: int, pitch: int, m: int, kind: SwizzleKind)
    requires
        0 <= col < pitch,
        0 <= start + col <= u32::MAX,
        0 <= m < chunks(kind),
        match kind {
            SwizzleKind::Xor32B => start % 32 == 0 && pitch % 32 == 0,
            SwizzleKind::Xor64B => start % 64 == 0 && pitch % 64 == 0,
            SwizzleKind::Xor128B => start % 128 == 0 && pitch % 128 == 0,
            _ => false,
        },
    ensures
        ({
            let y = xor_word(start + col, m * 16);
            start <= y < start + pitch && y / 128 == (start + col) / 128 && xor_word(y, m * 16)
                == start + col && (kind == SwizzleKind::Xor128B ==> (y - start) / 16 == col / 16 / 8
                * 8 + xor3(col / 16 % 8, m))
        }),
{
    let x = start + col;
    let y = xor_word(x, m * 16);
    lemma_xor_field(x as u32, m as u32);
    match kind {
        SwizzleKind::Xor32B => {
            lemma_row_32(start, col, pitch, y);
            lemma_xor1_bijective(col / 16 % 2, m);
            assert(y / 16 % 2 == xor1(col / 16 % 2, m));
            assert(xor1(y / 16 % 2, m) == col / 16 % 2);
        },
        SwizzleKind::Xor64B => {
            lemma_row_64(start, col, pitch, y);
            lemma_xor2_bijective(col / 16 % 4, m);
            assert(y / 16 % 4 == xor2(col / 16 % 4, m));
            assert(xor2(y / 16 % 4, m) == col / 16 % 4);
        },
        SwizzleKind::Xor128B => {
            lemma_row_128(start, col, pitch, y);
            lemma_xor3_bijective(col / 16 % 8, m);
            assert(y / 16 % 8 == xor3(col / 16 % 8, m));
            assert(xor3(y / 16 % 8, m) == col / 16 % 8);
            assert((y - start) / 16 == col / 16 / 8 * 8 + y / 16 % 8);
        },
        _ => {},
    }
    assert(start <= y < start + pitch);
}

proof fn lemma_row_chunk(base: int, row: int, col: int, y: int, m: int)
    requires
        base % 1024 == 0,
        0 <= col < 128,
        m == (base + row * 128 + col) / 128 % 8,
        (y - (base + row * 128)) / 16 == col / 16 / 8 * 8 + xor3(col / 16 % 8, m),
    ensures
        (y - base) / 16 == swizzle_xor128b_chunk(row, col / 16, 8),
{
    hide(xor3);
    let q = base / 1024;
    lemma_fundamental_div_mod(base, 1024);
    lemma_fundamental_div_mod_converse(base + row * 128 + col, 128, q * 8 + row, col);
    lemma_fundamental_div_mod(row, 8);
    lemma_fundamental_div_mod_converse(q * 8 + row, 8, q + row / 8, row % 8);
    assert(m == row % 8);
    let delta = y - (base + row * 128);
    lemma_fundamental_div_mod(delta, 16);
    lemma_fundamental_div_mod_converse(y - base, 16, row * 8 + delta / 16, delta % 16);
}

/// Reading the physical atom and applying its mask a second time is a left
/// inverse on every in-bounds byte, not just on chunk-aligned addresses.
pub proof fn lemma_decode_xor(kind: SwizzleKind, base: int, row: int, col: int, pitch: int)
    requires
        layout_aligned(kind, base),
        swizzle_geometry_valid(kind, 1, pitch),
        0 <= row,
        0 <= col < pitch,
        0 <= base + row * pitch + col <= u32::MAX,
    ensures
        ({
            let y = physical_addr(kind, base, row, col, pitch);
            let recovered = (y - base) / pitch;
            &&& recovered == row
            &&& xor_word(y, atom_mask(kind, y)) - base - recovered * pitch == col
            &&& kind == SwizzleKind::Xor128B && pitch == 128 ==> (y - base) / 16
                == swizzle_xor128b_chunk(row, col / 16, pitch / 16)
        }),
{
    hide(xor_word);
    hide(xor3);
    hide(swizzle_xor128b_chunk);
    let start = base + row * pitch;
    let x = start + col;
    let y = physical_addr(kind, base, row, col, pitch);
    let m = x / 128 % chunks(kind);
    match kind {
        SwizzleKind::Xor32B => lemma_aligned_product(row, pitch, 32),
        SwizzleKind::Xor64B => lemma_aligned_product(row, pitch, 64),
        SwizzleKind::Xor128B => lemma_aligned_product(row, pitch, 128),
        _ => {},
    }
    lemma_mod_pos_bound(x / 128, chunks(kind));
    lemma_xor_row(start, col, pitch, m, kind);
    if kind == SwizzleKind::Xor128B && pitch == 128 {
        lemma_row_chunk(base, row, col, y, m);
    }
    assert(atom_mask(kind, y) == m * 16);
    assert(y - base == pitch * row + (y - start)) by {
        lemma_mul_is_commutative(row, pitch);
    }
    lemma_fundamental_div_mod_converse(y - base, pitch, row, y - start);
}

/// In particular, equal physical 128-byte-layout addresses identify the same
/// logical row and chunk; the low four bits identify the byte in that chunk.
pub proof fn lemma_xor128_byte_injective(base: int, r: int, c: int, s: int, d: int, pitch: int)
    requires
        layout_aligned(SwizzleKind::Xor128B, base),
        swizzle_geometry_valid(SwizzleKind::Xor128B, 1, pitch),
        0 <= r,
        0 <= s,
        0 <= c < pitch,
        0 <= d < pitch,
        0 <= base + r * pitch + c <= u32::MAX,
        0 <= base + s * pitch + d <= u32::MAX,
        physical_addr(SwizzleKind::Xor128B, base, r, c, pitch) == physical_addr(
            SwizzleKind::Xor128B,
            base,
            s,
            d,
            pitch,
        ),
    ensures
        r == s,
        c == d,
{
    lemma_decode_xor(SwizzleKind::Xor128B, base, r, c, pitch);
    lemma_decode_xor(SwizzleKind::Xor128B, base, s, d, pitch);
}

#[derive(PartialEq, Eq, Debug)]
pub struct DecodedSmemAddr {
    pub region_id: u32,
    /// Base of the selected slab, including any ring-dependent displacement.
    pub base_offset: SymInt,
    /// Logical byte offset, before the XOR permutation.
    pub offset_in_region: SymInt,
    pub row: SymInt,
    pub col_bytes: SymInt,
}

fn aligned(x: &SymInt, n: i64, depth: u32) -> (ok: bool)
    requires
        n > 0,
    ensures
        ok ==> forall|e: IntEvalEnv| #[trigger] eval_sym_int(*x, e) % n as int == 0,
    decreases depth,
{
    if depth == 0 {
        return false;
    }
    match x {
        SymInt::Const { val } => *val >= 0 && (*val as u64) % (n as u64) == 0,
        SymInt::MulConst { base, factor } => {
            if *factor < 0 || (*factor as u64) % (n as u64) != 0 {
                return false;
            }
            proof {
                assert forall|e: IntEvalEnv| #[trigger] eval_sym_int(*x, e) % n as int == 0 by {
                    lemma_aligned_product(eval_sym_int(**base, e), *factor as int, n as int);
                }
            }
            true
        },
        SymInt::Add { lhs, rhs } => {
            if !aligned(lhs, n, depth - 1) || !aligned(rhs, n, depth - 1) {
                return false;
            }
            proof {
                assert forall|e: IntEvalEnv| #[trigger] eval_sym_int(*x, e) % n as int == 0 by {
                    lemma_mod_adds(eval_sym_int(**lhs, e), eval_sym_int(**rhs, e), n as int);
                    lemma_mod_multiples_basic(0, n as int);
                }
            }
            true
        },
        _ => false,
    }
}

/// The mask may use just the low lane component of a full warp or tile row.
fn same_row_bits(row: &SymInt, mask_row: &SymInt, n: i64, depth: u32) -> (ok: bool)
    requires
        n > 0,
    ensures
        ok ==> forall|e: IntEvalEnv| #[trigger]
            eval_sym_int(*row, e) % n as int == eval_sym_int(*mask_row, e) % n as int,
    decreases depth,
{
    if depth == 0 {
        return false;
    }
    if same_coord(row, mask_row, depth) {
        return true;
    }
    let SymInt::Add { lhs, rhs } = row else {
        return false;
    };
    if !aligned(lhs, n, depth - 1) || !same_row_bits(rhs, mask_row, n, depth - 1) {
        return false;
    }
    proof {
        assert forall|e: IntEvalEnv| #[trigger]
            eval_sym_int(*row, e) % n as int == eval_sym_int(*mask_row, e) % n as int by {
            let a = eval_sym_int(**lhs, e);
            let b = eval_sym_int(**rhs, e);
            lemma_fundamental_div_mod(a, n as int);
            lemma_mod_multiples_vanish(a / n as int, b, n as int);
        }
    }
    true
}

proof fn lemma_narrow_atom(row: int)
    ensures
        row / 4 % 2 == row % 8 / 4,
        row / 2 % 4 == row % 8 / 2,
{
    assert(row / 4 == row / 8 * 2 + row % 8 / 4);
    assert(row / 2 == row / 8 * 4 + row % 8 / 2);
}

/// With a slab-aligned base, four 32-byte rows or two 64-byte rows share an atom.
fn row_atom(row: &SymInt, atom: &SymInt, pitch: u32, kind: SwizzleKind) -> (ok: bool)
    ensures
        ok ==> (pitch == 32 || pitch == 64 || pitch == 128) && (forall|e: IntEvalEnv| #[trigger]
            eval_sym_int(*atom, e) % chunks(kind) == eval_sym_int(*row, e) * pitch / 128 % chunks(
                kind,
            )),
{
    let (source, period) = match (pitch, atom, kind) {
        (32, SymInt::ShrPow2 { base, shift: 2 }, SwizzleKind::Xor32B)
        | (64, SymInt::ShrPow2 { base, shift: 1 }, SwizzleKind::Xor64B) => (&**base, 8i64),
        (128, _, SwizzleKind::Xor32B) => (atom, 2),
        (128, _, SwizzleKind::Xor64B) => (atom, 4),
        (128, _, SwizzleKind::Xor128B) => (atom, 8),
        _ => return false,
    };
    if !same_row_bits(row, source, period, 64) {
        return false;
    }
    proof {
        lemma2_to64();
        assert forall|e: IntEvalEnv| #[trigger]
            eval_sym_int(*atom, e) % chunks(kind) == eval_sym_int(*row, e) * pitch / 128 % chunks(
                kind,
            ) by {
            assert(eval_sym_int(*row, e) % period as int == eval_sym_int(*source, e)
                % period as int);
            let r = eval_sym_int(*row, e);
            let s = eval_sym_int(*source, e);
            lemma_narrow_atom(r);
            lemma_narrow_atom(s);
            if pitch == 32 {
                assert(eval_sym_int(*atom, e) == s / 4);
                assert(r * pitch == r * 32);
                assert(r % 8 == s % 8);
            } else if pitch == 64 {
                assert(eval_sym_int(*atom, e) == s / 2);
                assert(r * pitch == r * 64);
                assert(r % 8 == s % 8);
            } else {
                assert(pitch == 128);
                assert(r * pitch == r * 128);
            }
        }
    }
    true
}

spec fn mask_matches(
    m: int,
    flat: int,
    offset: int,
    row: int,
    pitch: u32,
    kind: SwizzleKind,
) -> bool {
    m == atom_mask(kind, flat) || m == atom_mask(kind, offset) || ((pitch == 32 || pitch == 64
        || pitch == 128) && m == atom_mask(kind, row * pitch))
}

fn check_mask(
    flat: &SymInt,
    offset: &SymInt,
    row: &SymInt,
    mask: &SymInt,
    pitch: u32,
    kind: SwizzleKind,
) -> (ok: bool)
    ensures
        ok ==> forall|e: IntEvalEnv|
            mask_matches(
                #[trigger] eval_sym_int(*mask, e),
                eval_sym_int(*flat, e),
                eval_sym_int(*offset, e),
                eval_sym_int(*row, e),
                pitch,
                kind,
            ),
{
    let SymInt::MulConst { base, factor: 16 } = mask else {
        return false;
    };
    let SymInt::ModPow2 { base: atom, bits } = &**base else {
        return false;
    };
    if !matches!((kind, *bits), (SwizzleKind::Xor32B, 1) | (SwizzleKind::Xor64B, 2) | (SwizzleKind::Xor128B, 3)) {
        return false;
    }
    proof {
        lemma2_to64();
        assert forall|e: IntEvalEnv| #[trigger]
            eval_sym_int(*mask, e) == eval_sym_int(**atom, e) % chunks(kind) * 16 by {
            assert(eval_sym_int(**base, e) == eval_sym_int(**atom, e) % chunks(kind));
        }
    }
    if row_atom(row, atom, pitch, kind) {
        return true;
    }
    let SymInt::ShrPow2 { base: addr, shift: 7 } = &**atom else {
        return false;
    };
    if same_coord(flat, addr, 64) || same_coord(offset, addr, 64) {
        return true;
    }
    let SymInt::MulConst { base: r, factor } = &**addr else {
        return false;
    };
    proof {
        reveal_with_fuel(eval_sym_int, 2);
    }
    *factor == pitch as i64 && (pitch == 32 || pitch == 64 || pitch == 128) && same_coord(
        row,
        r,
        64,
    )
}

proof fn lemma_atom_slab(base: int, off: int, kind: SwizzleKind)
    requires
        layout_aligned(kind, base),
    ensures
        atom_mask(kind, base + off) == atom_mask(kind, off),
{
    let n = chunks(kind);
    assert(base % 128 == 0);
    assert((base + off) / 128 == base / 128 + off / 128);
    assert(base / 128 % n == 0) by {
        match kind {
            SwizzleKind::Xor32B => assert(base / 128 % 2 == base % 256 / 128),
            SwizzleKind::Xor64B => assert(base / 128 % 4 == base % 512 / 128),
            SwizzleKind::Xor128B => assert(base / 128 % 8 == base % 1024 / 128),
            _ => {},
        }
    }
    lemma_mod_bound(off / 128, n);
    lemma_mod_adds(base / 128, off / 128, n);
}

proof fn lemma_mask_matches(
    m: int,
    region: int,
    b: int,
    row: int,
    col: int,
    pitch: u32,
    kind: SwizzleKind,
)
    requires
        layout_aligned(kind, region),
        layout_aligned(kind, b),
        0 <= col < pitch,
        mask_matches(m, region + b + row * pitch + col, b + row * pitch + col, row, pitch, kind),
    ensures
        m == atom_mask(kind, region + b + row * pitch + col),
{
    let x = row * pitch;
    lemma_atom_slab(region, b + x + col, kind);
    lemma_atom_slab(b, x + col, kind);
    if pitch == 32 {
        assert(x == row * 32);
        assert((x + col) / 128 == x / 128);
    } else if pitch == 64 {
        assert(x == row * 64);
        assert((x + col) / 128 == x / 128);
    } else if pitch == 128 {
        assert(x == row * 128);
        assert((x + col) / 128 == x / 128);
    }
}

/// Bounds for the column forms generated by lane-bit selection.
fn column_max(x: &SymInt, depth: u32) -> (res: Option<i64>)
    ensures
        res is Some ==> 0 <= res->Some_0 && (forall|e: IntEvalEnv|
            0 <= (e.special)(SpecialReg::LaneId) < 32 ==> 0 <= #[trigger] eval_sym_int(*x, e)
                <= res->Some_0),
    decreases depth,
{
    if depth == 0 {
        return None;
    }
    match x {
        SymInt::Const { val } => if *val >= 0 {
            Some(*val)
        } else {
            None
        },
        SymInt::Special(SpecialReg::LaneId) => Some(31),
        SymInt::ModPow2 { base, bits } if *bits <= 32 => {
            let m = power(*bits);
            proof {
                assert forall|e: IntEvalEnv| 0 <= #[trigger] eval_sym_int(*x, e) < m by {
                    lemma_mod_bound(eval_sym_int(**base, e), m as int);
                }
            }
            Some(m - 1)
        },
        SymInt::ShrPow2 { base, shift } if *shift <= 32 => {
            let m = power(*shift);
            let hi = column_max(base, depth - 1)?;
            proof {
                assert forall|e: IntEvalEnv| 0 <= (e.special)(SpecialReg::LaneId) < 32 implies 0
                    <= #[trigger] eval_sym_int(*x, e) <= hi as int / m as int by {
                    lemma_div_is_ordered(eval_sym_int(**base, e), hi as int, m as int);
                    lemma_div_is_ordered(0, eval_sym_int(**base, e), m as int);
                }
            }
            proof {
                lemma_div_nonincreasing(hi as int, m as int);
            }
            Some(((hi as u64) / (m as u64)) as i64)
        },
        SymInt::MulConst { base, factor } if *factor >= 0 => {
            let hi = column_max(base, depth - 1)?;
            let upper = hi.checked_mul(*factor)?;
            proof {
                lemma_mul_inequality(0, hi as int, *factor as int);
                assert forall|e: IntEvalEnv| 0 <= (e.special)(SpecialReg::LaneId) < 32 implies 0
                    <= #[trigger] eval_sym_int(*x, e) <= upper by {
                    lemma_mul_inequality(0, eval_sym_int(**base, e), *factor as int);
                    lemma_mul_inequality(eval_sym_int(**base, e), hi as int, *factor as int);
                }
            }
            Some(upper)
        },
        SymInt::Add { lhs, rhs } => {
            let a = column_max(lhs, depth - 1)?;
            let b = column_max(rhs, depth - 1)?;
            let hi = a.checked_add(b)?;
            proof {
                assert forall|e: IntEvalEnv| 0 <= (e.special)(SpecialReg::LaneId) < 32 implies 0
                    <= #[trigger] eval_sym_int(*x, e) <= hi by {
                    assert(0 <= eval_sym_int(**lhs, e) <= a);
                    assert(0 <= eval_sym_int(**rhs, e) <= b);
                }
            }
            Some(hi)
        },
        _ => None,
    }
}

/// Accept both `base + (row * pitch + col)` and `(base + row * pitch) + col`.
fn split_flat(x: &SymInt, pitch: u32) -> (res: Option<(&SymInt, &SymInt, &SymInt)>)
    ensures
        match res {
            Some((b, r, c)) => forall|e: IntEvalEnv| #[trigger]
                eval_sym_int(*x, e) == eval_sym_int(*b, e) + eval_sym_int(*r, e) * pitch
                    + eval_sym_int(*c, e),
            None => true,
        },
{
    let SymInt::Add { lhs, rhs } = x else {
        return None;
    };
    proof {
        reveal_with_fuel(eval_sym_int, 3);
    }
    let right = &**rhs;
    if let SymInt::Add { lhs: scaled, rhs: col } = right {
        let term = &**scaled;
        if let SymInt::MulConst { base, factor } = term {
            if *factor == (pitch as i64) {
                return Some((lhs, base, col));
            }
        }
    }
    let SymInt::Add { lhs: prefix, rhs: scaled } = &**lhs else {
        return None;
    };
    let SymInt::MulConst { base, factor } = &**scaled else {
        return None;
    };
    if *factor != (pitch as i64) {
        return None;
    }
    Some((prefix, base, rhs))
}

fn flat_delta(x: &SymInt, pitch: u32) -> (res: Option<(&SymInt, &SymInt, &SymInt, i64)>)
    ensures
        match res {
            Some((b, r, c, k)) => k >= 0 && (forall|e: IntEvalEnv| #[trigger]
                eval_sym_int(*x, e) == eval_sym_int(*b, e) + eval_sym_int(*r, e) * pitch
                    + eval_sym_int(*c, e) + k),
            None => true,
        },
{
    if let SymInt::Add { lhs, rhs } = x {
        let right = &**rhs;
        if let SymInt::Const { val } = right {
            if *val < 0 {
                return None;
            }
            if let Some((b, r, c)) = split_flat(lhs, pitch) {
                proof {
                    assert forall|e: IntEvalEnv| #[trigger]
                        eval_sym_int(*x, e) == eval_sym_int(*b, e) + eval_sym_int(*r, e) * pitch
                            + eval_sym_int(*c, e) + *val by {
                        assert(eval_sym_int(**lhs, e) == eval_sym_int(*b, e) + eval_sym_int(*r, e)
                            * pitch + eval_sym_int(*c, e));
                        assert(eval_sym_int(**rhs, e) == *val);
                    }
                }
                return Some((b, r, c, *val));
            }
        }
    }
    let (b, r, c) = split_flat(x, pitch)?;
    Some((b, r, c, 0))
}

pub open spec fn decoded_form(
    d: DecodedSmemAddr,
    addr: SymInt,
    k: SwizzleKind,
    pitch: u32,
    e: IntEvalEnv,
) -> bool {
    let b = eval_sym_int(d.base_offset, e);
    let r = eval_sym_int(d.row, e);
    let c = eval_sym_int(d.col_bytes, e);
    &&& layout_aligned(k, b)
    &&& eval_sym_int(d.offset_in_region, e) == b + r * pitch + c
    &&& 0 <= (e.special)(SpecialReg::LaneId) < 32 ==> {
        &&& 0 <= c < pitch
        &&& layout_aligned(k, (e.smem)(d.region_id)) ==> eval_sym_int(addr, e) == physical_addr(
            k,
            (e.smem)(d.region_id) + b,
            r,
            c,
            pitch as int,
        )
    }
}

fn add_constant(x: SymInt, k: i64) -> (out: SymInt)
    ensures
        forall|e: IntEvalEnv| #[trigger] eval_sym_int(out, e) == eval_sym_int(x, e) + k,
{
    proof {
        reveal_with_fuel(eval_sym_int, 2);
    }
    if k == 0 {
        x
    } else {
        SymInt::Add { lhs: Box::new(x), rhs: Box::new(SymInt::Const { val: k }) }
    }
}

proof fn lemma_layout_multiple(kind: SwizzleKind, b: int, alignment: int)
    requires
        layout_aligned(kind, alignment),
        alignment > 0,
        b % alignment == 0,
    ensures
        layout_aligned(kind, b),
{
    lemma_fundamental_div_mod(b, alignment);
    lemma_mul_is_commutative(alignment, b / alignment);
    match kind {
        SwizzleKind::Xor32B => lemma_aligned_product(b / alignment, alignment, 256),
        SwizzleKind::Xor64B => lemma_aligned_product(b / alignment, alignment, 512),
        SwizzleKind::Xor128B => lemma_aligned_product(b / alignment, alignment, 1024),
        _ => {},
    }
}

proof fn lemma_xor_eval(x: SymInt, e: IntEvalEnv)
    requires
        x is XorPow2,
    ensures
        eval_sym_int(x, e) == xor_word(
            eval_sym_int(*x->XorPow2_lhs, e),
            eval_sym_int(*x->XorPow2_rhs, e),
        ),
{
}

fn decode_flat(x: &SymInt, kind: SwizzleKind, pitch: u32, alignment: i64) -> (res: Option<
    DecodedSmemAddr,
>)
    requires
        pitch > 0,
        alignment > 0,
        layout_aligned(kind, alignment as int),
    ensures
        res is Some ==> forall|e: IntEvalEnv| #[trigger]
            decoded_form(res->Some_0, *x, kind, pitch, e),
{
    hide(eval_sym_int);
    hide(xor_word);
    hide(layout_aligned);
    hide(chunks);
    let SymInt::XorPow2 { lhs, rhs } = x else {
        return None;
    };
    let (prefix, r, c, delta) = flat_delta(lhs, pitch)?;
    let (region_id, base) = relative(prefix, 64)?;
    let low = delta % pitch as i64;
    let base_offset = add_constant(base, delta - low);
    if !aligned(&base_offset, alignment, 64) {
        return None;
    }
    let col_bytes = add_constant(copy_expr(c)?, low);
    if column_max(&col_bytes, 64)? >= (pitch as i64) {
        return None;
    }
    let row = copy_expr(r)?;
    let (id, offset_in_region) = relative(lhs, 64)?;
    if id != region_id || !check_mask(lhs, &offset_in_region, r, rhs, pitch, kind) {
        return None;
    }
    let d = DecodedSmemAddr { region_id, base_offset, offset_in_region, row, col_bytes };
    proof {
        assert forall|e: IntEvalEnv| #[trigger] decoded_form(d, *x, kind, pitch, e) by {
            let b = eval_sym_int(base_offset, e);
            assert(b % alignment as int == 0);
            lemma_layout_multiple(kind, b, alignment as int);
            lemma_xor_eval(*x, e);
            assert(b == eval_sym_int(base, e) + delta - low);
            assert(eval_sym_int(col_bytes, e) == eval_sym_int(*c, e) + low);
            assert(eval_sym_int(**lhs, e) == eval_sym_int(*prefix, e) + eval_sym_int(*r, e) * pitch
                + eval_sym_int(*c, e) + delta);
            assert(eval_sym_int(**lhs, e) == (e.smem)(region_id) + eval_sym_int(
                offset_in_region,
                e,
            ));
            assert(eval_sym_int(*prefix, e) == (e.smem)(region_id) + eval_sym_int(base, e));
            assert(eval_sym_int(**lhs, e) == (e.smem)(region_id) + b + eval_sym_int(row, e) * pitch
                + eval_sym_int(col_bytes, e));
            if 0 <= (e.special)(SpecialReg::LaneId) < 32 && layout_aligned(
                kind,
                (e.smem)(region_id),
            ) {
                lemma_mask_matches(
                    eval_sym_int(**rhs, e),
                    (e.smem)(region_id),
                    b,
                    eval_sym_int(row, e),
                    eval_sym_int(col_bytes, e),
                    pitch,
                    kind,
                );
            }
        }
    }
    Some(d)
}

pub open spec fn recovered(
    d: DecodedSmemAddr,
    addr: SymInt,
    k: SwizzleKind,
    pitch: u32,
    e: IntEvalEnv,
) -> bool {
    let region = (e.smem)(d.region_id);
    let base = region + eval_sym_int(d.base_offset, e);
    let x = region + eval_sym_int(d.offset_in_region, e);
    let y = eval_sym_int(addr, e);
    let row = (y - base) / pitch as int;
    let flat = xor_word(y, atom_mask(k, y));
    &&& decoded_form(d, addr, k, pitch, e)
    &&& layout_aligned(k, region) && 0 <= (e.special)(SpecialReg::LaneId) < 32 && 0 <= eval_sym_int(
        d.row,
        e,
    ) && 0 <= x <= u32::MAX ==> {
        &&& row == eval_sym_int(d.row, e)
        &&& flat - base - row * pitch == eval_sym_int(d.col_bytes, e)
        &&& flat == x
    }
}

/// Check the exact physical atom mask and TMA slab alignment, then certify an inverse
/// for every valuation with a physical 32-bit shared address.
pub fn verify_xor_swizzle_recovery(
    addr_fact: &IntFact,
    region_align: u32,
    swizzle: SwizzleKind,
    row_bytes: u32,
) -> (res: Option<DecodedSmemAddr>)
    ensures
        res is Some ==> region_align > 0 && layout_aligned(swizzle, region_align as int)
            && swizzle_geometry_valid(swizzle, 1, row_bytes as int) && (forall|e: IntEvalEnv|
         #[trigger]
            recovered(res->Some_0, addr_fact.expr, swizzle, row_bytes, e)),
{
    hide(eval_sym_int);
    hide(xor_word);
    let align = tma_align(swizzle);
    if matches!(swizzle, SwizzleKind::Linear | SwizzleKind::Pad16B) {
        return None;
    }
    if region_align == 0 || region_align % align != 0 || addr_fact.lo < 0 || addr_fact.hi
        < addr_fact.lo || addr_fact.hi > u32::MAX as i64 || !check_swizzle_layout(
        swizzle,
        1,
        row_bytes,
    ) {
        return None;
    }
    let d = decode_flat(&addr_fact.expr, swizzle, row_bytes, align as i64)?;
    proof {
        assert forall|e: IntEvalEnv| #[trigger]
            recovered(d, addr_fact.expr, swizzle, row_bytes, e) by {
            assert(decoded_form(d, addr_fact.expr, swizzle, row_bytes, e));
            let region = (e.smem)(d.region_id);
            let base = region + eval_sym_int(d.base_offset, e);
            let x = region + eval_sym_int(d.offset_in_region, e);
            let row = eval_sym_int(d.row, e);
            let col = eval_sym_int(d.col_bytes, e);
            if layout_aligned(swizzle, region) && 0 <= (e.special)(SpecialReg::LaneId) < 32 && 0
                <= row && 0 <= x <= u32::MAX {
                assert(layout_aligned(swizzle, base));
                lemma_decode_xor(swizzle, base, row, col, row_bytes as int);
            }
        }
    }
    Some(d)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_spec_model::{CoreParamDecl, CoreSharedDecl, SharedElemKind, TargetArch};
    use KernelInst::*;

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn reg(id: u32) -> U32Operand {
        U32Operand::Reg { reg: r(id) }
    }
    fn imm(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }
    fn mov(dst: u32, val: u32) -> KernelInst {
        MovU32 {
            dst_r: r(dst),
            src_u32: imm(val),
        }
    }
    fn read(dst: u32, reg: SpecialReg) -> KernelInst {
        ReadSpecial { dst_r: r(dst), reg }
    }
    fn shr(dst: u32, src: u32, shift: u32) -> KernelInst {
        ShrU32 {
            dst_r: r(dst),
            src_r: r(src),
            shift,
        }
    }
    fn shl(dst: u32, src: u32, shift: u32) -> KernelInst {
        ShlB32 {
            dst_r: r(dst),
            src_r: r(src),
            shift,
        }
    }
    fn and(dst: u32, src: u32, mask: u32) -> KernelInst {
        AndB32 {
            dst_r: r(dst),
            src_r: r(src),
            mask,
        }
    }
    fn plus(dst: u32, lhs: u32, rhs_u32: U32Operand) -> KernelInst {
        AddU32 {
            dst_r: r(dst),
            lhs_r: r(lhs),
            rhs_u32,
        }
    }
    fn compare(dst: u32, op: CmpOp, lhs: u32, rhs_u32: U32Operand) -> KernelInst {
        SetpU32 {
            dst_p: Pred { id: dst },
            op,
            lhs_r: r(lhs),
            rhs_u32,
        }
    }
    fn fact(s: &SymIntEnv, i: usize) -> &IntFact {
        s.r[i].as_ref().unwrap()
    }

    fn run(s: &mut SymIntEnv, code: &[KernelInst]) -> Result<(), TransferError> {
        let dim_id = 0;
        let launch = CoreLaunch {
            entry_name: b"test".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [384, 1, 1],
            grid: [
                DimExpr::Const { val: 64 },
                DimExpr::Const { val: 1 },
                DimExpr::DivConst {
                    dim_id,
                    divisor: 128,
                },
            ],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 98304,
            max_smem_limit: 232448,
            maxnreg: None,
            params: vec![CoreParamDecl {
                param_id: 0,
                name: b"len".to_vec(),
                kind: CoreParamKind::ScalarDim { dim_id },
            }],
            tensor_maps: vec![],
            shared_regions: vec![CoreSharedDecl {
                region_id: 3,
                name: b"tiles".to_vec(),
                align_bytes: 1024,
                elem_bytes: 1,
                count: 0,
                is_extern: true,
                elem_kind: SharedElemKind::B8,
            }],
        };
        let dims = vec![DimBound {
            min: 128,
            max: 16384,
            multiple_of: 128,
        }];
        for inst in code {
            step_int_inst(s, inst, &launch, &dims)?;
        }
        Ok(())
    }

    #[test]
    fn thread_warp_lane_and_quad_decomposition() {
        let mut s = sym_env_new(8, 0, 3);
        run(
            &mut s,
            &[
                read(0, SpecialReg::TidX),
                read(1, SpecialReg::LaneId),
                shr(2, 0, 5),
                shr(3, 0, 7),
                and(4, 2, 3),
                shr(5, 1, 2),
                and(6, 1, 3),
                compare(0, CmpOp::Eq, 0, imm(0)),
                compare(1, CmpOp::Eq, 3, imm(0)),
                compare(2, CmpOp::Eq, 3, imm(1)),
            ],
        )
        .unwrap();
        for (i, hi) in [383, 31, 11, 2, 3, 7, 3].into_iter().enumerate() {
            assert_eq!((fact(&s, i).lo, fact(&s, i).hi), (0, hi));
        }
        assert_eq!(s.p[2].as_ref().unwrap().lhs, fact(&s, 3).expr);
        assert_ne!(s.p[1], s.p[2]);
        for tid in 0..384 {
            assert!(verify_pow2_decompose_bijection(2, 7, tid));
            assert!(verify_pow2_decompose_bijection(2, 5, tid % 128));
            assert!(verify_pow2_decompose_bijection(3, 2, tid % 32));
        }
        assert!(verify_pow2_decompose_bijection(0, 32, u32::MAX));
        assert!(!verify_pow2_decompose_bijection(2, 5, 128));
        assert!(!verify_pow2_decompose_bijection(1, 32, 1));
    }

    #[test]
    fn reversed_grid_causal_limit_and_mask() {
        let mut s = sym_env_new(10, 0, 2);
        run(
            &mut s,
            &[
                read(0, SpecialReg::NCtaIdZ),
                mov(1, 1),
                read(2, SpecialReg::CtaIdZ),
                SubU32 {
                    dst_r: r(3),
                    lhs_r: r(0),
                    rhs_u32: reg(1),
                },
                SubU32 {
                    dst_r: r(4),
                    lhs_r: r(3),
                    rhs_u32: reg(2),
                },
                shl(5, 4, 7),
                plus(6, 5, imm(128)),
                LoadParamU32 {
                    dst_r: r(7),
                    param_id: 0,
                },
                MinU32 {
                    dst_r: r(8),
                    lhs_r: r(7),
                    rhs_r: r(6),
                },
                read(9, SpecialReg::CtaIdX),
                shr(9, 9, 2),
                compare(0, CmpOp::Ge, 5, reg(9)),
                compare(1, CmpOp::Gt, 5, reg(9)),
            ],
        )
        .unwrap();
        assert_eq!((fact(&s, 4).lo, fact(&s, 4).hi), (0, 127));
        assert_eq!(fact(&s, 9).hi, 15);
        assert!(verify_causal_bound_expr(
            fact(&s, 8),
            0,
            &fact(&s, 5).expr,
            128
        ));
        assert!(!verify_causal_bound_expr(
            fact(&s, 8),
            0,
            &fact(&s, 5).expr,
            64
        ));
        assert!(!verify_causal_bound_expr(
            fact(&s, 8),
            5,
            &fact(&s, 5).expr,
            128
        ));
        assert_eq!(s.p[0].as_ref().unwrap().op, CmpOp::Ge);
        assert_eq!(s.p[1].as_ref().unwrap().op, CmpOp::Gt);
    }

    #[test]
    fn xor_swizzle_recovers_lane_row_and_subtile() {
        let mut s = sym_env_new(14, 0, 0);
        run(
            &mut s,
            &[
                read(0, SpecialReg::LaneId),
                and(1, 0, 15),
                shr(2, 0, 4),
                shl(3, 2, 4),
                read(4, SpecialReg::TidX),
                shr(4, 4, 7),
                MadLoU32 {
                    dst_r: r(5),
                    a_r: r(4),
                    b_u32: imm(64),
                    c_r: r(1),
                },
                shl(6, 5, 7),
                plus(7, 6, reg(3)),
                SmemBase {
                    dst_r: r(8),
                    region_id: 3,
                },
                plus(8, 8, imm(16384)),
                plus(9, 8, reg(7)),
                plus(10, 9, imm(2048 + 96)),
                and(11, 1, 7),
                shl(11, 11, 4),
                XorB32 {
                    dst_r: r(12),
                    lhs_r: r(10),
                    rhs_u32: reg(11),
                },
            ],
        )
        .unwrap();
        let kind = SwizzleKind::Xor128B;
        let d = verify_xor_swizzle_recovery(fact(&s, 12), 1024, kind, 128).unwrap();
        assert_eq!(d.region_id, 3);
        assert_eq!(d.row, fact(&s, 5).expr);
        assert_eq!(
            d.col_bytes,
            SymInt::Add {
                lhs: Box::new(copy_expr(&fact(&s, 3).expr).unwrap()),
                rhs: Box::new(SymInt::Const { val: 96 })
            }
        );
        assert!(verify_xor_swizzle_recovery(fact(&s, 12), 512, kind, 128).is_none());
        assert!(verify_xor_swizzle_recovery(fact(&s, 12), 1024, kind, 64).is_none());
        run(
            &mut s,
            &[
                and(11, 2, 7),
                shl(11, 11, 4),
                XorB32 {
                    dst_r: r(12),
                    lhs_r: r(10),
                    rhs_u32: reg(11),
                },
            ],
        )
        .unwrap();
        assert!(verify_xor_swizzle_recovery(fact(&s, 12), 1024, kind, 128).is_none());
    }

    #[test]
    fn narrow_swizzle_uses_physical_atoms_not_logical_rows() {
        for (kind, shift, mask, align) in [
            (SwizzleKind::Xor32B, 5, 1, 256),
            (SwizzleKind::Xor64B, 6, 3, 512),
        ] {
            let pitch = 1 << shift;
            for (src, bits, valid) in [
                (5, 7, true),
                (3, 7, true),
                (2, 7, true),
                (1, 7 - shift, true),
                (1, 0, false),
            ] {
                let mut s = sym_env_new(8, 0, 0);
                run(
                    &mut s,
                    &[
                        read(1, SpecialReg::LaneId),
                        shl(2, 1, shift),
                        plus(3, 2, imm(16)),
                        SmemBase {
                            dst_r: r(4),
                            region_id: 3,
                        },
                        plus(5, 4, reg(3)),
                        shr(6, src, bits),
                        and(6, if bits == 0 { src } else { 6 }, mask),
                        shl(6, 6, 4),
                        XorB32 {
                            dst_r: r(7),
                            lhs_r: r(5),
                            rhs_u32: reg(6),
                        },
                    ],
                )
                .unwrap();
                let addr = fact(&s, 7);
                let decoded = verify_xor_swizzle_recovery(addr, align, kind, pitch);
                assert_eq!(decoded.is_some(), valid);
                if let Some(d) = decoded {
                    assert_eq!(d.row, fact(&s, 1).expr);
                    assert_eq!(d.col_bytes, SymInt::Const { val: 16 });
                }
                assert!(verify_xor_swizzle_recovery(addr, align / 2, kind, pitch).is_none());
            }
        }
    }

    #[test]
    fn gmma_descriptor_preserves_region_and_checks_carry() {
        let mut s = sym_env_new(3, 3, 0);
        let upper = 0x4000_0040_0001_0000;
        run(
            &mut s,
            &[
                SmemBase {
                    dst_r: r(0),
                    region_id: 3,
                },
                plus(0, 0, imm(8192)),
                shr(1, 0, 4),
                and(2, 1, 0x3fff),
                CvtU64U32 {
                    dst_rd: rd(0),
                    src_r: r(2),
                },
                OrB64Imm {
                    dst_rd: rd(1),
                    src_rd: rd(0),
                    imm64: upper,
                },
                AddU64Imm {
                    dst_rd: rd(2),
                    lhs_rd: rd(1),
                    imm64: 32 >> 4,
                },
                AddU64Imm {
                    dst_rd: rd(2),
                    lhs_rd: rd(2),
                    imm64: 64 >> 4,
                },
            ],
        )
        .unwrap();
        assert!(matches!(
            s.rd[2],
            Some(WideFact::Descriptor {
                desc: GmmaDescFact {
                    region_id: 3,
                    smem_offset: SymInt::Const { val: 8192 },
                    swizzle: SwizzleKind::Xor128B,
                    byte_delta: 96
                },
                ..
            })
        ));
        assert!(run(
            &mut s,
            &[AddU64Imm {
                dst_rd: rd(2),
                lhs_rd: rd(2),
                imm64: 0x3fff
            }]
        )
        .is_err());
        assert!(run(
            &mut s,
            &[OrB64Imm {
                dst_rd: rd(1),
                src_rd: rd(0),
                imm64: upper | 1
            }]
        )
        .is_err());
        assert!(run(&mut s, &[plus(0, 0, imm(1)), shr(1, 0, 4)]).is_err());
    }

    fn ring(overwrite_parity: bool, n: u32) -> SymIntEnv {
        let mut s = sym_env_new(4, 0, 1);
        s.r[0] = Some(IntFact {
            expr: SymInt::RingStage { ring_id: 7 },
            lo: 0,
            hi: i64::from(n) - 1,
            align_pow2: 1,
        });
        s.r[1] = Some(IntFact {
            expr: SymInt::RingParity { ring_id: 7 },
            lo: 0,
            hi: 1,
            align_pow2: 1,
        });
        run(
            &mut s,
            &[
                plus(2, 0, imm(1)),
                compare(0, CmpOp::Eq, 2, imm(n)),
                mov(3, 0),
                XorB32 {
                    dst_r: r(3),
                    lhs_r: r(1),
                    rhs_u32: imm(1),
                },
            ],
        )
        .unwrap();
        if overwrite_parity {
            run(&mut s, &[mov(3, 0)]).unwrap();
        }
        run(
            &mut s,
            &[
                SelpU32 {
                    dst_r: r(1),
                    a_u32: reg(3),
                    b_u32: reg(1),
                    pred: Pred { id: 0 },
                },
                SelpU32 {
                    dst_r: r(0),
                    a_u32: imm(0),
                    b_u32: reg(2),
                    pred: Pred { id: 0 },
                },
            ],
        )
        .unwrap();
        s
    }

    #[test]
    fn ring_advance_rejects_overwrite_parity() {
        for n in [2, 3] {
            let s = ring(false, n);
            assert!(verify_ring_advance_update(&s, r(0), r(1), n, 7));
            assert!(!verify_ring_advance_update(&s, r(0), r(1), n + 1, 7));
            assert!(!verify_ring_advance_update(&s, r(0), r(1), n, 8));
            assert!(!verify_ring_advance_update(
                &ring(true, n),
                r(0),
                r(1),
                n,
                7
            ));
        }
    }

    #[test]
    fn rejected_wrap_and_non_integer_overwrite_do_not_forge_facts() {
        let mut s = sym_env_new(2, 0, 0);
        run(&mut s, &[mov(0, u32::MAX), mov(1, 0)]).unwrap();
        assert!(run(&mut s, &[plus(0, 0, imm(1))]).is_err());
        assert!(run(&mut s, &[shl(0, 0, 1)]).is_err());
        assert!(run(
            &mut s,
            &[SubU32 {
                dst_r: r(1),
                lhs_r: r(1),
                rhs_u32: imm(1)
            }]
        )
        .is_err());
        assert!(run(&mut s, &[mov(2, 0)]).is_err());
        run(
            &mut s,
            &[CvtRnBf16x2F32 {
                dst_r: r(0),
                hi_f: RegF32 { id: 1 },
                lo_f: RegF32 { id: 0 },
            }],
        )
        .unwrap();
        assert!(s.r[0].is_none());
        assert!(run(&mut s, &[plus(1, 0, imm(1))]).is_err());
        assert!(sym_env_new(u32::MAX, 0, 0).r.is_empty());
    }
}
