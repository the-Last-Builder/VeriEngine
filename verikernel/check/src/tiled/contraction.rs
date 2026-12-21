//! Rank-polymorphic, buffer-ID-agnostic, epilogue-composable tensor contraction
//! `OpSpec` recognizer and `spec_valid` proof (`rank >= 2`, arbitrary buffer IDs,
//! `Expr::Fold` or `Expr::Reduce(Sum)`, optional constant-scale epilogue).
use super::contraction_eval::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::policy::valid_policies;
use verimath_check::numerics::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    Access, BinaryOp, DimBound, Expr, Extent, Mode, OpSpec, ReduceKind, Sort, Storage,
    TolerancePolicy, ValueId,
};
use verimath_model::rounding::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

impl ContractionSpec {
    /// Complete structural + mathematical specification validity for an arbitrary-rank
    /// contraction with arbitrary buffer IDs and composable epilogue.
    pub open spec fn valid(&self, s: &OpSpec) -> bool {
        let r = self.batch_dims@.len();
        let rank = r + 2;
        &&& spec_valid(s)
        &&& s.domain.constraints@.len() == 0
        &&& s.numerics.mode == Mode::ExactAlgebraic
        &&& s.math.outputs@.len() == 1
        &&& (self.lhs_buf as int) < s.domain.buffers@.len()
        &&& (self.rhs_buf as int) < s.domain.buffers@.len()
        &&& (self.out_buf as int) < s.domain.buffers@.len()
        &&& self.lhs_buf != self.rhs_buf && self.lhs_buf != self.out_buf && self.rhs_buf
            != self.out_buf
        &&& s.math.outputs@[0].target == self.out_buf
        &&& s.effects.access@[self.lhs_buf as int] == Access::In
        &&& s.effects.access@[self.rhs_buf as int] == Access::In
        &&& s.effects.access@[self.out_buf as int] == Access::Out
        &&& forall|bid: int|
            0 <= bid < s.domain.buffers@.len() && bid != self.out_buf as int ==> (
            #[trigger] s.effects.access@[bid]) == Access::In
        &&& !s.effects.null_slot_protected@[self.out_buf as int]
        &&& s.domain.buffers@[self.lhs_buf as int].dtype == Storage::Bf16
        &&& s.domain.buffers@[self.rhs_buf as int].dtype == Storage::Bf16
        &&& (self.out_dtype is Bf16 || self.out_dtype is F32)
        &&& s.domain.buffers@[self.out_buf as int].dtype == self.out_dtype
        &&& s.domain.buffers@[self.lhs_buf as int].shape@.len() == rank
        &&& s.domain.buffers@[self.rhs_buf as int].shape@.len() == rank
        &&& s.domain.buffers@[self.out_buf as int].shape@.len() == rank
        &&& forall|j: int|
            0 <= j < r ==> {
                let d = #[trigger] self.batch_dims@[j];
                &&& d.valid_in(s.domain.dims@)
                &&& d.matches_extent(s.domain.buffers@[self.lhs_buf as int].shape@[j])
                &&& d.matches_extent(s.domain.buffers@[self.rhs_buf as int].shape@[j])
                &&& d.matches_extent(s.domain.buffers@[self.out_buf as int].shape@[j])
            }
        &&& self.m_dim.valid_in(s.domain.dims@)
        &&& self.n_dim.valid_in(s.domain.dims@)
        &&& self.k_dim.valid_in(s.domain.dims@)
        &&& self.m_dim.matches_extent(s.domain.buffers@[self.lhs_buf as int].shape@[r as int])
        &&& self.k_dim.matches_extent(s.domain.buffers@[self.lhs_buf as int].shape@[(r + 1) as int])
        &&& self.n_dim.matches_extent(s.domain.buffers@[self.rhs_buf as int].shape@[r as int])
        &&& self.k_dim.matches_extent(s.domain.buffers@[self.rhs_buf as int].shape@[(r + 1) as int])
        &&& self.m_dim.matches_extent(s.domain.buffers@[self.out_buf as int].shape@[r as int])
        &&& self.n_dim.matches_extent(s.domain.buffers@[self.out_buf as int].shape@[(r + 1) as int])
        &&& resolved_policy(s, self.out_buf as int) == Some(
            TolerancePolicy::Bounded {
                abs_tol: self.abs_tol,
                rel_tol: self.rel_tol,
                scale: self.scale,
            },
        )
        &&& real_dy(self.abs_tol) >= 0real && real_dy(self.rel_tol) >= 0real
        &&& real_dy(self.bound_lhs) >= 0real && real_dy(self.bound_rhs) >= 0real
        &&& forall|inp: InputState| #[trigger]
            input_valid(s, &inp) ==> {
                let bsh = eval_dims(self.batch_dims@, &inp);
                let m = self.m_dim.eval(&inp);
                let n = self.n_dim.eval(&inp);
                let k = self.k_dim.eval(&inp);
                &&& buffer_shape(s, &inp, self.lhs_buf as int) == bsh.push(m).push(k)
                &&& buffer_shape(s, &inp, self.rhs_buf as int) == bsh.push(n).push(k)
                &&& buffer_shape(s, &inp, self.out_buf as int) == bsh.push(m).push(n)
                &&& self.m_dim.min_val() as int <= m <= self.m_dim.max_val() as int
                &&& m % (self.m_dim.multiple() as int) == 0
                &&& self.n_dim.min_val() as int <= n <= self.n_dim.max_val() as int
                &&& n % (self.n_dim.multiple() as int) == 0
                &&& self.k_dim.min_val() as int <= k <= self.k_dim.max_val() as int
                &&& k % (self.k_dim.multiple() as int) == 0
                &&& (forall|j: int|
                    0 <= j < r ==> self.batch_dims@[j].min_val() as int <= (#[trigger] bsh[j])
                        <= self.batch_dims@[j].max_val() as int && bsh[j] % (
                    self.batch_dims@[j].multiple() as int) == 0)
                &&& (forall|cs: Shape|
                    inside(bsh.push(m).push(k), cs) ==> {
                        let bits = #[trigger] tensor_bits(&inp, self.lhs_buf as int, cs);
                        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(
                            self.bound_lhs,
                        )
                    })
                &&& (forall|cs: Shape|
                    inside(bsh.push(n).push(k), cs) ==> {
                        let bits = #[trigger] tensor_bits(&inp, self.rhs_buf as int, cs);
                        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(
                            self.bound_rhs,
                        )
                    })
                &&& (forall|p: Shape|
                    inside(bsh.push(m).push(n), p) ==> {
                        let ev = #[trigger] out_expr_eval(s, &inp, p);
                        let batch = p.subrange(0, r as int);
                        let row = p[r as int];
                        let col = p[(r + 1) as int];
                        let raw = contraction_exact_real(
                            &inp,
                            self.lhs_buf as int,
                            self.rhs_buf as int,
                            batch,
                            row,
                            col,
                            k as nat,
                        );
                        ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && ev->Real_0.x
                            == self.epilogue.apply_real(raw)
                    })
            }
    }
}

fn first_multiple_u64(min: u64, m: u64) -> (out: Option<u64>)
    requires
        m > 0,
    ensures
        out is Some ==> {
            let v = out->Some_0;
            v >= min && (v as int) % (m as int) == 0
        },
{
    let rem = min % m;
    if rem == 0 {
        Some(min)
    } else {
        let delta = m - rem;
        let v = min.checked_add(delta)?;
        proof {
            lemma_fundamental_div_mod(min as int, m as int);
            let q = (min as int) / (m as int);
            assert(v as int == (q + 1) * (m as int)) by (nonlinear_arith)
                requires
                    min as int == (m as int) * q + (rem as int),
                    v as int == (min as int) + ((m as int) - (rem as int)),
            ;
            lemma_fundamental_div_mod_converse(v as int, m as int, q + 1, 0);
        }
        Some(v)
    }
}

fn dim_source_eq(a: DimSource, b: DimSource) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (DimSource::Const(x), DimSource::Const(y)) => x == y,
        (
            DimSource::Sym { dim_id: d1, min: m1, max: x1, multiple_of: u1 },
            DimSource::Sym { dim_id: d2, min: m2, max: x2, multiple_of: u2 },
        ) => d1 == d2 && m1 == m2 && x1 == x2 && u1 == u2,
        _ => false,
    }
}

fn extract_dim_source(dims: &Vec<DimBound>, ext: &Extent) -> (out: Option<DimSource>)
    ensures
        out is Some ==> {
            let d = out->Some_0;
            d.valid_in(dims@) && d.matches_extent(*ext)
        },
{
    match ext {
        Extent::Const { val } => {
            if *val == 0 || *val > u32::MAX as u64 {
                None
            } else {
                Some(DimSource::Const(*val))
            }
        },
        Extent::Dim { dim_id } => {
            let idx = *dim_id as usize;
            if idx >= dims.len() {
                return None;
            }
            let d = dims[idx];
            if d.min == 0 || d.min > d.max || d.max > u32::MAX as u64 || d.multiple_of == 0 {
                return None;
            }
            Some(
                DimSource::Sym {
                    dim_id: *dim_id,
                    min: d.min,
                    max: d.max,
                    multiple_of: d.multiple_of,
                },
            )
        },
        _ => None,
    }
}

fn check_symmetric_range(vr: Option<CoreValueRange>) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> {
            let b = out->Some_0;
            &&& vr is Some
            &&& real_dy(b) >= 0real
            &&& real_dy(vr->Some_0.lo) <= 0real && 0real <= real_dy(vr->Some_0.hi)
            &&& forall|x: real|
                real_dy(vr->Some_0.lo) <= x && x <= real_dy(vr->Some_0.hi) ==> abs(x) <= real_dy(b)
        },
{
    let rng = vr?;
    let zero = CoreDy { m: 0, e: 0 };
    if !dy_le(rng.lo, zero) || !dy_le(zero, rng.hi) {
        return None;
    }
    if rng.lo.m == i128::MIN {
        return None;
    }
    let neg_lo_m = -rng.lo.m;
    let neg_lo = CoreDy { m: neg_lo_m, e: rng.lo.e };
    let b = if dy_le(neg_lo, rng.hi) {
        rng.hi
    } else {
        neg_lo
    };
    proof {
        lemma_dy_to_rat_wf(rng.lo);
        lemma_dy_to_rat_wf(rng.hi);
        lemma_dy_to_rat_wf(zero);
        lemma_dy_to_rat_wf(neg_lo);
        lemma_dy_to_rat_def(rng.lo);
        lemma_dy_to_rat_def(rng.hi);
        lemma_dy_to_rat_def(zero);
        lemma_dy_to_rat_def(neg_lo);
        lemma_rat_compare(dy_to_rat(rng.lo), dy_to_rat(zero));
        lemma_rat_compare(dy_to_rat(zero), dy_to_rat(rng.hi));
        lemma_rat_compare(dy_to_rat(neg_lo), dy_to_rat(rng.hi));
        lemma_dy_scale(rng.lo);
        lemma_dy_scale(neg_lo);
        assert(real_dy(zero) == 0real) by {
            lemma_dy_scale(zero);
            assert((0 as real) * two(0) == 0real) by (nonlinear_arith);
        }
        assert(real_dy(neg_lo) == -real_dy(rng.lo)) by (nonlinear_arith)
            requires
                real_dy(rng.lo) == (rng.lo.m as real) * two(rng.lo.e as int),
                real_dy(neg_lo) == ((-rng.lo.m) as real) * two(rng.lo.e as int),
        ;
    }
    Some(b)
}

fn before_ok(v: ValueId, end: u32) -> (ok: bool)
    ensures
        ok == before(v, end as int),
{
    v.output == 0 && v.node < end
}

fn check_graph_ordered(nodes: &Vec<Expr>) -> (ok: bool)
    ensures
        ok ==> graph_ordered(nodes@),
{
    if nodes.len() > u32::MAX as usize {
        return false;
    }
    let mut i: usize = 0;
    while i < nodes.len()
        invariant
            i <= nodes@.len() <= u32::MAX as usize,
            forall|k: int| 0 <= k < i ==> operands_before(#[trigger] nodes@[k], k),
        decreases nodes.len() - i,
    {
        let end = i as u32;
        let ok = match &nodes[i] {
            Expr::BoolLit { .. }
            | Expr::IntLit { .. }
            | Expr::RealLit { .. }
            | Expr::Dim { .. }
            | Expr::Scalar { .. }
            | Expr::Coord { .. }
            | Expr::Local { .. }
            | Expr::Length { .. } => true,
            Expr::At { value, index, .. } => before_ok(*value, end) && before_ok(*index, end),
            Expr::Read { index, .. } => before_ok(*index, end),
            Expr::Unary { arg, .. }
            | Expr::Cast { arg, .. }
            | Expr::Quantize { arg, .. } => before_ok(*arg, end),
            Expr::Decode { bits, .. } => before_ok(*bits, end),
            Expr::Binary { lhs, rhs, .. } | Expr::Let { value: lhs, body: rhs } => {
                before_ok(*lhs, end) && before_ok(*rhs, end)
            },
            Expr::If { cond, then_expr, else_expr } => {
                before_ok(*cond, end) && before_ok(*then_expr, end) && before_ok(*else_expr, end)
            },
            Expr::Reduce { lo, hi, body, .. } => {
                before_ok(*lo, end) && before_ok(*hi, end) && before_ok(*body, end)
            },
            Expr::Fold { init, lo, hi, step } => {
                before_ok(*init, end) && before_ok(*lo, end) && before_ok(*hi, end) && before_ok(
                    *step,
                    end,
                )
            },
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

fn node_get(nodes: &Vec<Expr>, id: ValueId) -> (out: Option<&Expr>)
    requires
        graph_ordered(nodes@),
    ensures
        match out {
            Some(e) => node_at(nodes@, id) == Some(*e),
            None => node_at(nodes@, id) is None,
        },
{
    if id.output == 0 && (id.node as usize) < nodes.len() {
        Some(&nodes[id.node as usize])
    } else {
        None
    }
}

fn check_dim_expr(nodes: &Vec<Expr>, id: ValueId, d: DimSource) -> (ok: bool)
    requires
        graph_ordered(nodes@),
    ensures
        ok ==> dim_expr_matches(nodes@, id, d),
{
    match (node_get(nodes, id), d) {
        (Some(Expr::Dim { id: did }), DimSource::Sym { dim_id, .. }) => *did == dim_id,
        (Some(Expr::IntLit { int_val }), DimSource::Const(v)) => {
            *int_val > 0 && (*int_val as u64) == v
        },
        _ => false,
    }
}

fn check_horner_prefix(
    nodes: &Vec<Expr>,
    id: ValueId,
    dims: &Vec<DimSource>,
    axes: &Vec<u32>,
    len: usize,
) -> (ok: bool)
    requires
        graph_ordered(nodes@),
        1 <= len <= dims@.len() && len <= axes@.len(),
    ensures
        ok ==> horner_prefix_matches(nodes@, id, dims@, axes@, len as nat),
    decreases len,
{
    if len == 1 {
        matches!(node_get(nodes, id), Some(Expr::Coord { axis }) if *axis == axes[0])
    } else {
        let Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) = node_get(nodes, id) else {
            return false;
        };
        if !matches!(node_get(nodes, *rhs), Some(Expr::Coord { axis }) if *axis == axes[len - 1]) {
            return false;
        }
        let Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: prev, rhs: dim_id }) = node_get(
            nodes,
            *lhs,
        ) else {
            return false;
        };
        if !check_dim_expr(nodes, *dim_id, dims[len - 1]) {
            return false;
        }
        check_horner_prefix(nodes, *prev, dims, axes, len - 1)
    }
}

fn check_contraction_read(
    nodes: &Vec<Expr>,
    id: ValueId,
    buf: u32,
    dims: &Vec<DimSource>,
    axes: &Vec<u32>,
    k_dim: DimSource,
) -> (ok: bool)
    requires
        graph_ordered(nodes@),
        dims@.len() >= 1 && axes@.len() == dims@.len() && dims@.len() < u32::MAX as usize,
    ensures
        ok ==> contraction_read_matches(nodes@, id, buf, dims@, axes@, k_dim),
{
    let Some(Expr::Read { buf: b, index }) = node_get(nodes, id) else {
        return false;
    };
    if *b != buf {
        return false;
    }
    let Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) = node_get(nodes, *index) else {
        return false;
    };
    if !matches!(node_get(nodes, *rhs), Some(Expr::Local { depth: 0 })) {
        return false;
    }
    let Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: pref, rhs: kid }) = node_get(
        nodes,
        *lhs,
    ) else {
        return false;
    };
    if !check_horner_prefix(nodes, *pref, dims, axes, dims.len()) {
        return false;
    }
    if check_dim_expr(nodes, *kid, k_dim) {
        return true;
    }
    match node_get(nodes, *kid) {
        Some(Expr::Length { buf: lb, axis }) => *lb == buf && *axis == (dims.len() as u32),
        _ => false,
    }
}

/// Extract a zero-valued finite bit pattern for any input storage type (for witness non-emptiness).
proof fn lemma_zero_input_ok(dtype: Storage, rng: Option<CoreValueRange>)
    requires
        matches!(
            dtype,
            Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                | Storage::F16 | Storage::Bf16 | Storage::F32
        ),
        match rng {
            Some(r) => real_dy(r.lo) <= 0real && 0real <= real_dy(r.hi),
            None => true,
        },
    ensures
        input_bits_value_ok(dtype, 0, rng),
{
    reveal(vstd::arithmetic::power::pow);
    match dtype {
        Storage::U8 | Storage::U16 | Storage::U32 | Storage::U64 => {
            lemma_pow2_pos(dtype.bits());
            assert(dtype.finite(0) && dtype.decode(0) == 0real);
        },
        Storage::I32 => {
            assert(Storage::I32.bits() == 32 && Storage::I32.sign_bit() == 0x80000000 && pow2(32)
                == 0x100000000) by (compute);
            assert(Storage::I32.finite(0) && Storage::I32.decode(0) == 0real);
        },
        Storage::F16 => {
            assert(Storage::F16.finite(0) && Storage::F16.decode(0) == 0real) by (compute);
        },
        Storage::Bf16 => {
            assert(Storage::Bf16.bits() == 16 && Storage::Bf16.fraction_bits() == 7
                && Storage::Bf16.sign_bit() == 32768 && pow2(7) == 128 && pow2(16) == 65536)
                by (compute);
            lemma_scale(-126);
            assert(Storage::Bf16.finite(0));
            assert((0 as real) / (128 as real) == 0real);
            assert(0real * two(-126) == 0real) by (nonlinear_arith);
            assert(Storage::Bf16.decode(0) == 0real);
        },
        Storage::F32 => {
            assert(Storage::F32.bits() == 32 && Storage::F32.fraction_bits() == 23
                && Storage::F32.sign_bit() == 0x80000000 && pow2(23) == 8388608 && pow2(32)
                == 0x100000000) by (compute);
            lemma_scale(-126);
            assert(Storage::F32.finite(0));
            assert((0 as real) / (8388608 as real) == 0real);
            assert(0real * two(-126) == 0real) by (nonlinear_arith);
            assert(Storage::F32.decode(0) == 0real);
        },
        _ => {},
    }
}

/// Reduction form matched in `OpSpec`: either `Expr::Fold` or `Expr::Reduce(Sum)`.
pub ghost enum RedKind {
    Fold { init: ValueId, lo: ValueId, hi: ValueId, step: ValueId },
    Reduce { lo: ValueId, hi: ValueId, body: ValueId },
}

proof fn lemma_fold_red_eval(
    s: &OpSpec,
    inp: &InputState,
    cs: &ContractionSpec,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    red_id: ValueId,
    init: ValueId,
    lo: ValueId,
    hi: ValueId,
    step: ValueId,
    a_read: ValueId,
    b_read: ValueId,
    p: Shape,
)
    requires
        graph_ordered(s.math.nodes@),
        (cs.lhs_buf as int) < s.domain.buffers@.len() && (cs.rhs_buf as int)
            < s.domain.buffers@.len(),
        readable_buffer(s, cs.lhs_buf as int) && readable_buffer(s, cs.rhs_buf as int),
        s.domain.buffers@[cs.lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[cs.rhs_buf as int].dtype == Storage::Bf16,
        cs.batch_dims@.len() <= 6,
        lhs_dims == cs.batch_dims@.push(cs.m_dim),
        rhs_dims == cs.batch_dims@.push(cs.n_dim),
        lhs_axes.len() == cs.batch_dims@.len() + 1 && rhs_axes.len() == cs.batch_dims@.len() + 1,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[cs.batch_dims@.len() as int] == cs.batch_dims@.len() as u32,
        rhs_axes[cs.batch_dims@.len() as int] == (cs.batch_dims@.len() + 1) as u32,
        s.domain.buffers@[cs.lhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.rhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        buffer_shape(s, inp, cs.lhs_buf as int) == eval_dims(lhs_dims, inp).push(
            cs.k_dim.eval(inp),
        ),
        buffer_shape(s, inp, cs.rhs_buf as int) == eval_dims(rhs_dims, inp).push(
            cs.k_dim.eval(inp),
        ),
        buffer_input_ok(s, inp, cs.lhs_buf as int) && buffer_input_ok(s, inp, cs.rhs_buf as int),
        cs.k_dim.valid_in(s.domain.dims@) && cs.k_dim.eval(inp) > 0,
        forall|j: int|
            0 <= j < lhs_dims.len() ==> (#[trigger] lhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> (#[trigger] rhs_dims[j]).valid_in(s.domain.dims@),
        inside(eval_dims(cs.batch_dims@, inp).push(cs.m_dim.eval(inp)).push(cs.n_dim.eval(inp)), p),
        contraction_read_matches(s.math.nodes@, a_read, cs.lhs_buf, lhs_dims, lhs_axes, cs.k_dim),
        contraction_read_matches(s.math.nodes@, b_read, cs.rhs_buf, rhs_dims, rhs_axes, cs.k_dim),
        node_at(s.math.nodes@, red_id) == Some(Expr::Fold { init, lo, hi, step }),
        match node_at(s.math.nodes@, init) {
            Some(Expr::RealLit { real_val }) => real_dy(real_val) == 0real,
            _ => false,
        },
        node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 }),
        dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi) == Some(
            Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 },
        ),
        match node_at(s.math.nodes@, step) {
            Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                &&& node_at(s.math.nodes@, lhs) == Some(Expr::Local { depth: 1 })
                &&& node_at(s.math.nodes@, rhs) == Some(
                    Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                )
            },
            _ => false,
        },
    ensures
        expr_sort(s, p.len() as int, Seq::empty(), &red_id) == Some(Sort::Real),
        ({
            let r = cs.batch_dims@.len();
            let raw = contraction_exact_real(
                inp,
                cs.lhs_buf as int,
                cs.rhs_buf as int,
                p.subrange(0, r as int),
                p[r as int],
                p[(r + 1) as int],
                cs.k_dim.eval(inp) as nat,
            );
            let ev = eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &red_id);
            ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && abs(ev->Real_0.x)
                <= ev->Real_0.mag && ev->Real_0.x == raw
        }),
{
    let k = cs.k_dim.eval(inp);
    if dim_expr_matches(s.math.nodes@, hi, cs.k_dim) {
        lemma_dim_expr_eval(s, inp, p, Seq::empty(), Seq::empty(), p.len() as int, hi, cs.k_dim);
    } else {
        assert(expr_sort(s, p.len() as int, Seq::empty(), &hi) == Some(Sort::Int));
        assert(buffer_shape(s, inp, cs.lhs_buf as int)[lhs_dims.len() as int] == k);
        assert(extent(s.domain.buffers@[cs.lhs_buf as int].shape@[lhs_dims.len() as int], inp.dims)
            == k);
        assert(eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &hi) == Value::Int(k));
    }
    let lsorts = seq![Sort::Int, Sort::Real];
    let frame0 = seq![Value::Int(0), Value::Real(exact(0real))];
    lemma_contraction_read_eval(
        s,
        inp,
        p,
        0,
        frame0,
        lsorts,
        cs.lhs_buf,
        lhs_dims,
        lhs_axes,
        cs.k_dim,
        a_read,
    );
    lemma_contraction_read_eval(
        s,
        inp,
        p,
        0,
        frame0,
        lsorts,
        cs.rhs_buf,
        rhs_dims,
        rhs_axes,
        cs.k_dim,
        b_read,
    );
    match node_at(s.math.nodes@, step) {
        Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
            assert(expr_sort(s, p.len() as int, lsorts, &lhs) == Some(Sort::Real));
            assert(expr_sort(s, p.len() as int, lsorts, &rhs) == Some(Sort::Real));
            assert(expr_sort(s, p.len() as int, lsorts, &step) == Some(Sort::Real));
        },
        _ => {},
    }
    assert(expr_sort(s, p.len() as int, Seq::empty(), &init) == Some(Sort::Real));
    assert(expr_sort(s, p.len() as int, Seq::empty(), &lo) == Some(Sort::Int));
    assert(expr_sort(s, p.len() as int, Seq::empty(), &red_id) == Some(Sort::Real));
    assert(eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &init) == Value::Real(exact(0real)));
    assert(eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &lo) == Value::Int(0));
    lemma_contraction_fold_eval(
        s,
        inp,
        p,
        cs.lhs_buf,
        cs.rhs_buf,
        lhs_dims,
        rhs_dims,
        lhs_axes,
        rhs_axes,
        cs.k_dim,
        step,
        a_read,
        b_read,
        0,
        0real,
    );
}

proof fn lemma_reduce_red_eval(
    s: &OpSpec,
    inp: &InputState,
    cs: &ContractionSpec,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    red_id: ValueId,
    lo: ValueId,
    hi: ValueId,
    body: ValueId,
    a_read: ValueId,
    b_read: ValueId,
    p: Shape,
)
    requires
        graph_ordered(s.math.nodes@),
        (cs.lhs_buf as int) < s.domain.buffers@.len() && (cs.rhs_buf as int)
            < s.domain.buffers@.len(),
        readable_buffer(s, cs.lhs_buf as int) && readable_buffer(s, cs.rhs_buf as int),
        s.domain.buffers@[cs.lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[cs.rhs_buf as int].dtype == Storage::Bf16,
        cs.batch_dims@.len() <= 6,
        lhs_dims == cs.batch_dims@.push(cs.m_dim),
        rhs_dims == cs.batch_dims@.push(cs.n_dim),
        lhs_axes.len() == cs.batch_dims@.len() + 1 && rhs_axes.len() == cs.batch_dims@.len() + 1,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[cs.batch_dims@.len() as int] == cs.batch_dims@.len() as u32,
        rhs_axes[cs.batch_dims@.len() as int] == (cs.batch_dims@.len() + 1) as u32,
        s.domain.buffers@[cs.lhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.rhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        buffer_shape(s, inp, cs.lhs_buf as int) == eval_dims(lhs_dims, inp).push(
            cs.k_dim.eval(inp),
        ),
        buffer_shape(s, inp, cs.rhs_buf as int) == eval_dims(rhs_dims, inp).push(
            cs.k_dim.eval(inp),
        ),
        buffer_input_ok(s, inp, cs.lhs_buf as int) && buffer_input_ok(s, inp, cs.rhs_buf as int),
        cs.k_dim.valid_in(s.domain.dims@) && cs.k_dim.eval(inp) > 0,
        forall|j: int|
            0 <= j < lhs_dims.len() ==> (#[trigger] lhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> (#[trigger] rhs_dims[j]).valid_in(s.domain.dims@),
        inside(eval_dims(cs.batch_dims@, inp).push(cs.m_dim.eval(inp)).push(cs.n_dim.eval(inp)), p),
        contraction_read_matches(s.math.nodes@, a_read, cs.lhs_buf, lhs_dims, lhs_axes, cs.k_dim),
        contraction_read_matches(s.math.nodes@, b_read, cs.rhs_buf, rhs_dims, rhs_axes, cs.k_dim),
        node_at(s.math.nodes@, red_id) == Some(
            Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body },
        ),
        node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 }),
        dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi) == Some(
            Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 },
        ),
        node_at(s.math.nodes@, body) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
        ),
    ensures
        expr_sort(s, p.len() as int, Seq::empty(), &red_id) == Some(Sort::Real),
        ({
            let r = cs.batch_dims@.len();
            let raw = contraction_exact_real(
                inp,
                cs.lhs_buf as int,
                cs.rhs_buf as int,
                p.subrange(0, r as int),
                p[r as int],
                p[(r + 1) as int],
                cs.k_dim.eval(inp) as nat,
            );
            let ev = eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &red_id);
            ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && abs(ev->Real_0.x)
                <= ev->Real_0.mag && ev->Real_0.x == raw
        }),
{
    let r = cs.batch_dims@.len();
    let batch = p.subrange(0, r as int);
    let row = p[r as int];
    let col = p[(r + 1) as int];
    let k = cs.k_dim.eval(inp);
    if dim_expr_matches(s.math.nodes@, hi, cs.k_dim) {
        lemma_dim_expr_eval(s, inp, p, Seq::empty(), Seq::empty(), p.len() as int, hi, cs.k_dim);
    } else {
        assert(expr_sort(s, p.len() as int, Seq::empty(), &hi) == Some(Sort::Int));
        assert(buffer_shape(s, inp, cs.lhs_buf as int)[lhs_dims.len() as int] == k);
        assert(extent(s.domain.buffers@[cs.lhs_buf as int].shape@[lhs_dims.len() as int], inp.dims)
            == k);
        assert(eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &hi) == Value::Int(k));
    }
    let lsorts = seq![Sort::Int];
    let frame0 = seq![Value::Int(0)];
    assert(frame0 + Seq::<Value>::empty() =~= frame0);
    lemma_contraction_read_eval(
        s,
        inp,
        p,
        0,
        frame0,
        lsorts,
        cs.lhs_buf,
        lhs_dims,
        lhs_axes,
        cs.k_dim,
        a_read,
    );
    lemma_contraction_read_eval(
        s,
        inp,
        p,
        0,
        frame0,
        lsorts,
        cs.rhs_buf,
        rhs_dims,
        rhs_axes,
        cs.k_dim,
        b_read,
    );
    assert(expr_sort(s, p.len() as int, lsorts, &body) == Some(Sort::Real));
    assert(expr_sort(s, p.len() as int, Seq::empty(), &lo) == Some(Sort::Int));
    assert(expr_sort(s, p.len() as int, Seq::empty(), &red_id) == Some(Sort::Real));
    assert(eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &lo) == Value::Int(0));
    assert(Seq::new(lhs_dims.len(), |j: int| p[lhs_axes[j] as int]).push(0) =~= batch.push(
        row,
    ).push(0));
    assert(Seq::new(rhs_dims.len(), |j: int| p[rhs_axes[j] as int]).push(0) =~= batch.push(
        col,
    ).push(0));
    let a0 = Storage::Bf16.decode(old_bits(inp, cs.lhs_buf as int, batch.push(row).push(0)));
    let b0 = Storage::Bf16.decode(old_bits(inp, cs.rhs_buf as int, batch.push(col).push(0)));
    let prod0 = exact(a0).times(exact(b0));
    assert(abs(a0 * b0) == abs(a0) * abs(b0)) by {
        let aa = if a0 >= 0real {
            a0
        } else {
            -a0
        };
        let bb = if b0 >= 0real {
            b0
        } else {
            -b0
        };
        if a0 >= 0real && b0 >= 0real {
            assert(a0 * b0 >= 0real && a0 * b0 == aa * bb) by (nonlinear_arith)
                requires
                    a0 >= 0real && b0 >= 0real && aa == a0 && bb == b0,
            ;
        } else if a0 >= 0real && b0 < 0real {
            assert(a0 * b0 <= 0real && -(a0 * b0) == aa * bb) by (nonlinear_arith)
                requires
                    a0 >= 0real && b0 < 0real && aa == a0 && bb == -b0,
            ;
        } else if a0 < 0real && b0 >= 0real {
            assert(a0 * b0 <= 0real && -(a0 * b0) == aa * bb) by (nonlinear_arith)
                requires
                    a0 < 0real && b0 >= 0real && aa == -a0 && bb == b0,
            ;
        } else {
            assert(a0 * b0 >= 0real && a0 * b0 == aa * bb) by (nonlinear_arith)
                requires
                    a0 < 0real && b0 < 0real && aa == -a0 && bb == -b0,
            ;
        }
    }
    assert(eval_node(s, s.math.nodes@, inp, p, frame0, &body) == Value::Real(prod0));
    assert(contraction_exact_real(inp, cs.lhs_buf as int, cs.rhs_buf as int, batch, row, col, 0nat)
        == 0real);
    assert(prod0.x == contraction_exact_real(
        inp,
        cs.lhs_buf as int,
        cs.rhs_buf as int,
        batch,
        row,
        col,
        1nat,
    ));
    if k > 1 {
        lemma_contraction_reduce_eval(
            s,
            inp,
            p,
            cs.lhs_buf,
            cs.rhs_buf,
            lhs_dims,
            rhs_dims,
            lhs_axes,
            rhs_axes,
            cs.k_dim,
            body,
            a_read,
            b_read,
            1,
            prod0.mag,
        );
    }
}

proof fn lemma_contraction_output_eval(
    s: &OpSpec,
    inp: &InputState,
    cs: &ContractionSpec,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    red_id: ValueId,
    red_kind: RedKind,
    a_read: ValueId,
    b_read: ValueId,
    scale_lit_opt: Option<(ValueId, bool)>,
    p: Shape,
)
    requires
        graph_ordered(s.math.nodes@),
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == cs.out_buf,
        (cs.lhs_buf as int) < s.domain.buffers@.len() && (cs.rhs_buf as int)
            < s.domain.buffers@.len() && (cs.out_buf as int) < s.domain.buffers@.len(),
        readable_buffer(s, cs.lhs_buf as int) && readable_buffer(s, cs.rhs_buf as int),
        s.domain.buffers@[cs.lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[cs.rhs_buf as int].dtype == Storage::Bf16,
        cs.batch_dims@.len() <= 6,
        lhs_dims == cs.batch_dims@.push(cs.m_dim),
        rhs_dims == cs.batch_dims@.push(cs.n_dim),
        lhs_axes.len() == cs.batch_dims@.len() + 1 && rhs_axes.len() == cs.batch_dims@.len() + 1,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[cs.batch_dims@.len() as int] == cs.batch_dims@.len() as u32,
        rhs_axes[cs.batch_dims@.len() as int] == (cs.batch_dims@.len() + 1) as u32,
        s.domain.buffers@[cs.lhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.rhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.out_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        buffer_shape(s, inp, cs.lhs_buf as int) == eval_dims(lhs_dims, inp).push(
            cs.k_dim.eval(inp),
        ),
        buffer_shape(s, inp, cs.rhs_buf as int) == eval_dims(rhs_dims, inp).push(
            cs.k_dim.eval(inp),
        ),
        buffer_input_ok(s, inp, cs.lhs_buf as int) && buffer_input_ok(s, inp, cs.rhs_buf as int),
        cs.k_dim.valid_in(s.domain.dims@) && cs.k_dim.eval(inp) > 0,
        forall|j: int|
            0 <= j < lhs_dims.len() ==> (#[trigger] lhs_dims[j]).valid_in(s.domain.dims@),
        forall|j: int|
            0 <= j < rhs_dims.len() ==> (#[trigger] rhs_dims[j]).valid_in(s.domain.dims@),
        inside(eval_dims(cs.batch_dims@, inp).push(cs.m_dim.eval(inp)).push(cs.n_dim.eval(inp)), p),
        contraction_read_matches(s.math.nodes@, a_read, cs.lhs_buf, lhs_dims, lhs_axes, cs.k_dim),
        contraction_read_matches(s.math.nodes@, b_read, cs.rhs_buf, rhs_dims, rhs_axes, cs.k_dim),
        match red_kind {
            RedKind::Fold { init, lo, hi, step } => {
                &&& node_at(s.math.nodes@, red_id) == Some(Expr::Fold { init, lo, hi, step })
                &&& match node_at(s.math.nodes@, init) {
                    Some(Expr::RealLit { real_val }) => real_dy(real_val) == 0real,
                    _ => false,
                }
                &&& node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& (dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi)
                    == Some(Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 }))
                &&& match node_at(s.math.nodes@, step) {
                    Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                        &&& node_at(s.math.nodes@, lhs) == Some(Expr::Local { depth: 1 })
                        &&& node_at(s.math.nodes@, rhs) == Some(
                            Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                        )
                    },
                    _ => false,
                }
            },
            RedKind::Reduce { lo, hi, body } => {
                &&& node_at(s.math.nodes@, red_id) == Some(
                    Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body },
                )
                &&& node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& (dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi)
                    == Some(Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 }))
                &&& node_at(s.math.nodes@, body) == Some(
                    Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                )
            },
        },
        match (cs.epilogue, scale_lit_opt) {
            (EpilogueOp::Identity, None) => s.math.outputs@[0].body == red_id,
            (EpilogueOp::Scale { factor }, Some((lit_id, lit_on_left))) => {
                &&& node_at(s.math.nodes@, lit_id) == Some(Expr::RealLit { real_val: factor })
                &&& node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(
                    Expr::Binary {
                        binary_op: BinaryOp::Mul,
                        lhs: if lit_on_left {
                            lit_id
                        } else {
                            red_id
                        },
                        rhs: if lit_on_left {
                            red_id
                        } else {
                            lit_id
                        },
                    },
                )
            },
            _ => false,
        },
    ensures
        expr_sort(s, p.len() as int, Seq::empty(), &s.math.outputs@[0].body) == Some(Sort::Real),
        ({
            let r = cs.batch_dims@.len();
            let batch = p.subrange(0, r as int);
            let row = p[r as int];
            let col = p[(r + 1) as int];
            let k = cs.k_dim.eval(inp);
            let raw = contraction_exact_real(
                inp,
                cs.lhs_buf as int,
                cs.rhs_buf as int,
                batch,
                row,
                col,
                k as nat,
            );
            let ev = out_expr_eval(s, inp, p);
            ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && abs(ev->Real_0.x)
                <= ev->Real_0.mag && ev->Real_0.x == cs.epilogue.apply_real(raw)
        }),
{
    let r = cs.batch_dims@.len();
    let batch = p.subrange(0, r as int);
    let row = p[r as int];
    let col = p[(r + 1) as int];
    let k = cs.k_dim.eval(inp);
    let raw = contraction_exact_real(
        inp,
        cs.lhs_buf as int,
        cs.rhs_buf as int,
        batch,
        row,
        col,
        k as nat,
    );
    match red_kind {
        RedKind::Fold { init, lo, hi, step } => {
            lemma_fold_red_eval(
                s,
                inp,
                cs,
                lhs_dims,
                rhs_dims,
                lhs_axes,
                rhs_axes,
                red_id,
                init,
                lo,
                hi,
                step,
                a_read,
                b_read,
                p,
            );
        },
        RedKind::Reduce { lo, hi, body } => {
            lemma_reduce_red_eval(
                s,
                inp,
                cs,
                lhs_dims,
                rhs_dims,
                lhs_axes,
                rhs_axes,
                red_id,
                lo,
                hi,
                body,
                a_read,
                b_read,
                p,
            );
        },
    }
    let red_ev = eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &red_id);
    assert(red_ev is Real && red_ev->Real_0.valid && red_ev->Real_0.mag >= 0real && abs(
        red_ev->Real_0.x,
    ) <= red_ev->Real_0.mag && red_ev->Real_0.x == raw);
    match (cs.epilogue, scale_lit_opt) {
        (EpilogueOp::Identity, None) => {},
        (EpilogueOp::Scale { factor }, Some((lit_id, lit_on_left))) => {
            reveal_with_fuel(eval_node, 2);
            assert(expr_sort(s, p.len() as int, Seq::empty(), &lit_id) == Some(Sort::Real));
            assert(expr_sort(s, p.len() as int, Seq::empty(), &s.math.outputs@[0].body) == Some(
                Sort::Real,
            ));
            let f_num = exact(real_dy(factor));
            let r_num = red_ev->Real_0;
            assert(eval_node(s, s.math.nodes@, inp, p, Seq::empty(), &lit_id) == Value::Real(
                f_num,
            ));
            let prod = if lit_on_left {
                f_num.times(r_num)
            } else {
                r_num.times(f_num)
            };
            assert(prod.x == real_dy(factor) * raw) by (nonlinear_arith)
                requires
                    prod.x == (if lit_on_left {
                        real_dy(factor) * raw
                    } else {
                        raw * real_dy(factor)
                    }),
            ;
            let af = abs(real_dy(factor));
            assert(prod.mag == af * r_num.mag && prod.mag >= 0real) by (nonlinear_arith)
                requires
                    prod.mag == (if lit_on_left {
                        af * r_num.mag
                    } else {
                        r_num.mag * af
                    }),
                    af >= 0real && r_num.mag >= 0real,
            ;
            assert(abs(prod.x) <= prod.mag) by {
                let fa = real_dy(factor);
                let ar = if raw >= 0real {
                    raw
                } else {
                    -raw
                };
                assert(abs(fa * raw) == af * ar) by {
                    if fa >= 0real && raw >= 0real {
                        assert(fa * raw >= 0real && fa * raw == af * ar) by (nonlinear_arith)
                            requires
                                fa >= 0real && raw >= 0real && af == fa && ar == raw,
                        ;
                    } else if fa >= 0real && raw < 0real {
                        assert(fa * raw <= 0real && -(fa * raw) == af * ar) by (nonlinear_arith)
                            requires
                                fa >= 0real && raw < 0real && af == fa && ar == -raw,
                        ;
                    } else if fa < 0real && raw >= 0real {
                        assert(fa * raw <= 0real && -(fa * raw) == af * ar) by (nonlinear_arith)
                            requires
                                fa < 0real && raw >= 0real && af == -fa && ar == raw,
                        ;
                    } else {
                        assert(fa * raw >= 0real && fa * raw == af * ar) by (nonlinear_arith)
                            requires
                                fa < 0real && raw < 0real && af == -fa && ar == -raw,
                        ;
                    }
                }
                assert(af * ar <= af * r_num.mag) by (nonlinear_arith)
                    requires
                        af >= 0real && ar <= r_num.mag,
                ;
            }
            assert(out_expr_eval(s, inp, p) == Value::Real(prod));
        },
        _ => {},
    }
}

/// Match an arbitrary-rank, buffer-ID-agnostic, epilogue-composable tensor contraction `OpSpec`.
pub fn match_contraction_spec(s: &OpSpec) -> (out: Option<ContractionSpec>)
    ensures
        out is Some ==> out->Some_0.valid(s),
{
    if s.domain.buffers.len() < 3 || s.domain.buffers.len() > 64 || !s.domain.constraints.is_empty()
        || s.effects.access.len() != s.domain.buffers.len() || s.effects.null_slot_protected.len()
        != s.domain.buffers.len() || s.numerics.output_tolerance.len() != s.domain.buffers.len()
        || s.math.outputs.len() != 1 {
        return None;
    }
    if s.domain.dims.len() > 64 || s.domain.scalars.len() > 64 {
        return None;
    }
    if !matches!(s.numerics.mode, Mode::ExactAlgebraic) || !valid_policies(s) {
        return None;
    }
    let out_def = &s.math.outputs[0];
    let out_buf = out_def.target;
    if (out_buf as usize) >= s.domain.buffers.len() {
        return None;
    }
    if !matches!(s.effects.access[out_buf as usize], Access::Out)
        || s.effects.null_slot_protected[out_buf as usize] {
        return None;
    }
    // Check every declared DimBound has a positive witness in [min, max] divisible by multiple_of.

    let mut dim_witnesses: Vec<u64> = Vec::with_capacity(s.domain.dims.len());
    let mut di: usize = 0;
    while di < s.domain.dims.len()
        invariant
            di <= s.domain.dims@.len() <= 64,
            dim_witnesses@.len() == di,
            forall|k: int|
                0 <= k < di ==> {
                    let d = #[trigger] s.domain.dims@[k];
                    let w = dim_witnesses@[k];
                    &&& d.multiple_of > 0 && 0 < d.min && d.min <= d.max <= u32::MAX
                    &&& d.min <= w <= d.max && (w as int) % (d.multiple_of as int) == 0
                },
        decreases s.domain.dims.len() - di,
    {
        let d = s.domain.dims[di];
        if d.multiple_of == 0 || d.min == 0 || d.min > d.max || d.max > u32::MAX as u64 {
            return None;
        }
        let w = first_multiple_u64(d.min, d.multiple_of)?;
        if w > d.max {
            return None;
        }
        dim_witnesses.push(w);
        di += 1;
    }

    // Check every declared ScalarDecl is a simple U32 scalar.
    let mut si: usize = 0;
    while si < s.domain.scalars.len()
        invariant
            si <= s.domain.scalars@.len() <= 64,
            forall|k: int|
                0 <= k < si ==> {
                    let sc = #[trigger] s.domain.scalars@[k];
                    &&& sc.dtype == Storage::U32 && sc.value_range is None && !sc.positive
                    &&& match sc.binds_dim {
                        Some(d) => (d as int) < s.domain.dims@.len(),
                        None => true,
                    }
                },
        decreases s.domain.scalars.len() - si,
    {
        let sc = &s.domain.scalars[si];
        if !matches!(sc.dtype, Storage::U32) || sc.value_range.is_some() || sc.positive {
            return None;
        }
        if let Some(d) = sc.binds_dim {
            if (d as usize) >= s.domain.dims.len() {
                return None;
            }
        }
        si += 1;
    }

    // Check all non-output buffers are valid `Access::In` buffers with positive shapes and valid ranges.
    let zero = CoreDy { m: 0, e: 0 };
    let mut bi: usize = 0;
    while bi < s.domain.buffers.len()
        invariant
            bi <= s.domain.buffers@.len(),
            zero == (CoreDy { m: 0, e: 0 }),
            s.effects.access@.len() == s.domain.buffers@.len(),
            s.effects.null_slot_protected@.len() == s.domain.buffers@.len(),
            dim_witnesses@.len() == s.domain.dims@.len(),
            forall|k: int|
                0 <= k < s.domain.dims@.len() ==> {
                    let d = #[trigger] s.domain.dims@[k];
                    let w = dim_witnesses@[k];
                    &&& d.multiple_of > 0 && 0 < d.min && d.min <= d.max <= u32::MAX
                    &&& d.min <= w <= d.max && (w as int) % (d.multiple_of as int) == 0
                },
            forall|k: int|
                0 <= k < bi ==> {
                    let b = #[trigger] s.domain.buffers@[k];
                    &&& matches!(
                        b.dtype,
                        Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                            | Storage::F16 | Storage::Bf16 | Storage::F32
                    )
                    &&& b.shape@.len() > 0 && b.elem_invariant is None
                    &&& !s.effects.null_slot_protected@[k]
                    &&& (k == out_buf as int || s.effects.access@[k] == Access::In)
                    &&& (k == out_buf as int ==> b.value_range is None)
                    &&& (match b.value_range {
                        Some(r) => real_dy(r.lo) <= 0real && 0real <= real_dy(r.hi),
                        None => true,
                    })
                    &&& (forall|ax: int|
                        0 <= ax < b.shape@.len() ==> match #[trigger] b.shape@[ax] {
                            Extent::Const { val } => 0 < val && val <= u32::MAX,
                            Extent::Dim { dim_id } => (dim_id as int) < s.domain.dims@.len()
                                && s.domain.dims@[dim_id as int].min > 0,
                            _ => false,
                        })
                },
        decreases s.domain.buffers.len() - bi,
    {
        let b = &s.domain.buffers[bi];
        if !matches!(
            b.dtype,
            Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                | Storage::F16 | Storage::Bf16 | Storage::F32
        ) {
            return None;
        }
        if b.shape.is_empty() || b.elem_invariant.is_some() || s.effects.null_slot_protected[bi] {
            return None;
        }
        if bi != out_buf as usize {
            if !matches!(s.effects.access[bi], Access::In) {
                return None;
            }
            if let Some(rng) = b.value_range {
                if !dy_le(rng.lo, zero) || !dy_le(zero, rng.hi) {
                    return None;
                }
                proof {
                    lemma_dy_to_rat_wf(rng.lo);
                    lemma_dy_to_rat_wf(rng.hi);
                    lemma_dy_to_rat_wf(zero);
                    lemma_dy_to_rat_def(rng.lo);
                    lemma_dy_to_rat_def(rng.hi);
                    lemma_dy_to_rat_def(zero);
                    lemma_rat_compare(dy_to_rat(rng.lo), dy_to_rat(zero));
                    lemma_rat_compare(dy_to_rat(zero), dy_to_rat(rng.hi));
                    lemma_dy_scale(zero);
                    assert(zero.m == 0 && zero.e == 0);
                    assert(real_dy(zero) == 0real) by (nonlinear_arith)
                        requires
                            real_dy(zero) == (zero.m as real) * two(zero.e as int),
                            zero.m == 0,
                    ;
                    assert(real_dy(rng.lo) <= 0real && 0real <= real_dy(rng.hi));
                }
            }
        } else if b.value_range.is_some() {
            return None;
        }
        let mut ax: usize = 0;
        while ax < b.shape.len()
            invariant
                ax <= b.shape@.len(),
                forall|j: int|
                    0 <= j < ax ==> match #[trigger] b.shape@[j] {
                        Extent::Const { val } => 0 < val && val <= u32::MAX,
                        Extent::Dim { dim_id } => (dim_id as int) < s.domain.dims@.len()
                            && s.domain.dims@[dim_id as int].min > 0,
                        _ => false,
                    },
            decreases b.shape.len() - ax,
        {
            match b.shape[ax] {
                Extent::Const { val } => {
                    if val == 0 || val > u32::MAX as u64 {
                        return None;
                    }
                },
                Extent::Dim { dim_id } => {
                    if (dim_id as usize) >= s.domain.dims.len()
                        || s.domain.dims[dim_id as usize].min == 0 {
                        return None;
                    }
                },
                _ => return None,
            }
            ax += 1;
        }
        bi += 1;
    }

    let resolved = match s.numerics.output_tolerance[out_buf as usize] {
        Some(p) => p,
        None => s.numerics.default_tolerance?,
    };
    let TolerancePolicy::Bounded { abs_tol, rel_tol, scale } = resolved else {
        return None;
    };
    if !dy_le(zero, abs_tol) || !dy_le(zero, rel_tol) {
        return None;
    }
    let bout = &s.domain.buffers[out_buf as usize];
    if !matches!(bout.dtype, Storage::Bf16 | Storage::F32) || bout.shape.len() < 2
        || bout.shape.len() > 8 {
        return None;
    }
    let rank = bout.shape.len();
    let b_rank = rank - 2;
    let mut batch_dims: Vec<DimSource> = Vec::with_capacity(b_rank);
    let mut j: usize = 0;
    while j < b_rank
        invariant
            j <= b_rank && b_rank + 2 == bout.shape@.len(),
            batch_dims@.len() == j,
            forall|k: int|
                0 <= k < j ==> (#[trigger] batch_dims@[k]).valid_in(s.domain.dims@)
                    && batch_dims@[k].matches_extent(bout.shape@[k]),
        decreases b_rank - j,
    {
        let d = extract_dim_source(&s.domain.dims, &bout.shape[j])?;
        batch_dims.push(d);
        j += 1;
    }
    let m_dim = extract_dim_source(&s.domain.dims, &bout.shape[b_rank])?;
    let n_dim = extract_dim_source(&s.domain.dims, &bout.shape[b_rank + 1])?;

    if !check_graph_ordered(&s.math.nodes) {
        return None;
    }
    // Peel optional constant-scale epilogue off `out_def.body`.

    let (red_id, epilogue, scale_lit_opt): (ValueId, EpilogueOp, Option<(ValueId, bool)>) =
        match node_get(&s.math.nodes, out_def.body) {
        Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs, rhs }) => {
            match (node_get(&s.math.nodes, *lhs), node_get(&s.math.nodes, *rhs)) {
                (Some(Expr::RealLit { real_val }), _) => {
                    (*rhs, EpilogueOp::Scale { factor: *real_val }, Some((*lhs, true)))
                },
                (_, Some(Expr::RealLit { real_val })) => {
                    (*lhs, EpilogueOp::Scale { factor: *real_val }, Some((*rhs, false)))
                },
                _ => return None,
            }
        },
        _ => (out_def.body, EpilogueOp::Identity, None),
    };

    // Match either `Expr::Fold` or `Expr::Reduce(Sum)` and discover `(lhs_buf, rhs_buf)` from the reads!
    let (red_kind, hi_id, mul_lhs, mul_rhs): (Ghost<RedKind>, ValueId, ValueId, ValueId) =
        match node_get(&s.math.nodes, red_id) {
        Some(Expr::Fold { init, lo, hi, step }) => {
            let Some(Expr::RealLit { real_val }) = node_get(&s.math.nodes, *init) else {
                return None;
            };
            if real_val.m != 0 {
                return None;
            }
            if !matches!(node_get(&s.math.nodes, *lo), Some(Expr::IntLit { int_val: 0 })) {
                return None;
            }
            let Some(Expr::Binary { binary_op: BinaryOp::Add, lhs: acc_id, rhs: mul_id }) =
                node_get(&s.math.nodes, *step) else {
                return None;
            };
            if !matches!(node_get(&s.math.nodes, *acc_id), Some(Expr::Local { depth: 1 })) {
                return None;
            }
            let Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_r, rhs: b_r }) = node_get(
                &s.math.nodes,
                *mul_id,
            ) else {
                return None;
            };
            (Ghost(RedKind::Fold { init: *init, lo: *lo, hi: *hi, step: *step }), *hi, *a_r, *b_r)
        },
        Some(Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body }) => {
            if !matches!(node_get(&s.math.nodes, *lo), Some(Expr::IntLit { int_val: 0 })) {
                return None;
            }
            let Some(Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_r, rhs: b_r }) = node_get(
                &s.math.nodes,
                *body,
            ) else {
                return None;
            };
            (Ghost(RedKind::Reduce { lo: *lo, hi: *hi, body: *body }), *hi, *a_r, *b_r)
        },
        _ => return None,
    };

    let Some(Expr::Read { buf: lhs_buf_val, .. }) = node_get(&s.math.nodes, mul_lhs) else {
        return None;
    };
    let Some(Expr::Read { buf: rhs_buf_val, .. }) = node_get(&s.math.nodes, mul_rhs) else {
        return None;
    };
    let lhs_buf = *lhs_buf_val;
    let rhs_buf = *rhs_buf_val;
    if (lhs_buf as usize) >= s.domain.buffers.len() || (rhs_buf as usize) >= s.domain.buffers.len()
        || lhs_buf == rhs_buf || lhs_buf == out_buf || rhs_buf == out_buf {
        return None;
    }
    let blhs = &s.domain.buffers[lhs_buf as usize];
    let brhs = &s.domain.buffers[rhs_buf as usize];
    if !matches!(blhs.dtype, Storage::Bf16) || !matches!(brhs.dtype, Storage::Bf16)
        || blhs.shape.len() != rank || brhs.shape.len() != rank {
        return None;
    }
    // Verify LHS/RHS shapes match `[batch_dims.., m_dim, k_dim]` and `[batch_dims.., n_dim, k_dim]`.

    let mut k_idx_j: usize = 0;
    while k_idx_j < b_rank
        invariant
            k_idx_j <= b_rank && b_rank + 2 == rank,
            batch_dims@.len() == b_rank,
            blhs.shape@.len() == rank && brhs.shape@.len() == rank,
            forall|k: int| 0 <= k < b_rank ==> (#[trigger] batch_dims@[k]).valid_in(s.domain.dims@),
            forall|k: int|
                0 <= k < k_idx_j ==> (#[trigger] batch_dims@[k]).matches_extent(blhs.shape@[k])
                    && batch_dims@[k].matches_extent(brhs.shape@[k]),
        decreases b_rank - k_idx_j,
    {
        let dl = extract_dim_source(&s.domain.dims, &blhs.shape[k_idx_j])?;
        let dr = extract_dim_source(&s.domain.dims, &brhs.shape[k_idx_j])?;
        if !dim_source_eq(dl, batch_dims[k_idx_j]) || !dim_source_eq(dr, batch_dims[k_idx_j]) {
            return None;
        }
        k_idx_j += 1;
    }
    let m_lhs = extract_dim_source(&s.domain.dims, &blhs.shape[b_rank])?;
    let k_dim = extract_dim_source(&s.domain.dims, &blhs.shape[b_rank + 1])?;
    let n_rhs = extract_dim_source(&s.domain.dims, &brhs.shape[b_rank])?;
    let k_rhs = extract_dim_source(&s.domain.dims, &brhs.shape[b_rank + 1])?;
    if !dim_source_eq(m_lhs, m_dim) || !dim_source_eq(n_rhs, n_dim) || !dim_source_eq(
        k_rhs,
        k_dim,
    ) {
        return None;
    }
    let bound_lhs = check_symmetric_range(blhs.value_range)?;
    let bound_rhs = check_symmetric_range(brhs.value_range)?;

    // Build `(lhs_dims, lhs_axes)` and `(rhs_dims, rhs_axes)` and verify the read ASTs and `hi`.
    let mut lhs_dims: Vec<DimSource> = Vec::with_capacity(b_rank + 1);
    let mut rhs_dims: Vec<DimSource> = Vec::with_capacity(b_rank + 1);
    let mut lhs_axes: Vec<u32> = Vec::with_capacity(b_rank + 1);
    let mut rhs_axes: Vec<u32> = Vec::with_capacity(b_rank + 1);
    let mut a_j: usize = 0;
    while a_j < b_rank
        invariant
            a_j <= b_rank && b_rank == batch_dims@.len() && b_rank <= 6,
            lhs_dims@.len() == a_j && rhs_dims@.len() == a_j,
            lhs_axes@.len() == a_j && rhs_axes@.len() == a_j,
            forall|k: int|
                0 <= k < a_j ==> lhs_dims@[k] == batch_dims@[k] && rhs_dims@[k] == batch_dims@[k]
                    && lhs_axes@[k] == k as u32 && rhs_axes@[k] == k as u32,
        decreases b_rank - a_j,
    {
        lhs_dims.push(batch_dims[a_j]);
        rhs_dims.push(batch_dims[a_j]);
        lhs_axes.push(a_j as u32);
        rhs_axes.push(a_j as u32);
        a_j += 1;
    }
    lhs_dims.push(m_dim);
    rhs_dims.push(n_dim);
    lhs_axes.push(b_rank as u32);
    rhs_axes.push((b_rank + 1) as u32);

    let hi_ok = check_dim_expr(&s.math.nodes, hi_id, k_dim)
        || matches!(node_get(&s.math.nodes, hi_id), Some(Expr::Length { buf, axis }) if *buf == lhs_buf && *axis == (b_rank + 1) as u32);
    if !hi_ok {
        return None;
    }
    if !check_contraction_read(&s.math.nodes, mul_lhs, lhs_buf, &lhs_dims, &lhs_axes, k_dim)
        || !check_contraction_read(&s.math.nodes, mul_rhs, rhs_buf, &rhs_dims, &rhs_axes, k_dim) {
        return None;
    }
    let cs = ContractionSpec {
        lhs_buf,
        rhs_buf,
        out_buf,
        batch_dims,
        m_dim,
        n_dim,
        k_dim,
        out_dtype: bout.dtype,
        bound_lhs,
        bound_rhs,
        epilogue,
        abs_tol,
        rel_tol,
        scale,
    };
    proof {
        assert(lhs_dims@ =~= cs.batch_dims@.push(m_dim));
        assert(rhs_dims@ =~= cs.batch_dims@.push(n_dim));
        lemma_dy_to_rat_wf(zero);
        lemma_dy_to_rat_wf(abs_tol);
        lemma_dy_to_rat_wf(rel_tol);
        lemma_dy_to_rat_def(zero);
        lemma_dy_to_rat_def(abs_tol);
        lemma_dy_to_rat_def(rel_tol);
        lemma_rat_compare(dy_to_rat(zero), dy_to_rat(abs_tol));
        lemma_rat_compare(dy_to_rat(zero), dy_to_rat(rel_tol));
        lemma_dy_scale(zero);
        assert((0 as real) * two(0) == 0real) by (nonlinear_arith);
        match red_kind@ {
            RedKind::Fold { init, .. } => {
                match node_at(s.math.nodes@, init) {
                    Some(Expr::RealLit { real_val }) => {
                        lemma_dy_scale(real_val);
                        assert((0 as real) * two(real_val.e as int) == 0real) by (nonlinear_arith);
                    },
                    _ => {},
                }
            },
            RedKind::Reduce { .. } => {},
        }
        lemma_contraction_spec_valid(
            s,
            &cs,
            dim_witnesses@,
            lhs_dims@,
            rhs_dims@,
            lhs_axes@,
            rhs_axes@,
            red_id,
            red_kind@,
            mul_lhs,
            mul_rhs,
            scale_lit_opt,
        );
    }
    Some(cs)
}

proof fn lemma_contraction_spec_valid(
    s: &OpSpec,
    cs: &ContractionSpec,
    dim_witnesses: Seq<u64>,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    red_id: ValueId,
    red_kind: RedKind,
    a_read: ValueId,
    b_read: ValueId,
    scale_lit_opt: Option<(ValueId, bool)>,
)
    requires
        s.domain.buffers@.len() >= 3 && s.domain.constraints@.len() == 0,
        s.effects.access@.len() == s.domain.buffers@.len(),
        s.effects.null_slot_protected@.len() == s.domain.buffers@.len(),
        s.numerics.output_tolerance@.len() == s.domain.buffers@.len(),
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == cs.out_buf,
        s.numerics.mode == Mode::ExactAlgebraic && numerics_well_formed(s),
        graph_ordered(s.math.nodes@),
        (cs.lhs_buf as int) < s.domain.buffers@.len() && (cs.rhs_buf as int)
            < s.domain.buffers@.len() && (cs.out_buf as int) < s.domain.buffers@.len(),
        cs.lhs_buf != cs.rhs_buf && cs.lhs_buf != cs.out_buf && cs.rhs_buf != cs.out_buf,
        s.effects.access@[cs.out_buf as int] == Access::Out,
        s.domain.buffers@[cs.lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[cs.rhs_buf as int].dtype == Storage::Bf16,
        (cs.out_dtype is Bf16 || cs.out_dtype is F32) && s.domain.buffers@[cs.out_buf as int].dtype
            == cs.out_dtype,
        dim_witnesses.len() == s.domain.dims@.len(),
        s.domain.dims@.len() <= 64 && s.domain.scalars@.len() <= 64 && s.domain.buffers@.len()
            <= 64,
        forall|k: int|
            0 <= k < s.domain.dims@.len() ==> {
                let d = #[trigger] s.domain.dims@[k];
                let w = dim_witnesses[k];
                &&& d.multiple_of > 0 && 0 < d.min && d.min <= d.max <= u32::MAX
                &&& d.min <= w <= d.max && (w as int) % (d.multiple_of as int) == 0
            },
        forall|k: int|
            0 <= k < s.domain.scalars@.len() ==> {
                let sc = #[trigger] s.domain.scalars@[k];
                &&& sc.dtype == Storage::U32 && sc.value_range is None && !sc.positive
                &&& match sc.binds_dim {
                    Some(d) => (d as int) < s.domain.dims@.len(),
                    None => true,
                }
            },
        forall|k: int|
            0 <= k < s.domain.buffers@.len() ==> {
                let b = #[trigger] s.domain.buffers@[k];
                &&& matches!(
                    b.dtype,
                    Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
                        | Storage::F16 | Storage::Bf16 | Storage::F32
                )
                &&& b.shape@.len() > 0 && b.elem_invariant is None
                &&& !s.effects.null_slot_protected@[k]
                &&& (k == cs.out_buf as int || s.effects.access@[k] == Access::In)
                &&& (k == cs.out_buf as int ==> b.value_range is None)
                &&& (match b.value_range {
                    Some(r) => real_dy(r.lo) <= 0real && 0real <= real_dy(r.hi),
                    None => true,
                })
                &&& (forall|ax: int|
                    0 <= ax < b.shape@.len() ==> match #[trigger] b.shape@[ax] {
                        Extent::Const { val } => 0 < val && val <= u32::MAX,
                        Extent::Dim { dim_id } => (dim_id as int) < s.domain.dims@.len()
                            && s.domain.dims@[dim_id as int].min > 0,
                        _ => false,
                    })
            },
        s.domain.buffers@[cs.lhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.rhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.out_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        cs.batch_dims@.len() <= 6,
        lhs_dims == cs.batch_dims@.push(cs.m_dim),
        rhs_dims == cs.batch_dims@.push(cs.n_dim),
        lhs_axes.len() == cs.batch_dims@.len() + 1 && rhs_axes.len() == cs.batch_dims@.len() + 1,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[cs.batch_dims@.len() as int] == cs.batch_dims@.len() as u32,
        rhs_axes[cs.batch_dims@.len() as int] == (cs.batch_dims@.len() + 1) as u32,
        forall|j: int|
            0 <= j < cs.batch_dims@.len() ==> {
                let d = #[trigger] cs.batch_dims@[j];
                &&& d.valid_in(s.domain.dims@)
                &&& d.matches_extent(s.domain.buffers@[cs.lhs_buf as int].shape@[j])
                &&& d.matches_extent(s.domain.buffers@[cs.rhs_buf as int].shape@[j])
                &&& d.matches_extent(s.domain.buffers@[cs.out_buf as int].shape@[j])
            },
        cs.m_dim.valid_in(s.domain.dims@) && cs.n_dim.valid_in(s.domain.dims@) && cs.k_dim.valid_in(
            s.domain.dims@,
        ),
        cs.m_dim.matches_extent(
            s.domain.buffers@[cs.lhs_buf as int].shape@[cs.batch_dims@.len() as int],
        ),
        cs.k_dim.matches_extent(
            s.domain.buffers@[cs.lhs_buf as int].shape@[(cs.batch_dims@.len() + 1) as int],
        ),
        cs.n_dim.matches_extent(
            s.domain.buffers@[cs.rhs_buf as int].shape@[cs.batch_dims@.len() as int],
        ),
        cs.k_dim.matches_extent(
            s.domain.buffers@[cs.rhs_buf as int].shape@[(cs.batch_dims@.len() + 1) as int],
        ),
        cs.m_dim.matches_extent(
            s.domain.buffers@[cs.out_buf as int].shape@[cs.batch_dims@.len() as int],
        ),
        cs.n_dim.matches_extent(
            s.domain.buffers@[cs.out_buf as int].shape@[(cs.batch_dims@.len() + 1) as int],
        ),
        resolved_policy(s, cs.out_buf as int) == Some(
            TolerancePolicy::Bounded { abs_tol: cs.abs_tol, rel_tol: cs.rel_tol, scale: cs.scale },
        ),
        real_dy(cs.abs_tol) >= 0real && real_dy(cs.rel_tol) >= 0real,
        real_dy(cs.bound_lhs) >= 0real && real_dy(cs.bound_rhs) >= 0real,
        s.domain.buffers@[cs.lhs_buf as int].value_range is Some,
        s.domain.buffers@[cs.rhs_buf as int].value_range is Some,
        forall|x: real|
            real_dy(s.domain.buffers@[cs.lhs_buf as int].value_range->Some_0.lo) <= x && x
                <= real_dy(s.domain.buffers@[cs.lhs_buf as int].value_range->Some_0.hi) ==> abs(x)
                <= real_dy(cs.bound_lhs),
        forall|x: real|
            real_dy(s.domain.buffers@[cs.rhs_buf as int].value_range->Some_0.lo) <= x && x
                <= real_dy(s.domain.buffers@[cs.rhs_buf as int].value_range->Some_0.hi) ==> abs(x)
                <= real_dy(cs.bound_rhs),
        contraction_read_matches(s.math.nodes@, a_read, cs.lhs_buf, lhs_dims, lhs_axes, cs.k_dim),
        contraction_read_matches(s.math.nodes@, b_read, cs.rhs_buf, rhs_dims, rhs_axes, cs.k_dim),
        match red_kind {
            RedKind::Fold { init, lo, hi, step } => {
                &&& node_at(s.math.nodes@, red_id) == Some(Expr::Fold { init, lo, hi, step })
                &&& match node_at(s.math.nodes@, init) {
                    Some(Expr::RealLit { real_val }) => real_dy(real_val) == 0real,
                    _ => false,
                }
                &&& node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& (dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi)
                    == Some(Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 }))
                &&& match node_at(s.math.nodes@, step) {
                    Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                        &&& node_at(s.math.nodes@, lhs) == Some(Expr::Local { depth: 1 })
                        &&& node_at(s.math.nodes@, rhs) == Some(
                            Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                        )
                    },
                    _ => false,
                }
            },
            RedKind::Reduce { lo, hi, body } => {
                &&& node_at(s.math.nodes@, red_id) == Some(
                    Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body },
                )
                &&& node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& (dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi)
                    == Some(Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 }))
                &&& node_at(s.math.nodes@, body) == Some(
                    Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                )
            },
        },
        match (cs.epilogue, scale_lit_opt) {
            (EpilogueOp::Identity, None) => s.math.outputs@[0].body == red_id,
            (EpilogueOp::Scale { factor }, Some((lit_id, lit_on_left))) => {
                &&& node_at(s.math.nodes@, lit_id) == Some(Expr::RealLit { real_val: factor })
                &&& node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(
                    Expr::Binary {
                        binary_op: BinaryOp::Mul,
                        lhs: if lit_on_left {
                            lit_id
                        } else {
                            red_id
                        },
                        rhs: if lit_on_left {
                            red_id
                        } else {
                            lit_id
                        },
                    },
                )
            },
            _ => false,
        },
    ensures
        cs.valid(s),
{
    hide(eval_node);
    hide(eval_steps);
    assert(domain_well_formed(s));
    assert(effects_well_formed(s));
    let r = cs.batch_dims@.len();

    // Construct concrete witness InputState for `input_domain_nonempty(s)` and `math_well_formed(s)`.
    let witness_dims = |id: u32|
        if (id as int) < dim_witnesses.len() {
            dim_witnesses[id as int] as int
        } else {
            0int
        };
    let witness_scalars = |sid: u32|
        if (sid as int) < s.domain.scalars@.len() {
            match s.domain.scalars@[sid as int].binds_dim {
                Some(d) => witness_dims(d),
                None => 0int,
            }
        } else {
            0int
        };
    let winp = InputState {
        dims: witness_dims,
        scalar_bits: witness_scalars,
        tensors: |bid: u32|
            if (bid as int) < s.domain.buffers@.len() {
                bit_tensor(
                    shape(s.domain.buffers@[bid as int].shape@, witness_dims),
                    true,
                    |_: Shape| 0int,
                )
            } else {
                bit_tensor(Seq::empty(), false, |_: Shape| 0int)
            },
    };
    assert(domain_assumptions(s, &winp)) by {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::U32.bits() == 32 && pow2(32) == 4294967296) by (compute_only);
        assert forall|sid: int| 0 <= sid < s.domain.scalars@.len() implies scalar_input_ok(
            s,
            &winp,
            sid,
        ) by {
            let sc = s.domain.scalars@[sid];
            match sc.binds_dim {
                Some(d) => {
                    let _dd = s.domain.dims@[d as int];
                    assert(0 <= dim_witnesses[d as int] <= u32::MAX);
                },
                None => {},
            }
            let bits = (winp.scalar_bits)(sid as u32);
            assert(0 <= bits < 4294967296);
            assert(Storage::U32.finite(bits));
            assert(Storage::U32.decode(bits) == bits as real);
        }
        assert forall|bid: int| 0 <= bid < s.domain.buffers@.len() implies buffer_input_ok(
            s,
            &winp,
            bid,
        ) by {
            let b = s.domain.buffers@[bid];
            lemma_zero_input_ok(b.dtype, b.value_range);
        }
    }
    let wbsh = eval_dims(cs.batch_dims@, &winp);
    let wm = cs.m_dim.eval(&winp);
    let wn = cs.n_dim.eval(&winp);
    let wk = cs.k_dim.eval(&winp);
    let wp = Seq::new(r + 2, |_: int| 0int);
    assert(buffer_shape(s, &winp, cs.lhs_buf as int) =~= eval_dims(lhs_dims, &winp).push(wk));
    assert(buffer_shape(s, &winp, cs.rhs_buf as int) =~= eval_dims(rhs_dims, &winp).push(wk));
    assert(inside(wbsh.push(wm).push(wn), wp));
    lemma_contraction_output_eval(
        s,
        &winp,
        cs,
        lhs_dims,
        rhs_dims,
        lhs_axes,
        rhs_axes,
        red_id,
        red_kind,
        a_read,
        b_read,
        scale_lit_opt,
        wp,
    );
    assert(math_well_formed(s)) by {
        assert(s.math.outputs@[0].target == cs.out_buf);
        assert forall|bid: int|
            0 <= bid < s.domain.buffers@.len() implies match #[trigger] access_at(s, bid) {
            Some(Access::Out) | Some(Access::InOut) => exists|oi: int|
                0 <= oi < s.math.outputs@.len() && s.math.outputs@[oi].target == bid,
            Some(Access::In) => true,
            None => false,
        } by {
            if bid == cs.out_buf as int {
                assert(0 <= 0int < s.math.outputs@.len() && s.math.outputs@[0].target == bid);
            } else {
                let _b = s.domain.buffers@[bid];
                assert(s.effects.access@[bid] == Access::In);
            }
        }
    }
    assert(well_formed(s));
    assert(constraints_hold(s, &winp));
    assert(input_domain_nonempty(s));
    assert(constraints_defined(s));

    // Prove outputs_defined and exact evaluation for every valid input.
    assert forall|inp: InputState| #[trigger]
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies {
        let bsh = eval_dims(cs.batch_dims@, &inp);
        let m = cs.m_dim.eval(&inp);
        let n = cs.n_dim.eval(&inp);
        let k = cs.k_dim.eval(&inp);
        &&& outputs_defined(s, &inp)
        &&& buffer_shape(s, &inp, cs.lhs_buf as int) == bsh.push(m).push(k)
        &&& buffer_shape(s, &inp, cs.rhs_buf as int) == bsh.push(n).push(k)
        &&& buffer_shape(s, &inp, cs.out_buf as int) == bsh.push(m).push(n)
        &&& cs.m_dim.min_val() as int <= m <= cs.m_dim.max_val() as int
        &&& m % (cs.m_dim.multiple() as int) == 0
        &&& cs.n_dim.min_val() as int <= n <= cs.n_dim.max_val() as int
        &&& n % (cs.n_dim.multiple() as int) == 0
        &&& cs.k_dim.min_val() as int <= k <= cs.k_dim.max_val() as int
        &&& k % (cs.k_dim.multiple() as int) == 0
        &&& (forall|j: int|
            0 <= j < r ==> cs.batch_dims@[j].min_val() as int <= (#[trigger] bsh[j])
                <= cs.batch_dims@[j].max_val() as int && bsh[j] % (
            cs.batch_dims@[j].multiple() as int) == 0)
        &&& (forall|coord_v: Shape|
            inside(bsh.push(m).push(k), coord_v) ==> {
                let bits = #[trigger] tensor_bits(&inp, cs.lhs_buf as int, coord_v);
                Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(
                    cs.bound_lhs,
                )
            })
        &&& (forall|coord_v: Shape|
            inside(bsh.push(n).push(k), coord_v) ==> {
                let bits = #[trigger] tensor_bits(&inp, cs.rhs_buf as int, coord_v);
                Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(
                    cs.bound_rhs,
                )
            })
        &&& (forall|p: Shape|
            inside(bsh.push(m).push(n), p) ==> {
                let ev = #[trigger] out_expr_eval(s, &inp, p);
                let batch = p.subrange(0, r as int);
                let row = p[r as int];
                let col = p[(r + 1) as int];
                let raw = contraction_exact_real(
                    &inp,
                    cs.lhs_buf as int,
                    cs.rhs_buf as int,
                    batch,
                    row,
                    col,
                    k as nat,
                );
                ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && ev->Real_0.x
                    == cs.epilogue.apply_real(raw)
            })
    } by {
        lemma_contraction_domain_eval(
            s,
            &inp,
            cs,
            lhs_dims,
            rhs_dims,
            lhs_axes,
            rhs_axes,
            red_id,
            red_kind,
            a_read,
            b_read,
            scale_lit_opt,
        );
    }
    assert(formula_defined(s));
    assert(spec_valid(s));
    let _bl = s.domain.buffers@[cs.lhs_buf as int];
    let _br = s.domain.buffers@[cs.rhs_buf as int];
    assert forall|bid: int| 0 <= bid < s.domain.buffers@.len() && bid != cs.out_buf as int implies (
    #[trigger] s.effects.access@[bid]) == Access::In by {
        let _b = s.domain.buffers@[bid];
    }
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
        let bsh = eval_dims(cs.batch_dims@, &inp);
        let m = cs.m_dim.eval(&inp);
        let n = cs.n_dim.eval(&inp);
        let k = cs.k_dim.eval(&inp);
        &&& buffer_shape(s, &inp, cs.lhs_buf as int) == bsh.push(m).push(k)
        &&& buffer_shape(s, &inp, cs.rhs_buf as int) == bsh.push(n).push(k)
        &&& buffer_shape(s, &inp, cs.out_buf as int) == bsh.push(m).push(n)
    } by {
        assert(domain_assumptions(s, &inp) && constraints_hold(s, &inp));
    }
}

proof fn lemma_contraction_domain_eval(
    s: &OpSpec,
    inp: &InputState,
    cs: &ContractionSpec,
    lhs_dims: Seq<DimSource>,
    rhs_dims: Seq<DimSource>,
    lhs_axes: Seq<u32>,
    rhs_axes: Seq<u32>,
    red_id: ValueId,
    red_kind: RedKind,
    a_read: ValueId,
    b_read: ValueId,
    scale_lit_opt: Option<(ValueId, bool)>,
)
    requires
        domain_assumptions(s, inp) && constraints_hold(s, inp),
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == cs.out_buf,
        graph_ordered(s.math.nodes@),
        (cs.lhs_buf as int) < s.domain.buffers@.len() && (cs.rhs_buf as int)
            < s.domain.buffers@.len() && (cs.out_buf as int) < s.domain.buffers@.len(),
        readable_buffer(s, cs.lhs_buf as int) && readable_buffer(s, cs.rhs_buf as int),
        s.domain.buffers@[cs.lhs_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[cs.rhs_buf as int].dtype == Storage::Bf16,
        (cs.out_dtype is Bf16 || cs.out_dtype is F32) && s.domain.buffers@[cs.out_buf as int].dtype
            == cs.out_dtype,
        s.domain.buffers@[cs.lhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.rhs_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        s.domain.buffers@[cs.out_buf as int].shape@.len() == cs.batch_dims@.len() + 2,
        cs.batch_dims@.len() <= 6,
        lhs_dims == cs.batch_dims@.push(cs.m_dim),
        rhs_dims == cs.batch_dims@.push(cs.n_dim),
        lhs_axes.len() == cs.batch_dims@.len() + 1 && rhs_axes.len() == cs.batch_dims@.len() + 1,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] lhs_axes[j]) == j as u32,
        forall|j: int| 0 <= j < cs.batch_dims@.len() ==> (#[trigger] rhs_axes[j]) == j as u32,
        lhs_axes[cs.batch_dims@.len() as int] == cs.batch_dims@.len() as u32,
        rhs_axes[cs.batch_dims@.len() as int] == (cs.batch_dims@.len() + 1) as u32,
        forall|j: int|
            0 <= j < cs.batch_dims@.len() ==> {
                let d = #[trigger] cs.batch_dims@[j];
                &&& d.valid_in(s.domain.dims@)
                &&& d.matches_extent(s.domain.buffers@[cs.lhs_buf as int].shape@[j])
                &&& d.matches_extent(s.domain.buffers@[cs.rhs_buf as int].shape@[j])
                &&& d.matches_extent(s.domain.buffers@[cs.out_buf as int].shape@[j])
            },
        cs.m_dim.valid_in(s.domain.dims@) && cs.n_dim.valid_in(s.domain.dims@) && cs.k_dim.valid_in(
            s.domain.dims@,
        ),
        cs.m_dim.matches_extent(
            s.domain.buffers@[cs.lhs_buf as int].shape@[cs.batch_dims@.len() as int],
        ),
        cs.k_dim.matches_extent(
            s.domain.buffers@[cs.lhs_buf as int].shape@[(cs.batch_dims@.len() + 1) as int],
        ),
        cs.n_dim.matches_extent(
            s.domain.buffers@[cs.rhs_buf as int].shape@[cs.batch_dims@.len() as int],
        ),
        cs.k_dim.matches_extent(
            s.domain.buffers@[cs.rhs_buf as int].shape@[(cs.batch_dims@.len() + 1) as int],
        ),
        cs.m_dim.matches_extent(
            s.domain.buffers@[cs.out_buf as int].shape@[cs.batch_dims@.len() as int],
        ),
        cs.n_dim.matches_extent(
            s.domain.buffers@[cs.out_buf as int].shape@[(cs.batch_dims@.len() + 1) as int],
        ),
        s.domain.buffers@[cs.lhs_buf as int].value_range is Some,
        s.domain.buffers@[cs.rhs_buf as int].value_range is Some,
        forall|x: real|
            real_dy(s.domain.buffers@[cs.lhs_buf as int].value_range->Some_0.lo) <= x && x
                <= real_dy(s.domain.buffers@[cs.lhs_buf as int].value_range->Some_0.hi) ==> abs(x)
                <= real_dy(cs.bound_lhs),
        forall|x: real|
            real_dy(s.domain.buffers@[cs.rhs_buf as int].value_range->Some_0.lo) <= x && x
                <= real_dy(s.domain.buffers@[cs.rhs_buf as int].value_range->Some_0.hi) ==> abs(x)
                <= real_dy(cs.bound_rhs),
        contraction_read_matches(s.math.nodes@, a_read, cs.lhs_buf, lhs_dims, lhs_axes, cs.k_dim),
        contraction_read_matches(s.math.nodes@, b_read, cs.rhs_buf, rhs_dims, rhs_axes, cs.k_dim),
        match red_kind {
            RedKind::Fold { init, lo, hi, step } => {
                &&& node_at(s.math.nodes@, red_id) == Some(Expr::Fold { init, lo, hi, step })
                &&& match node_at(s.math.nodes@, init) {
                    Some(Expr::RealLit { real_val }) => real_dy(real_val) == 0real,
                    _ => false,
                }
                &&& node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& (dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi)
                    == Some(Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 }))
                &&& match node_at(s.math.nodes@, step) {
                    Some(Expr::Binary { binary_op: BinaryOp::Add, lhs, rhs }) => {
                        &&& node_at(s.math.nodes@, lhs) == Some(Expr::Local { depth: 1 })
                        &&& node_at(s.math.nodes@, rhs) == Some(
                            Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                        )
                    },
                    _ => false,
                }
            },
            RedKind::Reduce { lo, hi, body } => {
                &&& node_at(s.math.nodes@, red_id) == Some(
                    Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body },
                )
                &&& node_at(s.math.nodes@, lo) == Some(Expr::IntLit { int_val: 0 })
                &&& (dim_expr_matches(s.math.nodes@, hi, cs.k_dim) || node_at(s.math.nodes@, hi)
                    == Some(Expr::Length { buf: cs.lhs_buf, axis: lhs_dims.len() as u32 }))
                &&& node_at(s.math.nodes@, body) == Some(
                    Expr::Binary { binary_op: BinaryOp::Mul, lhs: a_read, rhs: b_read },
                )
            },
        },
        match (cs.epilogue, scale_lit_opt) {
            (EpilogueOp::Identity, None) => s.math.outputs@[0].body == red_id,
            (EpilogueOp::Scale { factor }, Some((lit_id, lit_on_left))) => {
                &&& node_at(s.math.nodes@, lit_id) == Some(Expr::RealLit { real_val: factor })
                &&& node_at(s.math.nodes@, s.math.outputs@[0].body) == Some(
                    Expr::Binary {
                        binary_op: BinaryOp::Mul,
                        lhs: if lit_on_left {
                            lit_id
                        } else {
                            red_id
                        },
                        rhs: if lit_on_left {
                            red_id
                        } else {
                            lit_id
                        },
                    },
                )
            },
            _ => false,
        },
    ensures
        ({
            let r = cs.batch_dims@.len();
            let bsh = eval_dims(cs.batch_dims@, inp);
            let m = cs.m_dim.eval(inp);
            let n = cs.n_dim.eval(inp);
            let k = cs.k_dim.eval(inp);
            &&& outputs_defined(s, inp)
            &&& buffer_shape(s, inp, cs.lhs_buf as int) == bsh.push(m).push(k)
            &&& buffer_shape(s, inp, cs.rhs_buf as int) == bsh.push(n).push(k)
            &&& buffer_shape(s, inp, cs.out_buf as int) == bsh.push(m).push(n)
            &&& cs.m_dim.min_val() as int <= m <= cs.m_dim.max_val() as int
            &&& m % (cs.m_dim.multiple() as int) == 0
            &&& cs.n_dim.min_val() as int <= n <= cs.n_dim.max_val() as int
            &&& n % (cs.n_dim.multiple() as int) == 0
            &&& cs.k_dim.min_val() as int <= k <= cs.k_dim.max_val() as int
            &&& k % (cs.k_dim.multiple() as int) == 0
            &&& (forall|j: int|
                0 <= j < r ==> cs.batch_dims@[j].min_val() as int <= (#[trigger] bsh[j])
                    <= cs.batch_dims@[j].max_val() as int && bsh[j] % (
                cs.batch_dims@[j].multiple() as int) == 0)
            &&& (forall|coord_v: Shape|
                inside(bsh.push(m).push(k), coord_v) ==> {
                    let bits = #[trigger] tensor_bits(inp, cs.lhs_buf as int, coord_v);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(
                        cs.bound_lhs,
                    )
                })
            &&& (forall|coord_v: Shape|
                inside(bsh.push(n).push(k), coord_v) ==> {
                    let bits = #[trigger] tensor_bits(inp, cs.rhs_buf as int, coord_v);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= real_dy(
                        cs.bound_rhs,
                    )
                })
            &&& (forall|p: Shape|
                inside(bsh.push(m).push(n), p) ==> {
                    let ev = #[trigger] out_expr_eval(s, inp, p);
                    let batch = p.subrange(0, r as int);
                    let row = p[r as int];
                    let col = p[(r + 1) as int];
                    let raw = contraction_exact_real(
                        inp,
                        cs.lhs_buf as int,
                        cs.rhs_buf as int,
                        batch,
                        row,
                        col,
                        k as nat,
                    );
                    ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && ev->Real_0.x
                        == cs.epilogue.apply_real(raw)
                })
        }),
{
    hide(eval_node);
    hide(eval_steps);
    let r = cs.batch_dims@.len();
    let bsh = eval_dims(cs.batch_dims@, inp);
    let m = cs.m_dim.eval(inp);
    let n = cs.n_dim.eval(inp);
    let k = cs.k_dim.eval(inp);
    match cs.m_dim {
        DimSource::Const(v) => {
            lemma_mod_self_0(v as int);
        },
        DimSource::Sym { dim_id, .. } => {
            assert(dim_assignment_ok(s, inp, dim_id as int));
        },
    }
    match cs.n_dim {
        DimSource::Const(v) => {
            lemma_mod_self_0(v as int);
        },
        DimSource::Sym { dim_id, .. } => {
            assert(dim_assignment_ok(s, inp, dim_id as int));
        },
    }
    match cs.k_dim {
        DimSource::Const(v) => {
            lemma_mod_self_0(v as int);
        },
        DimSource::Sym { dim_id, .. } => {
            assert(dim_assignment_ok(s, inp, dim_id as int));
        },
    }
    assert forall|j: int| 0 <= j < r implies cs.batch_dims@[j].min_val() as int <= (
    #[trigger] bsh[j]) <= cs.batch_dims@[j].max_val() as int && bsh[j] % (
    cs.batch_dims@[j].multiple() as int) == 0 by {
        match cs.batch_dims@[j] {
            DimSource::Const(v) => {
                lemma_mod_self_0(v as int);
            },
            DimSource::Sym { dim_id, .. } => {
                assert(dim_assignment_ok(s, inp, dim_id as int));
            },
        }
    }
    assert(buffer_shape(s, inp, cs.lhs_buf as int) =~= bsh.push(m).push(k));
    assert(buffer_shape(s, inp, cs.rhs_buf as int) =~= bsh.push(n).push(k));
    assert(buffer_shape(s, inp, cs.out_buf as int) =~= bsh.push(m).push(n));
    assert(eval_dims(lhs_dims, inp).push(k) =~= bsh.push(m).push(k));
    assert(eval_dims(rhs_dims, inp).push(k) =~= bsh.push(n).push(k));
    assert(buffer_input_ok(s, inp, cs.lhs_buf as int));
    assert(buffer_input_ok(s, inp, cs.rhs_buf as int));
    assert forall|p: Shape| inside(bsh.push(m).push(n), p) implies {
        let ev = #[trigger] out_expr_eval(s, inp, p);
        let batch = p.subrange(0, r as int);
        let row = p[r as int];
        let col = p[(r + 1) as int];
        let raw = contraction_exact_real(
            inp,
            cs.lhs_buf as int,
            cs.rhs_buf as int,
            batch,
            row,
            col,
            k as nat,
        );
        ev is Real && ev->Real_0.valid && ev->Real_0.mag >= 0real && abs(ev->Real_0.x)
            <= ev->Real_0.mag && ev->Real_0.x == cs.epilogue.apply_real(raw)
    } by {
        lemma_contraction_output_eval(
            s,
            inp,
            cs,
            lhs_dims,
            rhs_dims,
            lhs_axes,
            rhs_axes,
            red_id,
            red_kind,
            a_read,
            b_read,
            scale_lit_opt,
            p,
        );
    }
    assert(outputs_defined(s, inp)) by {
        assert forall|p: Shape| #[trigger]
            inside(buffer_shape(s, inp, cs.out_buf as int), p) implies reference_value_defined(
            cs.out_dtype,
            eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[0].body),
        ) by {
            let ev = out_expr_eval(s, inp, p);
            assert(ev is Real && ev->Real_0.valid && abs(ev->Real_0.x) <= ev->Real_0.mag);
        }
    }
}

} // verus!
