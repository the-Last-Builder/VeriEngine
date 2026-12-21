//! An affine winner must be proved for the ideals, not inferred from the words.
use super::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::numerics::exact;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::CoreDy;

verus! {

fn larger(a: CoreDy, b: CoreDy) -> (r: CoreDy)
    ensures
        real_dy(r) == max(real_dy(a), real_dy(b)),
{
    if exact::cmp(a, b) > 0 {
        a
    } else {
        b
    }
}

spec fn radius(a: Float) -> real {
    real_dy(a.bound) + real_dy(a.error)
}

// A fixed ideal outside the entire other interval decides either order.
fn constant_wins(c: CoreDy, other: Float) -> (out: Option<bool>)
    ensures
        out is Some ==> if out->Some_0 {
            radius(other) <= real_dy(c)
        } else {
            real_dy(c) <= -radius(other)
        },
{
    let envelope = add_up(other.bound, other.error)?;
    if exact::cmp(c, envelope) >= 0 {
        return Some(true);
    }
    let sum = add_up(c, envelope)?;
    if exact::cmp(sum, zero()) <= 0 {
        Some(false)
    } else {
        None
    }
}

fn zero() -> (z: CoreDy)
    ensures
        real_dy(z) == 0real,
{
    let z = CoreDy { m: 0, e: 0 };
    proof {
        lemma_dy_scale(z);
        assert(real_dy(z) == 0real) by (nonlinear_arith)
            requires
                z.m == 0,
                real_dy(z) == z.m as real * two(z.e as int),
        ;
    }
    z
}

pub(super) closed spec fn correct(a: Float, b: Float, r: Float) -> bool {
    &&& real_dy(r.error) == max(real_dy(a.error), real_dy(b.error))
    &&& real_dy(r.bound) == max(real_dy(a.bound), real_dy(b.bound))
    &&& forall|at: spec_fn(Cell) -> real|
        {
            let x = affine::eval(a.ideal, at);
            let y = affine::eval(b.ideal, at);
            abs(x) <= radius(a) && abs(y) <= radius(b) ==> #[trigger] affine::eval(r.ideal, at)
                == max(x, y)
        }
}

pub(super) fn evaluate(a: Float, b: Float) -> (out: Option<Float>)
    ensures
        out is Some ==> correct(a, b, out->Some_0),
{
    let left = if a.ideal.variable.is_none() && b.ideal.variable.is_some() {
        constant_wins(a.ideal.bias, b)?
    } else if b.ideal.variable.is_none() && a.ideal.variable.is_some() {
        !constant_wins(b.ideal.bias, a)?
    } else if a.ideal.variable.is_none() {
        exact::cmp(a.ideal.bias, b.ideal.bias) >= 0
    } else {
        let d = affine::sub(a.ideal, b.ideal)?;
        if d.variable.is_some() {
            return None;
        }
        assert forall|at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(a.ideal, at) - affine::eval(b.ideal, at) == real_dy(d.bias) by {
            assert(affine::eval(d, at) == real_dy(d.bias));
        }
        exact::cmp(d.bias, zero()) >= 0
    };
    Some(
        Float {
            ideal: if left {
                a.ideal
            } else {
                b.ideal
            },
            error: larger(a.error, b.error),
            bound: larger(a.bound, b.bound),
        },
    )
}

pub(super) fn evaluate_sym(a: SymFloat, b: SymFloat) -> (out: Option<SymFloat>)
    ensures
        out is Some ==> forall|t: u32| #[trigger] correct(a.at(t), b.at(t), out->Some_0.at(t)),
{
    let left = if a.variable.is_none() && b.variable.is_some() {
        constant_wins(a.bias, b.at_zero())?
    } else if b.variable.is_none() && a.variable.is_some() {
        !constant_wins(b.bias, a.at_zero())?
    } else if a.variable.is_none() && b.variable.is_none() {
        exact::cmp(a.bias, b.bias) >= 0
    } else {
        return None;
    };
    let error = larger(a.error, b.error);
    let bound = larger(a.bound, b.bound);
    let out = if left {
        SymFloat { error, bound, ..a }
    } else {
        SymFloat { error, bound, ..b }
    };
    proof {
        assert forall|t: u32| #[trigger] correct(a.at(t), b.at(t), out.at(t)) by {
            assert(radius(a.at(t)) == radius(a.at(0)));
            assert(radius(b.at(t)) == radius(b.at(0)));
        }
    }
    Some(out)
}

proof fn lemma_nonexpansive(x: real, y: real, u: real, v: real)
    ensures
        abs(max(x, y) - max(u, v)) <= max(abs(x - u), abs(y - v)),
        abs(max(x, y)) <= max(abs(x), abs(y)),
{
}

pub(super) proof fn lemma_word(
    a: Float,
    b: Float,
    r: Float,
    at: spec_fn(Cell) -> real,
    ctx: ThreadContext,
    pre: ThreadState,
    v: IdealValues,
    dst_f: RegF32,
    lhs_f: RegF32,
    rhs_f: RegF32,
)
    requires
        correct(a, b, r),
        spec_current_f(pre, lhs_f) is Ok,
        spec_current_f(pre, rhs_f) is Ok,
        models(a, at, spec_current_f(pre, lhs_f)->Ok_0, ideal_reg(pre, v, lhs_f)),
        models(b, at, spec_current_f(pre, rhs_f)->Ok_0, ideal_reg(pre, v, rhs_f)),
    ensures
        ({
            let inst = KernelInst::MaxF32 { dst_f, lhs_f, rhs_f };
            let word = spec_scalar_word(inst, ctx, pre);
            let exact = Some(Cut::point(affine::eval(r.ideal, at)));
            &&& word is Ok
            &&& models(r, at, word->Ok_0, exact)
            &&& ideal_transfer(inst, pre, v) == Some(write_ideal_reg(v, dst_f, exact))
        }),
{
    let i = spec_current_f(pre, lhs_f)->Ok_0;
    let j = spec_current_f(pre, rhs_f)->Ok_0;
    let result = max_f32(ctx.target_arch, i, j);
    let m = crate::model_proofs::hardware_rounding::rounding::lemma_max_singleton(
        ctx.target_arch,
        i,
        j,
    );
    assert(exists|word: int| result.allows(word));
    lemma_resolve_scalar(result, (ctx.scalar_choices)(pre.scalar_ordinal));
    let inst = KernelInst::MaxF32 { dst_f, lhs_f, rhs_f };
    reveal(spec_scalar_result);
    assert(spec_scalar_result(inst, ctx.target_arch, pre) == Ok(result));
    let word = spec_scalar_word(inst, ctx, pre);
    assert(word is Ok && result.allows(word->Ok_0));
    assert(word == Ok(m));
    let x = affine::eval(a.ideal, at);
    let y = affine::eval(b.ideal, at);
    assert(abs(x) <= radius(a) && abs(y) <= radius(b));
    assert(affine::eval(r.ideal, at) == max(x, y));
    verimath_check::model_proofs::analysis::limits::lemma_point_order(x, y);
    lemma_nonexpansive(Storage::F32.decode(i), Storage::F32.decode(j), x, y);
}

} // verus!
