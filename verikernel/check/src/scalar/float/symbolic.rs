//! Thread-parametric affine float abstractions and O(1) inductive loop accumulation.
//! Each symbolic transfer proves the pointwise `Float` relation for every thread `t`.
use super::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::affine::{self, Affine, Cell, Run};
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use verimath_model::{CoreDy, CoreValueRange};
use vstd::prelude::*;

verus! {

/// Symbolic rank-one cell `buffer[scale * t + bias]` parameterized by thread ordinal `t`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct SymCell {
    pub buffer: u32,
    pub scale: u32,
    pub bias: u32,
}

impl SymCell {
    pub open spec fn at(self, t: u32) -> Cell {
        Cell {
            buffer: self.buffer,
            index: (self.scale as int * t as int + self.bias as int) as u32,
        }
    }

    pub open spec fn no_wrap(self, n: u64) -> bool {
        n == 0 || (self.scale as int * (n - 1) + self.bias as int <= u32::MAX)
    }

    pub open spec fn in_bounds(self, n: u64, len: int) -> bool {
        n == 0 || ((self.scale as int * (n - 1) + self.bias as int) < len && (self.scale as int * (n
            - 1) + self.bias as int) <= u32::MAX)
    }
}

/// Symbolic strided run over `[0..=last]` with optional paired factor.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct SymRun {
    pub last: u32,
    pub stride: u32,
    pub pair: Option<(SymCell, u32)>,
}

impl SymRun {
    pub open spec fn single() -> Self {
        SymRun { last: 0, stride: 1, pair: None }
    }

    pub open spec fn at(self, t: u32) -> Run {
        Run {
            last: self.last,
            stride: self.stride,
            pair: match self.pair {
                Some((d, step)) => Some((d.at(t), step)),
                None => None,
            },
        }
    }
}

/// Symbolic affine float value parameterized by thread ordinal `t`.
#[derive(Copy, Clone, Debug)]
pub struct SymFloat {
    pub variable: Option<SymCell>,
    pub run: SymRun,
    pub scale: CoreDy,
    pub bias: CoreDy,
    pub error: CoreDy,
    pub bound: CoreDy,
}

impl SymFloat {
    pub open spec fn ideal_at(self, t: u32) -> Affine {
        Affine {
            variable: match self.variable {
                Some(c) => Some(c.at(t)),
                None => None,
            },
            run: match self.variable {
                Some(_) => self.run.at(t),
                None => Run { last: 0, stride: 1, pair: None },
            },
            scale: self.scale,
            bias: self.bias,
        }
    }

    pub open spec fn at(self, t: u32) -> Float {
        Float { ideal: self.ideal_at(t), error: self.error, bound: self.bound }
    }

    pub fn at_zero(self) -> (out: Float)
        ensures
            out == self.at(0),
    {
        Float {
            ideal: Affine {
                variable: match self.variable {
                    Some(c) => Some(Cell { buffer: c.buffer, index: c.bias }),
                    None => None,
                },
                run: match self.variable {
                    Some(_) => Run {
                        last: self.run.last,
                        stride: self.run.stride,
                        pair: match self.run.pair {
                            Some((d, step)) => Some(
                                (Cell { buffer: d.buffer, index: d.bias }, step),
                            ),
                            None => None,
                        },
                    },
                    None => Run { last: 0, stride: 1, pair: None },
                },
                scale: self.scale,
                bias: self.bias,
            },
            error: self.error,
            bound: self.bound,
        }
    }
}

fn single_run() -> (r: SymRun)
    ensures
        r == SymRun::single(),
{
    SymRun { last: 0, stride: 1, pair: None }
}

pub fn sym_immediate(bits: u32) -> (out: Option<SymFloat>)
    ensures
        out is Some <==> Storage::F32.finite(bits as int),
        out is Some ==> {
            let v = out->Some_0;
            &&& v.variable is None
            &&& real_dy(v.error) == 0real
            &&& forall|t: u32, at: spec_fn(Cell) -> real| #[trigger]
                models(v.at(t), at, bits as int, Some(Cut::point(Storage::F32.decode(bits as int))))
        },
{
    let decoded = decode_f32(bits)?;
    let bound = match magnitude(decoded) {
        Some(d) => d,
        None => {
            proof {
                lemma_f32_range(bits as int);
            }
            power_of_two(128)
        },
    };
    let error = core_dy_zero();
    let v = SymFloat {
        variable: None,
        run: single_run(),
        scale: core_dy_zero(),
        bias: decoded,
        error,
        bound,
    };
    proof {
        lemma_zero(error);
        assert forall|t: u32, at: spec_fn(Cell) -> real| #[trigger]
            models(
                v.at(t),
                at,
                bits as int,
                Some(Cut::point(Storage::F32.decode(bits as int))),
            ) by {
            assert(affine::eval(v.ideal_at(t), at) == real_dy(decoded));
        }
    }
    Some(v)
}

pub fn sym_input(cell: SymCell, range: Option<CoreValueRange>) -> (v: SymFloat)
    ensures
        v.variable == Some(cell),
        v.run == SymRun::single(),
        real_dy(v.error) == 0real,
        forall|t: u32, at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(v.at(t).ideal, at) == at(cell.at(t)),
        forall|t: u32, at: spec_fn(Cell) -> real, d: Storage, bits: int|
            (d == Storage::F32 || d == Storage::Bf16) && d.finite(bits) && d.decode(bits) == at(
                cell.at(t),
            ) && in_range(range, at(cell.at(t))) ==> #[trigger] stored(
                v.at(t),
                at,
                d,
                bits,
                Some(Cut::point(at(cell.at(t)))),
            ),
{
    let error = core_dy_zero();
    let bound = envelope(range);
    let v = SymFloat {
        variable: Some(cell),
        run: single_run(),
        scale: core_dy_one(),
        bias: core_dy_zero(),
        error,
        bound,
    };
    proof {
        lemma_zero(error);
        verimath_check::numerics::lemma_dy_zero_one_rat();
        reveal(affine::series);
        assert(0real / 1real == 0real && 1real / 1real == 1real) by (nonlinear_arith);
        assert forall|t: u32, at: spec_fn(Cell) -> real| #[trigger]
            affine::eval(v.at(t).ideal, at) == at(cell.at(t)) by {
            assert(affine::offset(cell.at(t), 1, 0) == cell.at(t));
        }
        assert forall|t: u32, at: spec_fn(Cell) -> real, d: Storage, bits: int|
            (d == Storage::F32 || d == Storage::Bf16) && d.finite(bits) && d.decode(bits) == at(
                cell.at(t),
            ) && in_range(range, at(cell.at(t))) implies #[trigger] stored(
            v.at(t),
            at,
            d,
            bits,
            Some(Cut::point(at(cell.at(t)))),
        ) by {
            if d == Storage::Bf16 {
                lemma_widen_value(bits);
            }
        }
    }
    v
}

fn same_cell(a: SymCell, b: SymCell) -> (eq: bool)
    ensures
        eq == (a == b),
{
    a.buffer == b.buffer && a.scale == b.scale && a.bias == b.bias
}

fn same_run(a: SymRun, b: SymRun) -> (eq: bool)
    ensures
        eq == (a == b),
{
    a.last == b.last && a.stride == b.stride && match (a.pair, b.pair) {
        (Some((c, s)), Some((d, t))) => s == t && same_cell(c, d),
        (None, None) => true,
        _ => false,
    }
}

fn sym_normalized(v: SymFloat) -> (r: SymFloat)
    ensures
        r.error == v.error && r.bound == v.bound,
        r.variable is Some ==> r.scale.m != 0,
        forall|t: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(v.at(t).ideal, at)]
            #![trigger affine::eval(r.at(t).ideal, at)]
            affine::eval(r.at(t).ideal, at) == affine::eval(v.at(t).ideal, at),
{
    if v.variable.is_none() || v.scale.m == 0 {
        proof {
            if v.scale.m == 0 {
                lemma_zero(v.scale);
            }
        }
        SymFloat {
            variable: None,
            run: single_run(),
            scale: core_dy_zero(),
            bias: v.bias,
            error: v.error,
            bound: v.bound,
        }
    } else {
        v
    }
}

#[derive(Copy, Clone, Debug)]
struct SymIdeal {
    variable: Option<SymCell>,
    run: SymRun,
    scale: CoreDy,
    bias: CoreDy,
}

impl SymIdeal {
    spec fn at(self, t: u32) -> Affine {
        Affine {
            variable: match self.variable {
                Some(c) => Some(c.at(t)),
                None => None,
            },
            run: match self.variable {
                Some(_) => self.run.at(t),
                None => Run { last: 0, stride: 1, pair: None },
            },
            scale: self.scale,
            bias: self.bias,
        }
    }
}

fn sym_ideal_of(v: SymFloat) -> (out: SymIdeal)
    ensures
        forall|t: u32| #[trigger] out.at(t) == v.at(t).ideal,
{
    SymIdeal { variable: v.variable, run: v.run, scale: v.scale, bias: v.bias }
}

fn sym_ideal_add(a: SymIdeal, b: SymIdeal) -> (out: Option<SymIdeal>)
    ensures
        out is Some ==> forall|t: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out->Some_0.at(t), at)]
            affine::eval(out->Some_0.at(t), at) == affine::eval(a.at(t), at) + affine::eval(
                b.at(t),
                at,
            ),
{
    let bias = exact::add(a.bias, b.bias)?;
    let (variable, run, scale) = match (a.variable, b.variable) {
        (None, None) => (None, single_run(), core_dy_zero()),
        (Some(c), None) => (Some(c), a.run, a.scale),
        (None, Some(c)) => (Some(c), b.run, b.scale),
        (Some(c), Some(d)) => {
            if same_cell(c, d) && same_run(a.run, b.run) {
                let s = exact::add(a.scale, b.scale)?;
                if s.m == 0 {
                    proof {
                        lemma_zero(s);
                    }
                    (None, single_run(), core_dy_zero())
                } else {
                    (Some(c), a.run, s)
                }
            } else {
                return None;
            }
        },
    };
    let out = SymIdeal { variable, run, scale, bias };
    proof {
        assert forall|t: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out.at(t), at)]
            affine::eval(out.at(t), at) == affine::eval(a.at(t), at) + affine::eval(
                b.at(t),
                at,
            ) by {
            match (a.variable, b.variable) {
                (Some(c), Some(d)) => {
                    let s = affine::series(c.at(t), a.run.at(t), a.run.last as nat, at);
                    assert(real_dy(a.scale) * s + real_dy(b.scale) * s == (real_dy(a.scale)
                        + real_dy(b.scale)) * s) by (nonlinear_arith);
                },
                _ => {},
            }
        }
    }
    Some(out)
}

fn sym_ideal_mul(a: SymIdeal, b: SymIdeal) -> (out: Option<SymIdeal>)
    ensures
        out is Some ==> forall|t: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out->Some_0.at(t), at)]
            affine::eval(out->Some_0.at(t), at) == affine::eval(a.at(t), at) * affine::eval(
                b.at(t),
                at,
            ),
{
    let bias = exact::mul(a.bias, b.bias)?;
    let (variable, run, scale) = match (a.variable, b.variable) {
        (None, None) => (None, single_run(), core_dy_zero()),
        (Some(c), None) => {
            if b.bias.m == 0 {
                proof {
                    lemma_zero(b.bias);
                }
                (None, single_run(), core_dy_zero())
            } else {
                (Some(c), a.run, exact::mul(a.scale, b.bias)?)
            }
        },
        (None, Some(c)) => {
            if a.bias.m == 0 {
                proof {
                    lemma_zero(a.bias);
                }
                (None, single_run(), core_dy_zero())
            } else {
                (Some(c), b.run, exact::mul(a.bias, b.scale)?)
            }
        },
        (Some(c), Some(d)) => {
            if a.bias.m != 0 || b.bias.m != 0 || a.run.last != 0 || b.run.last != 0
                || a.run.pair.is_some() || b.run.pair.is_some() {
                return None;
            }
            proof {
                lemma_zero(a.bias);
                lemma_zero(b.bias);
            }
            let s = exact::mul(a.scale, b.scale)?;
            let run = SymRun { last: 0, stride: 1, pair: Some((d, 1)) };
            (Some(c), run, s)
        },
    };
    let out = SymIdeal { variable, run, scale, bias };
    proof {
        reveal(affine::series);
        assert forall|t: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(out.at(t), at)]
            affine::eval(out.at(t), at) == affine::eval(a.at(t), at) * affine::eval(
                b.at(t),
                at,
            ) by {
            match (a.variable, b.variable) {
                (None, None) => {},
                (Some(c), None) => {
                    let s = affine::series(c.at(t), a.run.at(t), a.run.last as nat, at);
                    assert((real_dy(a.scale) * s + real_dy(a.bias)) * real_dy(b.bias) == (real_dy(
                        a.scale,
                    ) * real_dy(b.bias)) * s + real_dy(a.bias) * real_dy(b.bias))
                        by (nonlinear_arith);
                },
                (None, Some(c)) => {
                    let s = affine::series(c.at(t), b.run.at(t), b.run.last as nat, at);
                    assert(real_dy(a.bias) * (real_dy(b.scale) * s + real_dy(b.bias)) == (real_dy(
                        a.bias,
                    ) * real_dy(b.scale)) * s + real_dy(a.bias) * real_dy(b.bias))
                        by (nonlinear_arith);
                },
                (Some(c), Some(d)) => {
                    assert(affine::offset(c.at(t), a.run.stride, 0) == c.at(t));
                    assert(affine::offset(d.at(t), b.run.stride, 0) == d.at(t));
                    assert(affine::offset(c.at(t), 1, 0) == c.at(t));
                    assert(affine::offset(d.at(t), 1, 0) == d.at(t));
                    let x = at(c.at(t));
                    let y = at(d.at(t));
                    assert((real_dy(a.scale) * x) * (real_dy(b.scale) * y) == (real_dy(a.scale)
                        * real_dy(b.scale)) * (x * y)) by (nonlinear_arith);
                },
            }
        }
    }
    Some(out)
}

fn sym_distance(ideal: SymIdeal, trial: SymFloat) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> forall|t: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(ideal.at(t), at)]
            abs(affine::eval(ideal.at(t), at) - affine::eval(trial.at(t).ideal, at)) + real_dy(
                trial.error,
            ) <= real_dy(out->Some_0),
{
    let t = sym_normalized(trial);
    let same_var = match (ideal.variable, t.variable) {
        (None, None) => true,
        (Some(c), Some(d)) => {
            same_cell(c, d) && same_run(ideal.run, t.run) && exact::cmp(ideal.scale, t.scale) == 0
        },
        _ => false,
    };
    if !same_var {
        return None;
    }
    let neg_t = dy_neg(t.bias)?;
    proof {
        let x = dy_to_rat(t.bias);
        lemma_dy_to_rat_wf(t.bias);
        lemma_rat_wf_ops(x, x);
        lemma_rat_order_props(dy_to_rat(neg_t), rat_neg(x));
        lemma_rat_compare(dy_to_rat(neg_t), rat_neg(x));
        lemma_rat_compare(rat_neg(x), dy_to_rat(neg_t));
        reveal(rat_neg);
        assert((-x.num) as real / x.den as real == -(x.num as real / x.den as real))
            by (nonlinear_arith)
            requires
                x.den > 0,
        ;
        assert(real_dy(neg_t) == -real_dy(t.bias));
    }
    let diff_bias = exact::add(ideal.bias, neg_t)?;
    let d = add_up(magnitude(diff_bias)?, trial.error)?;
    proof {
        assert forall|tid: u32, at: spec_fn(Cell) -> real|
            #![trigger affine::eval(ideal.at(tid), at)]
            abs(affine::eval(ideal.at(tid), at) - affine::eval(trial.at(tid).ideal, at)) + real_dy(
                trial.error,
            ) <= real_dy(d) by {
            assert(affine::eval(trial.at(tid).ideal, at) == affine::eval(t.at(tid).ideal, at));
            assert(affine::eval(ideal.at(tid), at) - affine::eval(t.at(tid).ideal, at) == real_dy(
                diff_bias,
            ));
        }
    }
    Some(d)
}

/// Symbolic FMA transfer proving `fma_correct` simultaneously for every thread `t`.
pub fn sym_fma(a: SymFloat, b: SymFloat, c: SymFloat) -> (out: Option<SymFloat>)
    ensures
        out is Some ==> forall|t: u32| #[trigger]
            fma_correct(a.at(t), b.at(t), c.at(t), out->Some_0.at(t)),
{
    if a.error.m < 0 || b.error.m < 0 || c.error.m < 0 {
        return None;
    }
    let na = sym_normalized(a);
    let nb = sym_normalized(b);
    let nc = sym_normalized(c);
    let ia = sym_ideal_of(na);
    let ib = sym_ideal_of(nb);
    let ic = sym_ideal_of(nc);
    let prod = sym_ideal_mul(ia, ib)?;
    let ideal = sym_ideal_add(prod, ic)?;
    let a0 = a.at_zero();
    let b0 = b.at_zero();
    let c0 = c.at_zero();
    let p = propagation(a0, b0, c0)?;
    let da = sym_distance(ideal, a);
    let db = sym_distance(ideal, b);
    let dc = sym_distance(ideal, c);
    let dist = smaller(smaller(da, db), dc);
    let trial_radius = trial_bound(dist, p);
    let fused_size = fused_bound(a0, b0, c0);
    let relative = match fused_size {
        Some(bound) => fma_radius(bound),
        None => None,
    };
    let radius = smaller(trial_radius, relative)?;
    let full = power_of_two(128);
    let bound = match fused_size {
        Some(bound) => match add_up(bound, radius) {
            Some(z) => if exact::cmp(z, full) < 0 {
                z
            } else {
                full
            },
            None => full,
        },
        None => full,
    };
    let r = SymFloat {
        variable: ideal.variable,
        run: ideal.run,
        scale: ideal.scale,
        bias: ideal.bias,
        error: add_up(radius, p)?,
        bound,
    };
    proof {
        assert forall|tid: u32| #[trigger]
            fma_correct(a.at(tid), b.at(tid), c.at(tid), r.at(tid)) by {
            let at_a = a.at(tid);
            let at_b = b.at(tid);
            let at_c = c.at(tid);
            let at_r = r.at(tid);
            assert(propagated(at_a, at_b, at_c) == propagated(a0, b0, c0));
            assert forall|at: spec_fn(Cell) -> real| #[trigger]
                affine::eval(at_r.ideal, at) == affine::eval(at_a.ideal, at) * affine::eval(
                    at_b.ideal,
                    at,
                ) + affine::eval(at_c.ideal, at) by {
                assert(at_r.ideal == ideal.at(tid));
                assert(ia.at(tid) == na.at(tid).ideal);
                assert(ib.at(tid) == nb.at(tid).ideal);
                assert(ic.at(tid) == nc.at(tid).ideal);
                assert(affine::eval(at_a.ideal, at) == affine::eval(na.at(tid).ideal, at));
                assert(affine::eval(at_b.ideal, at) == affine::eval(nb.at(tid).ideal, at));
                assert(affine::eval(at_c.ideal, at) == affine::eval(nc.at(tid).ideal, at));
                assert(affine::eval(prod.at(tid), at) == affine::eval(ia.at(tid), at)
                    * affine::eval(ib.at(tid), at));
                assert(affine::eval(ideal.at(tid), at) == affine::eval(prod.at(tid), at)
                    + affine::eval(ic.at(tid), at));
            }
            assert forall|at: spec_fn(Cell) -> real, arch: TargetArch, i: int, j: int, k: int|
                #![trigger affine::eval(at_a.ideal, at), fma_rn_f32(arch, i, j, k)]
                models(at_a, at, i, Some(Cut::point(affine::eval(at_a.ideal, at)))) && models(
                    at_b,
                    at,
                    j,
                    Some(Cut::point(affine::eval(at_b.ideal, at))),
                ) && models(at_c, at, k, Some(Cut::point(affine::eval(at_c.ideal, at)))) implies {
                let result = fma_rn_f32(arch, i, j, k);
                &&& exists|word: int| result.allows(word)
                &&& forall|word: int| #[trigger]
                    result.allows(word) ==> models(
                        at_r,
                        at,
                        word,
                        Some(Cut::point(affine::eval(at_r.ideal, at))),
                    )
            } by {
                let st = Storage::F32;
                let x = affine::eval(at_r.ideal, at);
                let fused = st.decode(i) * st.decode(j) + st.decode(k);
                lemma_fused(
                    st.decode(i),
                    st.decode(j),
                    st.decode(k),
                    real_dy(at_a.bound),
                    real_dy(at_b.bound),
                    real_dy(at_c.bound),
                );
                lemma_propagation(at_a, at_b, at_c, at, i, j, k);
                assert(abs(fused - x) <= real_dy(p));
                let word = if trial_radius == Some(radius) {
                    let d = dist->Some_0;
                    assert(at_r.ideal == ideal.at(tid));
                    let trial = if da == Some(d) {
                        assert(abs(x - affine::eval(at_a.ideal, at)) + real_dy(a.error) <= real_dy(
                            d,
                        ));
                        assert(abs(st.decode(i) - affine::eval(at_a.ideal, at)) <= real_dy(
                            a.error,
                        ));
                        i
                    } else if db == Some(d) {
                        assert(abs(x - affine::eval(at_b.ideal, at)) + real_dy(b.error) <= real_dy(
                            d,
                        ));
                        assert(abs(st.decode(j) - affine::eval(at_b.ideal, at)) <= real_dy(
                            b.error,
                        ));
                        j
                    } else {
                        assert(dc == Some(d));
                        assert(abs(x - affine::eval(at_c.ideal, at)) + real_dy(c.error) <= real_dy(
                            d,
                        ));
                        assert(abs(st.decode(k) - affine::eval(at_c.ideal, at)) <= real_dy(
                            c.error,
                        ));
                        k
                    };
                    assert(abs(x - st.decode(trial)) <= real_dy(d));
                    lemma_fma_trial_radius(arch, i, j, k, trial, real_dy(radius))
                } else {
                    lemma_fma_radius(arch, i, j, k, real_dy(fused_size->Some_0), real_dy(radius))
                };
                assert(fma_rn_f32(arch, i, j, k).allows(word));
                assert forall|y: int| #[trigger] fma_rn_f32(arch, i, j, k).allows(y) implies models(
                    at_r,
                    at,
                    y,
                    Some(Cut::point(affine::eval(at_r.ideal, at))),
                ) by {
                    assert(st.finite(y) && abs(st.decode(y) - fused) <= real_dy(radius));
                    lemma_f32_range(y);
                    assert(abs(st.decode(y)) <= real_dy(bound));
                }
            }
        }
    }
    Some(r)
}

/// Symbolic BF16 narrowing cast proving `cast_correct` simultaneously for every thread `t`.
pub fn sym_cast_bf16(arch: TargetArch, v: SymFloat) -> (out: Option<SymFloat>)
    ensures
        out is Some ==> forall|t: u32| #[trigger]
            packed::cast_correct(arch, v.at(t), out->Some_0.at(t)),
{
    if v.variable.is_none() {
        let r = packed::cast(arch, v.at_zero())?;
        let out = SymFloat {
            variable: None,
            run: v.run,
            scale: v.scale,
            bias: v.bias,
            error: r.error,
            bound: r.bound,
        };
        proof {
            assert forall|t: u32| #[trigger] packed::cast_correct(arch, v.at(t), out.at(t)) by {
                assert(v.at(t) == v.at(0));
                assert(out.at(t) == r);
            }
        }
        Some(out)
    } else {
        let (out_bound, out_error) = packed::cast_bounds(arch, v.bound, v.error)?;
        let out = SymFloat { bound: out_bound, error: out_error, ..v };
        proof {
            assert forall|t: u32| #[trigger] packed::cast_correct(arch, v.at(t), out.at(t)) by {
                assert(v.at(t) == (Float { ideal: v.ideal_at(t), bound: v.bound, error: v.error }));
                assert(out.at(t) == (Float {
                    ideal: v.ideal_at(t),
                    bound: out_bound,
                    error: out_error,
                }));
            }
        }
        Some(out)
    }
}

/// Symbolic constant-input SFU transfer (`ex2.approx.ftz` / `rcp.approx.ftz`) for every thread `t`.
pub(in crate::scalar) fn sym_sfu(a: SymFloat, reciprocal: bool) -> (out: Option<SymFloat>)
    ensures
        out is Some ==> forall|t: u32| #[trigger]
            sfu::correct(a.at(t), out->Some_0.at(t), reciprocal),
{
    if a.variable.is_some() {
        return None;
    }
    let r = sfu::evaluate(a.at_zero(), reciprocal)?;
    if r.ideal.variable.is_some() {
        return None;
    }
    let out = SymFloat {
        variable: None,
        run: single_run(),
        scale: core_dy_zero(),
        bias: r.ideal.bias,
        error: r.error,
        bound: r.bound,
    };
    proof {
        assert forall|t: u32| #[trigger] sfu::correct(a.at(t), out.at(t), reciprocal) by {
            assert(a.at(t) == a.at(0));
            assert forall|at: spec_fn(Cell) -> real| #[trigger]
                sfu::correct_at(a.at(t), out.at(t), reciprocal, at) by {
                assert(sfu::correct_at(a.at(0), r, reciprocal, at));
                let e = choose|e: int| #[trigger] sfu::at_exponent(a.at(0), r, reciprocal, at, e);
                assert(affine::eval(out.at(t).ideal, at) == affine::eval(r.ideal, at));
                assert(sfu::at_exponent(a.at(t), out.at(t), reciprocal, at, e));
            }
        }
    }
    Some(out)
}

/// Closed-form O(1) inductive summary of a `WhileLtU32` counted loop accumulating
/// `acc = fma(a[k], b[k], acc)` (or `acc = add(acc, a[k])` when `pair` is `None`)
/// over `trips` steps starting from constant seed `acc0`.
#[derive(Copy, Clone, Debug)]
pub struct LoopAccumSummary {
    pub result: SymFloat,
    pub seed: CoreDy,
    pub seed_bound: CoreDy,
    pub seed_error: CoreDy,
    pub step_mag: CoreDy,
    pub step_eps: CoreDy,
    pub cap: CoreDy,
}

impl LoopAccumSummary {
    /// Exact k-step intermediate invariant (`0 <= k <= trips`).
    pub open spec fn invariant_at(
        self,
        t: u32,
        a: SymCell,
        stride_a: u32,
        pair: Option<(SymCell, u32)>,
        k: nat,
        at: spec_fn(Cell) -> real,
        word: int,
        ideal: Option<Cut>,
    ) -> bool {
        let run = Run {
            last: if k == 0 {
                0
            } else {
                (k - 1) as u32
            },
            stride: stride_a,
            pair: match pair {
                Some((b, sb)) => Some((b.at(t), sb)),
                None => None,
            },
        };
        let exact_val = if k == 0 {
            real_dy(self.seed)
        } else {
            affine::series(a.at(t), run, (k - 1) as nat, at) + real_dy(self.seed)
        };
        &&& Storage::F32.finite(word)
        &&& ideal == Some(Cut::point(exact_val))
        &&& abs(Storage::F32.decode(word)) <= real_dy(self.seed_bound) + (k as real) * (real_dy(
            self.step_mag,
        ) + real_dy(self.step_eps))
        &&& abs(Storage::F32.decode(word) - exact_val) <= real_dy(self.seed_error) + (k as real)
            * real_dy(self.step_eps)
    }

    pub open spec fn well_formed(
        self,
        acc0: SymFloat,
        trips: u32,
        a: SymCell,
        stride_a: u32,
        range_a: Option<CoreValueRange>,
        pair: Option<(SymCell, u32, Option<CoreValueRange>)>,
    ) -> bool {
        let raw_pair = match pair {
            Some((b, sb, _)) => Some((b, sb)),
            None => None,
        };
        &&& acc0.variable is None
        &&& self.seed == acc0.bias
        &&& self.seed_bound == acc0.bound
        &&& self.seed_error == acc0.error
        &&& 0real <= real_dy(self.seed_bound)
        &&& 0real <= real_dy(self.seed_error)
        &&& 0real <= real_dy(self.step_mag)
        &&& 0real <= real_dy(self.step_eps)
        &&& real_dy(self.step_eps) < two(103)
        &&& real_dy(self.seed_bound) + (trips as real) * (real_dy(self.step_mag) + real_dy(
            self.step_eps,
        )) <= real_dy(self.cap)
        &&& real_dy(self.cap) < two(128) - two(103)
        &&& (forall|arch: TargetArch, x: int, y: int, z: int|
            Storage::F32.finite(x) && Storage::F32.finite(y) && Storage::F32.finite(z) && abs(
                Storage::F32.decode(x) * Storage::F32.decode(y) + Storage::F32.decode(z),
            ) <= real_dy(self.cap) ==> {
                let res = #[trigger] fma_rn_f32(arch, x, y, z);
                &&& exists|w: int| res.allows(w)
                &&& forall|w: int| #[trigger]
                    res.allows(w) ==> Storage::F32.finite(w) && abs(
                        Storage::F32.decode(w) - (Storage::F32.decode(x) * Storage::F32.decode(y)
                            + Storage::F32.decode(z)),
                    ) <= real_dy(self.step_eps)
            })
        &&& (forall|bits_a: int| #[trigger]
            Storage::F32.finite(bits_a) && in_range(range_a, Storage::F32.decode(bits_a))
                ==> match pair {
                None => abs(Storage::F32.decode(bits_a)) <= real_dy(self.step_mag),
                Some((_, _, range_b)) => forall|bits_b: int| #[trigger]
                    Storage::F32.finite(bits_b) && in_range(range_b, Storage::F32.decode(bits_b))
                        ==> abs(Storage::F32.decode(bits_a) * Storage::F32.decode(bits_b))
                        <= real_dy(self.step_mag),
            })
        &&& if trips == 0 {
            self.result == acc0
        } else {
            &&& self.result.variable == Some(a)
            &&& self.result.run == (SymRun {
                last: (trips - 1) as u32,
                stride: stride_a,
                pair: raw_pair,
            })
            &&& real_dy(self.result.scale) == 1real
            &&& self.result.bias == acc0.bias
            &&& real_dy(self.result.error) >= real_dy(self.seed_error) + (trips as real) * real_dy(
                self.step_eps,
            )
            &&& real_dy(self.result.bound) >= real_dy(self.seed_bound) + (trips as real) * (real_dy(
                self.step_mag,
            ) + real_dy(self.step_eps))
        }
    }
}

/// Compute an O(1) closed-form inductive summary for a counted sum or dot-product loop.
pub fn sym_loop_accumulate(
    acc0: SymFloat,
    trips: u32,
    a: SymCell,
    stride_a: u32,
    range_a: Option<CoreValueRange>,
    pair: Option<(SymCell, u32, Option<CoreValueRange>)>,
) -> (out: Option<LoopAccumSummary>)
    ensures
        out is Some ==> out->Some_0.well_formed(acc0, trips, a, stride_a, range_a, pair),
{
    if acc0.variable.is_some() || acc0.error.m < 0 || acc0.bound.m < 0 {
        return None;
    }
    let ba = envelope(range_a);
    let bb = match pair {
        Some((_, _, rb)) => envelope(rb),
        None => ba,
    };
    let step_mag = match pair {
        Some(_) => mul_up(ba, bb)?,
        None => ba,
    };
    let k_dy = core_dy_from_int(trips as i64);
    let ideal_span = mul_up(k_dy, step_mag)?;
    let b_ideal = add_up(acc0.bound, ideal_span)?;
    let cap1 = add_up(b_ideal, core_dy_one())?;
    let mut cap = cap1;
    let mut step_eps = fma_radius(cap)?;
    let mut eps_total = mul_up(k_dy, step_eps)?;
    let mut total_bound = add_up(b_ideal, eps_total)?;
    if exact::cmp(total_bound, cap) > 0 {
        cap = add_up(b_ideal, cap1)?;
        step_eps = fma_radius(cap)?;
        eps_total = mul_up(k_dy, step_eps)?;
        total_bound = add_up(b_ideal, eps_total)?;
        if exact::cmp(total_bound, cap) > 0 {
            return None;
        }
    }
    let total_error = add_up(acc0.error, eps_total)?;
    let limit = CoreDy { m: 16_777_215, e: 104 };
    if exact::cmp(cap, limit) >= 0 {
        return None;
    }
    let raw_pair = match pair {
        Some((b, sb, _)) => Some((b, sb)),
        None => None,
    };
    let result = if trips == 0 {
        acc0
    } else {
        SymFloat {
            variable: Some(a),
            run: SymRun { last: trips - 1, stride: stride_a, pair: raw_pair },
            scale: core_dy_one(),
            bias: acc0.bias,
            error: total_error,
            bound: total_bound,
        }
    };
    let summary = LoopAccumSummary {
        result,
        seed: acc0.bias,
        seed_bound: acc0.bound,
        seed_error: acc0.error,
        step_mag,
        step_eps,
        cap,
    };
    proof {
        verimath_check::numerics::lemma_dy_zero_one_rat();
        lemma_dy_scale(k_dy);
        lemma_dy_scale(limit);
        lemma_scale(103);
        vstd::arithmetic::power2::lemma_pow2_adds(24, 104);
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real && vstd::arithmetic::power2::pow2(24) == 16_777_216) by (compute);
        assert(two(128) == 16_777_216real * two(104)) by (nonlinear_arith)
            requires
                two(128) == vstd::arithmetic::power2::pow2(128) as real,
                two(104) == vstd::arithmetic::power2::pow2(104) as real,
                vstd::arithmetic::power2::pow2(128) == vstd::arithmetic::power2::pow2(24)
                    * vstd::arithmetic::power2::pow2(104),
                vstd::arithmetic::power2::pow2(24) == 16_777_216,
        ;
        assert(real_dy(limit) < two(128) - two(103)) by (nonlinear_arith)
            requires
                real_dy(limit) == 16_777_215real * two(104),
                two(128) == 16_777_216real * two(104),
                two(104) == 2real * two(103),
                two(103) > 0real,
        ;
        assert(real_dy(k_dy) == trips as real) by (nonlinear_arith)
            requires
                k_dy.m == trips as i64,
                real_dy(k_dy) == k_dy.m as real * 1real,
        ;
        lemma_dy_nonneg_iff(acc0.bound);
        lemma_dy_nonneg_iff(acc0.error);
        lemma_rat_compare(rat_zero(), dy_to_rat(acc0.bound));
        lemma_rat_compare(rat_zero(), dy_to_rat(acc0.error));
        assert(rat_real(rat_zero()) == 0real) by (compute);
        assert(0real <= real_dy(step_mag)) by {
            match pair {
                None => {},
                Some(_) => {
                    assert(real_dy(step_mag) >= real_dy(ba) * real_dy(bb));
                    assert(real_dy(ba) * real_dy(bb) >= 0real) by (nonlinear_arith)
                        requires
                            0real <= real_dy(ba),
                            0real <= real_dy(bb),
                    ;
                },
            }
        }
        assert forall|arch: TargetArch, x: int, y: int, z: int|
            Storage::F32.finite(x) && Storage::F32.finite(y) && Storage::F32.finite(z) && abs(
                Storage::F32.decode(x) * Storage::F32.decode(y) + Storage::F32.decode(z),
            ) <= real_dy(cap) implies {
            let res = #[trigger] fma_rn_f32(arch, x, y, z);
            &&& exists|w: int| res.allows(w)
            &&& forall|w: int| #[trigger]
                res.allows(w) ==> Storage::F32.finite(w) && abs(
                    Storage::F32.decode(w) - (Storage::F32.decode(x) * Storage::F32.decode(y)
                        + Storage::F32.decode(z)),
                ) <= real_dy(step_eps)
        } by {
            let w = lemma_fma_radius(arch, x, y, z, real_dy(cap), real_dy(step_eps));
            assert(fma_rn_f32(arch, x, y, z).allows(w));
        }
        assert forall|bits_a: int| #[trigger]
            Storage::F32.finite(bits_a) && in_range(
                range_a,
                Storage::F32.decode(bits_a),
            ) implies match pair {
            None => abs(Storage::F32.decode(bits_a)) <= real_dy(step_mag),
            Some((_, _, range_b)) => forall|bits_b: int| #[trigger]
                Storage::F32.finite(bits_b) && in_range(range_b, Storage::F32.decode(bits_b))
                    ==> abs(Storage::F32.decode(bits_a) * Storage::F32.decode(bits_b)) <= real_dy(
                    step_mag,
                ),
        } by {
            assert(abs(Storage::F32.decode(bits_a)) <= real_dy(ba));
            if let Some((_, _, range_b)) = pair {
                assert forall|bits_b: int| #[trigger]
                    Storage::F32.finite(bits_b) && in_range(
                        range_b,
                        Storage::F32.decode(bits_b),
                    ) implies abs(Storage::F32.decode(bits_a) * Storage::F32.decode(bits_b))
                    <= real_dy(step_mag) by {
                    assert(abs(Storage::F32.decode(bits_b)) <= real_dy(bb));
                    assert(abs(Storage::F32.decode(bits_a) * Storage::F32.decode(bits_b))
                        <= real_dy(ba) * real_dy(bb)) by (nonlinear_arith)
                        requires
                            abs(Storage::F32.decode(bits_a)) <= real_dy(ba),
                            abs(Storage::F32.decode(bits_b)) <= real_dy(bb),
                    ;
                }
            }
        }
        assert(real_dy(acc0.bound) + (trips as real) * (real_dy(step_mag) + real_dy(step_eps))
            <= real_dy(total_bound)) by (nonlinear_arith)
            requires
                real_dy(ideal_span) >= (trips as real) * real_dy(step_mag),
                real_dy(b_ideal) >= real_dy(acc0.bound) + real_dy(ideal_span),
                real_dy(eps_total) >= (trips as real) * real_dy(step_eps),
                real_dy(total_bound) >= real_dy(b_ideal) + real_dy(eps_total),
        ;
        assert(summary.well_formed(acc0, trips, a, stride_a, range_a, pair));
    }
    Some(summary)
}

/// One inductive step of `LoopAccumSummary`: advances `k -> k + 1` for FMA or Add.
pub proof fn lemma_loop_accum_step(
    summary: LoopAccumSummary,
    acc0: SymFloat,
    trips: u32,
    a: SymCell,
    stride_a: u32,
    range_a: Option<CoreValueRange>,
    pair: Option<(SymCell, u32, Option<CoreValueRange>)>,
    t: u32,
    k: nat,
    at: spec_fn(Cell) -> real,
    arch: TargetArch,
    word_acc: int,
    ideal_acc: Option<Cut>,
    word_a: int,
    word_b: int,
)
    requires
        summary.well_formed(acc0, trips, a, stride_a, range_a, pair),
        k < trips,
        summary.invariant_at(
            t,
            a,
            stride_a,
            match pair {
                Some((b, sb, _)) => Some((b, sb)),
                None => None,
            },
            k,
            at,
            word_acc,
            ideal_acc,
        ),
        Storage::F32.finite(word_a),
        Storage::F32.decode(word_a) == at(affine::offset(a.at(t), stride_a, k)),
        in_range(range_a, Storage::F32.decode(word_a)),
        match pair {
            None => word_b == 0x3f80_0000,
            Some((b, sb, rb)) => {
                &&& Storage::F32.finite(word_b)
                &&& Storage::F32.decode(word_b) == at(affine::offset(b.at(t), sb, k))
                &&& in_range(rb, Storage::F32.decode(word_b))
            },
        },
    ensures
        ({
            let res = fma_rn_f32(arch, word_a, word_b, word_acc);
            let raw_pair = match pair {
                Some((b, sb, _)) => Some((b, sb)),
                None => None,
            };
            let run = Run {
                last: k as u32,
                stride: stride_a,
                pair: match raw_pair {
                    Some((b, sb)) => Some((b.at(t), sb)),
                    None => None,
                },
            };
            let next_exact = affine::series(a.at(t), run, k, at) + real_dy(summary.seed);
            &&& exists|w: int| res.allows(w)
            &&& forall|w: int| #[trigger]
                res.allows(w) ==> summary.invariant_at(
                    t,
                    a,
                    stride_a,
                    raw_pair,
                    k + 1,
                    at,
                    w,
                    Some(Cut::point(next_exact)),
                )
        }),
{
    let raw_pair = match pair {
        Some((b, sb, _)) => Some((b, sb)),
        None => None,
    };
    let st = Storage::F32;
    let da = st.decode(word_a);
    let db = st.decode(word_b);
    let dc = st.decode(word_acc);
    reveal(vstd::arithmetic::power::pow);
    if pair is None {
        lemma_layout(0x3f80_0000);
        assert(vstd::arithmetic::power2::pow2(23) == 8388608 && two(0) == 1real) by {
            reveal(vstd::arithmetic::power::pow);
            assert(vstd::arithmetic::power2::pow2(23) == 8388608 && two(0) == 1real) by (compute);
        }
        assert(0real / 8388608real == 0real && (1real + 0real) * 1real == 1real)
            by (nonlinear_arith);
        assert(st.decode(0x3f80_0000) == 1real);
        assert(da * db == da) by (nonlinear_arith)
            requires
                db == 1real,
        ;
    }
    assert(abs(da * db) <= real_dy(summary.step_mag));
    let bound_k = real_dy(summary.seed_bound) + (k as real) * (real_dy(summary.step_mag) + real_dy(
        summary.step_eps,
    ));
    assert(abs(da * db + dc) <= real_dy(summary.cap)) by (nonlinear_arith)
        requires
            abs(da * db) <= real_dy(summary.step_mag),
            abs(dc) <= bound_k,
            bound_k == real_dy(summary.seed_bound) + (k as real) * (real_dy(summary.step_mag)
                + real_dy(summary.step_eps)),
            real_dy(summary.seed_bound) + (trips as real) * (real_dy(summary.step_mag) + real_dy(
                summary.step_eps,
            )) <= real_dy(summary.cap),
            real_dy(summary.step_eps) >= 0real,
            real_dy(summary.step_mag) >= 0real,
            k < trips,
    ;
    let res = fma_rn_f32(arch, word_a, word_b, word_acc);
    assert(exists|w: int| res.allows(w));
    let run_next = Run {
        last: k as u32,
        stride: stride_a,
        pair: match raw_pair {
            Some((b, sb)) => Some((b.at(t), sb)),
            None => None,
        },
    };
    reveal(affine::series);
    if k > 0 {
        let run_prev = Run { last: (k - 1) as u32, ..run_next };
        assert(affine::series(a.at(t), run_next, (k - 1) as nat, at) == affine::series(
            a.at(t),
            run_prev,
            (k - 1) as nat,
            at,
        )) by {
            lemma_series_last_irrelevant(a.at(t), run_prev, run_next, (k - 1) as nat, at);
        }
    }
    let exact_prev = if k == 0 {
        real_dy(summary.seed)
    } else {
        let run_prev = Run { last: (k - 1) as u32, ..run_next };
        affine::series(a.at(t), run_prev, (k - 1) as nat, at) + real_dy(summary.seed)
    };
    let exact_next = affine::series(a.at(t), run_next, k, at) + real_dy(summary.seed);
    assert(exact_next == da * db + exact_prev) by {
        let term = match raw_pair {
            Some((b, sb)) => at(affine::offset(a.at(t), stride_a, k)) * at(
                affine::offset(b.at(t), sb, k),
            ),
            None => at(affine::offset(a.at(t), stride_a, k)),
        };
        assert(term == da * db);
    }
    assert forall|w: int| #[trigger] res.allows(w) implies summary.invariant_at(
        t,
        a,
        stride_a,
        raw_pair,
        k + 1,
        at,
        w,
        Some(Cut::point(exact_next)),
    ) by {
        assert(st.finite(w));
        assert(abs(st.decode(w) - (da * db + dc)) <= real_dy(summary.step_eps));
        assert(abs(dc - exact_prev) <= real_dy(summary.seed_error) + (k as real) * real_dy(
            summary.step_eps,
        ));
        assert(abs(st.decode(w) - exact_next) <= real_dy(summary.seed_error) + ((k + 1) as real)
            * real_dy(summary.step_eps)) by (nonlinear_arith)
            requires
                exact_next == da * db + exact_prev,
                abs(st.decode(w) - (da * db + dc)) <= real_dy(summary.step_eps),
                abs(dc - exact_prev) <= real_dy(summary.seed_error) + (k as real) * real_dy(
                    summary.step_eps,
                ),
        ;
        let sm = real_dy(summary.step_mag);
        let se = real_dy(summary.step_eps);
        let sb = real_dy(summary.seed_bound);
        assert(abs(st.decode(w)) <= abs(da * db + dc) + se);
        assert(abs(da * db + dc) <= sm + bound_k);
        assert(bound_k + sm + se == sb + ((k + 1) as real) * (sm + se)) by (nonlinear_arith)
            requires
                bound_k == sb + (k as real) * (sm + se),
        ;
        assert(abs(st.decode(w)) <= sb + ((k + 1) as real) * (sm + se));
    }
}

proof fn lemma_series_last_irrelevant(c: Cell, r1: Run, r2: Run, n: nat, at: spec_fn(Cell) -> real)
    requires
        r1.stride == r2.stride,
        r1.pair == r2.pair,
    ensures
        affine::series(c, r1, n, at) == affine::series(c, r2, n, at),
    decreases n,
{
    reveal(affine::series);
    if n > 0 {
        lemma_series_last_irrelevant(c, r1, r2, (n - 1) as nat, at);
    }
}

/// At `k == trips`, the inductive invariant yields `models(summary.result.at(t), ...)`.
pub proof fn lemma_loop_accum_finish(
    summary: LoopAccumSummary,
    acc0: SymFloat,
    trips: u32,
    a: SymCell,
    stride_a: u32,
    range_a: Option<CoreValueRange>,
    pair: Option<(SymCell, u32, Option<CoreValueRange>)>,
    t: u32,
    at: spec_fn(Cell) -> real,
    word: int,
    ideal: Option<Cut>,
)
    requires
        summary.well_formed(acc0, trips, a, stride_a, range_a, pair),
        summary.invariant_at(
            t,
            a,
            stride_a,
            match pair {
                Some((b, sb, _)) => Some((b, sb)),
                None => None,
            },
            trips as nat,
            at,
            word,
            ideal,
        ),
    ensures
        models(summary.result.at(t), at, word, ideal),
{
    if trips == 0 {
        assert(summary.result == acc0);
        assert(affine::eval(summary.result.at(t).ideal, at) == real_dy(summary.seed));
        assert((0nat as real) * real_dy(summary.step_eps) == 0real) by (nonlinear_arith);
        assert((0nat as real) * (real_dy(summary.step_mag) + real_dy(summary.step_eps)) == 0real)
            by (nonlinear_arith);
    } else {
        let r = summary.result.at(t);
        let run = Run {
            last: (trips - 1) as u32,
            stride: stride_a,
            pair: match pair {
                Some((b, sb, _)) => Some((b.at(t), sb)),
                None => None,
            },
        };
        assert(r.ideal.variable == Some(a.at(t)));
        assert(r.ideal.run == run);
        assert(real_dy(r.ideal.scale) == 1real);
        assert(r.ideal.bias == summary.seed);
        assert(affine::eval(r.ideal, at) == affine::series(a.at(t), run, (trips - 1) as nat, at)
            + real_dy(summary.seed)) by (nonlinear_arith)
            requires
                affine::eval(r.ideal, at) == real_dy(r.ideal.scale) * affine::series(
                    a.at(t),
                    run,
                    (trips - 1) as nat,
                    at,
                ) + real_dy(r.ideal.bias),
                real_dy(r.ideal.scale) == 1real,
                r.ideal.bias == summary.seed,
        ;
        assert(real_dy(r.error) >= 0real) by (nonlinear_arith)
            requires
                real_dy(r.error) >= real_dy(summary.seed_error) + (trips as real) * real_dy(
                    summary.step_eps,
                ),
                0real <= real_dy(summary.seed_error),
                0real <= real_dy(summary.step_eps),
                trips > 0,
        ;
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sym_fma_and_bf16_cast_cover_pointwise_and_dot_products() {
        let range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let a = sym_input(
            SymCell {
                buffer: 0,
                scale: 1,
                bias: 0,
            },
            range,
        );
        let one = sym_immediate(0x3f80_0000).unwrap();
        let half = sym_immediate(0x3f00_0000).unwrap();
        let y = sym_fma(a, one, half).unwrap();
        assert_eq!(y.variable, a.variable);
        let bf = sym_cast_bf16(TargetArch::Sm120a, y).unwrap();
        assert!(exact::cmp(bf.error, CoreDy { m: 1, e: -6 }) <= 0);
    }

    #[test]
    fn sym_loop_accumulate_is_o1_for_large_trip_counts() {
        let range = Some(CoreValueRange {
            lo: CoreDy { m: -1, e: 0 },
            hi: CoreDy { m: 1, e: 0 },
        });
        let zero = sym_immediate(0).unwrap();
        let a = SymCell {
            buffer: 0,
            scale: 128,
            bias: 0,
        };
        let b = SymCell {
            buffer: 1,
            scale: 128,
            bias: 0,
        };
        let dot = sym_loop_accumulate(zero, 128, a, 1, range, Some((b, 1, range))).unwrap();
        assert_eq!(dot.result.run.last, 127);
        assert!(exact::cmp(dot.result.error, CoreDy { m: 1, e: -9 }) <= 0);

        let zero_trip = sym_loop_accumulate(zero, 0, a, 1, range, None).unwrap();
        assert!(zero_trip.result.variable.is_none());

        let big = sym_loop_accumulate(zero, 100_000, a, 1, range, Some((b, 1, range))).unwrap();
        assert_eq!(big.result.run.last, 99_999);
    }
}
