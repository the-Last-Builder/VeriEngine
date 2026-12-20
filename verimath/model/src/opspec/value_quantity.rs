//! Exact operations on the completed field. Native points are a compact
//! representation, not a completeness premise or a second expression graph.
use super::value::*;
use super::*;
use crate::analysis::{
    addition::*, exponential::*, logarithm::*, native, positive::*, ring::quotient, ring::*,
    root::*, Cut,
};
use crate::rounding::interval::completed::codes;
use vstd::prelude::*;

verus! {

pub ghost struct Quantity {
    pub x: Cut,
    pub mag: Cut,
}

impl Quantity {
    pub open spec fn exact(x: Cut) -> Self {
        Self { x, mag: x.abs() }
    }

    pub open spec fn valid(self) -> bool {
        self.x.wf() && self.mag.wf() && self.x.abs().le(self.mag)
    }

    pub open spec fn read(v: Value) -> Option<Self> {
        match v {
            Value::Real(n) if n.valid => Some(Self { x: Cut::point(n.x), mag: Cut::point(n.mag) }),
            Value::Completed(q) => Some(q),
            _ => None,
        }
    }

    /// Retain both components when just one has a point representation.
    pub open spec fn value(self) -> Value {
        match (self.x.native(), self.mag.native()) {
            (Some(x), Some(mag)) => Value::Real(Number { x, mag, valid: true }),
            _ => Value::Completed(self),
        }
    }

    pub open spec fn cast(self, t: Storage) -> Value {
        if self.valid() && codes::castable(t, self.x) && codes::nearest_ok(t, self.x) {
            let x = Cut::point(t.decode(codes::nearest(t, self.x)));
            let mag = if self.mag.le(x.abs()) {
                x.abs()
            } else {
                self.mag
            };
            (Self { x, mag }).value()
        } else {
            Value::Invalid
        }
    }

    pub open spec fn within(self, p: &TolerancePolicy, observed: real) -> bool {
        match p {
            TolerancePolicy::Bounded { abs_tol, rel_tol, scale } => {
                let s = match scale {
                    ToleranceScale::Exact => self.x.abs(),
                    ToleranceScale::Magnitude => self.mag,
                };
                let budget = Cut::point(real_dy(*abs_tol)).add(
                    Cut::point(real_dy(*rel_tol)).mul(s),
                );
                Cut::point(observed).sub(self.x).abs().le(budget)
            },
            _ => false,
        }
    }
}

/// Compare exact values in one completion, never scales or rounded words.
/// A missing ideal cannot satisfy either branch.
pub open spec fn agrees(v: Value, word: Option<Cut>) -> bool {
    match v {
        Value::Real(n) => n.valid && word == Some(Cut::point(n.x)),
        Value::Completed(q) => q.x.wf() && word == Some(q.x),
        _ => false,
    }
}

/// An exact finite sum with the same empty identity and term order as `sum`.
/// This projection has no tolerance scale: the caller still owns error bounds.
pub open spec fn sum_cuts(n: nat, f: spec_fn(int) -> Cut) -> Cut
    decreases n,
{
    if n == 0 {
        Cut::point(0real)
    } else {
        sum_cuts((n - 1) as nat, f).add(f(n - 1))
    }
}

pub open spec fn binary(op: BinaryOp, l: Value, r: Value) -> Value {
    match (Quantity::read(l), Quantity::read(r)) {
        (Some(a), Some(b)) => match op {
            BinaryOp::Add => (Quantity { x: a.x.add(b.x), mag: a.mag.add(b.mag) }).value(),
            BinaryOp::Sub => (Quantity { x: a.x.sub(b.x), mag: a.mag.add(b.mag) }).value(),
            BinaryOp::Mul => (Quantity { x: a.x.mul(b.x), mag: a.mag.mul(b.mag) }).value(),
            BinaryOp::Div if b.x != Cut::point(0real) => (Quantity {
                x: a.x.div(b.x),
                mag: a.mag.div(b.x.abs()),
            }).value(),
            BinaryOp::Min => if a.x.le(b.x) {
                l
            } else {
                r
            },
            BinaryOp::Max => if b.x.le(a.x) {
                l
            } else {
                r
            },
            BinaryOp::Eq => Value::Bool(a.x == b.x),
            BinaryOp::Ne => Value::Bool(a.x != b.x),
            BinaryOp::Lt => Value::Bool(!b.x.le(a.x)),
            BinaryOp::Gt => Value::Bool(!a.x.le(b.x)),
            BinaryOp::Le => Value::Bool(a.x.le(b.x)),
            BinaryOp::Ge => Value::Bool(b.x.le(a.x)),
            _ => Value::Invalid,
        },
        _ => Value::Invalid,
    }
}

pub open spec fn unary(op: UnaryOp, v: Value) -> Value {
    match Quantity::read(v) {
        Some(q) => {
            let x = q.x;
            let one = Cut::point(1real);
            let two = Cut::point(2real);
            match op {
                UnaryOp::Neg => (Quantity { x: x.neg(), ..q }).value(),
                UnaryOp::Abs => (Quantity { x: x.abs(), ..q }).value(),
                UnaryOp::Floor => Value::Int(codes::floor(x)),
                UnaryOp::ToInt if x == Cut::point(codes::floor(x) as real) => Value::Int(
                    codes::floor(x),
                ),
                UnaryOp::Sqrt if x.nonnegative() && q.mag.nonnegative() => (Quantity {
                    x: x.sqrt(),
                    mag: q.mag.sqrt(),
                }).value(),
                UnaryOp::Rsqrt if x.above(0real) => Quantity::exact(one.div(x.sqrt())).value(),
                UnaryOp::Log if x.above(0real) => Quantity::exact(x.log()).value(),
                UnaryOp::Exp => Quantity::exact(x.exp()).value(),
                UnaryOp::Tanh => Quantity::exact(
                    one.sub(two.div(two.mul(x).exp().add(one))),
                ).value(),
                UnaryOp::Silu | UnaryOp::Sigmoid => {
                    let n = if op is Silu {
                        x
                    } else {
                        one
                    };
                    Quantity::exact(n.div(one.add(x.neg().exp()))).value()
                },
                // These series retain their native, partial definitions. Do
                // not mistake an unrepresentable argument for a native zero.
                UnaryOp::Gelu | UnaryOp::Sin | UnaryOp::Cos => match x.native() {
                    Some(r) => match (match op {
                        UnaryOp::Gelu => gelu(r),
                        UnaryOp::Sin => trig(r, 1),
                        _ => trig(r, 0),
                    }) {
                        Some(y) => Value::Real(exact(y)),
                        _ => Value::Invalid,
                    },
                    _ => Value::Invalid,
                },
                _ => Value::Invalid,
            }
        },
        None => Value::Invalid,
    }
}

} // verus!
