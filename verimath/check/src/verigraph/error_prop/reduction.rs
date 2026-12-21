//! Completed-real folds. Extrema preserve the uniform envelope. A nonnegative
//! sum also preserves any lower bound proved separately for its first term.
use super::super::compose::*;
use super::super::cut_env::*;
use super::lemmas::*;
use super::spec::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantities;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

#[allow(dead_code)]
pub(super) ghost struct Reduction {
    pub s: OpSpec,
    pub dims: spec_fn(u32) -> int,
    pub scalars: spec_fn(u32) -> int,
    pub bufs: spec_fn(u32) -> IdealTensor,
    pub coords: Seq<int>,
    pub locals: Seq<Value>,
    pub kind: ReduceKind,
    pub body: ValueId,
    pub hi: int,
    pub bound: AbsReal,
}

impl Reduction {
    pub(super) open spec fn term(self, i: int) -> Value {
        eval_node_ideal(
            &self.s,
            self.s.math.nodes@,
            self.dims,
            self.scalars,
            self.bufs,
            self.coords,
            seq![Value::Int(i)] + self.locals,
            &self.body,
        )
    }

    pub(super) open spec fn result(self, i: int, acc: Value) -> Value {
        eval_steps_ideal(
            &self.s,
            self.s.math.nodes@,
            self.dims,
            self.scalars,
            self.bufs,
            self.coords,
            self.locals,
            Some(self.kind),
            self.body,
            i,
            self.hi,
            acc,
        )
    }

    proof fn step(self, c: Value, x: Value, t: Value, y: Value)
        requires
            self.kind is Max || self.kind is Min,
            flat(self.bound.env),
            abs_real_sound(self.bound, c, x),
            abs_real_sound(self.bound, t, y),
        ensures
            value_valid(t),
            value_valid(y),
            value_valid(combine_reduce(self.kind, c, t)),
            value_valid(combine_reduce(self.kind, x, y)),
            abs_real_sound(
                self.bound,
                combine_reduce(self.kind, c, t),
                combine_reduce(self.kind, x, y),
            ),
    {
        let op = if self.kind is Max {
            BinaryOp::Max
        } else {
            BinaryOp::Min
        };
        select_flat(self.bound, op, c, t, x, y);
        lemma_abs_val_valid(AbsVal::Real(self.bound), t, y);
        lemma_abs_val_valid(
            AbsVal::Real(self.bound),
            combine_reduce(self.kind, c, t),
            combine_reduce(self.kind, x, y),
        );
    }

    pub(super) proof fn concrete(self, inp: &InputState, lc: Seq<Value>, i: int, c: Value, x: Value)
        requires
            self.kind is Max || self.kind is Min,
            flat(self.bound.env),
            abs_real_sound(self.bound, c, x),
            forall|k: int|
                i <= k < self.hi ==> abs_real_sound(
                    self.bound,
                    eval_node(
                        &self.s,
                        self.s.math.nodes@,
                        inp,
                        self.coords,
                        seq![Value::Int(k)] + lc,
                        &self.body,
                    ),
                    self.term(k),
                ),
        ensures
            abs_real_sound(
                self.bound,
                eval_steps(
                    &self.s,
                    self.s.math.nodes@,
                    inp,
                    self.coords,
                    lc,
                    Some(self.kind),
                    self.body,
                    i,
                    self.hi,
                    c,
                ),
                self.result(i, x),
            ),
        decreases self.hi - i,
    {
        if i < self.hi {
            let t = eval_node(
                &self.s,
                self.s.math.nodes@,
                inp,
                self.coords,
                seq![Value::Int(i)] + lc,
                &self.body,
            );
            let y = self.term(i);
            self.step(c, x, t, y);
            self.concrete(
                inp,
                lc,
                i + 1,
                combine_reduce(self.kind, c, t),
                combine_reduce(self.kind, x, y),
            );
        }
    }

    pub(super) proof fn ideal(self, i: int, x: Value)
        requires
            self.kind is Max || self.kind is Min,
            flat(self.bound.env),
            abs_val_ideal_sound(AbsVal::Real(self.bound), x),
            forall|k: int|
                i <= k < self.hi ==> abs_val_ideal_sound(AbsVal::Real(self.bound), self.term(k)),
        ensures
            abs_val_ideal_sound(AbsVal::Real(self.bound), self.result(i, x)),
        decreases self.hi - i,
    {
        if i < self.hi {
            let y = self.term(i);
            let c = lemma_extract_abs_real_witness(self.bound, x);
            let t = lemma_extract_abs_real_witness(self.bound, y);
            self.step(c, x, t, y);
            lemma_witness_abs_real_ideal(
                self.bound,
                combine_reduce(self.kind, c, t),
                combine_reduce(self.kind, x, y),
            );
            self.ideal(i + 1, combine_reduce(self.kind, x, y));
        }
    }
}

impl Reduction {
    proof fn sum_lower(self, i: int, x: Value)
        requires
            self.kind is Sum,
            self.bound.env.ideal_lo.m == 0,
            Quantity::read(x) is Some,
            Quantity::read(x)->Some_0.x.wf(),
            Quantity::read(self.result(i, x)) is Some,
            forall|k: int|
                i <= k < self.hi ==> abs_val_ideal_sound(AbsVal::Real(self.bound), self.term(k)),
        ensures
            Quantity::read(x)->Some_0.x.le(Quantity::read(self.result(i, x))->Some_0.x),
        decreases self.hi - i,
    {
        if i < self.hi {
            let y = self.term(i);
            let _ = lemma_extract_abs_real_witness(self.bound, y);
            let a = Quantity::read(x)->Some_0;
            let b = Quantity::read(y)->Some_0;
            let z = Cut::point(0real);
            cuts::lemma_point(0real);
            crate::model_proofs::opspec::value::lemma_dy_scale(self.bound.env.ideal_lo);
            assert(real_dy(self.bound.env.ideal_lo) == 0real) by (nonlinear_arith)
                requires
                    real_dy(self.bound.env.ideal_lo) == 0real * two(
                        self.bound.env.ideal_lo.e as int,
                    ),
            ;
            limits::lemma_endpoints(b.x, 0real);
            lemma_add_zero(a.x);
            lemma_add(a.x, z);
            lemma_add(a.x, b.x);
            lemma_add_order(z, b.x, a.x);
            agreement::lemma_binary(BinaryOp::Add, x, y);
            quantities::lemma_value(Quantity { x: a.x.add(b.x), mag: a.mag.add(b.mag) });
            let next = combine_reduce(ReduceKind::Sum, x, y);
            self.sum_lower(i + 1, next);
        }
    }

    pub(super) proof fn tighten(self, i: int, first: AbsReal, total: AbsReal, out: AbsReal)
        requires
            self.kind is Sum,
            self.bound.env.ideal_lo.m == 0,
            out == refined(total, first),
            abs_val_ideal_sound(AbsVal::Real(first), self.term(i)),
            forall|k: int|
                i <= k < self.hi ==> abs_val_ideal_sound(AbsVal::Real(self.bound), self.term(k)),
        ensures
            forall|c: Value|
                abs_real_sound(total, c, self.result(i + 1, self.term(i)))
                    ==> #[trigger] abs_real_sound(out, c, self.result(i + 1, self.term(i))),
    {
        let x = self.term(i);
        let y = self.result(i + 1, x);
        let lo = real_dy(first.env.ideal_lo);
        let _ = lemma_extract_abs_real_witness(first, x);
        limits::lemma_endpoints(Quantity::read(x)->Some_0.x, lo);
        assert forall|c: Value| abs_real_sound(total, c, y) implies #[trigger] abs_real_sound(
            out,
            c,
            y,
        ) by {
            self.sum_lower(i + 1, x);
            limits::lemma_endpoints(Quantity::read(y)->Some_0.x, lo);
        }
    }
}

pub(super) open spec fn refined(total: AbsReal, first: AbsReal) -> AbsReal {
    AbsReal { env: CoreErrorEnvelope { ideal_lo: first.env.ideal_lo, ..total.env }, ..total }
}

pub(super) proof fn extend_domain(
    dims: spec_fn(u32) -> int,
    ds: Seq<IntDomain>,
    l: Seq<Value>,
    d: IntDomain,
    k: int,
)
    requires
        local_domains_hold_env(dims, ds, l),
        int_domain_holds_env(dims, d, Value::Int(k)),
    ensures
        local_domains_hold_env(dims, ds.push(d), seq![Value::Int(k)] + l),
{
    let ext = ds.push(d);
    let li = seq![Value::Int(k)] + l;
    assert forall|j: int| 0 <= j < ext.len() implies int_domain_holds_env(
        dims,
        #[trigger] ext[ext.len() - 1 - j],
        li[j],
    ) by {
        if j > 0 {
            assert(ext[ext.len() - 1 - j] == ds[ds.len() - 1 - (j - 1)]);
            assert(li[j] == l[j - 1]);
        }
    }
}

} // verus!
