//! Connect the initial term and uniform body bounds to each reduction induction.
use super::super::cut_env::*;
use super::super::witness::*;
use super::lemmas::*;
use super::reduction::*;
use super::spec::*;
use super::sum_concrete::*;
use super::sum_ideal::*;
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::InputState;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

#[allow(dead_code)]
pub(super) ghost struct FoldBounds {
    pub first: Option<AbsReal>,
    pub uniform: AbsReal,
    pub out: AbsReal,
}

impl Reduction {
    pub(super) open spec fn fits(self, i: int, r: FoldBounds) -> bool {
        &&& i < self.hi
        &&& if self.kind is Sum {
            &&& forall|c: Value, v: Value| #[trigger]
                abs_sum_scaled(self.bound, self.hi - i, c, v) ==> abs_real_sound(r.uniform, c, v)
            &&& match r.first {
                Some(first) => {
                    &&& self.bound.env.ideal_lo.m == 0
                    &&& r.out == refined(r.uniform, first)
                    &&& abs_val_ideal_sound(AbsVal::Real(first), self.term(i))
                },
                None => r.out == r.uniform,
            }
        } else {
            &&& self.kind is Min || self.kind is Max
            &&& flat(r.out.env)
            &&& forall|c: Value, v: Value| #[trigger]
                abs_real_sound(self.bound, c, v) ==> abs_real_sound(r.out, c, v)
        }
    }

    pub(super) open spec fn concrete_term(self, inp: &InputState, lc: Seq<Value>, i: int) -> Value {
        eval_node(
            &self.s,
            self.s.math.nodes@,
            inp,
            self.coords,
            seq![Value::Int(i)] + lc,
            &self.body,
        )
    }

    pub(super) open spec fn concrete_result(
        self,
        inp: &InputState,
        lc: Seq<Value>,
        i: int,
    ) -> Value {
        eval_steps(
            &self.s,
            self.s.math.nodes@,
            inp,
            self.coords,
            lc,
            Some(self.kind),
            self.body,
            i + 1,
            self.hi,
            self.concrete_term(inp, lc, i),
        )
    }

    pub(super) proof fn finish(self, inp: &InputState, lc: Seq<Value>, i: int, r: FoldBounds)
        requires
            self.fits(i, r),
            inp.dims == self.dims,
            inp.scalar_bits == self.scalars,
            forall|k: int|
                i <= k < self.hi ==> abs_real_sound(
                    self.bound,
                    self.concrete_term(inp, lc, k),
                    self.term(k),
                ),
        ensures
            value_valid(self.concrete_term(inp, lc, i)),
            value_valid(self.term(i)),
            abs_real_sound(
                r.out,
                self.concrete_result(inp, lc, i),
                self.result(i + 1, self.term(i)),
            ),
    {
        let c = self.concrete_term(inp, lc, i);
        let v = self.term(i);
        let b = self.bound;
        lemma_abs_val_valid(AbsVal::Real(b), c, v);
        if self.kind is Sum {
            assert(abs_sum_scaled(b, 1, c, v)) by {
                lemma_cut_in_range_iff(Quantity::read(v)->Some_0.mag, 0real, real_dy(b.env.mag_hi));
            }
            assert forall|k: int| i + 1 <= k < self.hi implies abs_real_sound(
                b,
                eval_node(
                    &self.s,
                    self.s.math.nodes@,
                    inp,
                    self.coords,
                    seq![Value::Int(k)] + lc,
                    &self.body,
                ),
                eval_node_ideal(
                    &self.s,
                    self.s.math.nodes@,
                    inp.dims,
                    inp.scalar_bits,
                    self.bufs,
                    self.coords,
                    seq![Value::Int(k)] + self.locals,
                    &self.body,
                ),
            ) by {
                assert(abs_real_sound(b, self.concrete_term(inp, lc, k), self.term(k)));
            }
            lemma_eval_steps_abs_sum(
                &self.s,
                inp,
                self.bufs,
                self.coords,
                lc,
                self.locals,
                self.body,
                i + 1,
                self.hi,
                1,
                c,
                v,
                b,
            );
            let obs = self.concrete_result(inp, lc, i);
            let ideal = self.result(i + 1, v);
            assert(abs_sum_scaled(b, self.hi - i, obs, ideal));
            assert(abs_real_sound(r.uniform, obs, ideal));
            if let Some(first) = r.first {
                assert forall|k: int| i <= k < self.hi implies abs_val_ideal_sound(
                    AbsVal::Real(b),
                    self.term(k),
                ) by {
                    lemma_witness_abs_real_ideal(b, self.concrete_term(inp, lc, k), self.term(k));
                }
                self.tighten(i, first, r.uniform, r.out);
            }
        } else {
            let f = Reduction { bound: r.out, ..self };
            assert forall|k: int| i + 1 <= k < self.hi implies abs_real_sound(
                r.out,
                eval_node(&f.s, f.s.math.nodes@, inp, f.coords, seq![Value::Int(k)] + lc, &f.body),
                f.term(k),
            ) by {
                assert(abs_real_sound(b, self.concrete_term(inp, lc, k), self.term(k)));
            }
            f.concrete(inp, lc, i + 1, c, v);
        }
    }

    pub(super) proof fn finish_ideal(self, i: int, r: FoldBounds)
        requires
            self.fits(i, r),
            forall|k: int|
                i <= k < self.hi ==> abs_val_ideal_sound(AbsVal::Real(self.bound), self.term(k)),
        ensures
            value_valid(self.term(i)),
            abs_val_ideal_sound(AbsVal::Real(r.out), self.result(i + 1, self.term(i))),
    {
        let b = self.bound;
        let v = self.term(i);
        let c = lemma_extract_abs_real_witness(b, v);
        lemma_abs_val_valid(AbsVal::Real(b), c, v);
        if self.kind is Sum {
            assert(abs_sum_scaled(b, 1, c, v)) by {
                lemma_cut_in_range_iff(Quantity::read(v)->Some_0.mag, 0real, real_dy(b.env.mag_hi));
            }
            assert forall|k: int| i + 1 <= k < self.hi implies abs_val_ideal_sound(
                AbsVal::Real(b),
                eval_node_ideal(
                    &self.s,
                    self.s.math.nodes@,
                    self.dims,
                    self.scalars,
                    self.bufs,
                    self.coords,
                    seq![Value::Int(k)] + self.locals,
                    &self.body,
                ),
            ) by {
                assert(abs_val_ideal_sound(AbsVal::Real(b), self.term(k)));
            }
            lemma_eval_steps_abs_sum_ideal(
                &self.s,
                self.dims,
                self.scalars,
                self.bufs,
                self.coords,
                self.locals,
                self.body,
                i + 1,
                self.hi,
                1,
                c,
                v,
                b,
            );
            let ideal = self.result(i + 1, v);
            let obs = choose|x: Value| #[trigger] abs_sum_scaled(b, self.hi - i, x, ideal);
            assert(abs_real_sound(r.uniform, obs, ideal));
            if let Some(first) = r.first {
                self.tighten(i, first, r.uniform, r.out);
            }
            lemma_witness_abs_real_ideal(r.out, obs, ideal);
        } else {
            let f = Reduction { bound: r.out, ..self };
            assert forall|k: int| i <= k < self.hi implies abs_val_ideal_sound(
                AbsVal::Real(r.out),
                f.term(k),
            ) by {
                let x = lemma_extract_abs_real_witness(b, self.term(k));
                lemma_witness_abs_real_ideal(r.out, x, self.term(k));
            }
            lemma_witness_abs_real_ideal(r.out, c, v);
            f.ideal(i + 1, v);
        }
    }
}

} // verus!
