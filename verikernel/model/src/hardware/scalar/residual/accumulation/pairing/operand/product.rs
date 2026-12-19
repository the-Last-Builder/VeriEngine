//! Ordered inner products on a single dynamic trace. The schedule identifies
//! definitions, never values. Loads may be hoisted and the accumulator may
//! change registers; each use must still see its own producer.
use super::*;
use crate::hardware::scalar::inner_product as dot;
use crate::operational::scalar as op;
use live::trace;
use verimath_model::opspec::expr::inner_product::indexed;

mod controls;
pub mod ideal;
pub mod input;
pub mod maximum;
pub mod scale;
pub mod weights;

verus! {

pub ghost struct Definition {
    pub at: nat,
    pub reg: RegF32,
}

impl Definition {
    pub open spec fn word(self, r: Run) -> int {
        spec_current_f(r.before(self.at + 1), self.reg)->Ok_0
    }

    pub open spec fn written(self, r: Run) -> bool {
        spec_current_f(r.before(self.at + 1), self.reg) == Ok(self.word(r))
    }

    pub open spec fn reaches(self, r: Run, consumer: nat) -> bool {
        &&& self.at < consumer
        &&& spec_current_f(r.before(consumer), self.reg) == Ok(self.word(r))
        &&& forall|j: nat|
            self.at < j <= consumer ==> spec_current_f(#[trigger] r.before(j), self.reg) == Ok(
                self.word(r),
            )
    }

    pub open spec fn zero(self, r: Run) -> bool {
        let s = r.before(self.at);
        &&& s.pc < r.lines.len()
        &&& r.lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: self.reg, src_f32: F32Operand::Bits { bits: 0 } },
        })
    }
}

proof fn lemma_carry(r: Run, src: Definition, consumer: nat)
    requires
        trace::path(r, consumer + 1),
        trace::clear(r, src.at, consumer, src.reg),
    ensures
        spec_current_f(r.before(src.at + 1), src.reg) == spec_current_f(
            r.before(consumer),
            src.reg,
        ),
        src.written(r) ==> src.reaches(r, consumer),
{
    hide(spec_trace_state_after);
    hide(spec_step);
    trace::lemma_carry(r, src.at, consumer, src.reg, src.at + 1);
    assert forall|j: nat| src.at < j <= consumer implies spec_current_f(
        #[trigger] r.before(j),
        src.reg,
    ) == spec_current_f(r.before(consumer), src.reg) by {
        trace::lemma_carry(r, src.at, consumer, src.reg, j);
    }
}

pub ghost struct Term {
    pub left: Definition,
    pub right: Definition,
    pub result: Definition,
}

impl Term {
    pub open spec fn fma(self, prior: Definition) -> KernelInst {
        KernelInst::FmaRnF32 {
            dst_f: self.result.reg,
            a_f: self.left.reg,
            b_f: self.right.reg,
            c_f: prior.reg,
        }
    }

    pub open spec fn linked(self, r: Run, prior: Definition) -> bool {
        let k = self.result.at;
        let s = r.before(k);
        &&& s.pc < r.lines.len()
        &&& r.lines[s.pc as int] == (FlatPtxLine::Inst { inst: self.fma(prior) })
        &&& trace::clear(r, prior.at, k, prior.reg)
    }
}

/// Shared by any two sweeps over the original rows, including signed zeros.
/// The actual registers are proved equal to these words, not chosen from them.
pub open spec fn words(
    e: weighted::Environment,
    left: indexed::Row,
    right: indexed::Row,
) -> dot::Operands {
    dot::Operands {
        left: |d: int| left.bits(e, d) * 65536,
        right: |d: int| right.bits(e, d) * 65536,
    }
}

pub ghost struct Sweep {
    pub seed: Definition,
    pub terms: Seq<Term>,
}

impl Sweep {
    pub open spec fn acc(self, d: int) -> Definition {
        if d == 0 {
            self.seed
        } else {
            self.terms[d - 1].result
        }
    }

    pub open spec fn history(self, r: Run, n: nat) -> Seq<int> {
        Seq::new(n + 1, |d: int| self.acc(d).word(r))
    }

    /// No restriction on static PCs, choice ordinals or instruction gaps.
    pub open spec fn wired(
        self,
        r: Run,
        e: weighted::Environment,
        left: indexed::Row,
        right: indexed::Row,
        n: nat,
    ) -> bool {
        &&& n <= self.terms.len() && n <= 128
        &&& input::declared(e, left) && input::declared(e, right)
        &&& self.seed.zero(r) && trace::path(r, self.seed.at + 1)
        &&& forall|d: int|
            0 <= d < n ==> {
                let t = #[trigger] self.terms[d];
                let k = t.result.at;
                &&& trace::path(r, k + 1)
                &&& t.linked(r, self.acc(d))
                &&& t.left.load(r, e, input::cell(left, d), k)
                &&& t.right.load(r, e, input::cell(right, d), k)
            }
    }

    pub open spec fn issued(
        self,
        r: Run,
        e: weighted::Environment,
        left: indexed::Row,
        right: indexed::Row,
        d: int,
    ) -> bool {
        let t = self.terms[d];
        let k = t.result.at;
        let prior = self.acc(d);
        &&& t.left.supplied(r, e, left, d, k)
        &&& t.right.supplied(r, e, right, d, k)
        &&& prior.reaches(r, k)
        &&& t.result.written(r)
        &&& words(e, left, right).step(r.ctx.target_arch, d, prior.word(r)).allows(t.result.word(r))
    }

    pub open spec fn observed(
        self,
        r: Run,
        e: weighted::Environment,
        left: indexed::Row,
        right: indexed::Row,
        n: nat,
    ) -> bool {
        let w = words(e, left, right);
        let xs = indexed::factors(e, left, right);
        let h = self.history(r, n);
        &&& self.seed.written(r) && self.seed.word(r) == 0
        &&& forall|d: int| 0 <= d < n ==> #[trigger] self.issued(r, e, left, right, d)
        &&& w.bounded(xs, 0, n as int)
        &&& w.history(r.ctx.target_arch, 0, n as int, h)
        &&& h.last() == self.acc(n as int).word(r) && self.acc(n as int).written(r)
        &&& dot::accurate(xs, 0, n as int, h.last())
    }
}

proof fn lemma_zero(r: Run, seed: Definition)
    requires
        seed.zero(r),
        trace::path(r, seed.at + 1),
    ensures
        seed.written(r),
        seed.word(r) == 0,
{
    hide(spec_trace_state_after);
    assert(spec_step(r.lines, r.ctx, r.before(seed.at)) == StepOutcome::Next(
        r.before(seed.at + 1),
    ));
}

proof fn lemma_fma(r: Run, t: Term, prior: Definition)
    requires
        t.linked(r, prior),
        trace::path(r, t.result.at + 1),
        trace::clear(r, t.left.at, t.result.at, t.left.reg),
        trace::clear(r, t.right.at, t.result.at, t.right.reg),
    ensures
        prior.reaches(r, t.result.at),
        t.result.written(r),
        fma_rn_f32(r.ctx.target_arch, t.left.word(r), t.right.word(r), prior.word(r)).allows(
            t.result.word(r),
        ),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(fma_rn_f32);
    let k = t.result.at;
    let s = r.before(k);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(k + 1)));
    op::lemma_scalar_step(r.lines, r.ctx, s, t.fma(prior), t.result.reg, k);
    assert(op::spec_scalar_result(t.fma(prior), r.ctx.target_arch, s) is Ok);
    reveal(op::spec_scalar_result);
    lemma_carry(r, prior, k);
    lemma_carry(r, t.left, k);
    lemma_carry(r, t.right, k);
}

proof fn lemma_term(
    r: Run,
    e: weighted::Environment,
    left: indexed::Row,
    right: indexed::Row,
    sweep: Sweep,
    n: nat,
    d: int,
)
    requires
        r.bound(e),
        sweep.wired(r, e, left, right, n),
        0 <= d < n,
    ensures
        sweep.issued(r, e, left, right, d),
        words(e, left, right).paired(indexed::factors(e, left, right), d),
{
    hide(Run::bound);
    hide(trace::path);
    hide(trace::clear);
    hide(live::original);
    hide(Run::fetched);
    hide(Definition::reaches);
    hide(Definition::word);
    hide(fma_rn_f32);
    let t = sweep.terms[d];
    let k = t.result.at;
    input::lemma_supply(r, e, left, d, t.left, k);
    input::lemma_supply(r, e, right, d, t.right, k);
    lemma_fma(r, t, sweep.acc(d));
}

/// The induction follows the physical destination after every dynamic FMA,
/// including when the next instruction reuses an operand as its destination.
pub proof fn lemma_prefix(
    r: Run,
    e: weighted::Environment,
    left: indexed::Row,
    right: indexed::Row,
    sweep: Sweep,
    n: nat,
)
    requires
        r.bound(e),
        sweep.wired(r, e, left, right, n),
    ensures
        sweep.observed(r, e, left, right, n),
    decreases n,
{
    hide(Run::bound);
    hide(trace::path);
    hide(Definition::zero);
    hide(Definition::load);
    hide(Definition::supplied);
    hide(Definition::reaches);
    hide(Definition::word);
    hide(Definition::written);
    hide(Term::linked);
    hide(dot::Operands::step);
    hide(dot::Operands::paired);
    hide(dot::accurate);
    let h = sweep.history(r, n);
    let w = words(e, left, right);
    let xs = indexed::factors(e, left, right);
    if n == 0 {
        lemma_zero(r, sweep.seed);
    } else {
        let d = n - 1;
        lemma_prefix(r, e, left, right, sweep, d as nat);
        lemma_term(r, e, left, right, sweep, n, d);
        assert(h.drop_last() =~= sweep.history(r, d as nat));
        assert(h[d] == sweep.acc(d).word(r));
        assert(h.last() == sweep.terms[d].result.word(r));
    }
    assert(w.history(r.ctx.target_arch, 0, n as int, h));
    dot::lemma_prefix(r.ctx.target_arch, w, xs, 0, n as int, h);
}

/// Either sweep can use a different layout, instruction schedule, target and
/// choice stream. Neither intermediate agreement nor decoded equality is input.
pub proof fn lemma_repeat(
    e: weighted::Environment,
    left: indexed::Row,
    right: indexed::Row,
    r: Run,
    a: Sweep,
    s: Run,
    b: Sweep,
    n: nat,
)
    requires
        r.bound(e),
        s.bound(e),
        a.wired(r, e, left, right, n),
        b.wired(s, e, left, right, n),
    ensures
        a.observed(r, e, left, right, n),
        b.observed(s, e, left, right, n),
        a.history(r, n) == b.history(s, n),
        forall|d: int|
            0 <= d < n ==> {
                let t = #[trigger] a.terms[d];
                &&& t.left.word(r) == b.terms[d].left.word(s)
                &&& t.right.word(r) == b.terms[d].right.word(s)
            },
{
    hide(Run::bound);
    hide(Sweep::wired);
    hide(dot::Operands::history);
    hide(dot::Operands::bounded);
    hide(dot::Operands::step);
    hide(dot::accurate);
    hide(Run::fetched);
    hide(Run::event);
    hide(Definition::reaches);
    hide(Definition::word);
    lemma_prefix(r, e, left, right, a, n);
    lemma_prefix(s, e, left, right, b, n);
    dot::lemma_repeat(
        r.ctx.target_arch,
        s.ctx.target_arch,
        words(e, left, right),
        0,
        n as int,
        a.history(r, n),
        b.history(s, n),
    );
    assert forall|d: int| 0 <= d < n implies {
        let t = #[trigger] a.terms[d];
        &&& t.left.word(r) == b.terms[d].left.word(s)
        &&& t.right.word(r) == b.terms[d].right.word(s)
    } by {
        assert(a.issued(r, e, left, right, d));
        assert(b.issued(s, e, left, right, d));
    }
}

} // verus!
