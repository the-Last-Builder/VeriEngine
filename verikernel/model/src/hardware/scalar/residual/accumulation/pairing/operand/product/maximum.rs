//! First-pass masked maxima. Score producers and comparison operands are
//! supplied separately; the selected and accumulated words come from the run.
use super::*;
use envelope::shift;
use live::weight::predicate;

mod controls;

verus! {

pub ghost struct Update {
    pub compare: nat,
    pub mask: Pred,
    pub selected: Definition,
    pub result: Definition,
}

impl Update {
    pub open spec fn select(self, prior: Definition, score: Definition) -> KernelInst {
        KernelInst::SelpF32 {
            dst_f: self.selected.reg,
            a_f32: F32Operand::Reg { reg: prior.reg },
            b_f: score.reg,
            pred: self.mask,
        }
    }

    pub open spec fn combine(self, prior: Definition) -> KernelInst {
        KernelInst::MaxF32 { dst_f: self.result.reg, lhs_f: prior.reg, rhs_f: self.selected.reg }
    }

    pub open spec fn linked(
        self,
        r: Run,
        prior: Definition,
        score: Definition,
        active: bool,
    ) -> bool {
        let a = self.selected.at;
        let b = self.result.at;
        let s = r.before(a);
        let t = r.before(b);
        &&& trace::path(r, a + 1) && trace::path(r, b + 1)
        &&& s.pc < r.lines.len() && t.pc < r.lines.len()
        &&& r.lines[s.pc as int] == (FlatPtxLine::Inst { inst: self.select(prior, score) })
        &&& r.lines[t.pc as int] == (FlatPtxLine::Inst { inst: self.combine(prior) })
        &&& predicate::aligned(r, self.compare, a, self.mask, active)
        &&& trace::clear(r, score.at, a, score.reg)
        &&& prior.at < a && trace::clear(r, prior.at, b, prior.reg)
        &&& trace::clear(r, a, b, self.selected.reg)
    }
}

pub ghost struct Pass {
    pub seed: Definition,
    pub updates: Seq<Update>,
}

impl Pass {
    pub open spec fn acc(self, i: int) -> Definition {
        if i == 0 {
            self.seed
        } else {
            self.updates[i - 1].result
        }
    }

    pub open spec fn initialized(self, r: Run, x: shift::Shift) -> bool {
        let s = r.before(self.seed.at);
        &&& trace::path(r, self.seed.at + 1)
        &&& s.pc < r.lines.len()
        &&& r.lines[s.pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f, src_f32: F32Operand::Bits { bits } },
        } && dst_f == self.seed.reg && bits as int == x.sentinel
    }

    pub open spec fn wired(self, r: Run, x: shift::Shift, scores: Seq<Definition>) -> bool {
        &&& x.arch == r.ctx.target_arch
        &&& scores.len() == x.scores.len() && self.updates.len() == scores.len()
        &&& self.initialized(r, x)
        &&& forall|i: int|
            0 <= i < scores.len() ==> {
                let u = #[trigger] self.updates[i];
                &&& scores[i].written(r) && scores[i].word(r) == x.scores[i]
                &&& u.linked(r, self.acc(i), scores[i], x.active[i])
            }
    }

    pub open spec fn issued(
        self,
        r: Run,
        x: shift::Shift,
        scores: Seq<Definition>,
        i: int,
    ) -> bool {
        let u = self.updates[i];
        let prior = self.acc(i);
        let a = u.selected.at;
        let b = u.result.at;
        &&& spec_current_p(r.before(a), u.mask) == Ok(!x.active[i])
        &&& scores[i].reaches(r, a) && prior.reaches(r, a) && prior.reaches(r, b)
        &&& prior.word(r) == x.prefix(i as nat)
        &&& u.selected.written(r) && u.selected.reaches(r, b)
        &&& u.selected.word(r) == x.present(i, prior.word(r))
        &&& u.result.written(r) && u.result.word(r) == x.prefix((i + 1) as nat)
        &&& max_f32(x.arch, prior.word(r), u.selected.word(r)).allows(u.result.word(r))
        &&& !x.active[i] ==> u.result.word(r) == prior.word(r)
    }

    pub open spec fn observed(
        self,
        r: Run,
        x: shift::Shift,
        scores: Seq<Definition>,
        n: nat,
    ) -> bool {
        &&& self.seed.written(r) && self.seed.word(r) == x.sentinel
        &&& forall|i: int| 0 <= i < n ==> #[trigger] self.issued(r, x, scores, i)
        &&& self.acc(n as int).written(r) && self.acc(n as int).word(r) == x.prefix(n)
    }
}

proof fn seed(r: Run, x: shift::Shift, pass: Pass)
    requires
        pass.initialized(r, x),
    ensures
        pass.seed.written(r),
        pass.seed.word(r) == x.sentinel,
{
    hide(spec_trace_state_after);
    let k = pass.seed.at;
    assert(spec_step(r.lines, r.ctx, r.before(k)) == StepOutcome::Next(r.before(k + 1)));
}

// Unfold the transfer without the quantified path and reaching definitions.
proof fn select_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    u: Update,
    prior: Definition,
    score: Definition,
    active: bool,
    m: int,
    y: int,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst { inst: u.select(prior, score) }),
        spec_step(lines, ctx, s) == StepOutcome::Next(t),
        spec_current_p(s, u.mask) == Ok(!active),
        spec_current_f(s, prior.reg) == Ok(m),
        spec_current_f(s, score.reg) == Ok(y),
    ensures
        spec_current_f(t, u.selected.reg) == Ok(
            if active {
                y
            } else {
                m
            },
        ),
{
}

proof fn select(r: Run, u: Update, prior: Definition, score: Definition, active: bool)
    requires
        u.linked(r, prior, score, active),
        prior.written(r),
        score.written(r),
    ensures
        prior.reaches(r, u.selected.at),
        score.reaches(r, u.selected.at),
        spec_current_p(r.before(u.selected.at), u.mask) == Ok(!active),
        u.selected.written(r),
        u.selected.word(r) == (if active {
            score.word(r)
        } else {
            prior.word(r)
        }),
{
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(Definition::reaches);
    let a = u.selected.at;
    assert(trace::clear(r, prior.at, a, prior.reg));
    lemma_carry(r, prior, a);
    lemma_carry(r, score, a);
    predicate::lemma_aligned(r, u.compare, a, u.mask, active, a);
    assert(spec_step(r.lines, r.ctx, r.before(a)) == StepOutcome::Next(r.before(a + 1)));
    select_step(
        r.lines,
        r.ctx,
        r.before(a),
        r.before(a + 1),
        u,
        prior,
        score,
        active,
        prior.word(r),
        score.word(r),
    );
}

proof fn combine(r: Run, u: Update, prior: Definition, score: Definition, active: bool)
    requires
        u.linked(r, prior, score, active),
    ensures
        prior.reaches(r, u.result.at),
        u.selected.reaches(r, u.result.at),
        u.result.written(r),
        max_f32(r.ctx.target_arch, prior.word(r), u.selected.word(r)).allows(u.result.word(r)),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(max_f32);
    hide(predicate::aligned);
    let b = u.result.at;
    let t = r.before(b);
    assert(spec_step(r.lines, r.ctx, t) == StepOutcome::Next(r.before(b + 1)));
    op::lemma_scalar_step(r.lines, r.ctx, t, u.combine(prior), u.result.reg, b);
    reveal(op::spec_scalar_result);
    lemma_carry(r, prior, b);
    lemma_carry(r, u.selected, b);
}

/// Both inputs are read before either destination is written. In particular,
/// the selected word can replace the score and the max can replace its prior.
pub proof fn lemma_prefix(r: Run, x: shift::Shift, scores: Seq<Definition>, pass: Pass, n: nat)
    requires
        x.finite(),
        pass.wired(r, x, scores),
        n <= scores.len(),
    ensures
        pass.observed(r, x, scores, n),
    decreases n,
{
    hide(Pass::initialized);
    hide(Update::linked);
    hide(Definition::written);
    hide(Definition::word);
    hide(Definition::reaches);
    hide(spec_trace_state_after);
    hide(max_f32);
    if n == 0 {
        seed(r, x, pass);
    } else {
        let i = n - 1;
        let u = pass.updates[i];
        let prior = pass.acc(i);
        lemma_prefix(r, x, scores, pass, i as nat);
        select(r, u, prior, scores[i], x.active[i]);
        combine(r, u, prior, scores[i], x.active[i]);
        x.lemma_prefix(n);
        assert(u.selected.word(r) == x.present(i, prior.word(r)));
        assert(u.result.word(r) == x.prefix(n));
        assert(pass.issued(r, x, scores, i));
    }
}

/// The live definition has the exact prefix bits. Attainment is decoded:
/// a tied active zero need not have the same sign as the chosen maximum.
pub proof fn lemma_maximum(
    r: Run,
    x: shift::Shift,
    span: real,
    scores: Seq<Definition>,
    pass: Pass,
    consumer: nat,
) -> (k: int)
    requires
        x.ready(span),
        pass.wired(r, x, scores),
        trace::path(r, consumer + 1),
        ({
            let last = pass.acc(x.scores.len() as int);
            trace::clear(r, last.at, consumer, last.reg)
        }),
    ensures
        pass.observed(r, x, scores, x.scores.len()),
        0 <= k < x.scores.len(),
        x.active[k],
        ({
            let last = pass.acc(x.scores.len() as int);
            &&& last.reaches(r, consumer)
            &&& spec_current_f(r.before(consumer), last.reg) == Ok(x.maximum())
            &&& last.word(r) == x.maximum() && Storage::F32.finite(last.word(r))
            &&& Storage::F32.decode(x.scores[k]) == Storage::F32.decode(last.word(r))
            &&& forall|i: int|
                0 <= i < x.scores.len() && #[trigger] x.active[i] ==> Storage::F32.decode(
                    x.scores[i],
                ) <= Storage::F32.decode(last.word(r))
        }),
{
    hide(trace::path);
    hide(trace::clear);
    hide(Definition::written);
    hide(Definition::word);
    hide(Pass::issued);
    hide(Update::linked);
    hide(spec_trace_state_after);
    hide(max_f32);
    let n = x.scores.len();
    lemma_prefix(r, x, scores, pass, n);
    lemma_carry(r, pass.acc(n as int), consumer);
    x.lemma_maximum()
}

} // verus!
