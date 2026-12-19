//! Two ordered score passes on one trace. Only dynamic definitions are
//! scheduled; neither a history nor a list of mathematical scores is input.
use super::*;
use crate::hardware::scalar::envelope::shift::Shift;
use verimath_model::opspec::expr::weighted::application::grouped::{self, score::Inputs};
use verimath_model::rounding::interval::completed;

mod controls;

verus! {

pub ghost struct Pass {
    pub sweeps: Seq<Sweep>,
    pub results: Seq<Definition>,
}

impl Pass {
    pub open spec fn scores(self, r: Run) -> Seq<int> {
        Seq::new(self.results.len(), |j: int| self.results[j].word(r))
    }

    pub open spec fn wired(
        self,
        r: Run,
        e: weighted::Environment,
        row: grouped::Row,
        b: Inputs,
    ) -> bool {
        &&& self.sweeps.len() == row.time && self.results.len() == row.time
        &&& forall|j: int|
            0 <= j < row.time ==> {
                let a = #[trigger] self.sweeps[j];
                &&& a.terms.len() == 128
                &&& a.wired(r, e, b.query(row), b.key(row, j), 128)
                &&& linked(r, a.acc(128), self.results[j])
                &&& a.seed.at < self.results[j].at
            }
        &&& forall|i: int, j: int|
            0 <= i < j < row.time ==> (#[trigger] self.results[i]).at < (
            #[trigger] self.sweeps[j]).seed.at
    }

    pub open spec fn before(self, next: Pass) -> bool {
        forall|i: int, j: int|
            0 <= i < self.results.len() && 0 <= j < next.sweeps.len() ==> (
            #[trigger] self.results[i]).at < (#[trigger] next.sweeps[j]).seed.at
    }

    pub open spec fn shift(self, r: Run, row: grouped::Row) -> Shift {
        Shift {
            arch: r.ctx.target_arch,
            scores: self.scores(r),
            active: Seq::new(row.time as nat, |j: int| j <= row.i()),
            sentinel: 0xc1800000,
            scale: 0x3fb8aa3b,
        }
    }
}

pub open spec fn bracket(x: Cut, word: int) -> bool {
    let y = Storage::F32.decode(word);
    &&& Storage::F32.finite(word)
    &&& -12real < y < 12real
    &&& x.wf()
    &&& x.above(y - 1real / 4096real)
    &&& x.below(y + 1real / 4096real)
}

proof fn reference(e: weighted::Environment, row: grouped::Row, b: Inputs, j: int)
    requires
        row.width == 128,
        0 <= j < row.time,
    ensures
        b.scores(e, row)[j] == dot::scale::ideal(b.dot(e, row, j).x),
{
    lemma_point(128real);
    lemma_point_order(0real, 128real);
    root::lemma_sqrt(Cut::point(128real));
    reveal(Cut::div);
}

proof fn key(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    p: Pass,
    q: Pass,
    j: int,
)
    requires
        r.bound(e),
        row.width == 128,
        0 <= j < row.time,
        p.wired(r, e, row, b),
        q.wired(r, e, row, b),
    ensures
        p.results[j].written(r),
        q.results[j].written(r),
        p.sweeps[j].history(r, 128) == q.sweeps[j].history(r, 128),
        p.results[j].word(r) == q.results[j].word(r),
        bracket(b.scores(e, row)[j], p.results[j].word(r)),
{
    hide(Run::bound);
    hide(Sweep::wired);
    hide(Sweep::issued);
    hide(dot::Operands::history);
    hide(dot::Operands::bounded);
    hide(dot::accurate);
    hide(linked);
    hide(mul_rn_f32);
    hide(Definition::word);
    hide(Definition::reaches);
    let left = b.query(row);
    let right = b.key(row, j);
    let a = p.sweeps[j];
    let c = q.sweeps[j];
    lemma_scale(r, e, left, right, a, p.results[j]);
    lemma_scale(r, e, left, right, c, q.results[j]);
    dot::scale::lemma_repeat(
        r.ctx.target_arch,
        r.ctx.target_arch,
        words(e, left, right),
        0,
        a.history(r, 128),
        c.history(r, 128),
        p.results[j].word(r),
        q.results[j].word(r),
    );
    reference(e, row, b, j);
}

proof fn margins()
    ensures
        ({
            let t = Storage::F32;
            &&& t.finite(0xc1800000) && t.decode(0xc1800000) == -16real
            &&& t.finite(0x3fb8aa3b) && t.decode(0x3fb8aa3b) == 12102203real / 8388608real
            &&& t.castable(32real) && t.castable(64real * t.decode(0x3fb8aa3b))
        }),
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0xc1800000) && t.decode(0xc1800000) == -16real
        &&& t.finite(0x3fb8aa3b) && t.decode(0x3fb8aa3b) == 12102203real / 8388608real
        &&& t.castable(32real) && t.castable(64real * t.decode(0x3fb8aa3b))
    }) by (compute);
}

pub open spec fn correlated(r: Run, p: Pass, q: Pass, j: int, x: Cut, y: int) -> bool {
    &&& p.results[j].written(r) && q.results[j].written(r)
    &&& p.results[j].at < q.results[j].at
    &&& p.sweeps[j].history(r, 128) == q.sweeps[j].history(r, 128)
    &&& y == p.results[j].word(r) && y == q.results[j].word(r)
    &&& bracket(x, y)
}

/// Both passes include future keys. Their scores are finite even though
/// those slots will select the running or final maximum instead.
pub proof fn lemma_rows(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    p: Pass,
    q: Pass,
) -> (s: Shift)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        p.wired(r, e, row, b),
        q.wired(r, e, row, b),
        p.before(q),
    ensures
        s == p.shift(r, row),
        s == q.shift(r, row),
        s.scores == p.scores(r),
        s.scores == q.scores(r),
        s.scores.len() == row.time,
        s.active == b.samples(e, row).active,
        0 <= row.i() < row.time,
        s.active[row.i()],
        forall|j: int| 0 <= j < row.time ==> (#[trigger] s.active[j] == (j <= row.i())),
        s.eligible(),
        s.ready(32real),
        s.scale == completed::nearest(Cut::point(2real).log().reciprocal()),
        forall|j: int|
            0 <= j < row.time ==> correlated(
                r,
                p,
                q,
                j,
                b.scores(e, row)[j],
                #[trigger] s.scores[j],
            ),
{
    hide(Run::bound);
    hide(Sweep::wired);
    hide(linked);
    hide(Definition::written);
    hide(Definition::word);
    hide(Sweep::history);
    hide(Inputs::dot);
    grouped::lemma_domains(row, 0, 0);
    let s = p.shift(r, row);
    assert forall|j: int| 0 <= j < row.time implies correlated(
        r,
        p,
        q,
        j,
        b.scores(e, row)[j],
        #[trigger] s.scores[j],
    ) by {
        key(r, e, row, b, p, q, j);
        assert(p.results[j].at < q.sweeps[j].seed.at);
    }
    assert(s.scores =~= q.scores(r));
    assert(s.active =~= b.samples(e, row).active);
    assert(s.active[row.i()]);
    margins();
    assert(s.eligible());
    assert(s.ready(32real));
    completed::lemma_inverse_log_nearest();
    s
}

} // verus!
