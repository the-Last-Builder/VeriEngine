//! The key interval is half open. Prefixes end at the first excluded
//! logical token, which can be in the middle of a physical page.
use super::distance::*;
use super::domain::*;
use super::number::*;
use super::ratio::*;
use super::row::*;
use super::statistics::*;
use crate::tiled::tail_gemm::grid::*;
use verikernel_model::hardware::scalar::inner_product::scale;

verus! {

pub ghost struct Slice {
    pub row: Row,
    pub part: int,
    pub split: bool,
}

impl Slice {
    pub open spec fn lo(self) -> int {
        self.part * 2048
    }

    pub open spec fn cap(self) -> int {
        self.lo() + if self.split {
            2048int
        } else {
            4096int
        }
    }

    pub open spec fn hi(self) -> int {
        if self.row.end() < self.cap() {
            self.row.end()
        } else {
            self.cap()
        }
    }

    pub open spec fn legal(self, s: &OpSpec, k: Stage) -> bool {
        self.row.valid(s, k) && self.split == (k is Parts) && (self.part == 0 || (self.split
            && self.part == 1))
    }

    pub open spec fn stat(self) -> Shape {
        let r = self.row;
        seq![self.part, r.b, r.h, r.i]
    }

    pub open spec fn pos(self) -> Shape {
        if self.split {
            self.stat().push(self.row.c)
        } else {
            self.row.coordinate()
        }
    }

    pub open spec fn peak(self, j: int) -> Cut {
        peak(self.row.data().scores, self.lo(), j)
    }

    pub open spec fn fold(self, j: int) -> Totals {
        self.row.data().fold(self.lo(), j, self.peak(self.hi()))
    }

    pub open spec fn mean(self) -> Cut {
        normalized(self.row.data().fold(0, self.hi(), pt(0real)))
    }
}

pub proof fn segment(s: &OpSpec, k: Stage, x: Slice)
    requires
        x.legal(s, k),
    ensures
        0 <= x.lo() < x.hi() <= x.row.end() <= 4096,
        x.split ==> 512 <= x.hi() - x.lo() <= 2048 && (x.part == 0 ==> x.hi() == 2048),
        !x.split || x.part == 1 ==> x.hi() == x.row.end(),
{
    causal(s, k, x.row);
}

pub proof fn ideal(s: &OpSpec, k: Stage, r: Row)
    requires
        r.valid(s, k),
    ensures
        good(r.data()),
        !(k is Direct) ==> super::mass::bounded_scores(r.data()),
        r.data().active.len() == r.end(),
{
    causal(s, k, r);
    if !(k is Direct) {
        super::mass::scores(s, k, r);
    }
    let xs = r.data();
    assert forall|j: int| 0 <= j < xs.active.len() implies {
        &&& #[trigger] xs.active[j]
        &&& bounded(xs.values[j], 1real)
        &&& bounded(xs.scores[j], 13real)
    } by {
        samples_at(s, k, r, j);
        score_at(r, TargetArch::Sm90a, j);
        let x = val(r.value(j));
        native(x, x, 1real);
    }
    assert forall|j: int|
        0 <= j < xs.active.len() && #[trigger] xs.active[j] implies xs.scores[j].wf()
        && xs.values[j].wf() by {
        assert(bounded(xs.scores[j], 13real));
        assert(bounded(xs.values[j], 1real));
    }
    assert(xs.wf());
    assert(good(xs));
}

pub proof fn online(s: &OpSpec, k: Stage, r: Row, arch: TargetArch)
    requires
        r.valid(s, k),
    ensures
        r.vector(arch).valid(),
        r.vector(arch).samples() == r.data(),
        good(r.data()),
        !(k is Direct) ==> super::mass::bounded_scores(r.data()),
        r.data().active.len() == r.end(),
{
    reveal(OnlineRowVecs::valid);
    ideal(s, k, r);
    let v = r.vector(arch);
    assert(v.active[0]);
    assert forall|j: int| 0 <= j < v.seq_len implies #[trigger] scale::scaled(
        v.dots[j],
        v.scores[j],
    ) by {
        samples_at(s, k, r, j);
        score_at(r, arch, j);
    }
    assert forall|j: int| 0 <= j < v.seq_len implies Storage::F32.finite(#[trigger] v.v_words[j])
        && abs(val(v.v_words[j])) <= 1real by {
        samples_at(s, k, r, j);
    }
    assert(v.samples().scores =~= r.data().scores);
    assert(v.samples().values =~= r.data().values);
}

proof fn same_mass(x: Samples, y: Samples, lo: int, end: int, m: Cut)
    requires
        x.scores == y.scores,
        x.active == y.active,
    ensures
        x.fold(lo, end, m).mass == y.fold(lo, end, m).mass,
    decreases end - lo,
{
    if lo < end {
        same_mass(x, y, lo, end - 1, m);
    }
}

/// Statistics computed by lane zero apply to every component in the row.
pub proof fn shared(x: Slice, y: Slice)
    requires
        x.row.b == y.row.b,
        x.row.h == y.row.h,
        x.row.i == y.row.i,
        x.row.inp == y.row.inp,
        x.part == y.part,
        x.split == y.split,
    ensures
        x.peak(x.hi()) == y.peak(y.hi()),
        x.fold(x.hi()).mass == y.fold(y.hi()).mass,
{
    let a = x.row.data();
    let b = y.row.data();
    assert(a.scores =~= b.scores) by {
        assert forall|i: int| 0 <= i < a.scores.len() implies a.scores[i] == b.scores[i] by {
            assert((x.row.factors(i).left) =~= (y.row.factors(i).left));
            assert((x.row.factors(i).right) =~= (y.row.factors(i).right));
        }
    }
    assert(a.active =~= b.active);
    same_mass(a, b, x.lo(), x.hi(), x.peak(x.hi()));
}

} // verus!
