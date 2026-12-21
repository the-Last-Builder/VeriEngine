//! A query row uses a right-aligned causal mask. Every logical key
//! resolves through a U32 table entry before either physical tensor is read.
use super::distance::*;
use super::domain::*;
use super::estimate::{self};
use super::inputs::*;
use super::number::*;
use super::ratio::*;
use crate::model_proofs::hardware::scalar::*;
use crate::model_proofs::hardware_inner_product::inner_product::*;
use crate::tiled::tail_gemm::grid::*;
use verikernel_model::hardware::scalar::inner_product::{scale, Operands};
use verimath_model::opspec::expr::inner_product::Factors;

verus! {

pub ghost struct Row {
    pub inp: InputState,
    pub b: int,
    pub h: int,
    pub i: int,
    pub c: int,
}

impl Row {
    pub open spec fn rows(self) -> int {
        (self.inp.dims)(0)
    }

    pub open spec fn coordinate(self) -> Shape {
        self.q(self.c)
    }

    pub open spec fn q(self, d: int) -> Shape {
        seq![self.b, self.h, self.i, d]
    }

    pub open spec fn length(self) -> int {
        old_bits(&self.inp, 4, seq![self.b])
    }

    pub open spec fn end(self) -> int {
        self.length() - self.rows() + self.i + 1
    }

    pub open spec fn slot(self, j: int) -> Shape {
        seq![self.b, j / 16]
    }

    pub open spec fn page(self, j: int) -> int {
        old_bits(&self.inp, 3, self.slot(j))
    }

    pub open spec fn kv(self, j: int, d: int) -> Shape {
        seq![self.page(j), self.h / 2, j % 16, d]
    }

    pub open spec fn valid(self, s: &OpSpec, k: Stage) -> bool {
        &&& !(k is Merge) && k.declares(s) && input_valid(s, &self.inp)
        &&& 0 <= self.b < 2 && 0 <= self.h < 4 && 0 <= self.i < self.rows() && 0 <= self.c < 128
    }

    pub open spec fn factors(self, j: int) -> Factors {
        Factors {
            left: |d: int| Storage::Bf16.decode(old_bits(&self.inp, 0, self.q(d))),
            right: |d: int| Storage::Bf16.decode(old_bits(&self.inp, 1, self.kv(j, d))),
        }
    }

    pub open spec fn operands(self, j: int) -> Operands {
        Operands {
            left: |d: int| old_bits(&self.inp, 0, self.q(d)) * 65536,
            right: |d: int| old_bits(&self.inp, 1, self.kv(j, d)) * 65536,
        }
    }

    pub open spec fn dot(self, j: int) -> real {
        self.factors(j).prefix(0, 128).x
    }

    pub open spec fn value(self, j: int) -> int {
        old_bits(&self.inp, 2, self.kv(j, self.c)) * 65536
    }

    pub open spec fn exact_score(self, j: int) -> Cut {
        scale::ideal(self.dot(j))
    }

    pub open spec fn history(self, arch: TargetArch, j: int) -> Seq<int> {
        choose|h: Seq<int>| self.operands(j).history(arch, 0, 128, h)
    }

    pub open spec fn score(self, arch: TargetArch, j: int) -> int {
        choose|w: int| mul_rn_f32(arch, self.history(arch, j).last(), 0x3db504f3).allows(w)
    }

    pub open spec fn data(self) -> Samples {
        Samples {
            scores: Seq::new(self.end() as nat, |j: int| self.exact_score(j)),
            active: Seq::new(self.end() as nat, |j: int| true),
            values: Seq::new(self.end() as nat, |j: int| pt(val(self.value(j)))),
        }
    }

    pub open spec fn vector(self, arch: TargetArch) -> OnlineRowVecs {
        let n = self.end() as nat;
        OnlineRowVecs {
            arch,
            seq_len: self.end(),
            t_max: 0,
            active: self.data().active,
            dots: Seq::new(n, |j: int| self.dot(j)),
            scores: Seq::new(n, |j: int| self.score(arch, j)),
            v_words: Seq::new(n, |j: int| self.value(j)),
        }
    }
}

pub proof fn causal(s: &OpSpec, k: Stage, r: Row)
    requires
        r.valid(s, k),
    ensures
        1 <= r.rows() <= 128,
        k.min_keys() <= r.length() <= 4096,
        1 <= r.end() <= r.length(),
        !(k is Direct) ==> 2560 <= r.end(),
        forall|j: int| 0 <= j < r.end() ==> 0 <= #[trigger] r.page(j) < 512,
{
    let inp = r.inp;
    assert(dim_assignment_ok(s, &inp, 0));
    assert(inside(seq![2int], seq![r.b]));
    read(s, k, inp, 4, seq![r.b]);
    assert forall|j: int| 0 <= j < r.end() implies 0 <= #[trigger] r.page(j) < 512 by {
        assert(inside(seq![2int, 256int], r.slot(j))) by {
            assert forall|d: int| #![trigger r.slot(j)[d]] 0 <= d < 2 implies 0 <= r.slot(j)[d]
                < seq![2int, 256int][d] by {
                assert(d == 0 || d == 1);
            }
        }
        read(s, k, inp, 3, r.slot(j));
    }
}

pub proof fn coordinates(r: Row, j: int, d: int)
    requires
        0 <= r.b < 2,
        0 <= r.h < 4,
        0 <= r.i < r.rows(),
        0 <= d < 128,
        0 <= r.page(j) < 512,
    ensures
        inside(seq![2int, 4int, r.rows(), 128int], r.q(d)),
        inside(seq![512int, 2int, 16int, 128int], r.kv(j, d)),
{
    assert forall|i: int| #![trigger r.q(d)[i]] #![trigger r.kv(j,d)[i]] 0 <= i < 4 implies 0
        <= r.q(d)[i] < seq![2int, 4int, r.rows(), 128int][i] && 0 <= r.kv(j, d)[i] < seq![
        512int,
        2int,
        16int,
        128int,
    ][i] by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
}

pub proof fn samples_at(s: &OpSpec, k: Stage, r: Row, j: int)
    requires
        r.valid(s, k),
        0 <= j < r.end(),
    ensures
        r.operands(j).bounded(r.factors(j), 0, 128),
        Storage::F32.finite(r.value(j)),
        abs(val(r.value(j))) <= 1real,
        val(r.value(j)) == Storage::Bf16.decode(old_bits(&r.inp, 2, r.kv(j, r.c))),
{
    causal(s, k, r);
    coordinates(r, j, r.c);
    read(s, k, r.inp, 2, r.kv(j, r.c));
    lemma_widen_value(old_bits(&r.inp, 2, r.kv(j, r.c)));
    assert forall|d: int| 0 <= d < 128 implies #[trigger] r.operands(j).paired(r.factors(j), d) by {
        coordinates(r, j, d);
        read(s, k, r.inp, 0, r.q(d));
        read(s, k, r.inp, 1, r.kv(j, d));
        lemma_widen_value(old_bits(&r.inp, 0, r.q(d)));
        lemma_widen_value(old_bits(&r.inp, 1, r.kv(j, d)));
    }
}

pub proof fn score_at(r: Row, arch: TargetArch, j: int)
    requires
        r.operands(j).bounded(r.factors(j), 0, 128),
    ensures
        ({
            let h = r.history(arch, j);
            let w = r.score(arch, j);
            &&& r.operands(j).history(arch, 0, 128, h)
            &&& mul_rn_f32(arch, h.last(), 0x3db504f3) == ScalarResult::Finite(set![w])
            &&& mul_rn_f32(arch, h.last(), 0x3db504f3).allows(w)
            &&& scale::scaled(r.dot(j), w)
            &&& fp(w, r.exact_score(j)).peak()
            &&& bounded(r.exact_score(j), 13real)
        }),
{
    let o = r.operands(j);
    let a = r.factors(j);
    lemma_exists(arch, o, a, 0, 128);
    let h = r.history(arch, j);
    assert(o.history(arch, 0, 128, h));
    let w = crate::model_proofs::hardware_inner_product::scale::lemma_scale(arch, o, a, 0, h);
    assert(mul_rn_f32(arch, h.last(), 0x3db504f3).allows(r.score(arch, j)));
    let x = r.exact_score(j);
    let u = val(w);
    let e = 1real / 4096real;
    estimate::interval(x, u, e);
    assert(pt(u - e).le(x));
    assert(!x.above(u + e));
    assert(x.le(pt(u + e)));
    estimate::enclosure(x, 13real);
    lemma_point_order(-13real, u - e);
    lemma_point_order(u + e, 13real);
}

} // verus!
