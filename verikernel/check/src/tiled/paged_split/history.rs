//! A fixed 128-step FMA history determines the dot product even though
//! the execution quantifies over every hardware rounding stream.
use super::distance::*;
use super::number::*;
use super::row::*;
use super::visit::*;
use crate::model_proofs::hardware_inner_product::inner_product::*;
use crate::tiled::tail_gemm::grid::*;
use verikernel_model::hardware::scalar::inner_product::*;

verus! {

proof fn history(r: Row, j: int, a: TargetArch, end: int, h: Seq<int>)
    requires
        r.operands(j).bounded(r.factors(j), 0, 128),
        0 <= end <= 128,
        r.operands(j).history(a, 0, end, h),
    ensures
        h[0] == 0,
        forall|i: int|
            0 <= i < end ==> {
                let step = #[trigger] r.operands(j).step(a, i, h[i]);
                &&& step.allows(h[i + 1])
                &&& forall|w: int| #[trigger] step.allows(w) ==> w == h[i + 1]
            },
    decreases end,
{
    if end > 0 {
        let o = r.operands(j);
        let x = r.factors(j);
        let k = end - 1;
        let s = h.drop_last();
        history(r, j, a, k, s);
        assert(o.bounded(x, 0, k));
        lemma_prefix(a, o, x, 0, k, s);
        assert(s.last() == h[k]);
        let w = lemma_next(a, o, x, 0, k, h[k]);
        assert(o.step(a, k, h[k]).allows(h[k + 1]));
        assert forall|i: int| 0 <= i < end implies {
            let step = #[trigger] o.step(a, i, h[i]);
            &&& step.allows(h[i + 1])
            &&& forall|u: int| #[trigger] step.allows(u) ==> u == h[i + 1]
        } by {
            if i < k {
                assert(s[i] == h[i] && s[i + 1] == h[i + 1]);
                assert(o.step(a, i, s[i]).allows(s[i + 1]));
            }
        }
    }
}

impl Visit {
    pub open spec fn arch(self) -> TargetArch {
        self.ec().ctx.target_arch
    }

    pub open spec fn dot(self, d: int) -> Float {
        let r = self.r();
        fp(r.history(self.arch(), self.j)[d], pt(r.factors(self.j).prefix(0, d).x))
    }

    pub open spec fn score(self) -> Float {
        let r = self.r();
        fp(r.score(self.arch(), self.j), r.exact_score(self.j))
    }
}

pub proof fn dot(v: Visit)
    requires
        v.ok(),
    ensures
        v.dot(0) == fp(0, pt(0real)),
        v.dot(128).ideal == pt(v.r().dot(v.j)),
        v.score().peak(),
        mul_rn_f32(v.arch(), v.dot(128).bits, 0x3db504f3) == ScalarResult::Finite(
            set![v.score().bits],
        ),
        mul_rn_f32(v.arch(), v.dot(128).bits, 0x3db504f3).allows(v.score().bits),
        forall|i: int|
            0 <= i < 128 ==> {
                let step = #[trigger] v.r().operands(v.j).step(v.arch(), i, v.dot(i).bits);
                &&& step.allows(v.dot(i + 1).bits)
                &&& forall|w: int| #[trigger] step.allows(w) ==> w == v.dot(i + 1).bits
            },
{
    valid(v);
    let r = v.r();
    samples_at(&v.l.g.s, v.l.k, r, v.j);
    score_at(r, v.arch(), v.j);
    let h = r.history(v.arch(), v.j);
    history(r, v.j, v.arch(), 128, h);
    assert(h.last() == h[128]);
}

pub proof fn extension(v: Visit, d: int)
    requires
        v.ok(),
        0 <= d < 128,
    ensures
        ({
            let o = v.r().operands(v.j);
            let a = pt(val((o.left)(d)));
            let b = pt(val((o.right)(d)));
            &&& a.wf() && b.wf() && v.dot(d).ideal.wf()
            &&& v.dot(d + 1).ideal == v.dot(d).ideal.add(a.mul(b))
        }),
{
    valid(v);
    let r = v.r();
    samples_at(&v.l.g.s, v.l.k, r, v.j);
    let x = r.factors(v.j);
    let y = x.prefix(0, d).x;
    assert(r.operands(v.j).paired(x, d));
    let a = (x.left)(d);
    let b = (x.right)(d);
    lemma_point(a);
    lemma_point(b);
    lemma_point(y);
    lemma_mul_points(a, b);
    lemma_add_points(y, a * b);
    assert(x.prefix(0, d + 1).x == y + a * b);
}

} // verus!
