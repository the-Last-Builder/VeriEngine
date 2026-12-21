//! A common shift cancels in exact arithmetic. The hardware normalization
//! uses the actual rounded mass and the normalized residual from the key loop.
use super::accumulator::*;
use super::address::*;
use super::arithmetic::*;
use super::distance::*;
use super::domain::*;
use super::number::*;
use super::output::*;
use super::ownership::*;
use super::prefix::*;
use super::reference::*;
use super::sfu::*;
use super::weighted_sum::*;
use crate::tiled::online::*;
use crate::tiled::tail_gemm::{grid::*, index::*, store::*};
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::CoreDy;

verus! {

proof fn tolerance()
    ensures
        real_dy(online_budget_dy(4096, 0, Storage::F32)) <= real_dy(CoreDy { m: 1, e: -6i64 }),
        real_dy(CoreDy { m: 1, e: -6i64 }) == two(-6),
{
    let a = online_budget_dy(4096, 0, Storage::F32);
    let b = CoreDy { m: 1, e: -6i64 };
    lemma_dy_scale(a);
    lemma_dy_scale(b);
    reveal(vstd::arithmetic::power::pow);
    assert(two(-20) == 1real / 1048576real && two(-6) == 1real / 64real) by (compute);
    assert(real_dy(a) == 15360real * two(-20));
}

proof fn result(l: Work, s: Sums)
    requires
        l.paged(),
        l.k is Direct,
        s.accurate(l, l.x().hi()),
    ensures
        s.mass.ideal.wf(),
        s.mass.ideal.above(0real),
        s.num.ideal.div(s.mass.ideal) == l.x().mean(),
        exists|r: int| #[trigger] rcp_approx_ftz_f32(l.ec().ctx.target_arch, s.mass.bits).allows(r),
        forall|r: int| #[trigger]
            rcp_approx_ftz_f32(l.ec().ctx.target_arch, s.mass.bits).allows(r) ==> {
                &&& exists|q: int| #[trigger]
                    mul_rn_f32(l.ec().ctx.target_arch, s.num.bits, r).allows(q)
                &&& forall|q: int| #[trigger]
                    mul_rn_f32(l.ec().ctx.target_arch, s.num.bits, r).allows(q) ==> l.precise(
                        5,
                        fp(q, l.x().mean()),
                    )
            },
{
    locations(l);
    let x = l.x();
    let a = l.ec().ctx.target_arch;
    let p = x.row.data();
    segment(&l.g.s, l.k, x);
    online(&l.g.s, l.k, x.row, a);
    assert(p.active[0] && p.has_active(0, x.hi()));
    lemma_fold(p, 0, x.hi(), s.peak.ideal);
    lemma_normalized(p, 0, x.hi(), s.peak.ideal);
    tolerance();
    lemma_online_epilogue(
        x.row.vector(a),
        4096,
        Storage::F32,
        0,
        s.peak.bits,
        s.num.bits,
        s.mass.bits,
        CoreDy { m: 1, e: -6i64 },
    );
    assert forall|r: int| #[trigger] rcp_approx_ftz_f32(a, s.mass.bits).allows(r) implies {
        &&& exists|q: int| #[trigger] mul_rn_f32(a, s.num.bits, r).allows(q)
        &&& forall|q: int| #[trigger]
            mul_rn_f32(a, s.num.bits, r).allows(q) ==> l.precise(5, fp(q, x.mean()))
    } by {
        assert forall|q: int| #[trigger] mul_rn_f32(a, s.num.bits, r).allows(q) implies l.precise(
            5,
            fp(q, x.mean()),
        ) by {
            lemma_point(val(q));
        }
    }
}

pub proof fn execute(l: Work) -> (u: Trace)
    requires
        l.ready(),
        l.k is Direct,
        reference(&l.g.s, l.k),
    ensures
        l.g.finished(l.t, u),
{
    reveal(Stage::code);
    reveal(super::program::quotient);
    let ec = l.ec();
    let z = super::weighted_sum::execute(l);
    result(l, sums(z));
    let w = normalize(ec, z, 5, 6);
    let a = value(w, 5);
    assert(l.precise(5, a));
    acceptable(l, 5, a);
    destination(l, 5);
    writes(l);
    let p = address(ec, w, 19, 5, 14, 4);
    let u = one(l.g, l.t, p, l.value(), 19, 5);
    finish(l.g, l.t, u);
    u
}

} // verus!
