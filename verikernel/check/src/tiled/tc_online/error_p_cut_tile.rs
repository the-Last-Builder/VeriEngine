//! Per-key BF16-weight Cut telescoping and final tile rounding-tail Cut algebra
//! supporting `error_p_bf16`.
use super::error_p_cut::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

/// Bundled Cut inputs for one exact (pre-rounding) BF16-weight key step.
pub ghost struct TcCutKeyCtx {
    pub y: Cut,
    pub p_num: Cut,
    pub p_mass: Cut,
    pub e: Cut,
    pub nv: real,
    pub mv: real,
    pub pb: real,
    pub mw: real,
    pub v: real,
    pub prev_bound: real,
    pub d_pm: real,
    pub d_me: real,
}

/// Bundled Cut inputs for adding final tile rounding deltas `(dn, dm)`.
pub ghost struct TcCutTailCtx {
    pub y: Cut,
    pub p_num: Cut,
    pub p_mass: Cut,
    pub nv_ex: real,
    pub mv_ex: real,
    pub dn: real,
    pub dm: real,
    pub exact_bound: real,
}

/// One active key exact Cut telescoping step handling distinct BF16 numerator weight `pb`
/// and F32/BF16 mass weight `mw`: adds `d_pm + 2 * d_me` to the residual bound.
pub proof fn lemma_tc_cut_key_step(c: TcCutKeyCtx)
    requires
        c.y.wf() && c.y.abs().le(Cut::point(1real)),
        c.p_num.wf() && c.p_mass.wf() && c.e.wf(),
        abs(c.v) <= 1real && c.prev_bound >= 0real && c.d_pm >= 0real && c.d_me >= 0real,
        abs(c.pb - c.mw) <= c.d_pm,
        Cut::point(c.mw).sub(c.e).abs().le(Cut::point(c.d_me)),
        Cut::point(c.nv).sub(c.p_num).sub(c.y.mul(Cut::point(c.mv).sub(c.p_mass))).abs().le(
            Cut::point(c.prev_bound),
        ),
    ensures
        ({
            let next_num = c.p_num.add(c.e.mul(Cut::point(c.v)));
            let next_mass = c.p_mass.add(c.e);
            let rk2 = Cut::point(c.nv + c.pb * c.v).sub(next_num).sub(
                c.y.mul(Cut::point(c.mv + c.mw).sub(next_mass)),
            );
            &&& rk2.wf()
            &&& rk2.abs().le(Cut::point(c.prev_bound + c.d_pm + 2real * c.d_me))
        }),
{
    let cv = Cut::point(c.v);
    let cmw = Cut::point(c.mw);
    let cnv = Cut::point(c.nv);
    let cmv = Cut::point(c.mv);
    let cnv2 = Cut::point(c.nv + c.pb * c.v);
    let cmv2 = Cut::point(c.mv + c.mw);
    let cdiff = Cut::point((c.pb - c.mw) * c.v);
    lemma_point(c.v);
    lemma_point(c.mw);
    lemma_point(c.pb);
    lemma_point(c.nv);
    lemma_point(c.mv);
    lemma_point(c.nv + c.pb * c.v);
    lemma_point(c.mv + c.mw);
    lemma_point((c.pb - c.mw) * c.v);
    lemma_point(1real);
    lemma_point(2real);
    lemma_point(c.prev_bound);
    lemma_point(c.d_pm);
    lemma_point(c.d_me);
    let rk = cnv.sub(c.p_num).sub(c.y.mul(cmv.sub(c.p_mass)));
    let dw = cmw.sub(c.e);
    let diff_vy = cv.sub(c.y);
    let t1 = dw.mul(diff_vy);
    let next_num = c.p_num.add(c.e.mul(cv));
    let next_mass = c.p_mass.add(c.e);
    addition::lemma_sub(cnv, c.p_num);
    addition::lemma_sub(cmv, c.p_mass);
    ring::lemma_mul(c.y, cmv.sub(c.p_mass));
    addition::lemma_sub(cnv.sub(c.p_num), c.y.mul(cmv.sub(c.p_mass)));
    addition::lemma_sub(cmw, c.e);
    addition::lemma_sub(cv, c.y);
    ring::lemma_mul(dw, diff_vy);
    ring::lemma_mul(c.e, cv);
    addition::lemma_add(c.p_num, c.e.mul(cv));
    addition::lemma_add(c.p_mass, c.e);
    addition::lemma_sub(cnv2, next_num);
    addition::lemma_sub(cmv2, next_mass);
    ring::lemma_mul(c.y, cmv2.sub(next_mass));
    let rk2 = cnv2.sub(next_num).sub(c.y.mul(cmv2.sub(next_mass)));
    addition::lemma_sub(cnv2.sub(next_num), c.y.mul(cmv2.sub(next_mass)));
    assert(c.nv + c.pb * c.v == (c.nv + c.mw * c.v) + (c.pb - c.mw) * c.v) by (nonlinear_arith);
    ring::lemma_mul_points(c.mw, c.v);
    addition::lemma_add_points(c.nv, c.mw * c.v);
    addition::lemma_add_points(c.nv + c.mw * c.v, (c.pb - c.mw) * c.v);
    addition::lemma_add_points(c.mv, c.mw);
    addition::lemma_neg(c.e);
    addition::lemma_neg(c.p_mass);
    addition::lemma_neg(c.p_num);
    addition::lemma_neg(c.e.mul(cv));
    addition::lemma_neg_add(c.p_num, c.e.mul(cv));
    addition::lemma_neg_add(c.p_mass, c.e);
    ring::lemma_mul_neg(cv, c.e);
    ring::lemma_mul(cv, dw);
    ring::lemma_mul(cv, cmw);
    ring::lemma_mul(cv, c.e);
    ring::lemma_distributive(cv, cmw, c.e.neg());
    let a_num = cnv.sub(c.p_num);
    let a_mass = cmv.sub(c.p_mass);
    assert(cmv2.sub(next_mass) == a_mass.add(dw)) by {
        lemma_tc_cut_rearrange4(cmv, cmw, c.p_mass.neg(), c.e.neg());
    }
    assert(cnv2.sub(next_num) == a_num.add(dw.mul(cv)).add(cdiff)) by {
        let mv_c = cmw.mul(cv);
        addition::lemma_add(cnv, mv_c);
        addition::lemma_add(c.p_num.neg(), c.e.mul(cv).neg());
        addition::lemma_add(cdiff, c.p_num.neg().add(c.e.mul(cv).neg()));
        addition::lemma_add_assoc(cnv.add(mv_c), cdiff, c.p_num.neg().add(c.e.mul(cv).neg()));
        addition::lemma_add(cnv.add(mv_c), c.p_num.neg().add(c.e.mul(cv).neg()));
        addition::lemma_add_assoc(cnv.add(mv_c), c.p_num.neg().add(c.e.mul(cv).neg()), cdiff);
        lemma_tc_cut_rearrange4(cnv, mv_c, c.p_num.neg(), c.e.mul(cv).neg());
    }
    assert(rk2 == rk.add(t1.add(cdiff))) by {
        ring::lemma_distributive(c.y, a_mass, dw);
        ring::lemma_mul(c.y, dw);
        ring::lemma_mul(c.y, a_mass);
        addition::lemma_add(c.y.mul(a_mass), c.y.mul(dw));
        addition::lemma_neg(c.y);
        addition::lemma_neg(c.y.mul(a_mass));
        addition::lemma_neg(c.y.mul(dw));
        addition::lemma_neg_add(c.y.mul(a_mass), c.y.mul(dw));
        ring::lemma_mul_neg(dw, c.y);
        ring::lemma_distributive(dw, cv, c.y.neg());
        let u1 = a_num;
        let u2 = dw.mul(cv);
        let v1 = c.y.mul(a_mass).neg();
        let v2 = c.y.mul(dw).neg();
        addition::lemma_add(u1, u2);
        addition::lemma_add(v1, v2);
        addition::lemma_add(u1, v1);
        addition::lemma_add(u2, v2);
        addition::lemma_add(u1.add(u2), v1.add(v2));
        addition::lemma_add(cdiff, v1.add(v2));
        addition::lemma_add_assoc(u1.add(u2), cdiff, v1.add(v2));
        addition::lemma_add_assoc(u1.add(u2), v1.add(v2), cdiff);
        lemma_tc_cut_rearrange4(u1, u2, v1, v2);
        addition::lemma_add_assoc(rk, t1, cdiff);
    }
    ring::quotient::lemma_abs_point(c.v);
    limits::lemma_point_order(abs(c.v), 1real);
    weighted_range::lemma_difference_bound(cv, c.y, Cut::point(1real));
    ring::lemma_mul_points(2real, 1real);
    ring::quotient::lemma_abs(dw);
    ring::quotient::lemma_abs(diff_vy);
    lemma_tc_cut_mul_abs(dw, diff_vy);
    ring::lemma_mul(Cut::point(c.d_me), diff_vy.abs());
    ring::lemma_mul(Cut::point(c.d_me), Cut::point(2real));
    ring::lemma_mul_order(dw.abs(), Cut::point(c.d_me), diff_vy.abs());
    ring::lemma_mul_order(diff_vy.abs(), Cut::point(2real), Cut::point(c.d_me));
    ring::lemma_mul_points(c.d_me, 2real);
    assert(abs((c.pb - c.mw) * c.v) <= c.d_pm) by (nonlinear_arith)
        requires
            abs(c.pb - c.mw) <= c.d_pm && abs(c.v) <= 1real,
    ;
    ring::quotient::lemma_abs_point((c.pb - c.mw) * c.v);
    limits::lemma_point_order(abs((c.pb - c.mw) * c.v), c.d_pm);
    lemma_point(2real * c.d_me);
    lemma_tc_cut_add_abs(t1, cdiff, Cut::point(2real * c.d_me), Cut::point(c.d_pm));
    addition::lemma_add_points(2real * c.d_me, c.d_pm);
    lemma_point(2real * c.d_me + c.d_pm);
    lemma_tc_cut_add_abs(
        rk,
        t1.add(cdiff),
        Cut::point(c.prev_bound),
        Cut::point(2real * c.d_me + c.d_pm),
    );
    addition::lemma_add_points(c.prev_bound, 2real * c.d_me + c.d_pm);
}

/// Adds final tile rounding deltas `(dn, dm)` to the exact tile residual.
pub proof fn lemma_tc_cut_add_tail(c: TcCutTailCtx)
    requires
        c.y.wf() && c.y.abs().le(Cut::point(1real)),
        c.p_num.wf() && c.p_mass.wf() && c.exact_bound >= 0real,
        Cut::point(c.nv_ex).sub(c.p_num).sub(c.y.mul(Cut::point(c.mv_ex).sub(c.p_mass))).abs().le(
            Cut::point(c.exact_bound),
        ),
    ensures
        ({
            let rk2 = Cut::point(c.nv_ex + c.dn).sub(c.p_num).sub(
                c.y.mul(Cut::point(c.mv_ex + c.dm).sub(c.p_mass)),
            );
            &&& rk2.wf()
            &&& rk2.abs().le(Cut::point(c.exact_bound + abs(c.dn) + abs(c.dm)))
        }),
{
    let cnv = Cut::point(c.nv_ex);
    let cmv = Cut::point(c.mv_ex);
    let cdn = Cut::point(c.dn);
    let cdm = Cut::point(c.dm);
    lemma_point(c.nv_ex);
    lemma_point(c.mv_ex);
    lemma_point(c.dn);
    lemma_point(c.dm);
    lemma_point(1real);
    lemma_point(c.exact_bound);
    lemma_point(abs(c.dn));
    lemma_point(abs(c.dm));
    addition::lemma_add_points(c.nv_ex, c.dn);
    addition::lemma_add_points(c.mv_ex, c.dm);
    let rk = cnv.sub(c.p_num).sub(c.y.mul(cmv.sub(c.p_mass)));
    let tail = cdn.sub(c.y.mul(cdm));
    addition::lemma_sub(cnv, c.p_num);
    addition::lemma_sub(cmv, c.p_mass);
    ring::lemma_mul(c.y, cmv.sub(c.p_mass));
    addition::lemma_sub(cnv.sub(c.p_num), c.y.mul(cmv.sub(c.p_mass)));
    ring::lemma_mul(c.y, cdm);
    addition::lemma_sub(cdn, c.y.mul(cdm));
    addition::lemma_neg(c.p_num);
    addition::lemma_neg(c.p_mass);
    addition::lemma_add_assoc(cnv, cdn, c.p_num.neg());
    addition::lemma_add(cdn, c.p_num.neg());
    addition::lemma_add_assoc(cnv, c.p_num.neg(), cdn);
    addition::lemma_add_assoc(cmv, cdm, c.p_mass.neg());
    addition::lemma_add(cdm, c.p_mass.neg());
    addition::lemma_add_assoc(cmv, c.p_mass.neg(), cdm);
    ring::lemma_distributive(c.y, cmv.sub(c.p_mass), cdm);
    addition::lemma_neg(c.y.mul(cmv.sub(c.p_mass)));
    addition::lemma_neg(c.y.mul(cdm));
    addition::lemma_neg_add(c.y.mul(cmv.sub(c.p_mass)), c.y.mul(cdm));
    lemma_tc_cut_rearrange4(
        cnv.sub(c.p_num),
        cdn,
        c.y.mul(cmv.sub(c.p_mass)).neg(),
        c.y.mul(cdm).neg(),
    );
    ring::quotient::lemma_abs(c.y);
    ring::quotient::lemma_abs_point(c.dn);
    ring::quotient::lemma_abs_point(c.dm);
    lemma_tc_cut_mul_abs(c.y, cdm);
    ring::lemma_mul_order(c.y.abs(), Cut::point(1real), cdm.abs());
    ring::lemma_mul_points(1real, abs(c.dm));
    ring::quotient::lemma_abs(c.y.mul(cdm));
    lemma_tc_cut_add_abs(cdn, c.y.mul(cdm).neg(), Cut::point(abs(c.dn)), Cut::point(abs(c.dm)));
    addition::lemma_add_points(abs(c.dn), abs(c.dm));
    lemma_point(abs(c.dn) + abs(c.dm));
    lemma_tc_cut_add_abs(rk, tail, Cut::point(c.exact_bound), Cut::point(abs(c.dn) + abs(c.dm)));
    addition::lemma_add_points(c.exact_bound, abs(c.dn) + abs(c.dm));
}

} // verus!
