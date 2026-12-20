//! Completed-real (`Cut`) triangle/product/rearrangement primitives and rescale
//! telescoping identity supporting `error_p_cut_tile`, `error_p_ex2`, and `error_p_bf16`.
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

/// Bundled Cut inputs for `lemma_tc_cut_rescale_algebra`.
pub ghost struct TcCutRescaleCtx {
    pub y: Cut,
    pub p_num: Cut,
    pub p_mass: Cut,
    pub e_scale: Cut,
    pub nv: real,
    pub mv: real,
    pub nv2: real,
    pub mv2: real,
    pub dn: real,
    pub dm: real,
    pub alpha: real,
    pub prev_bound: real,
    pub a_err: real,
}

pub proof fn lemma_tc_cut_triangle(a: Cut, b: Cut, c: Cut, b1: Cut, b2: Cut)
    requires
        a.wf() && b.wf() && c.wf() && b1.wf() && b2.wf(),
        a.sub(b).abs().le(b1),
        b.sub(c).abs().le(b2),
    ensures
        a.sub(c).wf(),
        a.sub(c).abs().le(b1.add(b2)),
{
    let x = a.sub(b);
    let y = b.sub(c);
    addition::lemma_sub(a, b);
    addition::lemma_sub(b, c);
    addition::lemma_sub(a, c);
    addition::lemma_neg(b);
    addition::lemma_neg(c);
    addition::lemma_add(x, y);
    addition::lemma_add_assoc(a, b.neg(), b);
    addition::lemma_add_zero(a);
    addition::lemma_add_assoc(a.sub(b), b, c.neg());
    assert(x.add(y) == a.sub(c));
    lemma_tc_cut_add_abs(x, y, b1, b2);
}

pub proof fn lemma_tc_cut_abs_sym(a: Cut, b: Cut)
    requires
        a.wf() && b.wf(),
    ensures
        a.sub(b).abs() == b.sub(a).abs(),
{
    addition::lemma_sub(a, b);
    addition::lemma_sub(b, a);
    addition::lemma_neg(a);
    addition::lemma_neg(b);
    addition::lemma_neg_add(a, b.neg());
    addition::lemma_add(a.neg(), b);
    ring::quotient::lemma_abs(a.sub(b));
}

pub proof fn lemma_tc_cut_mul_abs(a: Cut, b: Cut)
    requires
        a.wf() && b.wf(),
    ensures
        a.mul(b).abs() == a.abs().mul(b.abs()),
{
    let z = Cut::point(0real);
    lemma_point(0real);
    addition::lemma_neg(a);
    addition::lemma_neg(b);
    ring::quotient::lemma_abs(a);
    ring::quotient::lemma_abs(b);
    ring::lemma_mul(a, b);
    ring::lemma_mul_neg(a, b);
    ring::lemma_mul_neg(b, a);
    ring::lemma_mul_neg(a.neg(), b);
    addition::lemma_neg(a.mul(b));
    ring::quotient::lemma_abs(a.mul(b));
    let pa = if a.nonnegative() {
        a
    } else {
        a.neg()
    };
    let pb = if b.nonnegative() {
        b
    } else {
        b.neg()
    };
    ring::lemma_mul(pa, pb);
    assert(pa.mul(pb).nonnegative()) by {
        ring::lemma_mul_zero(pb);
        ring::lemma_mul_order(z, pa, pb);
    }
}

pub proof fn lemma_tc_cut_add_abs(x: Cut, y: Cut, bx: Cut, by_: Cut)
    requires
        x.wf() && y.wf() && bx.wf() && by_.wf(),
        x.abs().le(bx),
        y.abs().le(by_),
    ensures
        x.add(y).wf(),
        x.add(y).abs().le(bx.add(by_)),
{
    addition::lemma_add(x, y);
    addition::lemma_neg(x);
    addition::lemma_neg(y);
    addition::lemma_neg_add(x, y);
    ring::quotient::lemma_abs(x);
    ring::quotient::lemma_abs(y);
    lemma_point(0real);
    lemma_order(x, Cut::point(0real));
    lemma_order(x.neg(), Cut::point(0real));
    lemma_order(y, Cut::point(0real));
    lemma_order(y.neg(), Cut::point(0real));
    let u = if x.add(y).nonnegative() {
        x
    } else {
        x.neg()
    };
    let v = if x.add(y).nonnegative() {
        y
    } else {
        y.neg()
    };
    addition::lemma_add_order(u, bx, v);
    addition::lemma_add(bx, v);
    addition::lemma_add_order(v, by_, bx);
    addition::lemma_add(bx, by_);
}

pub proof fn lemma_tc_cut_rearrange4(a: Cut, b: Cut, c: Cut, d: Cut)
    requires
        a.wf() && b.wf() && c.wf() && d.wf(),
    ensures
        a.add(b).add(c.add(d)) == a.add(c).add(b.add(d)),
{
    addition::lemma_add(a, b);
    addition::lemma_add(c, d);
    addition::lemma_add(a, c);
    addition::lemma_add(b, d);
    addition::lemma_add(b, c);
    addition::lemma_add_assoc(a, b, c.add(d));
    addition::lemma_add_assoc(b, c, d);
    addition::lemma_add_assoc(c, b, d);
    addition::lemma_add_assoc(a, c, b.add(d));
}

/// Rescale step Cut telescoping identity for `alpha * (nv, mv) + (dn, dm)`.
pub proof fn lemma_tc_cut_rescale_algebra(c: TcCutRescaleCtx)
    requires
        c.y.wf() && c.y.abs().le(Cut::point(1real)),
        c.p_num.wf() && c.p_mass.wf(),
        c.e_scale.wf() && c.e_scale.above(0real) && c.e_scale.le(Cut::point(1real)),
        c.mv >= 0real && c.alpha >= 0real,
        c.nv2 == c.alpha * c.nv + c.dn && c.mv2 == c.alpha * c.mv + c.dm,
        c.prev_bound >= 0real && c.a_err >= 0real,
        Cut::point(c.nv).sub(c.p_num).sub(c.y.mul(Cut::point(c.mv).sub(c.p_mass))).abs().le(
            Cut::point(c.prev_bound),
        ),
        Cut::point(c.alpha).sub(c.e_scale).abs().le(Cut::point(c.a_err)),
    ensures
        ({
            let next_num = c.e_scale.mul(c.p_num);
            let next_mass = c.e_scale.mul(c.p_mass);
            let rk2 = Cut::point(c.nv2).sub(next_num).sub(
                c.y.mul(Cut::point(c.mv2).sub(next_mass)),
            );
            &&& rk2.wf()
            &&& rk2.abs().le(
                c.e_scale.mul(Cut::point(c.prev_bound)).add(
                    Cut::point(c.a_err * (abs(c.nv) + c.mv) + abs(c.dn) + abs(c.dm)),
                ),
            )
        }),
{
    let ca = Cut::point(c.alpha);
    let cnv = Cut::point(c.nv);
    let cmv = Cut::point(c.mv);
    let cnv2 = Cut::point(c.nv2);
    let cmv2 = Cut::point(c.mv2);
    let cdn = Cut::point(c.dn);
    let cdm = Cut::point(c.dm);
    lemma_point(c.alpha);
    lemma_point(c.nv);
    lemma_point(c.mv);
    lemma_point(c.nv2);
    lemma_point(c.mv2);
    lemma_point(c.dn);
    lemma_point(c.dm);
    lemma_point(1real);
    lemma_point(c.prev_bound);
    lemma_point(c.a_err);
    lemma_point(abs(c.nv));
    lemma_point(abs(c.dn));
    lemma_point(abs(c.dm));
    let rk = cnv.sub(c.p_num).sub(c.y.mul(cmv.sub(c.p_mass)));
    let da = ca.sub(c.e_scale);
    let diff_nm = cnv.sub(c.y.mul(cmv));
    let t1 = c.e_scale.mul(rk);
    let t2 = da.mul(diff_nm);
    let t3 = cdn.sub(c.y.mul(cdm));
    let next_num = c.e_scale.mul(c.p_num);
    let next_mass = c.e_scale.mul(c.p_mass);
    addition::lemma_sub(cnv, c.p_num);
    addition::lemma_sub(cmv, c.p_mass);
    ring::lemma_mul(c.y, cmv.sub(c.p_mass));
    addition::lemma_sub(cnv.sub(c.p_num), c.y.mul(cmv.sub(c.p_mass)));
    addition::lemma_sub(ca, c.e_scale);
    ring::lemma_mul(c.y, cmv);
    addition::lemma_sub(cnv, c.y.mul(cmv));
    ring::lemma_mul(c.e_scale, rk);
    ring::lemma_mul(da, diff_nm);
    ring::lemma_mul(c.y, cdm);
    addition::lemma_sub(cdn, c.y.mul(cdm));
    ring::lemma_mul(c.e_scale, c.p_num);
    ring::lemma_mul(c.e_scale, c.p_mass);
    addition::lemma_sub(cnv2, next_num);
    addition::lemma_sub(cmv2, next_mass);
    ring::lemma_mul(c.y, cmv2.sub(next_mass));
    let rk2 = cnv2.sub(next_num).sub(c.y.mul(cmv2.sub(next_mass)));
    addition::lemma_sub(cnv2.sub(next_num), c.y.mul(cmv2.sub(next_mass)));
    ring::lemma_mul_points(c.alpha, c.nv);
    ring::lemma_mul_points(c.alpha, c.mv);
    addition::lemma_add_points(c.alpha * c.nv, c.dn);
    addition::lemma_add_points(c.alpha * c.mv, c.dm);
    addition::lemma_neg(c.e_scale);
    addition::lemma_neg(c.p_num);
    addition::lemma_neg(c.p_mass);
    addition::lemma_neg(next_num);
    addition::lemma_neg(next_mass);
    addition::lemma_neg(c.y.mul(cmv));
    addition::lemma_neg(c.y.mul(cdm));
    addition::lemma_neg(c.y.mul(cmv.sub(c.p_mass)));
    assert(cnv2.sub(next_num) == c.e_scale.mul(cnv.sub(c.p_num)).add(da.mul(cnv)).add(cdn)) by {
        ring::lemma_mul(c.e_scale, cnv);
        ring::lemma_mul(ca, cnv);
        ring::lemma_mul(cnv, da);
        ring::lemma_mul(cnv, ca);
        ring::lemma_mul(cnv, c.e_scale);
        ring::lemma_mul_neg(c.e_scale, c.p_num);
        ring::lemma_distributive(c.e_scale, cnv, c.p_num.neg());
        ring::lemma_mul(da, cnv);
        ring::lemma_mul_neg(cnv, c.e_scale);
        ring::lemma_distributive(cnv, ca, c.e_scale.neg());
        addition::lemma_neg(c.e_scale.mul(cnv));
        addition::lemma_add(c.e_scale.mul(cnv), next_num.neg());
        addition::lemma_add(ca.mul(cnv), c.e_scale.mul(cnv).neg());
        addition::lemma_add(ca.mul(cnv), cdn);
        lemma_tc_cut_rearrange4(
            c.e_scale.mul(cnv),
            next_num.neg(),
            c.e_scale.mul(cnv).neg(),
            ca.mul(cnv),
        );
        addition::lemma_add(c.e_scale.mul(cnv), c.e_scale.mul(cnv).neg());
        addition::lemma_sub(c.e_scale.mul(cnv), c.e_scale.mul(cnv));
        addition::lemma_add(next_num.neg(), ca.mul(cnv));
        addition::lemma_add(Cut::point(0real), next_num.neg().add(ca.mul(cnv)));
        addition::lemma_add_zero(next_num.neg().add(ca.mul(cnv)));
        addition::lemma_add(cdn, next_num.neg());
        addition::lemma_add_assoc(ca.mul(cnv), cdn, next_num.neg());
        addition::lemma_add_assoc(ca.mul(cnv), next_num.neg(), cdn);
    }
    assert(cmv2.sub(next_mass) == c.e_scale.mul(cmv.sub(c.p_mass)).add(da.mul(cmv)).add(cdm)) by {
        ring::lemma_mul(c.e_scale, cmv);
        ring::lemma_mul(ca, cmv);
        ring::lemma_mul(cmv, da);
        ring::lemma_mul(cmv, ca);
        ring::lemma_mul(cmv, c.e_scale);
        ring::lemma_mul_neg(c.e_scale, c.p_mass);
        ring::lemma_distributive(c.e_scale, cmv, c.p_mass.neg());
        ring::lemma_mul(da, cmv);
        ring::lemma_mul_neg(cmv, c.e_scale);
        ring::lemma_distributive(cmv, ca, c.e_scale.neg());
        addition::lemma_neg(c.e_scale.mul(cmv));
        addition::lemma_add(c.e_scale.mul(cmv), next_mass.neg());
        addition::lemma_add(ca.mul(cmv), c.e_scale.mul(cmv).neg());
        addition::lemma_add(ca.mul(cmv), cdm);
        lemma_tc_cut_rearrange4(
            c.e_scale.mul(cmv),
            next_mass.neg(),
            c.e_scale.mul(cmv).neg(),
            ca.mul(cmv),
        );
        addition::lemma_add(c.e_scale.mul(cmv), c.e_scale.mul(cmv).neg());
        addition::lemma_sub(c.e_scale.mul(cmv), c.e_scale.mul(cmv));
        addition::lemma_add(next_mass.neg(), ca.mul(cmv));
        addition::lemma_add(Cut::point(0real), next_mass.neg().add(ca.mul(cmv)));
        addition::lemma_add_zero(next_mass.neg().add(ca.mul(cmv)));
        addition::lemma_add(cdm, next_mass.neg());
        addition::lemma_add_assoc(ca.mul(cmv), cdm, next_mass.neg());
        addition::lemma_add_assoc(ca.mul(cmv), next_mass.neg(), cdm);
    }
    assert(rk2 == t1.add(t2.add(t3))) by {
        let m1 = c.e_scale.mul(cmv.sub(c.p_mass));
        let m2 = da.mul(cmv);
        ring::lemma_mul(c.e_scale, cnv.sub(c.p_num));
        ring::lemma_mul(c.e_scale, cmv.sub(c.p_mass));
        ring::lemma_mul(da, cnv);
        ring::lemma_mul(da, cmv);
        ring::lemma_mul(c.e_scale, c.y.mul(cmv.sub(c.p_mass)));
        ring::lemma_mul_neg(c.e_scale, c.y.mul(cmv.sub(c.p_mass)));
        ring::lemma_distributive(c.e_scale, cnv.sub(c.p_num), c.y.mul(cmv.sub(c.p_mass)).neg());
        ring::lemma_mul_assoc(c.e_scale, c.y, cmv.sub(c.p_mass));
        ring::lemma_mul(c.e_scale, c.y);
        ring::lemma_mul_assoc(c.y, c.e_scale, cmv.sub(c.p_mass));
        ring::lemma_mul(da, c.y.mul(cmv));
        ring::lemma_mul_neg(da, c.y.mul(cmv));
        ring::lemma_distributive(da, cnv, c.y.mul(cmv).neg());
        ring::lemma_mul_assoc(da, c.y, cmv);
        ring::lemma_mul(da, c.y);
        ring::lemma_mul_assoc(c.y, da, cmv);
        addition::lemma_add(m1, m2);
        ring::lemma_distributive(c.y, m1.add(m2), cdm);
        ring::lemma_distributive(c.y, m1, m2);
        ring::lemma_mul(c.y, m1);
        ring::lemma_mul(c.y, m2);
        addition::lemma_add(c.y.mul(m1), c.y.mul(m2));
        addition::lemma_neg(c.y.mul(m1));
        addition::lemma_neg(c.y.mul(m2));
        addition::lemma_neg_add(c.y.mul(m1).add(c.y.mul(m2)), c.y.mul(cdm));
        addition::lemma_neg_add(c.y.mul(m1), c.y.mul(m2));
        let u1 = c.e_scale.mul(cnv.sub(c.p_num));
        let u2 = da.mul(cnv);
        let v1 = c.y.mul(m1).neg();
        let v2 = c.y.mul(m2).neg();
        let v3 = c.y.mul(cdm).neg();
        addition::lemma_add(u1, u2);
        addition::lemma_add(v1, v2);
        addition::lemma_add(u1, v1);
        addition::lemma_add(u2, v2);
        addition::lemma_add(cdn, v3);
        lemma_tc_cut_rearrange4(u1.add(u2), cdn, v1.add(v2), v3);
        lemma_tc_cut_rearrange4(u1, u2, v1, v2);
        addition::lemma_add_assoc(t1, t2, t3);
    }
    lemma_tc_cut_mul_abs(c.e_scale, rk);
    ring::quotient::lemma_abs(rk);
    ring::quotient::lemma_abs(c.e_scale);
    lemma_point(0real);
    lemma_order(c.e_scale, Cut::point(0real));
    ring::lemma_mul(c.e_scale, rk.abs());
    ring::lemma_mul(c.e_scale, Cut::point(c.prev_bound));
    ring::lemma_mul_order(rk.abs(), Cut::point(c.prev_bound), c.e_scale);
    ring::quotient::lemma_abs_point(c.nv);
    ring::quotient::lemma_abs_point(c.mv);
    ring::quotient::lemma_abs(c.y);
    lemma_tc_cut_mul_abs(c.y, cmv);
    ring::lemma_mul_order(c.y.abs(), Cut::point(1real), cmv.abs());
    ring::lemma_mul_points(1real, c.mv);
    ring::quotient::lemma_abs(c.y.mul(cmv));
    lemma_tc_cut_add_abs(cnv, c.y.mul(cmv).neg(), Cut::point(abs(c.nv)), Cut::point(c.mv));
    addition::lemma_add_points(abs(c.nv), c.mv);
    lemma_point(abs(c.nv) + c.mv);
    lemma_tc_cut_mul_abs(da, diff_nm);
    ring::quotient::lemma_abs(da);
    ring::quotient::lemma_abs(diff_nm);
    ring::lemma_mul(Cut::point(c.a_err), diff_nm.abs());
    ring::lemma_mul(Cut::point(c.a_err), Cut::point(abs(c.nv) + c.mv));
    ring::lemma_mul_order(da.abs(), Cut::point(c.a_err), diff_nm.abs());
    ring::lemma_mul_order(diff_nm.abs(), Cut::point(abs(c.nv) + c.mv), Cut::point(c.a_err));
    ring::lemma_mul_points(c.a_err, abs(c.nv) + c.mv);
    lemma_point(c.a_err * (abs(c.nv) + c.mv));
    ring::quotient::lemma_abs_point(c.dn);
    ring::quotient::lemma_abs_point(c.dm);
    lemma_tc_cut_mul_abs(c.y, cdm);
    ring::lemma_mul_order(c.y.abs(), Cut::point(1real), cdm.abs());
    ring::lemma_mul_points(1real, abs(c.dm));
    ring::quotient::lemma_abs(c.y.mul(cdm));
    lemma_tc_cut_add_abs(cdn, c.y.mul(cdm).neg(), Cut::point(abs(c.dn)), Cut::point(abs(c.dm)));
    addition::lemma_add_points(abs(c.dn), abs(c.dm));
    lemma_point(abs(c.dn) + abs(c.dm));
    lemma_tc_cut_add_abs(
        t2,
        t3,
        Cut::point(c.a_err * (abs(c.nv) + c.mv)),
        Cut::point(abs(c.dn) + abs(c.dm)),
    );
    addition::lemma_add_points(c.a_err * (abs(c.nv) + c.mv), abs(c.dn) + abs(c.dm));
    lemma_point(c.a_err * (abs(c.nv) + c.mv) + abs(c.dn) + abs(c.dm));
    lemma_tc_cut_add_abs(
        t1,
        t2.add(t3),
        c.e_scale.mul(Cut::point(c.prev_bound)),
        Cut::point(c.a_err * (abs(c.nv) + c.mv) + abs(c.dn) + abs(c.dm)),
    );
}

} // verus!
