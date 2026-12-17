//! Bounded sorted exact rational polynomial normalizer (`CoreRatPoly`) over [`CoreMathExpr`]
//! with checked `i128`/`u128` arithmetic and machine-checked `SpecRat` value preservation.
use super::math::*;
use crate::numerics::rat::*;
#[cfg(verus_only)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

broadcast use group_rat_wf;

/// Maximum monomial count for bounded exact rational polynomial normalization.
pub const MAX_CORE_POLY_TERMS: usize = 64;

/// A single symbolic factor `atom^exp` (`exp >= 1`) inside a [`CoreMonomial`].
#[derive(PartialEq, Eq, Debug)]
pub struct CoreMonoFactor {
    pub atom: CoreMathExpr,
    pub exp: u32,
}

/// Product of sorted symbolic factors `prod_i atom_i^{exp_i}` (empty denotes `1`).
#[derive(PartialEq, Eq, Debug)]
pub struct CoreMonomial {
    pub factors: Vec<CoreMonoFactor>,
}

/// Weighted monomial term `coeff * mono` inside a [`CoreRatPoly`].
#[derive(PartialEq, Eq, Debug)]
pub struct CorePolyTerm {
    pub mono: CoreMonomial,
    pub coeff: CoreRat,
}

/// Bounded sorted exact rational polynomial `sum_i coeff_i * mono_i` (empty denotes `0`).
#[derive(PartialEq, Eq, Debug)]
pub struct CoreRatPoly {
    pub terms: Vec<CorePolyTerm>,
}

// ============================================================================
// 1. Specification Semantics, Opaque Well-Formedness, and Pure `SpecRat` Helpers
// ============================================================================
pub open spec fn eval_pow(x: SpecRat, exp: nat) -> SpecRat
    decreases exp,
{
    if exp == 0 {
        rat_one()
    } else {
        rat_mul(eval_pow(x, (exp - 1) as nat), x)
    }
}

#[verifier::opaque]
pub open spec fn mono_factors_wf(factors: Seq<CoreMonoFactor>, env: MathEnv) -> bool {
    forall|i: int| 0 <= i < factors.len() ==> expr_wf(&((#[trigger] factors[i]).atom), env)
}

pub open spec fn eval_mono_factors(factors: Seq<CoreMonoFactor>, env: MathEnv) -> SpecRat
    decreases factors.len(),
{
    if factors.len() == 0 {
        rat_one()
    } else {
        let last = factors.len() - 1;
        rat_mul(
            eval_mono_factors(factors.subrange(0, last), env),
            eval_pow(eval_math(&factors[last].atom, env), factors[last].exp as nat),
        )
    }
}

#[verifier::opaque]
pub open spec fn poly_terms_wf(terms: Seq<CorePolyTerm>, env: MathEnv) -> bool {
    forall|i: int|
        0 <= i < terms.len() ==> core_rat_wf((#[trigger] terms[i]).coeff) && mono_factors_wf(
            terms[i].mono.factors@,
            env,
        )
}

pub open spec fn eval_poly_terms(terms: Seq<CorePolyTerm>, env: MathEnv) -> SpecRat
    decreases terms.len(),
{
    if terms.len() == 0 {
        rat_zero()
    } else {
        let last = terms.len() - 1;
        rat_add(
            eval_poly_terms(terms.subrange(0, last), env),
            rat_mul(
                core_rat_to_spec(terms[last].coeff),
                eval_mono_factors(terms[last].mono.factors@, env),
            ),
        )
    }
}

pub open spec fn poly_wf(p: &CoreRatPoly, env: MathEnv) -> bool {
    poly_terms_wf(p.terms@, env)
}

pub open spec fn eval_poly(p: &CoreRatPoly, env: MathEnv) -> SpecRat {
    eval_poly_terms(p.terms@, env)
}

// --- Opaque `mono_factors_wf` / `poly_terms_wf` accessors ---
proof fn lemma_mono_factors_wf_empty(env: MathEnv)
    ensures
        mono_factors_wf(Seq::<CoreMonoFactor>::empty(), env),
{
    reveal(mono_factors_wf);
}

proof fn lemma_mono_factors_wf_singleton(f: CoreMonoFactor, env: MathEnv)
    requires
        expr_wf(&f.atom, env),
    ensures
        mono_factors_wf(seq![f], env),
{
    reveal(mono_factors_wf);
}

proof fn lemma_mono_factors_wf_get(s: Seq<CoreMonoFactor>, i: int, env: MathEnv)
    requires
        mono_factors_wf(s, env),
        0 <= i < s.len(),
    ensures
        expr_wf(&s[i].atom, env),
{
    reveal(mono_factors_wf);
}

proof fn lemma_mono_factors_wf_subrange(s: Seq<CoreMonoFactor>, lo: int, hi: int, env: MathEnv)
    requires
        mono_factors_wf(s, env),
        0 <= lo <= hi <= s.len(),
    ensures
        mono_factors_wf(s.subrange(lo, hi), env),
{
    reveal(mono_factors_wf);
    let sub = s.subrange(lo, hi);
    assert forall|i: int| 0 <= i < sub.len() implies expr_wf(&((#[trigger] sub[i]).atom), env) by {
        assert(sub[i] == s[lo + i]);
    }
}

proof fn lemma_mono_factors_wf_concat(a: Seq<CoreMonoFactor>, b: Seq<CoreMonoFactor>, env: MathEnv)
    requires
        mono_factors_wf(a, env),
        mono_factors_wf(b, env),
    ensures
        mono_factors_wf(a + b, env),
{
    reveal(mono_factors_wf);
    assert forall|i: int| 0 <= i < (a + b).len() implies expr_wf(
        &((#[trigger] (a + b)[i]).atom),
        env,
    ) by {
        if i < a.len() {
            assert((a + b)[i] == a[i]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
        }
    }
}

proof fn lemma_poly_terms_wf_empty(env: MathEnv)
    ensures
        poly_terms_wf(Seq::<CorePolyTerm>::empty(), env),
{
    reveal(poly_terms_wf);
}

proof fn lemma_poly_terms_wf_singleton(t: CorePolyTerm, env: MathEnv)
    requires
        core_rat_wf(t.coeff),
        mono_factors_wf(t.mono.factors@, env),
    ensures
        poly_terms_wf(seq![t], env),
{
    reveal(poly_terms_wf);
}

proof fn lemma_poly_terms_wf_get(s: Seq<CorePolyTerm>, i: int, env: MathEnv)
    requires
        poly_terms_wf(s, env),
        0 <= i < s.len(),
    ensures
        core_rat_wf(s[i].coeff),
        mono_factors_wf(s[i].mono.factors@, env),
{
    reveal(poly_terms_wf);
}

proof fn lemma_poly_terms_wf_subrange(s: Seq<CorePolyTerm>, lo: int, hi: int, env: MathEnv)
    requires
        poly_terms_wf(s, env),
        0 <= lo <= hi <= s.len(),
    ensures
        poly_terms_wf(s.subrange(lo, hi), env),
{
    reveal(poly_terms_wf);
    let sub = s.subrange(lo, hi);
    assert forall|i: int| 0 <= i < sub.len() implies core_rat_wf((#[trigger] sub[i]).coeff)
        && mono_factors_wf(sub[i].mono.factors@, env) by {
        assert(sub[i] == s[lo + i]);
    }
}

proof fn lemma_poly_terms_wf_concat(a: Seq<CorePolyTerm>, b: Seq<CorePolyTerm>, env: MathEnv)
    requires
        poly_terms_wf(a, env),
        poly_terms_wf(b, env),
    ensures
        poly_terms_wf(a + b, env),
{
    reveal(poly_terms_wf);
    assert forall|i: int| 0 <= i < (a + b).len() implies core_rat_wf((#[trigger] (a + b)[i]).coeff)
        && mono_factors_wf((a + b)[i].mono.factors@, env) by {
        if i < a.len() {
            assert((a + b)[i] == a[i]);
        } else {
            assert((a + b)[i] == b[i - a.len()]);
        }
    }
}

proof fn lemma_poly_terms_wf_push(s: Seq<CorePolyTerm>, t: CorePolyTerm, env: MathEnv)
    requires
        poly_terms_wf(s, env),
        core_rat_wf(t.coeff),
        mono_factors_wf(t.mono.factors@, env),
    ensures
        poly_terms_wf(s.push(t), env),
{
    reveal(poly_terms_wf);
    let p = s.push(t);
    assert forall|i: int| 0 <= i < p.len() implies core_rat_wf((#[trigger] p[i]).coeff)
        && mono_factors_wf(p[i].mono.factors@, env) by {
        if i < s.len() {
            assert(p[i] == s[i]);
        } else {
            assert(p[i] == t);
        }
    }
}

// --- Pure `SpecRat` Algebraic Lemmas (zero `Seq` / `CoreMathExpr` / `MathEnv`) ---
proof fn lemma_rat_mul_swap4(a: SpecRat, b: SpecRat, c: SpecRat, d: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
        rat_wf(d),
    ensures
        rat_eq(rat_mul(rat_mul(a, b), rat_mul(c, d)), rat_mul(rat_mul(a, c), rat_mul(b, d))),
{
    lemma_rat_mul_assoc(a, b, rat_mul(c, d));
    lemma_rat_mul_swap_left(b, c, d);
    lemma_rat_mul_congr(a, a, rat_mul(b, rat_mul(c, d)), rat_mul(c, rat_mul(b, d)));
    lemma_rat_mul_assoc(a, c, rat_mul(b, d));
    lemma_rat_eq_sym(rat_mul(rat_mul(a, c), rat_mul(b, d)), rat_mul(a, rat_mul(c, rat_mul(b, d))));
    lemma_rat_eq_trans(
        rat_mul(rat_mul(a, b), rat_mul(c, d)),
        rat_mul(a, rat_mul(b, rat_mul(c, d))),
        rat_mul(a, rat_mul(c, rat_mul(b, d))),
    );
    lemma_rat_eq_trans(
        rat_mul(rat_mul(a, b), rat_mul(c, d)),
        rat_mul(a, rat_mul(c, rat_mul(b, d))),
        rat_mul(rat_mul(a, c), rat_mul(b, d)),
    );
}

proof fn lemma_rat_mul_rot3(a: SpecRat, b: SpecRat, c: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
        rat_wf(c),
    ensures
        rat_eq(rat_mul(rat_mul(a, b), c), rat_mul(rat_mul(a, c), b)),
{
    lemma_rat_mul_assoc(a, b, c);
    lemma_rat_mul_comm(b, c);
    lemma_rat_mul_congr(a, a, rat_mul(b, c), rat_mul(c, b));
    lemma_rat_mul_assoc(a, c, b);
    lemma_rat_eq_sym(rat_mul(rat_mul(a, c), b), rat_mul(a, rat_mul(c, b)));
    lemma_rat_eq_trans(
        rat_mul(rat_mul(a, b), c),
        rat_mul(a, rat_mul(b, c)),
        rat_mul(a, rat_mul(c, b)),
    );
    lemma_rat_eq_trans(
        rat_mul(rat_mul(a, b), c),
        rat_mul(a, rat_mul(c, b)),
        rat_mul(rat_mul(a, c), b),
    );
}

proof fn lemma_rat_mul_insert_merge(
    vp: SpecRat,
    p_old: SpecRat,
    p_f: SpecRat,
    p_new: SpecRat,
    vs: SpecRat,
    v_po: SpecRat,
    v_pn: SpecRat,
    v_old: SpecRat,
    v_new: SpecRat,
)
    requires
        rat_wf(vp),
        rat_wf(p_old),
        rat_wf(p_f),
        rat_wf(p_new),
        rat_wf(vs),
        rat_wf(v_po),
        rat_wf(v_pn),
        rat_wf(v_old),
        rat_wf(v_new),
        rat_eq(p_new, rat_mul(p_old, p_f)),
        rat_eq(v_pn, rat_mul(vp, p_new)),
        rat_eq(v_po, rat_mul(vp, p_old)),
        rat_eq(v_new, rat_mul(v_pn, vs)),
        rat_eq(v_old, rat_mul(v_po, vs)),
    ensures
        rat_eq(v_new, rat_mul(v_old, p_f)),
{
    lemma_rat_mul_congr(vp, vp, p_new, rat_mul(p_old, p_f));
    lemma_rat_mul_assoc(vp, p_old, p_f);
    lemma_rat_eq_sym(rat_mul(rat_mul(vp, p_old), p_f), rat_mul(vp, rat_mul(p_old, p_f)));
    lemma_rat_eq_sym(v_po, rat_mul(vp, p_old));
    lemma_rat_mul_congr(rat_mul(vp, p_old), v_po, p_f, p_f);
    lemma_rat_eq_trans(v_pn, rat_mul(vp, p_new), rat_mul(vp, rat_mul(p_old, p_f)));
    lemma_rat_eq_trans(v_pn, rat_mul(vp, rat_mul(p_old, p_f)), rat_mul(rat_mul(vp, p_old), p_f));
    lemma_rat_eq_trans(v_pn, rat_mul(rat_mul(vp, p_old), p_f), rat_mul(v_po, p_f));
    lemma_rat_mul_congr(v_pn, rat_mul(v_po, p_f), vs, vs);
    lemma_rat_mul_rot3(v_po, p_f, vs);
    lemma_rat_eq_sym(v_old, rat_mul(v_po, vs));
    lemma_rat_mul_congr(rat_mul(v_po, vs), v_old, p_f, p_f);
    lemma_rat_eq_trans(v_new, rat_mul(v_pn, vs), rat_mul(rat_mul(v_po, p_f), vs));
    lemma_rat_eq_trans(v_new, rat_mul(rat_mul(v_po, p_f), vs), rat_mul(rat_mul(v_po, vs), p_f));
    lemma_rat_eq_trans(v_new, rat_mul(rat_mul(v_po, vs), p_f), rat_mul(v_old, p_f));
}

proof fn lemma_rat_mul_insert_new(
    vp: SpecRat,
    p_f: SpecRat,
    vs: SpecRat,
    v_pf: SpecRat,
    v_old: SpecRat,
    v_new: SpecRat,
)
    requires
        rat_wf(vp),
        rat_wf(p_f),
        rat_wf(vs),
        rat_wf(v_pf),
        rat_wf(v_old),
        rat_wf(v_new),
        rat_eq(v_pf, rat_mul(vp, p_f)),
        rat_eq(v_new, rat_mul(v_pf, vs)),
        rat_eq(v_old, rat_mul(vp, vs)),
    ensures
        rat_eq(v_new, rat_mul(v_old, p_f)),
{
    lemma_rat_mul_congr(v_pf, rat_mul(vp, p_f), vs, vs);
    lemma_rat_mul_rot3(vp, p_f, vs);
    lemma_rat_eq_sym(v_old, rat_mul(vp, vs));
    lemma_rat_mul_congr(rat_mul(vp, vs), v_old, p_f, p_f);
    lemma_rat_eq_trans(v_new, rat_mul(v_pf, vs), rat_mul(rat_mul(vp, p_f), vs));
    lemma_rat_eq_trans(v_new, rat_mul(rat_mul(vp, p_f), vs), rat_mul(rat_mul(vp, vs), p_f));
    lemma_rat_eq_trans(v_new, rat_mul(rat_mul(vp, vs), p_f), rat_mul(v_old, p_f));
}

proof fn lemma_rat_add_insert_merge(
    vp: SpecRat,
    t_old: SpecRat,
    t_add: SpecRat,
    v_mid: SpecRat,
    vs: SpecRat,
    v_po: SpecRat,
    v_pm: SpecRat,
    v_old: SpecRat,
    v_new: SpecRat,
)
    requires
        rat_wf(vp),
        rat_wf(t_old),
        rat_wf(t_add),
        rat_wf(v_mid),
        rat_wf(vs),
        rat_wf(v_po),
        rat_wf(v_pm),
        rat_wf(v_old),
        rat_wf(v_new),
        rat_eq(v_mid, rat_add(t_old, t_add)),
        rat_eq(v_pm, rat_add(vp, v_mid)),
        rat_eq(v_po, rat_add(vp, t_old)),
        rat_eq(v_new, rat_add(v_pm, vs)),
        rat_eq(v_old, rat_add(v_po, vs)),
    ensures
        rat_eq(v_new, rat_add(v_old, t_add)),
{
    lemma_rat_add_congr(vp, vp, v_mid, rat_add(t_old, t_add));
    lemma_rat_add_assoc(vp, t_old, t_add);
    lemma_rat_eq_sym(rat_add(rat_add(vp, t_old), t_add), rat_add(vp, rat_add(t_old, t_add)));
    lemma_rat_eq_sym(v_po, rat_add(vp, t_old));
    lemma_rat_add_congr(rat_add(vp, t_old), v_po, t_add, t_add);
    lemma_rat_eq_trans(v_pm, rat_add(vp, v_mid), rat_add(vp, rat_add(t_old, t_add)));
    lemma_rat_eq_trans(
        v_pm,
        rat_add(vp, rat_add(t_old, t_add)),
        rat_add(rat_add(vp, t_old), t_add),
    );
    lemma_rat_eq_trans(v_pm, rat_add(rat_add(vp, t_old), t_add), rat_add(v_po, t_add));
    lemma_rat_add_congr(v_pm, rat_add(v_po, t_add), vs, vs);
    lemma_rat_add_rot3(v_po, t_add, vs);
    lemma_rat_eq_sym(v_old, rat_add(v_po, vs));
    lemma_rat_add_congr(rat_add(v_po, vs), v_old, t_add, t_add);
    lemma_rat_eq_trans(v_new, rat_add(v_pm, vs), rat_add(rat_add(v_po, t_add), vs));
    lemma_rat_eq_trans(v_new, rat_add(rat_add(v_po, t_add), vs), rat_add(rat_add(v_po, vs), t_add));
    lemma_rat_eq_trans(v_new, rat_add(rat_add(v_po, vs), t_add), rat_add(v_old, t_add));
}

proof fn lemma_rat_add_insert_new(
    vp: SpecRat,
    t_v: SpecRat,
    vs: SpecRat,
    v_pt: SpecRat,
    v_old: SpecRat,
    v_new: SpecRat,
)
    requires
        rat_wf(vp),
        rat_wf(t_v),
        rat_wf(vs),
        rat_wf(v_pt),
        rat_wf(v_old),
        rat_wf(v_new),
        rat_eq(v_pt, rat_add(vp, t_v)),
        rat_eq(v_new, rat_add(v_pt, vs)),
        rat_eq(v_old, rat_add(vp, vs)),
    ensures
        rat_eq(v_new, rat_add(v_old, t_v)),
{
    lemma_rat_add_congr(v_pt, rat_add(vp, t_v), vs, vs);
    lemma_rat_add_rot3(vp, t_v, vs);
    lemma_rat_eq_sym(v_old, rat_add(vp, vs));
    lemma_rat_add_congr(rat_add(vp, vs), v_old, t_v, t_v);
    lemma_rat_eq_trans(v_new, rat_add(v_pt, vs), rat_add(rat_add(vp, t_v), vs));
    lemma_rat_eq_trans(v_new, rat_add(rat_add(vp, t_v), vs), rat_add(rat_add(vp, vs), t_v));
    lemma_rat_eq_trans(v_new, rat_add(rat_add(vp, vs), t_v), rat_add(v_old, t_v));
}

proof fn lemma_rat_poly_neg_step(
    vprev: SpecRat,
    vp: SpecRat,
    vnc: SpecRat,
    vc: SpecRat,
    vm: SpecRat,
)
    requires
        rat_wf(vprev),
        rat_wf(vp),
        rat_wf(vnc),
        rat_wf(vc),
        rat_wf(vm),
        rat_eq(vprev, rat_neg(vp)),
        rat_eq(vnc, rat_neg(vc)),
    ensures
        rat_eq(rat_add(vprev, rat_mul(vnc, vm)), rat_neg(rat_add(vp, rat_mul(vc, vm)))),
{
    lemma_rat_mul_congr(vnc, rat_neg(vc), vm, vm);
    lemma_rat_mul_neg_one(vc);
    lemma_rat_eq_sym(rat_mul(rat_from_int(-1), vc), rat_neg(vc));
    lemma_rat_mul_congr(rat_neg(vc), rat_mul(rat_from_int(-1), vc), vm, vm);
    lemma_rat_mul_assoc(rat_from_int(-1), vc, vm);
    lemma_rat_mul_neg_one(rat_mul(vc, vm));
    lemma_rat_eq_trans(
        rat_mul(vnc, vm),
        rat_mul(rat_neg(vc), vm),
        rat_mul(rat_mul(rat_from_int(-1), vc), vm),
    );
    lemma_rat_eq_trans(
        rat_mul(vnc, vm),
        rat_mul(rat_mul(rat_from_int(-1), vc), vm),
        rat_mul(rat_from_int(-1), rat_mul(vc, vm)),
    );
    lemma_rat_eq_trans(
        rat_mul(vnc, vm),
        rat_mul(rat_from_int(-1), rat_mul(vc, vm)),
        rat_neg(rat_mul(vc, vm)),
    );
    lemma_rat_add_congr(vprev, rat_neg(vp), rat_mul(vnc, vm), rat_neg(rat_mul(vc, vm)));
    lemma_rat_neg_add(vp, rat_mul(vc, vm));
    lemma_rat_eq_sym(
        rat_neg(rat_add(vp, rat_mul(vc, vm))),
        rat_add(rat_neg(vp), rat_neg(rat_mul(vc, vm))),
    );
    lemma_rat_eq_trans(
        rat_add(vprev, rat_mul(vnc, vm)),
        rat_add(rat_neg(vp), rat_neg(rat_mul(vc, vm))),
        rat_neg(rat_add(vp, rat_mul(vc, vm))),
    );
}

proof fn lemma_rat_poly_mul_add_step(
    vnext: SpecRat,
    vcur: SpecRat,
    vacc: SpecRat,
    ca: SpecRat,
    ma: SpecRat,
    cb: SpecRat,
    mb: SpecRat,
    pc: SpecRat,
    pm: SpecRat,
    vbp: SpecRat,
)
    requires
        rat_wf(vnext),
        rat_wf(vcur),
        rat_wf(vacc),
        rat_wf(ca),
        rat_wf(ma),
        rat_wf(cb),
        rat_wf(mb),
        rat_wf(pc),
        rat_wf(pm),
        rat_wf(vbp),
        rat_eq(vcur, rat_add(vacc, rat_mul(rat_mul(ca, ma), vbp))),
        rat_eq(pc, rat_mul(ca, cb)),
        rat_eq(pm, rat_mul(ma, mb)),
        rat_eq(vnext, rat_add(vcur, rat_mul(pc, pm))),
    ensures
        rat_eq(vnext, rat_add(vacc, rat_mul(rat_mul(ca, ma), rat_add(vbp, rat_mul(cb, mb))))),
{
    let ta = rat_mul(ca, ma);
    let tb = rat_mul(cb, mb);
    lemma_rat_mul_congr(pc, rat_mul(ca, cb), pm, rat_mul(ma, mb));
    lemma_rat_mul_swap4(ca, ma, cb, mb);
    lemma_rat_eq_sym(rat_mul(ta, tb), rat_mul(rat_mul(ca, cb), rat_mul(ma, mb)));
    lemma_rat_eq_trans(rat_mul(pc, pm), rat_mul(rat_mul(ca, cb), rat_mul(ma, mb)), rat_mul(ta, tb));
    lemma_rat_add_congr(vcur, rat_add(vacc, rat_mul(ta, vbp)), rat_mul(pc, pm), rat_mul(ta, tb));
    lemma_rat_add_assoc(vacc, rat_mul(ta, vbp), rat_mul(ta, tb));
    lemma_rat_mul_distrib_add_left(ta, vbp, tb);
    lemma_rat_eq_sym(rat_mul(ta, rat_add(vbp, tb)), rat_add(rat_mul(ta, vbp), rat_mul(ta, tb)));
    lemma_rat_add_congr(
        vacc,
        vacc,
        rat_add(rat_mul(ta, vbp), rat_mul(ta, tb)),
        rat_mul(ta, rat_add(vbp, tb)),
    );
    lemma_rat_eq_trans(
        vnext,
        rat_add(vcur, rat_mul(pc, pm)),
        rat_add(rat_add(vacc, rat_mul(ta, vbp)), rat_mul(ta, tb)),
    );
    lemma_rat_eq_trans(
        vnext,
        rat_add(rat_add(vacc, rat_mul(ta, vbp)), rat_mul(ta, tb)),
        rat_add(vacc, rat_add(rat_mul(ta, vbp), rat_mul(ta, tb))),
    );
    lemma_rat_eq_trans(
        vnext,
        rat_add(vacc, rat_add(rat_mul(ta, vbp), rat_mul(ta, tb))),
        rat_add(vacc, rat_mul(ta, rat_add(vbp, tb))),
    );
}

proof fn lemma_rat_poly_mul_step(
    vnext: SpecRat,
    vcur: SpecRat,
    vap: SpecRat,
    vb: SpecRat,
    ta: SpecRat,
)
    requires
        rat_wf(vnext),
        rat_wf(vcur),
        rat_wf(vap),
        rat_wf(vb),
        rat_wf(ta),
        rat_eq(vcur, rat_mul(vap, vb)),
        rat_eq(vnext, rat_add(vcur, rat_mul(ta, vb))),
    ensures
        rat_eq(vnext, rat_mul(rat_add(vap, ta), vb)),
{
    lemma_rat_add_congr(vcur, rat_mul(vap, vb), rat_mul(ta, vb), rat_mul(ta, vb));
    lemma_rat_mul_distrib_add_right(vap, ta, vb);
    lemma_rat_eq_sym(rat_mul(rat_add(vap, ta), vb), rat_add(rat_mul(vap, vb), rat_mul(ta, vb)));
    lemma_rat_eq_trans(
        vnext,
        rat_add(vcur, rat_mul(ta, vb)),
        rat_add(rat_mul(vap, vb), rat_mul(ta, vb)),
    );
    lemma_rat_eq_trans(
        vnext,
        rat_add(rat_mul(vap, vb), rat_mul(ta, vb)),
        rat_mul(rat_add(vap, ta), vb),
    );
}

// --- Sequence Evaluation Lemmas ---
proof fn lemma_eval_pow_wf(x: SpecRat, exp: nat)
    requires
        rat_wf(x),
    ensures
        rat_wf(eval_pow(x, exp)),
    decreases exp,
{
    if exp > 0 {
        lemma_eval_pow_wf(x, (exp - 1) as nat);
    }
}

proof fn lemma_eval_pow_one(x: SpecRat)
    requires
        rat_wf(x),
    ensures
        eval_pow(x, 1nat) == rat_mul(rat_one(), x),
        rat_eq(eval_pow(x, 1nat), x),
{
    assert(eval_pow(x, 0nat) == rat_one());
    lemma_rat_mul_one_zero(x);
}

proof fn lemma_eval_pow_add(x: SpecRat, e1: nat, e2: nat)
    requires
        rat_wf(x),
    ensures
        rat_eq(eval_pow(x, e1 + e2), rat_mul(eval_pow(x, e1), eval_pow(x, e2))),
    decreases e2,
{
    lemma_eval_pow_wf(x, e1);
    lemma_eval_pow_wf(x, e2);
    lemma_eval_pow_wf(x, e1 + e2);
    if e2 == 0 {
        lemma_rat_mul_one_zero(eval_pow(x, e1));
        lemma_rat_eq_sym(rat_mul(eval_pow(x, e1), rat_one()), eval_pow(x, e1));
    } else {
        let e2m = (e2 - 1) as nat;
        lemma_eval_pow_wf(x, e2m);
        lemma_eval_pow_wf(x, e1 + e2m);
        lemma_eval_pow_add(x, e1, e2m);
        lemma_rat_mul_congr(
            eval_pow(x, e1 + e2m),
            rat_mul(eval_pow(x, e1), eval_pow(x, e2m)),
            x,
            x,
        );
        lemma_rat_mul_assoc(eval_pow(x, e1), eval_pow(x, e2m), x);
        lemma_rat_eq_trans(
            eval_pow(x, e1 + e2),
            rat_mul(rat_mul(eval_pow(x, e1), eval_pow(x, e2m)), x),
            rat_mul(eval_pow(x, e1), eval_pow(x, e2)),
        );
    }
}

proof fn lemma_eval_mono_wf(factors: Seq<CoreMonoFactor>, env: MathEnv)
    requires
        math_env_wf(env),
        mono_factors_wf(factors, env),
    ensures
        rat_wf(eval_mono_factors(factors, env)),
    decreases factors.len(),
{
    if factors.len() > 0 {
        let last = factors.len() - 1;
        lemma_mono_factors_wf_subrange(factors, 0, last, env);
        lemma_eval_mono_wf(factors.subrange(0, last), env);
        lemma_mono_factors_wf_get(factors, last, env);
        lemma_eval_math_wf(&factors[last].atom, env);
        lemma_eval_pow_wf(eval_math(&factors[last].atom, env), factors[last].exp as nat);
    }
}

proof fn lemma_eval_mono_push(factors: Seq<CoreMonoFactor>, f: CoreMonoFactor, env: MathEnv)
    ensures
        eval_mono_factors(factors.push(f), env) == rat_mul(
            eval_mono_factors(factors, env),
            eval_pow(eval_math(&f.atom, env), f.exp as nat),
        ),
{
    let pushed = factors.push(f);
    assert(pushed.subrange(0, factors.len() as int) =~= factors);
    assert(pushed[factors.len() as int] == f);
}

proof fn lemma_eval_mono_concat(a: Seq<CoreMonoFactor>, b: Seq<CoreMonoFactor>, env: MathEnv)
    requires
        math_env_wf(env),
        mono_factors_wf(a, env),
        mono_factors_wf(b, env),
    ensures
        mono_factors_wf(a + b, env),
        rat_eq(
            eval_mono_factors(a + b, env),
            rat_mul(eval_mono_factors(a, env), eval_mono_factors(b, env)),
        ),
    decreases b.len(),
{
    lemma_mono_factors_wf_concat(a, b, env);
    lemma_eval_mono_wf(a, env);
    lemma_eval_mono_wf(b, env);
    if b.len() == 0 {
        assert(a + b =~= a);
        lemma_rat_mul_one_zero(eval_mono_factors(a, env));
        lemma_rat_eq_sym(rat_mul(eval_mono_factors(a, env), rat_one()), eval_mono_factors(a, env));
    } else {
        let last = b.len() - 1;
        let bp = b.subrange(0, last);
        lemma_mono_factors_wf_subrange(b, 0, last, env);
        lemma_mono_factors_wf_get(b, last, env);
        lemma_eval_mono_concat(a, bp, env);
        assert((a + b).subrange(0, (a.len() + last) as int) =~= a + bp);
        assert((a + b)[(a.len() + last) as int] == b[last]);
        lemma_eval_math_wf(&b[last].atom, env);
        let p_last = eval_pow(eval_math(&b[last].atom, env), b[last].exp as nat);
        lemma_eval_pow_wf(eval_math(&b[last].atom, env), b[last].exp as nat);
        lemma_eval_mono_wf(a + bp, env);
        lemma_eval_mono_wf(bp, env);
        lemma_rat_mul_congr(
            eval_mono_factors(a + bp, env),
            rat_mul(eval_mono_factors(a, env), eval_mono_factors(bp, env)),
            p_last,
            p_last,
        );
        lemma_rat_mul_assoc(eval_mono_factors(a, env), eval_mono_factors(bp, env), p_last);
        lemma_rat_eq_trans(
            eval_mono_factors(a + b, env),
            rat_mul(rat_mul(eval_mono_factors(a, env), eval_mono_factors(bp, env)), p_last),
            rat_mul(eval_mono_factors(a, env), eval_mono_factors(b, env)),
        );
    }
}

proof fn lemma_eval_mono_insert_merge(
    prefix: Seq<CoreMonoFactor>,
    old_f: CoreMonoFactor,
    new_f: CoreMonoFactor,
    suffix: Seq<CoreMonoFactor>,
    f: CoreMonoFactor,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        mono_factors_wf(prefix, env),
        expr_wf(&old_f.atom, env),
        mono_factors_wf(suffix, env),
        old_f.atom == f.atom,
        new_f.atom == f.atom,
        (new_f.exp as nat) == (old_f.exp as nat) + (f.exp as nat),
    ensures
        mono_factors_wf(prefix + seq![new_f] + suffix, env),
        rat_eq(
            eval_mono_factors(prefix + seq![new_f] + suffix, env),
            rat_mul(
                eval_mono_factors(prefix + seq![old_f] + suffix, env),
                eval_pow(eval_math(&f.atom, env), f.exp as nat),
            ),
        ),
{
    let x = eval_math(&f.atom, env);
    lemma_eval_math_wf(&f.atom, env);
    let p_old = eval_pow(x, old_f.exp as nat);
    let p_f = eval_pow(x, f.exp as nat);
    let p_new = eval_pow(x, new_f.exp as nat);
    lemma_eval_pow_wf(x, old_f.exp as nat);
    lemma_eval_pow_wf(x, f.exp as nat);
    lemma_eval_pow_wf(x, new_f.exp as nat);
    lemma_eval_pow_add(x, old_f.exp as nat, f.exp as nat);

    let s_old = seq![old_f];
    let s_new = seq![new_f];
    lemma_mono_factors_wf_singleton(old_f, env);
    lemma_mono_factors_wf_singleton(new_f, env);
    assert(s_old =~= Seq::<CoreMonoFactor>::empty().push(old_f));
    assert(s_new =~= Seq::<CoreMonoFactor>::empty().push(new_f));
    lemma_eval_mono_push(Seq::empty(), old_f, env);
    lemma_eval_mono_push(Seq::empty(), new_f, env);
    lemma_rat_mul_one_zero(p_old);
    lemma_rat_mul_one_zero(p_new);
    lemma_eval_mono_wf(prefix, env);
    lemma_eval_mono_wf(suffix, env);
    lemma_eval_mono_concat(prefix, s_new, env);
    lemma_eval_mono_concat(prefix + s_new, suffix, env);
    lemma_eval_mono_concat(prefix, s_old, env);
    lemma_eval_mono_concat(prefix + s_old, suffix, env);
    lemma_eval_mono_wf(prefix + s_new, env);
    lemma_eval_mono_wf(prefix + s_old, env);
    lemma_eval_mono_wf(prefix + s_new + suffix, env);
    lemma_eval_mono_wf(prefix + s_old + suffix, env);
    let vp = eval_mono_factors(prefix, env);
    let vs = eval_mono_factors(suffix, env);
    lemma_rat_mul_congr(vp, vp, eval_mono_factors(s_new, env), p_new);
    lemma_rat_eq_trans(
        eval_mono_factors(prefix + s_new, env),
        rat_mul(vp, eval_mono_factors(s_new, env)),
        rat_mul(vp, p_new),
    );
    lemma_rat_mul_congr(vp, vp, eval_mono_factors(s_old, env), p_old);
    lemma_rat_eq_trans(
        eval_mono_factors(prefix + s_old, env),
        rat_mul(vp, eval_mono_factors(s_old, env)),
        rat_mul(vp, p_old),
    );
    lemma_rat_mul_insert_merge(
        vp,
        p_old,
        p_f,
        p_new,
        vs,
        eval_mono_factors(prefix + s_old, env),
        eval_mono_factors(prefix + s_new, env),
        eval_mono_factors(prefix + s_old + suffix, env),
        eval_mono_factors(prefix + s_new + suffix, env),
    );
}

proof fn lemma_eval_mono_insert_new(
    prefix: Seq<CoreMonoFactor>,
    suffix: Seq<CoreMonoFactor>,
    f: CoreMonoFactor,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        mono_factors_wf(prefix, env),
        expr_wf(&f.atom, env),
        mono_factors_wf(suffix, env),
    ensures
        mono_factors_wf(prefix + seq![f] + suffix, env),
        rat_eq(
            eval_mono_factors(prefix + seq![f] + suffix, env),
            rat_mul(
                eval_mono_factors(prefix + suffix, env),
                eval_pow(eval_math(&f.atom, env), f.exp as nat),
            ),
        ),
{
    let x = eval_math(&f.atom, env);
    lemma_eval_math_wf(&f.atom, env);
    let p_f = eval_pow(x, f.exp as nat);
    lemma_eval_pow_wf(x, f.exp as nat);
    let sf = seq![f];
    lemma_mono_factors_wf_singleton(f, env);
    assert(sf =~= Seq::<CoreMonoFactor>::empty().push(f));
    lemma_eval_mono_push(Seq::empty(), f, env);
    lemma_rat_mul_one_zero(p_f);
    lemma_eval_mono_wf(prefix, env);
    lemma_eval_mono_wf(suffix, env);
    lemma_eval_mono_concat(prefix, sf, env);
    lemma_eval_mono_concat(prefix + sf, suffix, env);
    lemma_eval_mono_concat(prefix, suffix, env);
    lemma_eval_mono_wf(prefix + sf, env);
    lemma_eval_mono_wf(prefix + sf + suffix, env);
    lemma_eval_mono_wf(prefix + suffix, env);
    let vp = eval_mono_factors(prefix, env);
    let vs = eval_mono_factors(suffix, env);
    lemma_rat_mul_congr(vp, vp, eval_mono_factors(sf, env), p_f);
    lemma_rat_eq_trans(
        eval_mono_factors(prefix + sf, env),
        rat_mul(vp, eval_mono_factors(sf, env)),
        rat_mul(vp, p_f),
    );
    lemma_rat_mul_insert_new(
        vp,
        p_f,
        vs,
        eval_mono_factors(prefix + sf, env),
        eval_mono_factors(prefix + suffix, env),
        eval_mono_factors(prefix + sf + suffix, env),
    );
}

proof fn lemma_eval_poly_wf(terms: Seq<CorePolyTerm>, env: MathEnv)
    requires
        math_env_wf(env),
        poly_terms_wf(terms, env),
    ensures
        rat_wf(eval_poly_terms(terms, env)),
    decreases terms.len(),
{
    if terms.len() > 0 {
        let last = terms.len() - 1;
        lemma_poly_terms_wf_subrange(terms, 0, last, env);
        lemma_eval_poly_wf(terms.subrange(0, last), env);
        lemma_poly_terms_wf_get(terms, last, env);
        lemma_eval_mono_wf(terms[last].mono.factors@, env);
    }
}

proof fn lemma_eval_poly_push(terms: Seq<CorePolyTerm>, t: CorePolyTerm, env: MathEnv)
    ensures
        eval_poly_terms(terms.push(t), env) == rat_add(
            eval_poly_terms(terms, env),
            rat_mul(core_rat_to_spec(t.coeff), eval_mono_factors(t.mono.factors@, env)),
        ),
{
    let pushed = terms.push(t);
    assert(pushed.subrange(0, terms.len() as int) =~= terms);
    assert(pushed[terms.len() as int] == t);
}

proof fn lemma_eval_poly_concat(a: Seq<CorePolyTerm>, b: Seq<CorePolyTerm>, env: MathEnv)
    requires
        math_env_wf(env),
        poly_terms_wf(a, env),
        poly_terms_wf(b, env),
    ensures
        poly_terms_wf(a + b, env),
        rat_eq(
            eval_poly_terms(a + b, env),
            rat_add(eval_poly_terms(a, env), eval_poly_terms(b, env)),
        ),
    decreases b.len(),
{
    lemma_poly_terms_wf_concat(a, b, env);
    lemma_eval_poly_wf(a, env);
    lemma_eval_poly_wf(b, env);
    if b.len() == 0 {
        assert(a + b =~= a);
        lemma_rat_add_zero(eval_poly_terms(a, env));
        lemma_rat_eq_sym(rat_add(eval_poly_terms(a, env), rat_zero()), eval_poly_terms(a, env));
    } else {
        let last = b.len() - 1;
        let bp = b.subrange(0, last);
        lemma_poly_terms_wf_subrange(b, 0, last, env);
        lemma_poly_terms_wf_get(b, last, env);
        lemma_eval_poly_concat(a, bp, env);
        assert((a + b).subrange(0, (a.len() + last) as int) =~= a + bp);
        assert((a + b)[(a.len() + last) as int] == b[last]);
        lemma_eval_mono_wf(b[last].mono.factors@, env);
        let term_v = rat_mul(
            core_rat_to_spec(b[last].coeff),
            eval_mono_factors(b[last].mono.factors@, env),
        );
        lemma_eval_poly_wf(a + bp, env);
        lemma_eval_poly_wf(bp, env);
        lemma_rat_add_congr(
            eval_poly_terms(a + bp, env),
            rat_add(eval_poly_terms(a, env), eval_poly_terms(bp, env)),
            term_v,
            term_v,
        );
        lemma_rat_add_assoc(eval_poly_terms(a, env), eval_poly_terms(bp, env), term_v);
        lemma_rat_eq_trans(
            eval_poly_terms(a + b, env),
            rat_add(rat_add(eval_poly_terms(a, env), eval_poly_terms(bp, env)), term_v),
            rat_add(eval_poly_terms(a, env), eval_poly_terms(b, env)),
        );
    }
}

proof fn lemma_eval_poly_insert_merge(
    prefix: Seq<CorePolyTerm>,
    old_t: CorePolyTerm,
    mid_seq: Seq<CorePolyTerm>,
    suffix: Seq<CorePolyTerm>,
    mono_f: Seq<CoreMonoFactor>,
    c: CoreRat,
    new_c: CoreRat,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        poly_terms_wf(prefix, env),
        core_rat_wf(old_t.coeff),
        mono_factors_wf(old_t.mono.factors@, env),
        poly_terms_wf(suffix, env),
        old_t.mono.factors@ =~= mono_f,
        core_rat_wf(c),
        core_rat_wf(new_c),
        rat_eq(
            core_rat_to_spec(new_c),
            rat_add(core_rat_to_spec(old_t.coeff), core_rat_to_spec(c)),
        ),
        poly_terms_wf(mid_seq, env),
        (new_c.num == 0 ==> mid_seq.len() == 0),
        (new_c.num != 0 ==> mid_seq.len() == 1 && mid_seq[0].coeff == new_c
            && mid_seq[0].mono.factors@ =~= mono_f),
    ensures
        poly_terms_wf(prefix + mid_seq + suffix, env),
        rat_eq(
            eval_poly_terms(prefix + mid_seq + suffix, env),
            rat_add(
                eval_poly_terms(prefix + seq![old_t] + suffix, env),
                rat_mul(core_rat_to_spec(c), eval_mono_factors(mono_f, env)),
            ),
        ),
{
    lemma_eval_mono_wf(mono_f, env);
    let vm = eval_mono_factors(mono_f, env);
    let vc_old = core_rat_to_spec(old_t.coeff);
    let vc = core_rat_to_spec(c);
    let vc_new = core_rat_to_spec(new_c);
    let t_old = rat_mul(vc_old, vm);
    let t_add = rat_mul(vc, vm);
    let t_new = rat_mul(vc_new, vm);

    lemma_rat_mul_congr(vc_new, rat_add(vc_old, vc), vm, vm);
    lemma_rat_mul_distrib_add_right(vc_old, vc, vm);
    lemma_rat_eq_trans(t_new, rat_mul(rat_add(vc_old, vc), vm), rat_add(t_old, t_add));

    let v_mid = eval_poly_terms(mid_seq, env);
    lemma_eval_poly_wf(mid_seq, env);
    if new_c.num == 0 {
        assert(v_mid == rat_zero());
        assert(rat_eq(vc_new, rat_zero())) by {
            reveal(rat_eq);
            lemma_mul_basics(new_c.den as int);
        }
        lemma_rat_mul_congr(vc_new, rat_zero(), vm, vm);
        lemma_rat_mul_one_zero(vm);
        lemma_rat_eq_trans(t_new, rat_mul(rat_zero(), vm), rat_zero());
        lemma_rat_eq_sym(t_new, rat_zero());
        lemma_rat_eq_trans(v_mid, t_new, rat_add(t_old, t_add));
    } else {
        assert(mid_seq =~= Seq::<CorePolyTerm>::empty().push(mid_seq[0]));
        lemma_eval_poly_push(Seq::empty(), mid_seq[0], env);
        lemma_rat_add_zero(t_new);
        lemma_rat_eq_trans(v_mid, t_new, rat_add(t_old, t_add));
    }

    let s_old = seq![old_t];
    lemma_poly_terms_wf_singleton(old_t, env);
    assert(s_old =~= Seq::<CorePolyTerm>::empty().push(old_t));
    lemma_eval_poly_push(Seq::empty(), old_t, env);
    lemma_rat_add_zero(t_old);
    lemma_eval_poly_wf(prefix, env);
    lemma_eval_poly_wf(suffix, env);
    lemma_eval_poly_concat(prefix, mid_seq, env);
    lemma_eval_poly_concat(prefix + mid_seq, suffix, env);
    lemma_eval_poly_concat(prefix, s_old, env);
    lemma_eval_poly_concat(prefix + s_old, suffix, env);
    lemma_eval_poly_wf(prefix + mid_seq, env);
    lemma_eval_poly_wf(prefix + s_old, env);
    lemma_eval_poly_wf(prefix + mid_seq + suffix, env);
    lemma_eval_poly_wf(prefix + s_old + suffix, env);
    let vp = eval_poly_terms(prefix, env);
    let vs = eval_poly_terms(suffix, env);
    lemma_rat_add_congr(vp, vp, eval_poly_terms(s_old, env), t_old);
    lemma_rat_eq_trans(
        eval_poly_terms(prefix + s_old, env),
        rat_add(vp, eval_poly_terms(s_old, env)),
        rat_add(vp, t_old),
    );
    lemma_rat_add_insert_merge(
        vp,
        t_old,
        t_add,
        v_mid,
        vs,
        eval_poly_terms(prefix + s_old, env),
        eval_poly_terms(prefix + mid_seq, env),
        eval_poly_terms(prefix + s_old + suffix, env),
        eval_poly_terms(prefix + mid_seq + suffix, env),
    );
}

proof fn lemma_eval_poly_insert_new(
    prefix: Seq<CorePolyTerm>,
    suffix: Seq<CorePolyTerm>,
    t: CorePolyTerm,
    env: MathEnv,
)
    requires
        math_env_wf(env),
        poly_terms_wf(prefix, env),
        core_rat_wf(t.coeff),
        mono_factors_wf(t.mono.factors@, env),
        poly_terms_wf(suffix, env),
    ensures
        poly_terms_wf(prefix + seq![t] + suffix, env),
        rat_eq(
            eval_poly_terms(prefix + seq![t] + suffix, env),
            rat_add(
                eval_poly_terms(prefix + suffix, env),
                rat_mul(core_rat_to_spec(t.coeff), eval_mono_factors(t.mono.factors@, env)),
            ),
        ),
{
    lemma_eval_mono_wf(t.mono.factors@, env);
    let t_v = rat_mul(core_rat_to_spec(t.coeff), eval_mono_factors(t.mono.factors@, env));
    let st = seq![t];
    lemma_poly_terms_wf_singleton(t, env);
    assert(st =~= Seq::<CorePolyTerm>::empty().push(t));
    lemma_eval_poly_push(Seq::empty(), t, env);
    lemma_rat_add_zero(t_v);
    lemma_eval_poly_wf(prefix, env);
    lemma_eval_poly_wf(suffix, env);
    lemma_eval_poly_concat(prefix, st, env);
    lemma_eval_poly_concat(prefix + st, suffix, env);
    lemma_eval_poly_concat(prefix, suffix, env);
    lemma_eval_poly_wf(prefix + st, env);
    lemma_eval_poly_wf(prefix + st + suffix, env);
    lemma_eval_poly_wf(prefix + suffix, env);
    let vp = eval_poly_terms(prefix, env);
    let vs = eval_poly_terms(suffix, env);
    lemma_rat_add_congr(vp, vp, eval_poly_terms(st, env), t_v);
    lemma_rat_eq_trans(
        eval_poly_terms(prefix + st, env),
        rat_add(vp, eval_poly_terms(st, env)),
        rat_add(vp, t_v),
    );
    lemma_rat_add_insert_new(
        vp,
        t_v,
        vs,
        eval_poly_terms(prefix + st, env),
        eval_poly_terms(prefix + suffix, env),
        eval_poly_terms(prefix + st + suffix, env),
    );
}

// ============================================================================
// 2. Executable Helpers: Clone, Compare, Monomial Multiplication
// ============================================================================
fn dup_mono_factor(f: &CoreMonoFactor) -> (res: CoreMonoFactor)
    ensures
        res == *f,
{
    CoreMonoFactor { atom: dup_expr(&f.atom), exp: f.exp }
}

fn dup_mono_factors(factors: &Vec<CoreMonoFactor>) -> (res: Vec<CoreMonoFactor>)
    ensures
        res@ =~= factors@,
{
    let mut out: Vec<CoreMonoFactor> = Vec::new();
    let mut i: usize = 0;
    while i < factors.len()
        invariant
            0 <= i <= factors@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == factors@[j],
        decreases factors@.len() - i,
    {
        out.push(dup_mono_factor(&factors[i]));
        i = i + 1;
    }
    out
}

fn dup_monomial(m: &CoreMonomial) -> (res: CoreMonomial)
    ensures
        res.factors@ =~= m.factors@,
{
    CoreMonomial { factors: dup_mono_factors(&m.factors) }
}

fn dup_poly_term(t: &CorePolyTerm) -> (res: CorePolyTerm)
    ensures
        res.coeff == t.coeff,
        res.mono.factors@ =~= t.mono.factors@,
{
    CorePolyTerm { mono: dup_monomial(&t.mono), coeff: t.coeff }
}

fn dup_poly_terms(terms: &Vec<CorePolyTerm>) -> (res: Vec<CorePolyTerm>)
    ensures
        res@.len() == terms@.len(),
        forall|j: int|
            0 <= j < terms@.len() ==> (#[trigger] res@[j]).coeff == terms@[j].coeff
                && res@[j].mono.factors@ =~= terms@[j].mono.factors@,
{
    let mut out: Vec<CorePolyTerm> = Vec::new();
    let mut i: usize = 0;
    while i < terms.len()
        invariant
            0 <= i <= terms@.len(),
            out@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] out@[j]).coeff == terms@[j].coeff
                    && out@[j].mono.factors@ =~= terms@[j].mono.factors@,
        decreases terms@.len() - i,
    {
        out.push(dup_poly_term(&terms[i]));
        i = i + 1;
    }
    out
}

proof fn lemma_poly_terms_wf_ext(a: Seq<CorePolyTerm>, b: Seq<CorePolyTerm>, env: MathEnv)
    requires
        a.len() == b.len(),
        forall|j: int|
            0 <= j < a.len() ==> (#[trigger] a[j]).coeff == b[j].coeff && a[j].mono.factors@
                =~= b[j].mono.factors@,
    ensures
        poly_terms_wf(a, env) == poly_terms_wf(b, env),
{
    reveal(poly_terms_wf);
    if poly_terms_wf(a, env) {
        assert forall|i: int| 0 <= i < b.len() implies core_rat_wf((#[trigger] b[i]).coeff)
            && mono_factors_wf(b[i].mono.factors@, env) by {
            assert(a[i].coeff == b[i].coeff);
            assert(a[i].mono.factors@ =~= b[i].mono.factors@);
        }
    }
    if poly_terms_wf(b, env) {
        assert forall|i: int| 0 <= i < a.len() implies core_rat_wf((#[trigger] a[i]).coeff)
            && mono_factors_wf(a[i].mono.factors@, env) by {
            assert(a[i].coeff == b[i].coeff);
            assert(a[i].mono.factors@ =~= b[i].mono.factors@);
        }
    }
}

proof fn lemma_eval_poly_terms_ext(a: Seq<CorePolyTerm>, b: Seq<CorePolyTerm>, env: MathEnv)
    requires
        a.len() == b.len(),
        forall|j: int|
            0 <= j < a.len() ==> (#[trigger] a[j]).coeff == b[j].coeff && a[j].mono.factors@
                =~= b[j].mono.factors@,
    ensures
        poly_terms_wf(a, env) == poly_terms_wf(b, env),
        eval_poly_terms(a, env) == eval_poly_terms(b, env),
    decreases a.len(),
{
    lemma_poly_terms_wf_ext(a, b, env);
    if a.len() > 0 {
        let last = a.len() - 1;
        let ap = a.subrange(0, last);
        let bp = b.subrange(0, last);
        assert forall|j: int| 0 <= j < ap.len() implies (#[trigger] ap[j]).coeff == bp[j].coeff
            && ap[j].mono.factors@ =~= bp[j].mono.factors@ by {
            assert(ap[j] == a[j] && bp[j] == b[j]);
        }
        lemma_eval_poly_terms_ext(ap, bp, env);
        assert(a[last].mono.factors@ =~= b[last].mono.factors@);
    }
}

/// Deterministic structural comparator on [`CoreMonomial`], verified to return `0` iff the
/// factor sequences are elementwise equal.
pub fn cmp_monomial(a: &CoreMonomial, b: &CoreMonomial) -> (ord: i8)
    ensures
        ord == -1 || ord == 0 || ord == 1,
        (ord == 0) <==> (a.factors@ =~= b.factors@),
{
    let n = if a.factors.len() <= b.factors.len() {
        a.factors.len()
    } else {
        b.factors.len()
    };
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n <= a.factors@.len(),
            n <= b.factors@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] a.factors@[j] == b.factors@[j],
        decreases n - i,
    {
        let ca = cmp_core_math_expr(&a.factors[i].atom, &b.factors[i].atom);
        if ca != 0 {
            assert(a.factors@[i as int] != b.factors@[i as int]);
            return ca;
        }
        if a.factors[i].exp < b.factors[i].exp {
            assert(a.factors@[i as int] != b.factors@[i as int]);
            return -1;
        }
        if a.factors[i].exp > b.factors[i].exp {
            assert(a.factors@[i as int] != b.factors@[i as int]);
            return 1;
        }
        i = i + 1;
    }
    if a.factors.len() < b.factors.len() {
        -1
    } else if a.factors.len() > b.factors.len() {
        1
    } else {
        0
    }
}

fn find_mono_insert_pos(factors: &Vec<CoreMonoFactor>, atom: &CoreMathExpr) -> (pos: usize)
    ensures
        pos <= factors@.len(),
{
    let mut pos: usize = 0;
    while pos < factors.len() && cmp_core_math_expr(&factors[pos].atom, atom) < 0
        invariant
            0 <= pos <= factors@.len(),
        decreases factors@.len() - pos,
    {
        pos = pos + 1;
    }
    pos
}

fn copy_mono_prefix(factors: &Vec<CoreMonoFactor>, pos: usize) -> (out: Vec<CoreMonoFactor>)
    requires
        pos <= factors@.len(),
    ensures
        out@ =~= factors@.subrange(0, pos as int),
{
    let mut out: Vec<CoreMonoFactor> = Vec::new();
    let mut k: usize = 0;
    while k < pos
        invariant
            0 <= k <= pos <= factors@.len(),
            out@.len() == k,
            forall|j: int| 0 <= j < k ==> #[trigger] out@[j] == factors@[j],
        decreases pos - k,
    {
        out.push(dup_mono_factor(&factors[k]));
        k = k + 1;
    }
    out
}

fn append_mono_subrange(out: &mut Vec<CoreMonoFactor>, src: &Vec<CoreMonoFactor>, start: usize)
    requires
        start <= src@.len(),
    ensures
        final(out)@ =~= old(out)@ + src@.subrange(start as int, src@.len() as int),
{
    let ghost base = out@;
    let mut s: usize = start;
    while s < src.len()
        invariant
            start <= s <= src@.len(),
            out@ =~= base + src@.subrange(start as int, s as int),
        decreases src@.len() - s,
    {
        let ghost prev_sub = src@.subrange(start as int, s as int);
        out.push(dup_mono_factor(&src[s]));
        proof {
            assert(src@.subrange(start as int, (s + 1) as int) =~= prev_sub.push(src@[s as int]));
            assert(out@ =~= base + src@.subrange(start as int, (s + 1) as int));
        }
        s = s + 1;
    }
}

fn mono_insert_merge_at(factors: &Vec<CoreMonoFactor>, pos: usize, f: CoreMonoFactor) -> (res:
    Option<Vec<CoreMonoFactor>>)
    requires
        pos < factors@.len(),
        factors@[pos as int].atom == f.atom,
    ensures
        match res {
            Some(out) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(factors@, env) && expr_wf(&f.atom, env) ==> (
                mono_factors_wf(out@, env) && rat_eq(
                    eval_mono_factors(out@, env),
                    rat_mul(
                        eval_mono_factors(factors@, env),
                        eval_pow(eval_math(&f.atom, env), f.exp as nat),
                    ),
                )),
            None => true,
        },
{
    let new_exp = match factors[pos].exp.checked_add(f.exp) {
        Some(v) => v,
        None => return None,
    };
    let mut out = copy_mono_prefix(factors, pos);
    let ghost prefix = factors@.subrange(0, pos as int);
    let ghost old_f = factors@[pos as int];
    let new_f = CoreMonoFactor { atom: dup_expr(&f.atom), exp: new_exp };
    out.push(new_f);
    let ghost new_f_g = out@[pos as int];
    proof {
        assert(out@ =~= prefix + seq![new_f_g]);
    }
    let _n = factors.len();
    append_mono_subrange(&mut out, factors, pos + 1);
    let ghost suffix = factors@.subrange((pos + 1) as int, factors@.len() as int);
    proof {
        assert(out@ =~= prefix + seq![new_f_g] + suffix);
        assert(factors@ =~= prefix + seq![old_f] + suffix);
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && mono_factors_wf(factors@, env) && expr_wf(&f.atom, env) implies (
        mono_factors_wf(out@, env) && rat_eq(
            eval_mono_factors(out@, env),
            rat_mul(
                eval_mono_factors(factors@, env),
                eval_pow(eval_math(&f.atom, env), f.exp as nat),
            ),
        )) by {
            lemma_mono_factors_wf_subrange(factors@, 0, pos as int, env);
            lemma_mono_factors_wf_subrange(factors@, (pos + 1) as int, factors@.len() as int, env);
            lemma_eval_mono_insert_merge(prefix, old_f, new_f_g, suffix, f, env);
        }
    }
    Some(out)
}

fn mono_insert_new_at(factors: &Vec<CoreMonoFactor>, pos: usize, f: CoreMonoFactor) -> (out: Vec<
    CoreMonoFactor,
>)
    requires
        pos <= factors@.len(),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && mono_factors_wf(factors@, env) && expr_wf(&f.atom, env) ==> (
            mono_factors_wf(out@, env) && rat_eq(
                eval_mono_factors(out@, env),
                rat_mul(
                    eval_mono_factors(factors@, env),
                    eval_pow(eval_math(&f.atom, env), f.exp as nat),
                ),
            )),
{
    let mut out = copy_mono_prefix(factors, pos);
    let ghost prefix = factors@.subrange(0, pos as int);
    let ghost f_g = f;
    out.push(f);
    proof {
        assert(out@ =~= prefix + seq![f_g]);
    }
    append_mono_subrange(&mut out, factors, pos);
    let ghost suffix = factors@.subrange(pos as int, factors@.len() as int);
    proof {
        assert(out@ =~= prefix + seq![f_g] + suffix);
        assert(factors@ =~= prefix + suffix);
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && mono_factors_wf(factors@, env) && expr_wf(&f_g.atom, env) implies (
        mono_factors_wf(out@, env) && rat_eq(
            eval_mono_factors(out@, env),
            rat_mul(
                eval_mono_factors(factors@, env),
                eval_pow(eval_math(&f_g.atom, env), f_g.exp as nat),
            ),
        )) by {
            lemma_mono_factors_wf_subrange(factors@, 0, pos as int, env);
            lemma_mono_factors_wf_subrange(factors@, pos as int, factors@.len() as int, env);
            lemma_eval_mono_insert_new(prefix, suffix, f_g, env);
        }
    }
    out
}

fn mono_insert_factor(factors: &Vec<CoreMonoFactor>, f: CoreMonoFactor) -> (res: Option<
    Vec<CoreMonoFactor>,
>)
    ensures
        match res {
            Some(out) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(factors@, env) && expr_wf(&f.atom, env) ==> (
                mono_factors_wf(out@, env) && rat_eq(
                    eval_mono_factors(out@, env),
                    rat_mul(
                        eval_mono_factors(factors@, env),
                        eval_pow(eval_math(&f.atom, env), f.exp as nat),
                    ),
                )),
            None => true,
        },
{
    if f.exp == 0 {
        let out = dup_mono_factors(factors);
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(factors@, env) && expr_wf(
                    &f.atom,
                    env,
                ) implies (mono_factors_wf(out@, env) && rat_eq(
                eval_mono_factors(out@, env),
                rat_mul(
                    eval_mono_factors(factors@, env),
                    eval_pow(eval_math(&f.atom, env), f.exp as nat),
                ),
            )) by {
                lemma_eval_mono_wf(factors@, env);
                lemma_rat_mul_one_zero(eval_mono_factors(factors@, env));
                lemma_rat_eq_sym(
                    rat_mul(eval_mono_factors(factors@, env), rat_one()),
                    eval_mono_factors(factors@, env),
                );
            }
        }
        return Some(out);
    }
    let pos = find_mono_insert_pos(factors, &f.atom);
    if pos < factors.len() && cmp_core_math_expr(&factors[pos].atom, &f.atom) == 0 {
        mono_insert_merge_at(factors, pos, f)
    } else {
        Some(mono_insert_new_at(factors, pos, f))
    }
}

/// Multiplies two sorted monomials, summing exponents of matching factors.
pub fn mono_mul(a: &CoreMonomial, b: &CoreMonomial) -> (res: Option<CoreMonomial>)
    ensures
        match res {
            Some(m) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(a.factors@, env) && mono_factors_wf(
                    b.factors@,
                    env,
                ) ==> (mono_factors_wf(m.factors@, env) && rat_eq(
                    eval_mono_factors(m.factors@, env),
                    rat_mul(eval_mono_factors(a.factors@, env), eval_mono_factors(b.factors@, env)),
                )),
            None => true,
        },
{
    let mut cur = dup_mono_factors(&a.factors);
    proof {
        assert(b.factors@.subrange(0, 0) =~= Seq::<CoreMonoFactor>::empty());
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && mono_factors_wf(a.factors@, env) && mono_factors_wf(
                b.factors@,
                env,
            ) implies (mono_factors_wf(cur@, env) && rat_eq(
            eval_mono_factors(cur@, env),
            rat_mul(
                eval_mono_factors(a.factors@, env),
                eval_mono_factors(b.factors@.subrange(0, 0), env),
            ),
        )) by {
            lemma_eval_mono_wf(a.factors@, env);
            lemma_rat_mul_one_zero(eval_mono_factors(a.factors@, env));
            lemma_rat_eq_sym(
                rat_mul(eval_mono_factors(a.factors@, env), rat_one()),
                eval_mono_factors(a.factors@, env),
            );
        }
    }
    let mut i: usize = 0;
    while i < b.factors.len()
        invariant
            0 <= i <= b.factors@.len(),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(a.factors@, env) && mono_factors_wf(
                    b.factors@,
                    env,
                ) ==> (mono_factors_wf(cur@, env) && rat_eq(
                    eval_mono_factors(cur@, env),
                    rat_mul(
                        eval_mono_factors(a.factors@, env),
                        eval_mono_factors(b.factors@.subrange(0, i as int), env),
                    ),
                )),
        decreases b.factors@.len() - i,
    {
        let f = dup_mono_factor(&b.factors[i]);
        let next = match mono_insert_factor(&cur, f) {
            Some(v) => v,
            None => return None,
        };
        proof {
            let prev_sub = b.factors@.subrange(0, i as int);
            assert(b.factors@.subrange(0, (i + 1) as int) =~= prev_sub.push(b.factors@[i as int]));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(a.factors@, env) && mono_factors_wf(
                    b.factors@,
                    env,
                ) implies (mono_factors_wf(next@, env) && rat_eq(
                eval_mono_factors(next@, env),
                rat_mul(
                    eval_mono_factors(a.factors@, env),
                    eval_mono_factors(b.factors@.subrange(0, (i + 1) as int), env),
                ),
            )) by {
                lemma_mono_factors_wf_get(b.factors@, i as int, env);
                lemma_mono_factors_wf_subrange(b.factors@, 0, i as int, env);
                lemma_eval_mono_wf(next@, env);
                lemma_eval_mono_wf(a.factors@, env);
                lemma_eval_mono_wf(prev_sub, env);
                lemma_eval_mono_wf(cur@, env);
                lemma_eval_mono_push(prev_sub, b.factors@[i as int], env);
                lemma_eval_math_wf(&b.factors@[i as int].atom, env);
                let pf = eval_pow(
                    eval_math(&b.factors@[i as int].atom, env),
                    b.factors@[i as int].exp as nat,
                );
                lemma_eval_pow_wf(
                    eval_math(&b.factors@[i as int].atom, env),
                    b.factors@[i as int].exp as nat,
                );
                let va = eval_mono_factors(a.factors@, env);
                let vbp = eval_mono_factors(prev_sub, env);
                lemma_rat_mul_congr(eval_mono_factors(cur@, env), rat_mul(va, vbp), pf, pf);
                lemma_rat_mul_assoc(va, vbp, pf);
                lemma_rat_eq_trans(
                    eval_mono_factors(next@, env),
                    rat_mul(eval_mono_factors(cur@, env), pf),
                    rat_mul(rat_mul(va, vbp), pf),
                );
                lemma_rat_eq_trans(
                    eval_mono_factors(next@, env),
                    rat_mul(rat_mul(va, vbp), pf),
                    rat_mul(va, rat_mul(vbp, pf)),
                );
            }
        }
        cur = next;
        i = i + 1;
    }
    let res = CoreMonomial { factors: cur };
    proof {
        assert(b.factors@.subrange(0, b.factors@.len() as int) =~= b.factors@);
    }
    Some(res)
}

// ============================================================================
// 3. Sorted Polynomial Operations (`poly_add`, `poly_neg`, `poly_mul`)
// ============================================================================
fn find_poly_insert_pos(terms: &Vec<CorePolyTerm>, mono: &CoreMonomial) -> (pos: usize)
    ensures
        pos <= terms@.len(),
{
    let mut pos: usize = 0;
    while pos < terms.len() && cmp_monomial(&terms[pos].mono, mono) < 0
        invariant
            0 <= pos <= terms@.len(),
        decreases terms@.len() - pos,
    {
        pos = pos + 1;
    }
    pos
}

fn copy_poly_prefix(terms: &Vec<CorePolyTerm>, pos: usize) -> (out: Vec<CorePolyTerm>)
    requires
        pos <= terms@.len(),
    ensures
        out@.len() == pos,
        forall|j: int|
            0 <= j < pos ==> (#[trigger] out@[j]).coeff == terms@[j].coeff && out@[j].mono.factors@
                =~= terms@[j].mono.factors@,
{
    let mut out: Vec<CorePolyTerm> = Vec::new();
    let mut k: usize = 0;
    while k < pos
        invariant
            0 <= k <= pos <= terms@.len(),
            out@.len() == k,
            forall|j: int|
                0 <= j < k ==> (#[trigger] out@[j]).coeff == terms@[j].coeff
                    && out@[j].mono.factors@ =~= terms@[j].mono.factors@,
        decreases pos - k,
    {
        out.push(dup_poly_term(&terms[k]));
        k = k + 1;
    }
    out
}

fn append_poly_subrange(out: &mut Vec<CorePolyTerm>, src: &Vec<CorePolyTerm>, start: usize)
    requires
        start <= src@.len(),
    ensures
        final(out)@.len() == old(out)@.len() + (src@.len() - start),
        forall|j: int|
            0 <= j < old(out)@.len() ==> (#[trigger] final(out)@[j]).coeff == old(out)@[j].coeff
                && final(out)@[j].mono.factors@ =~= old(out)@[j].mono.factors@,
        forall|j: int|
            0 <= j < (src@.len() - start) ==> (#[trigger] final(out)@[old(out)@.len() + j]).coeff
                == src@[start as int + j].coeff && final(out)@[old(out)@.len() + j].mono.factors@
                =~= src@[start as int + j].mono.factors@,
{
    let ghost base = out@;
    let mut s: usize = start;
    while s < src.len()
        invariant
            start <= s <= src@.len(),
            out@.len() == base.len() + (s - start),
            forall|j: int|
                0 <= j < base.len() ==> (#[trigger] out@[j]).coeff == base[j].coeff
                    && out@[j].mono.factors@ =~= base[j].mono.factors@,
            forall|j: int|
                0 <= j < (s - start) ==> (#[trigger] out@[base.len() + j]).coeff
                    == src@[start as int + j].coeff && out@[base.len() + j].mono.factors@
                    =~= src@[start as int + j].mono.factors@,
        decreases src@.len() - s,
    {
        out.push(dup_poly_term(&src[s]));
        s = s + 1;
    }
}

proof fn lemma_poly_splice_ext(
    out: Seq<CorePolyTerm>,
    pre_append: Seq<CorePolyTerm>,
    terms: Seq<CorePolyTerm>,
    pos: int,
    suf_start: int,
)
    requires
        0 <= pos <= suf_start <= terms.len(),
        pos <= pre_append.len(),
        out.len() == pre_append.len() + (terms.len() - suf_start),
        forall|j: int|
            0 <= j < pos ==> (#[trigger] pre_append[j]).coeff == terms[j].coeff
                && pre_append[j].mono.factors@ =~= terms[j].mono.factors@,
        forall|j: int|
            0 <= j < pre_append.len() ==> (#[trigger] out[j]).coeff == pre_append[j].coeff
                && out[j].mono.factors@ =~= pre_append[j].mono.factors@,
        forall|j: int|
            0 <= j < (terms.len() - suf_start) ==> (#[trigger] out[pre_append.len() + j]).coeff
                == terms[suf_start + j].coeff && out[pre_append.len() + j].mono.factors@
                =~= terms[suf_start + j].mono.factors@,
    ensures
        ({
            let ref_out = terms.subrange(0, pos) + pre_append.subrange(pos, pre_append.len() as int)
                + terms.subrange(suf_start, terms.len() as int);
            out.len() == ref_out.len() && (forall|j: int|
                0 <= j < out.len() ==> (#[trigger] out[j]).coeff == ref_out[j].coeff
                    && out[j].mono.factors@ =~= ref_out[j].mono.factors@)
        }),
{
    let prefix = terms.subrange(0, pos);
    let mid_seq = pre_append.subrange(pos, pre_append.len() as int);
    let suffix = terms.subrange(suf_start, terms.len() as int);
    let ref_out = prefix + mid_seq + suffix;
    assert(out.len() == ref_out.len());
    assert forall|j: int| 0 <= j < out.len() implies (#[trigger] out[j]).coeff == ref_out[j].coeff
        && out[j].mono.factors@ =~= ref_out[j].mono.factors@ by {
        if j < pos {
            assert(out[j].coeff == pre_append[j].coeff);
            assert(out[j].mono.factors@ =~= pre_append[j].mono.factors@);
            assert(ref_out[j] == prefix[j]);
            assert(prefix[j] == terms[j]);
        } else if j < pre_append.len() {
            assert(out[j].coeff == pre_append[j].coeff);
            assert(out[j].mono.factors@ =~= pre_append[j].mono.factors@);
            assert(ref_out[j] == mid_seq[j - pos]);
            assert(mid_seq[j - pos] == pre_append[j]);
        } else {
            let off = j - pre_append.len();
            assert(out[pre_append.len() + off].coeff == terms[suf_start + off].coeff);
            assert(out[pre_append.len() + off].mono.factors@ =~= terms[suf_start
                + off].mono.factors@);
            assert(ref_out[j] == suffix[off]);
            assert(suffix[off] == terms[suf_start + off]);
        }
    }
}

fn poly_insert_merge_at(
    terms: &Vec<CorePolyTerm>,
    pos: usize,
    mono: CoreMonomial,
    coeff: CoreRat,
) -> (res: Option<Vec<CorePolyTerm>>)
    requires
        core_rat_wf(coeff),
        pos < terms@.len(),
        terms@[pos as int].mono.factors@ =~= mono.factors@,
    ensures
        match res {
            Some(out) => out@.len() <= MAX_CORE_POLY_TERMS && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_terms_wf(terms@, env) && mono_factors_wf(
                    mono.factors@,
                    env,
                ) ==> (poly_terms_wf(out@, env) && rat_eq(
                    eval_poly_terms(out@, env),
                    rat_add(
                        eval_poly_terms(terms@, env),
                        rat_mul(core_rat_to_spec(coeff), eval_mono_factors(mono.factors@, env)),
                    ),
                ))),
            None => true,
        },
{
    let old_coeff = terms[pos].coeff;
    if old_coeff.den == 0 {
        return None;
    }
    let sum_c = match core_rat_add(old_coeff, coeff) {
        Some(v) => v,
        None => return None,
    };
    let mut out = copy_poly_prefix(terms, pos);
    if sum_c.num != 0 {
        out.push(CorePolyTerm { mono: dup_monomial(&mono), coeff: sum_c });
    }
    let ghost pre_append = out@;
    let _n = terms.len();
    append_poly_subrange(&mut out, terms, pos + 1);
    if out.len() > MAX_CORE_POLY_TERMS {
        return None;
    }
    let ghost prefix = terms@.subrange(0, pos as int);
    let ghost mid_seq = pre_append.subrange(pos as int, pre_append.len() as int);
    let ghost old_t = terms@[pos as int];
    let ghost suffix = terms@.subrange((pos + 1) as int, terms@.len() as int);
    proof {
        lemma_poly_splice_ext(out@, pre_append, terms@, pos as int, (pos + 1) as int);
        assert(terms@ =~= prefix + seq![old_t] + suffix);
        let ref_out = prefix + mid_seq + suffix;
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && poly_terms_wf(terms@, env) && mono_factors_wf(
                mono.factors@,
                env,
            ) implies (poly_terms_wf(out@, env) && rat_eq(
            eval_poly_terms(out@, env),
            rat_add(
                eval_poly_terms(terms@, env),
                rat_mul(core_rat_to_spec(coeff), eval_mono_factors(mono.factors@, env)),
            ),
        )) by {
            lemma_eval_poly_terms_ext(out@, ref_out, env);
            lemma_poly_terms_wf_subrange(terms@, 0, pos as int, env);
            lemma_poly_terms_wf_get(terms@, pos as int, env);
            lemma_poly_terms_wf_subrange(terms@, (pos + 1) as int, terms@.len() as int, env);
            if sum_c.num == 0 {
                assert(mid_seq =~= Seq::<CorePolyTerm>::empty());
                lemma_poly_terms_wf_empty(env);
            } else {
                assert(mid_seq =~= seq![mid_seq[0]]);
                assert(mid_seq[0].coeff == sum_c);
                assert(mid_seq[0].mono.factors@ =~= mono.factors@);
                lemma_poly_terms_wf_singleton(mid_seq[0], env);
            }
            lemma_eval_poly_insert_merge(
                prefix,
                old_t,
                mid_seq,
                suffix,
                mono.factors@,
                coeff,
                sum_c,
                env,
            );
        }
    }
    Some(out)
}

fn poly_insert_new_at(
    terms: &Vec<CorePolyTerm>,
    pos: usize,
    mono: CoreMonomial,
    coeff: CoreRat,
) -> (res: Option<Vec<CorePolyTerm>>)
    requires
        core_rat_wf(coeff),
        pos <= terms@.len(),
    ensures
        match res {
            Some(out) => out@.len() <= MAX_CORE_POLY_TERMS && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_terms_wf(terms@, env) && mono_factors_wf(
                    mono.factors@,
                    env,
                ) ==> (poly_terms_wf(out@, env) && rat_eq(
                    eval_poly_terms(out@, env),
                    rat_add(
                        eval_poly_terms(terms@, env),
                        rat_mul(core_rat_to_spec(coeff), eval_mono_factors(mono.factors@, env)),
                    ),
                ))),
            None => true,
        },
{
    let mut out = copy_poly_prefix(terms, pos);
    let new_t = CorePolyTerm { mono: dup_monomial(&mono), coeff };
    out.push(new_t);
    let ghost pre_append = out@;
    let ghost pushed_t = pre_append[pos as int];
    append_poly_subrange(&mut out, terms, pos);
    if out.len() > MAX_CORE_POLY_TERMS {
        return None;
    }
    let ghost prefix = terms@.subrange(0, pos as int);
    let ghost mid_seq = pre_append.subrange(pos as int, pre_append.len() as int);
    let ghost suffix = terms@.subrange(pos as int, terms@.len() as int);
    proof {
        lemma_poly_splice_ext(out@, pre_append, terms@, pos as int, pos as int);
        assert(mid_seq =~= seq![pushed_t]);
        assert(terms@ =~= prefix + suffix);
        let ref_out = prefix + seq![pushed_t] + suffix;
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && poly_terms_wf(terms@, env) && mono_factors_wf(
                mono.factors@,
                env,
            ) implies (poly_terms_wf(out@, env) && rat_eq(
            eval_poly_terms(out@, env),
            rat_add(
                eval_poly_terms(terms@, env),
                rat_mul(core_rat_to_spec(coeff), eval_mono_factors(mono.factors@, env)),
            ),
        )) by {
            lemma_eval_poly_terms_ext(out@, ref_out, env);
            lemma_poly_terms_wf_subrange(terms@, 0, pos as int, env);
            lemma_poly_terms_wf_subrange(terms@, pos as int, terms@.len() as int, env);
            assert(pushed_t.mono.factors@ =~= mono.factors@);
            lemma_eval_poly_insert_new(prefix, suffix, pushed_t, env);
        }
    }
    Some(out)
}

fn poly_insert_term(terms: &Vec<CorePolyTerm>, mono: CoreMonomial, coeff: CoreRat) -> (res: Option<
    Vec<CorePolyTerm>,
>)
    requires
        core_rat_wf(coeff),
    ensures
        match res {
            Some(out) => out@.len() <= MAX_CORE_POLY_TERMS && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_terms_wf(terms@, env) && mono_factors_wf(
                    mono.factors@,
                    env,
                ) ==> (poly_terms_wf(out@, env) && rat_eq(
                    eval_poly_terms(out@, env),
                    rat_add(
                        eval_poly_terms(terms@, env),
                        rat_mul(core_rat_to_spec(coeff), eval_mono_factors(mono.factors@, env)),
                    ),
                ))),
            None => true,
        },
{
    if coeff.num == 0 {
        if terms.len() > MAX_CORE_POLY_TERMS {
            return None;
        }
        let out = dup_poly_terms(terms);
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_terms_wf(terms@, env) && mono_factors_wf(
                    mono.factors@,
                    env,
                ) implies (poly_terms_wf(out@, env) && rat_eq(
                eval_poly_terms(out@, env),
                rat_add(
                    eval_poly_terms(terms@, env),
                    rat_mul(core_rat_to_spec(coeff), eval_mono_factors(mono.factors@, env)),
                ),
            )) by {
                lemma_eval_poly_terms_ext(out@, terms@, env);
                lemma_eval_poly_wf(terms@, env);
                lemma_eval_mono_wf(mono.factors@, env);
                assert(rat_eq(core_rat_to_spec(coeff), rat_zero())) by {
                    reveal(rat_eq);
                    lemma_mul_basics(coeff.den as int);
                }
                let vm = eval_mono_factors(mono.factors@, env);
                let vp = eval_poly_terms(terms@, env);
                lemma_rat_mul_congr(core_rat_to_spec(coeff), rat_zero(), vm, vm);
                lemma_rat_mul_one_zero(vm);
                lemma_rat_eq_trans(
                    rat_mul(core_rat_to_spec(coeff), vm),
                    rat_mul(rat_zero(), vm),
                    rat_zero(),
                );
                lemma_rat_add_congr(vp, vp, rat_mul(core_rat_to_spec(coeff), vm), rat_zero());
                lemma_rat_add_zero(vp);
                lemma_rat_eq_trans(
                    rat_add(vp, rat_mul(core_rat_to_spec(coeff), vm)),
                    rat_add(vp, rat_zero()),
                    vp,
                );
                lemma_rat_eq_sym(rat_add(vp, rat_mul(core_rat_to_spec(coeff), vm)), vp);
            }
        }
        return Some(out);
    }
    let pos = find_poly_insert_pos(terms, &mono);
    if pos < terms.len() && cmp_monomial(&terms[pos].mono, &mono) == 0 {
        poly_insert_merge_at(terms, pos, mono, coeff)
    } else {
        poly_insert_new_at(terms, pos, mono, coeff)
    }
}

pub fn poly_zero() -> (res: CoreRatPoly)
    ensures
        res.terms@.len() == 0,
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) ==> poly_wf(&res, env) && eval_poly(&res, env) == rat_zero(),
{
    let res = CoreRatPoly { terms: Vec::new() };
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) implies poly_wf(&res, env)
            && eval_poly(&res, env) == rat_zero() by {
            assert(res.terms@ =~= Seq::<CorePolyTerm>::empty());
            lemma_poly_terms_wf_empty(env);
        }
    }
    res
}

pub(super) fn poly_const(c: CoreRat) -> (res: CoreRatPoly)
    requires
        core_rat_wf(c),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) ==> (poly_wf(&res, env) && rat_eq(
                eval_poly(&res, env),
                core_rat_to_spec(c),
            )),
{
    let cr = core_rat_reduce(c.num, c.den);
    let mut terms: Vec<CorePolyTerm> = Vec::new();
    if cr.num != 0 {
        terms.push(CorePolyTerm { mono: CoreMonomial { factors: Vec::new() }, coeff: cr });
    }
    let res = CoreRatPoly { terms };
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) implies (poly_wf(&res, env)
            && rat_eq(eval_poly(&res, env), core_rat_to_spec(c))) by {
            if cr.num == 0 {
                assert(res.terms@ =~= Seq::<CorePolyTerm>::empty());
                lemma_poly_terms_wf_empty(env);
                assert(rat_eq(rat_zero(), core_rat_to_spec(cr))) by {
                    reveal(rat_eq);
                    lemma_mul_basics(cr.den as int);
                }
                lemma_rat_eq_trans(rat_zero(), core_rat_to_spec(cr), core_rat_to_spec(c));
            } else {
                assert(res.terms@ =~= seq![res.terms@[0]]);
                assert(res.terms@[0].mono.factors@ =~= Seq::<CoreMonoFactor>::empty());
                lemma_mono_factors_wf_empty(env);
                lemma_poly_terms_wf_singleton(res.terms@[0], env);
                assert(res.terms@ =~= Seq::<CorePolyTerm>::empty().push(res.terms@[0]));
                lemma_eval_poly_push(Seq::empty(), res.terms@[0], env);
                let vc = core_rat_to_spec(cr);
                lemma_rat_mul_one_zero(vc);
                lemma_rat_add_zero(rat_mul(vc, rat_one()));
                lemma_rat_eq_trans(eval_poly(&res, env), rat_mul(vc, rat_one()), vc);
                lemma_rat_eq_trans(eval_poly(&res, env), vc, core_rat_to_spec(c));
            }
        }
    }
    res
}

pub fn poly_atom(e: CoreMathExpr) -> (res: CoreRatPoly)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(&e, env) ==> (poly_wf(&res, env) && rat_eq(
                eval_poly(&res, env),
                eval_math(&e, env),
            )),
{
    let mut factors: Vec<CoreMonoFactor> = Vec::new();
    factors.push(CoreMonoFactor { atom: dup_expr(&e), exp: 1 });
    let mut terms: Vec<CorePolyTerm> = Vec::new();
    terms.push(CorePolyTerm { mono: CoreMonomial { factors }, coeff: core_rat_one() });
    let res = CoreRatPoly { terms };
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(&e, env) implies (
        poly_wf(&res, env) && rat_eq(eval_poly(&res, env), eval_math(&e, env))) by {
            lemma_eval_math_wf(&e, env);
            let x = eval_math(&e, env);
            let fs = res.terms@[0].mono.factors@;
            assert(fs =~= seq![fs[0]]);
            lemma_mono_factors_wf_singleton(fs[0], env);
            assert(res.terms@ =~= seq![res.terms@[0]]);
            lemma_poly_terms_wf_singleton(res.terms@[0], env);
            assert(fs =~= Seq::<CoreMonoFactor>::empty().push(fs[0]));
            lemma_eval_mono_push(Seq::empty(), fs[0], env);
            lemma_eval_pow_one(x);
            lemma_rat_mul_one_zero(rat_mul(rat_one(), x));
            lemma_rat_eq_trans(eval_mono_factors(fs, env), rat_mul(rat_one(), x), x);
            assert(res.terms@ =~= Seq::<CorePolyTerm>::empty().push(res.terms@[0]));
            lemma_eval_poly_push(Seq::empty(), res.terms@[0], env);
            lemma_eval_mono_wf(fs, env);
            let vm = eval_mono_factors(fs, env);
            lemma_rat_mul_one_zero(vm);
            lemma_rat_add_zero(rat_mul(rat_one(), vm));
            lemma_rat_eq_trans(eval_poly(&res, env), rat_mul(rat_one(), vm), vm);
            lemma_rat_eq_trans(eval_poly(&res, env), vm, x);
        }
    }
    res
}

pub fn poly_neg(a: &CoreRatPoly) -> (res: Option<CoreRatPoly>)
    ensures
        match res {
            Some(p) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) ==> (poly_wf(&p, env) && rat_eq(
                    eval_poly(&p, env),
                    rat_neg(eval_poly(a, env)),
                )),
            None => true,
        },
{
    let mut out: Vec<CorePolyTerm> = Vec::new();
    proof {
        assert(a.terms@.subrange(0, 0) =~= Seq::<CorePolyTerm>::empty());
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && poly_wf(a, env) implies (
        poly_terms_wf(out@, env) && rat_eq(
            eval_poly_terms(out@, env),
            rat_neg(eval_poly_terms(a.terms@.subrange(0, 0), env)),
        )) by {
            assert(out@ =~= Seq::<CorePolyTerm>::empty());
            lemma_poly_terms_wf_empty(env);
            reveal(rat_neg);
            reveal(rat_eq);
        }
    }
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            0 <= i <= a.terms@.len(),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) ==> (poly_terms_wf(out@, env) && rat_eq(
                    eval_poly_terms(out@, env),
                    rat_neg(eval_poly_terms(a.terms@.subrange(0, i as int), env)),
                )),
        decreases a.terms@.len() - i,
    {
        let c = a.terms[i].coeff;
        if c.den == 0 {
            return None;
        }
        let nc = match core_rat_neg(c) {
            Some(v) => v,
            None => return None,
        };
        let ghost prev_out = out@;
        let ghost prev_sub = a.terms@.subrange(0, i as int);
        let nt = CorePolyTerm { mono: dup_monomial(&a.terms[i].mono), coeff: nc };
        out.push(nt);
        proof {
            assert(a.terms@.subrange(0, (i + 1) as int) =~= prev_sub.push(a.terms@[i as int]));
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && poly_wf(a, env) implies (
            poly_terms_wf(out@, env) && rat_eq(
                eval_poly_terms(out@, env),
                rat_neg(eval_poly_terms(a.terms@.subrange(0, (i + 1) as int), env)),
            )) by {
                let last_t = a.terms@[i as int];
                let pushed_nt = out@[prev_out.len() as int];
                lemma_poly_terms_wf_get(a.terms@, i as int, env);
                lemma_poly_terms_wf_subrange(a.terms@, 0, i as int, env);
                assert(pushed_nt.mono.factors@ =~= last_t.mono.factors@);
                lemma_poly_terms_wf_push(prev_out, pushed_nt, env);
                lemma_eval_poly_wf(prev_out, env);
                lemma_eval_poly_wf(prev_sub, env);
                lemma_eval_mono_wf(last_t.mono.factors@, env);
                lemma_eval_poly_push(prev_out, pushed_nt, env);
                lemma_eval_poly_push(prev_sub, last_t, env);
                lemma_rat_poly_neg_step(
                    eval_poly_terms(prev_out, env),
                    eval_poly_terms(prev_sub, env),
                    core_rat_to_spec(nc),
                    core_rat_to_spec(last_t.coeff),
                    eval_mono_factors(last_t.mono.factors@, env),
                );
            }
        }
        i = i + 1;
    }
    let res = CoreRatPoly { terms: out };
    proof {
        assert(a.terms@.subrange(0, a.terms@.len() as int) =~= a.terms@);
    }
    Some(res)
}

pub fn poly_add(a: &CoreRatPoly, b: &CoreRatPoly) -> (res: Option<CoreRatPoly>)
    ensures
        match res {
            Some(p) => p.terms@.len() <= MAX_CORE_POLY_TERMS && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) ==> (poly_wf(&p, env)
                    && rat_eq(eval_poly(&p, env), rat_add(eval_poly(a, env), eval_poly(b, env))))),
            None => true,
        },
{
    if a.terms.len() > MAX_CORE_POLY_TERMS {
        return None;
    }
    let mut cur = dup_poly_terms(&a.terms);
    proof {
        assert(b.terms@.subrange(0, 0) =~= Seq::<CorePolyTerm>::empty());
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) implies (poly_terms_wf(cur@, env)
            && rat_eq(
            eval_poly_terms(cur@, env),
            rat_add(eval_poly(a, env), eval_poly_terms(b.terms@.subrange(0, 0), env)),
        )) by {
            lemma_eval_poly_terms_ext(cur@, a.terms@, env);
            lemma_eval_poly_wf(a.terms@, env);
            lemma_rat_add_zero(eval_poly(a, env));
            lemma_rat_eq_sym(rat_add(eval_poly(a, env), rat_zero()), eval_poly(a, env));
        }
    }
    let mut i: usize = 0;
    while i < b.terms.len()
        invariant
            0 <= i <= b.terms@.len(),
            cur@.len() <= MAX_CORE_POLY_TERMS,
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) ==> (poly_terms_wf(cur@, env)
                    && rat_eq(
                    eval_poly_terms(cur@, env),
                    rat_add(
                        eval_poly(a, env),
                        eval_poly_terms(b.terms@.subrange(0, i as int), env),
                    ),
                )),
        decreases b.terms@.len() - i,
    {
        let c = b.terms[i].coeff;
        if c.den == 0 {
            return None;
        }
        let m = dup_monomial(&b.terms[i].mono);
        let next = match poly_insert_term(&cur, m, c) {
            Some(v) => v,
            None => return None,
        };
        proof {
            let prev_sub = b.terms@.subrange(0, i as int);
            assert(b.terms@.subrange(0, (i + 1) as int) =~= prev_sub.push(b.terms@[i as int]));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) implies (poly_terms_wf(
                next@,
                env,
            ) && rat_eq(
                eval_poly_terms(next@, env),
                rat_add(
                    eval_poly(a, env),
                    eval_poly_terms(b.terms@.subrange(0, (i + 1) as int), env),
                ),
            )) by {
                lemma_poly_terms_wf_get(b.terms@, i as int, env);
                lemma_poly_terms_wf_subrange(b.terms@, 0, i as int, env);
                assert(m.factors@ =~= b.terms@[i as int].mono.factors@);
                lemma_eval_poly_wf(next@, env);
                lemma_eval_poly_wf(a.terms@, env);
                lemma_eval_poly_wf(prev_sub, env);
                lemma_eval_poly_wf(cur@, env);
                lemma_eval_mono_wf(b.terms@[i as int].mono.factors@, env);
                lemma_eval_poly_push(prev_sub, b.terms@[i as int], env);
                let va = eval_poly(a, env);
                let vbp = eval_poly_terms(prev_sub, env);
                let vt = rat_mul(
                    core_rat_to_spec(c),
                    eval_mono_factors(b.terms@[i as int].mono.factors@, env),
                );
                lemma_rat_add_congr(eval_poly_terms(cur@, env), rat_add(va, vbp), vt, vt);
                lemma_rat_add_assoc(va, vbp, vt);
                lemma_rat_eq_trans(
                    eval_poly_terms(next@, env),
                    rat_add(eval_poly_terms(cur@, env), vt),
                    rat_add(rat_add(va, vbp), vt),
                );
                lemma_rat_eq_trans(
                    eval_poly_terms(next@, env),
                    rat_add(rat_add(va, vbp), vt),
                    rat_add(va, rat_add(vbp, vt)),
                );
            }
        }
        cur = next;
        i = i + 1;
    }
    let res = CoreRatPoly { terms: cur };
    proof {
        assert(b.terms@.subrange(0, b.terms@.len() as int) =~= b.terms@);
    }
    Some(res)
}

fn poly_mul_add_single_term(
    acc_in: &Vec<CorePolyTerm>,
    a_term: &CorePolyTerm,
    b: &CoreRatPoly,
) -> (res: Option<Vec<CorePolyTerm>>)
    requires
        core_rat_wf(a_term.coeff),
        acc_in@.len() <= MAX_CORE_POLY_TERMS,
    ensures
        match res {
            Some(out) => out@.len() <= MAX_CORE_POLY_TERMS && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_terms_wf(acc_in@, env) && mono_factors_wf(
                    a_term.mono.factors@,
                    env,
                ) && poly_wf(b, env) ==> (poly_terms_wf(out@, env) && rat_eq(
                    eval_poly_terms(out@, env),
                    rat_add(
                        eval_poly_terms(acc_in@, env),
                        rat_mul(
                            rat_mul(
                                core_rat_to_spec(a_term.coeff),
                                eval_mono_factors(a_term.mono.factors@, env),
                            ),
                            eval_poly(b, env),
                        ),
                    ),
                ))),
            None => true,
        },
{
    let mut cur = dup_poly_terms(acc_in);
    proof {
        assert(b.terms@.subrange(0, 0) =~= Seq::<CorePolyTerm>::empty());
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && poly_terms_wf(acc_in@, env) && mono_factors_wf(
                a_term.mono.factors@,
                env,
            ) && poly_wf(b, env) implies (poly_terms_wf(cur@, env) && rat_eq(
            eval_poly_terms(cur@, env),
            rat_add(
                eval_poly_terms(acc_in@, env),
                rat_mul(
                    rat_mul(
                        core_rat_to_spec(a_term.coeff),
                        eval_mono_factors(a_term.mono.factors@, env),
                    ),
                    eval_poly_terms(b.terms@.subrange(0, 0), env),
                ),
            ),
        )) by {
            lemma_eval_poly_terms_ext(cur@, acc_in@, env);
            lemma_eval_poly_wf(acc_in@, env);
            lemma_eval_mono_wf(a_term.mono.factors@, env);
            let ta = rat_mul(
                core_rat_to_spec(a_term.coeff),
                eval_mono_factors(a_term.mono.factors@, env),
            );
            let vacc = eval_poly_terms(acc_in@, env);
            lemma_rat_mul_one_zero(ta);
            lemma_rat_add_congr(vacc, vacc, rat_mul(ta, rat_zero()), rat_zero());
            lemma_rat_add_zero(vacc);
            lemma_rat_eq_trans(
                rat_add(vacc, rat_mul(ta, rat_zero())),
                rat_add(vacc, rat_zero()),
                vacc,
            );
            lemma_rat_eq_sym(rat_add(vacc, rat_mul(ta, rat_zero())), vacc);
        }
    }
    let mut j: usize = 0;
    while j < b.terms.len()
        invariant
            core_rat_wf(a_term.coeff),
            0 <= j <= b.terms@.len(),
            cur@.len() <= MAX_CORE_POLY_TERMS,
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_terms_wf(acc_in@, env) && mono_factors_wf(
                    a_term.mono.factors@,
                    env,
                ) && poly_wf(b, env) ==> (poly_terms_wf(cur@, env) && rat_eq(
                    eval_poly_terms(cur@, env),
                    rat_add(
                        eval_poly_terms(acc_in@, env),
                        rat_mul(
                            rat_mul(
                                core_rat_to_spec(a_term.coeff),
                                eval_mono_factors(a_term.mono.factors@, env),
                            ),
                            eval_poly_terms(b.terms@.subrange(0, j as int), env),
                        ),
                    ),
                )),
        decreases b.terms@.len() - j,
    {
        let b_c = b.terms[j].coeff;
        if b_c.den == 0 {
            return None;
        }
        let prod_c = match core_rat_mul(a_term.coeff, b_c) {
            Some(v) => v,
            None => return None,
        };
        let prod_m = match mono_mul(&a_term.mono, &b.terms[j].mono) {
            Some(v) => v,
            None => return None,
        };
        let next = match poly_insert_term(&cur, prod_m, prod_c) {
            Some(v) => v,
            None => return None,
        };
        proof {
            let prev_sub = b.terms@.subrange(0, j as int);
            assert(b.terms@.subrange(0, (j + 1) as int) =~= prev_sub.push(b.terms@[j as int]));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_terms_wf(acc_in@, env) && mono_factors_wf(
                    a_term.mono.factors@,
                    env,
                ) && poly_wf(b, env) implies (poly_terms_wf(next@, env) && rat_eq(
                eval_poly_terms(next@, env),
                rat_add(
                    eval_poly_terms(acc_in@, env),
                    rat_mul(
                        rat_mul(
                            core_rat_to_spec(a_term.coeff),
                            eval_mono_factors(a_term.mono.factors@, env),
                        ),
                        eval_poly_terms(b.terms@.subrange(0, (j + 1) as int), env),
                    ),
                ),
            )) by {
                lemma_poly_terms_wf_get(b.terms@, j as int, env);
                lemma_poly_terms_wf_subrange(b.terms@, 0, j as int, env);
                lemma_eval_poly_wf(next@, env);
                lemma_eval_poly_wf(acc_in@, env);
                lemma_eval_poly_wf(cur@, env);
                lemma_eval_poly_wf(prev_sub, env);
                lemma_eval_mono_wf(a_term.mono.factors@, env);
                lemma_eval_mono_wf(b.terms@[j as int].mono.factors@, env);
                lemma_eval_mono_wf(prod_m.factors@, env);
                lemma_eval_poly_push(prev_sub, b.terms@[j as int], env);
                lemma_rat_poly_mul_add_step(
                    eval_poly_terms(next@, env),
                    eval_poly_terms(cur@, env),
                    eval_poly_terms(acc_in@, env),
                    core_rat_to_spec(a_term.coeff),
                    eval_mono_factors(a_term.mono.factors@, env),
                    core_rat_to_spec(b_c),
                    eval_mono_factors(b.terms@[j as int].mono.factors@, env),
                    core_rat_to_spec(prod_c),
                    eval_mono_factors(prod_m.factors@, env),
                    eval_poly_terms(prev_sub, env),
                );
            }
        }
        cur = next;
        j = j + 1;
    }
    proof {
        assert(b.terms@.subrange(0, b.terms@.len() as int) =~= b.terms@);
    }
    Some(cur)
}

pub fn poly_mul(a: &CoreRatPoly, b: &CoreRatPoly) -> (res: Option<CoreRatPoly>)
    ensures
        match res {
            Some(p) => p.terms@.len() <= MAX_CORE_POLY_TERMS && (forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) ==> (poly_wf(&p, env)
                    && rat_eq(eval_poly(&p, env), rat_mul(eval_poly(a, env), eval_poly(b, env))))),
            None => true,
        },
{
    if a.terms.is_empty() || b.terms.is_empty() {
        let z = poly_zero();
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) implies (poly_wf(&z, env)
                && rat_eq(eval_poly(&z, env), rat_mul(eval_poly(a, env), eval_poly(b, env)))) by {
                lemma_eval_poly_wf(a.terms@, env);
                lemma_eval_poly_wf(b.terms@, env);
                if a.terms@.len() == 0 {
                    assert(eval_poly(a, env) == rat_zero());
                    lemma_rat_mul_one_zero(eval_poly(b, env));
                    lemma_rat_eq_sym(rat_mul(rat_zero(), eval_poly(b, env)), rat_zero());
                } else {
                    assert(eval_poly(b, env) == rat_zero());
                    lemma_rat_mul_one_zero(eval_poly(a, env));
                    lemma_rat_eq_sym(rat_mul(eval_poly(a, env), rat_zero()), rat_zero());
                }
            }
        }
        return Some(z);
    }
    let mut cur: Vec<CorePolyTerm> = Vec::new();
    proof {
        assert(a.terms@.subrange(0, 0) =~= Seq::<CorePolyTerm>::empty());
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) implies (poly_terms_wf(cur@, env)
            && rat_eq(
            eval_poly_terms(cur@, env),
            rat_mul(eval_poly_terms(a.terms@.subrange(0, 0), env), eval_poly(b, env)),
        )) by {
            assert(cur@ =~= Seq::<CorePolyTerm>::empty());
            lemma_poly_terms_wf_empty(env);
            lemma_eval_poly_wf(b.terms@, env);
            lemma_rat_mul_one_zero(eval_poly(b, env));
            lemma_rat_eq_sym(rat_mul(rat_zero(), eval_poly(b, env)), rat_zero());
        }
    }
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            0 <= i <= a.terms@.len(),
            cur@.len() <= MAX_CORE_POLY_TERMS,
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) ==> (poly_terms_wf(cur@, env)
                    && rat_eq(
                    eval_poly_terms(cur@, env),
                    rat_mul(
                        eval_poly_terms(a.terms@.subrange(0, i as int), env),
                        eval_poly(b, env),
                    ),
                )),
        decreases a.terms@.len() - i,
    {
        if a.terms[i].coeff.den == 0 {
            return None;
        }
        let next = match poly_mul_add_single_term(&cur, &a.terms[i], b) {
            Some(v) => v,
            None => return None,
        };
        proof {
            let prev_sub = a.terms@.subrange(0, i as int);
            assert(a.terms@.subrange(0, (i + 1) as int) =~= prev_sub.push(a.terms@[i as int]));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(a, env) && poly_wf(b, env) implies (poly_terms_wf(
                next@,
                env,
            ) && rat_eq(
                eval_poly_terms(next@, env),
                rat_mul(
                    eval_poly_terms(a.terms@.subrange(0, (i + 1) as int), env),
                    eval_poly(b, env),
                ),
            )) by {
                lemma_poly_terms_wf_get(a.terms@, i as int, env);
                lemma_poly_terms_wf_subrange(a.terms@, 0, i as int, env);
                lemma_eval_poly_wf(next@, env);
                lemma_eval_poly_wf(prev_sub, env);
                lemma_eval_poly_wf(b.terms@, env);
                lemma_eval_poly_wf(cur@, env);
                lemma_eval_mono_wf(a.terms@[i as int].mono.factors@, env);
                lemma_eval_poly_push(prev_sub, a.terms@[i as int], env);
                lemma_rat_poly_mul_step(
                    eval_poly_terms(next@, env),
                    eval_poly_terms(cur@, env),
                    eval_poly_terms(prev_sub, env),
                    eval_poly(b, env),
                    rat_mul(
                        core_rat_to_spec(a.terms@[i as int].coeff),
                        eval_mono_factors(a.terms@[i as int].mono.factors@, env),
                    ),
                );
            }
        }
        cur = next;
        i = i + 1;
    }
    let res = CoreRatPoly { terms: cur };
    proof {
        assert(a.terms@.subrange(0, a.terms@.len() as int) =~= a.terms@);
    }
    Some(res)
}

// ============================================================================
// 4. Conversion Between `CoreMathExpr` and `CoreRatPoly`
// ============================================================================
fn poly_combine_neg(b: &CoreMathExpr, pb: &CoreRatPoly) -> (res: Option<CoreRatPoly>)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(b, env) ==> (poly_wf(pb, env) && rat_eq(
                eval_poly(pb, env),
                eval_math(b, env),
            )),
    ensures
        match res {
            Some(p) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(b, env) ==> (poly_wf(&p, env) && rat_eq(
                    eval_poly(&p, env),
                    rat_neg(eval_math(b, env)),
                )),
            None => true,
        },
{
    let res = match poly_neg(pb) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(b, env) implies (poly_wf(
            &res,
            env,
        ) && rat_eq(eval_poly(&res, env), rat_neg(eval_math(b, env)))) by {
            lemma_eval_poly_wf(pb.terms@, env);
            lemma_eval_poly_wf(res.terms@, env);
            lemma_eval_math_wf(b, env);
            lemma_rat_neg_congr(eval_poly(pb, env), eval_math(b, env));
            lemma_rat_eq_trans(
                eval_poly(&res, env),
                rat_neg(eval_poly(pb, env)),
                rat_neg(eval_math(b, env)),
            );
        }
    }
    Some(res)
}

fn poly_combine_add(l: &CoreMathExpr, r: &CoreMathExpr, pl: &CoreRatPoly, pr: &CoreRatPoly) -> (res:
    Option<CoreRatPoly>)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) ==> (poly_wf(pl, env) && rat_eq(
                eval_poly(pl, env),
                eval_math(l, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(r, env) ==> (poly_wf(pr, env) && rat_eq(
                eval_poly(pr, env),
                eval_math(r, env),
            )),
    ensures
        match res {
            Some(p) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (poly_wf(&p, env)
                    && rat_eq(eval_poly(&p, env), rat_add(eval_math(l, env), eval_math(r, env)))),
            None => true,
        },
{
    let res = match poly_add(pl, pr) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (poly_wf(&res, env)
            && rat_eq(eval_poly(&res, env), rat_add(eval_math(l, env), eval_math(r, env)))) by {
            lemma_eval_poly_wf(pl.terms@, env);
            lemma_eval_poly_wf(pr.terms@, env);
            lemma_eval_poly_wf(res.terms@, env);
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_rat_add_congr(
                eval_poly(pl, env),
                eval_math(l, env),
                eval_poly(pr, env),
                eval_math(r, env),
            );
            lemma_rat_eq_trans(
                eval_poly(&res, env),
                rat_add(eval_poly(pl, env), eval_poly(pr, env)),
                rat_add(eval_math(l, env), eval_math(r, env)),
            );
        }
    }
    Some(res)
}

fn poly_combine_sub(l: &CoreMathExpr, r: &CoreMathExpr, pl: &CoreRatPoly, pr: &CoreRatPoly) -> (res:
    Option<CoreRatPoly>)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) ==> (poly_wf(pl, env) && rat_eq(
                eval_poly(pl, env),
                eval_math(l, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(r, env) ==> (poly_wf(pr, env) && rat_eq(
                eval_poly(pr, env),
                eval_math(r, env),
            )),
    ensures
        match res {
            Some(p) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (poly_wf(&p, env)
                    && rat_eq(eval_poly(&p, env), rat_sub(eval_math(l, env), eval_math(r, env)))),
            None => true,
        },
{
    let npr = match poly_neg(pr) {
        Some(v) => v,
        None => return None,
    };
    let res = match poly_add(pl, &npr) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (poly_wf(&res, env)
            && rat_eq(eval_poly(&res, env), rat_sub(eval_math(l, env), eval_math(r, env)))) by {
            lemma_eval_poly_wf(pl.terms@, env);
            lemma_eval_poly_wf(pr.terms@, env);
            lemma_eval_poly_wf(npr.terms@, env);
            lemma_eval_poly_wf(res.terms@, env);
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_rat_neg_congr(eval_poly(pr, env), eval_math(r, env));
            lemma_rat_eq_trans(
                eval_poly(&npr, env),
                rat_neg(eval_poly(pr, env)),
                rat_neg(eval_math(r, env)),
            );
            lemma_rat_add_congr(
                eval_poly(pl, env),
                eval_math(l, env),
                eval_poly(&npr, env),
                rat_neg(eval_math(r, env)),
            );
            lemma_rat_sub_as_add_neg(eval_math(l, env), eval_math(r, env));
            lemma_rat_eq_sym(
                rat_sub(eval_math(l, env), eval_math(r, env)),
                rat_add(eval_math(l, env), rat_neg(eval_math(r, env))),
            );
            lemma_rat_eq_trans(
                eval_poly(&res, env),
                rat_add(eval_poly(pl, env), eval_poly(&npr, env)),
                rat_add(eval_math(l, env), rat_neg(eval_math(r, env))),
            );
            lemma_rat_eq_trans(
                eval_poly(&res, env),
                rat_add(eval_math(l, env), rat_neg(eval_math(r, env))),
                rat_sub(eval_math(l, env), eval_math(r, env)),
            );
        }
    }
    Some(res)
}

fn poly_combine_mul(l: &CoreMathExpr, r: &CoreMathExpr, pl: &CoreRatPoly, pr: &CoreRatPoly) -> (res:
    Option<CoreRatPoly>)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) ==> (poly_wf(pl, env) && rat_eq(
                eval_poly(pl, env),
                eval_math(l, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(r, env) ==> (poly_wf(pr, env) && rat_eq(
                eval_poly(pr, env),
                eval_math(r, env),
            )),
    ensures
        match res {
            Some(p) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) ==> (poly_wf(&p, env)
                    && rat_eq(eval_poly(&p, env), rat_mul(eval_math(l, env), eval_math(r, env)))),
            None => true,
        },
{
    let res = match poly_mul(pl, pr) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(l, env) && expr_wf(r, env) implies (poly_wf(&res, env)
            && rat_eq(eval_poly(&res, env), rat_mul(eval_math(l, env), eval_math(r, env)))) by {
            lemma_eval_poly_wf(pl.terms@, env);
            lemma_eval_poly_wf(pr.terms@, env);
            lemma_eval_poly_wf(res.terms@, env);
            lemma_eval_math_wf(l, env);
            lemma_eval_math_wf(r, env);
            lemma_rat_mul_congr(
                eval_poly(pl, env),
                eval_math(l, env),
                eval_poly(pr, env),
                eval_math(r, env),
            );
            lemma_rat_eq_trans(
                eval_poly(&res, env),
                rat_mul(eval_poly(pl, env), eval_poly(pr, env)),
                rat_mul(eval_math(l, env), eval_math(r, env)),
            );
        }
    }
    Some(res)
}

fn poly_combine_fma(
    a: &CoreMathExpr,
    b: &CoreMathExpr,
    c: &CoreMathExpr,
    pa: &CoreRatPoly,
    pb: &CoreRatPoly,
    pc: &CoreRatPoly,
) -> (res: Option<CoreRatPoly>)
    requires
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(a, env) ==> (poly_wf(pa, env) && rat_eq(
                eval_poly(pa, env),
                eval_math(a, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(b, env) ==> (poly_wf(pb, env) && rat_eq(
                eval_poly(pb, env),
                eval_math(b, env),
            )),
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(c, env) ==> (poly_wf(pc, env) && rat_eq(
                eval_poly(pc, env),
                eval_math(c, env),
            )),
    ensures
        match res {
            Some(p) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(a, env) && expr_wf(b, env) && expr_wf(c, env) ==> (
                poly_wf(&p, env) && rat_eq(
                    eval_poly(&p, env),
                    rat_add(rat_mul(eval_math(a, env), eval_math(b, env)), eval_math(c, env)),
                )),
            None => true,
        },
{
    let pab = match poly_mul(pa, pb) {
        Some(v) => v,
        None => return None,
    };
    let res = match poly_add(&pab, pc) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(a, env) && expr_wf(b, env) && expr_wf(c, env) implies (
        poly_wf(&res, env) && rat_eq(
            eval_poly(&res, env),
            rat_add(rat_mul(eval_math(a, env), eval_math(b, env)), eval_math(c, env)),
        )) by {
            lemma_eval_poly_wf(pa.terms@, env);
            lemma_eval_poly_wf(pb.terms@, env);
            lemma_eval_poly_wf(pc.terms@, env);
            lemma_eval_poly_wf(pab.terms@, env);
            lemma_eval_poly_wf(res.terms@, env);
            lemma_eval_math_wf(a, env);
            lemma_eval_math_wf(b, env);
            lemma_eval_math_wf(c, env);
            lemma_rat_mul_congr(
                eval_poly(pa, env),
                eval_math(a, env),
                eval_poly(pb, env),
                eval_math(b, env),
            );
            lemma_rat_eq_trans(
                eval_poly(&pab, env),
                rat_mul(eval_poly(pa, env), eval_poly(pb, env)),
                rat_mul(eval_math(a, env), eval_math(b, env)),
            );
            lemma_rat_add_congr(
                eval_poly(&pab, env),
                rat_mul(eval_math(a, env), eval_math(b, env)),
                eval_poly(pc, env),
                eval_math(c, env),
            );
            lemma_rat_eq_trans(
                eval_poly(&res, env),
                rat_add(eval_poly(&pab, env), eval_poly(pc, env)),
                rat_add(rat_mul(eval_math(a, env), eval_math(b, env)), eval_math(c, env)),
            );
        }
    }
    Some(res)
}

/// Converts polynomial ring operations (`Const`, `Neg`, `Add`, `Sub`, `Mul`, `Fma`) of `e` into
/// a bounded sorted [`CoreRatPoly`], returning `None` on overflow or term-count cap exceeded.
pub fn expr_to_poly(e: &CoreMathExpr) -> (res: Option<CoreRatPoly>)
    ensures
        match res {
            Some(p) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(e, env) ==> (poly_wf(&p, env) && rat_eq(
                    eval_poly(&p, env),
                    eval_math(e, env),
                )),
            None => true,
        },
    decreases *e,
{
    match e {
        CoreMathExpr::Const(c) => {
            if c.den == 0 {
                return None;
            }
            Some(poly_const(*c))
        },
        CoreMathExpr::Unary(CoreUnaryOp::Neg, b) => {
            let pb = match expr_to_poly(b) {
                Some(v) => v,
                None => return None,
            };
            poly_combine_neg(b, &pb)
        },
        CoreMathExpr::Binary(CoreBinOp::Add, l, r) => {
            let pl = match expr_to_poly(l) {
                Some(v) => v,
                None => return None,
            };
            let pr = match expr_to_poly(r) {
                Some(v) => v,
                None => return None,
            };
            poly_combine_add(l, r, &pl, &pr)
        },
        CoreMathExpr::Binary(CoreBinOp::Sub, l, r) => {
            let pl = match expr_to_poly(l) {
                Some(v) => v,
                None => return None,
            };
            let pr = match expr_to_poly(r) {
                Some(v) => v,
                None => return None,
            };
            poly_combine_sub(l, r, &pl, &pr)
        },
        CoreMathExpr::Binary(CoreBinOp::Mul, l, r) => {
            let pl = match expr_to_poly(l) {
                Some(v) => v,
                None => return None,
            };
            let pr = match expr_to_poly(r) {
                Some(v) => v,
                None => return None,
            };
            poly_combine_mul(l, r, &pl, &pr)
        },
        CoreMathExpr::Fma(a, b, c) => {
            let pa = match expr_to_poly(a) {
                Some(v) => v,
                None => return None,
            };
            let pb = match expr_to_poly(b) {
                Some(v) => v,
                None => return None,
            };
            let pc = match expr_to_poly(c) {
                Some(v) => v,
                None => return None,
            };
            poly_combine_fma(a, b, c, &pa, &pb, &pc)
        },
        _ => Some(poly_atom(dup_expr(e))),
    }
}

fn build_pow_expr(atom: &CoreMathExpr, exp: u32) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(atom, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_pow(eval_math(atom, env), exp as nat),
            )),
{
    if exp == 0 {
        return CoreMathExpr::Const(core_rat_one());
    }
    let mut acc = dup_expr(atom);
    let mut k: u32 = 1;
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(atom, env) implies (
        expr_wf(&acc, env) && rat_eq(
            eval_math(&acc, env),
            eval_pow(eval_math(atom, env), 1nat),
        )) by {
            lemma_eval_math_wf(atom, env);
            let x = eval_math(atom, env);
            lemma_eval_pow_one(x);
            lemma_rat_eq_sym(eval_pow(x, 1nat), x);
        }
    }
    while k < exp
        invariant
            1 <= k <= exp,
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(atom, env) ==> (expr_wf(&acc, env) && rat_eq(
                    eval_math(&acc, env),
                    eval_pow(eval_math(atom, env), k as nat),
                )),
        decreases exp - k,
    {
        let next = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(acc), Box::new(dup_expr(atom)));
        proof {
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(atom, env) implies (
            expr_wf(&next, env) && rat_eq(
                eval_math(&next, env),
                eval_pow(eval_math(atom, env), (k + 1) as nat),
            )) by {
                lemma_eval_math_wf(&acc, env);
                lemma_eval_math_wf(atom, env);
                let x = eval_math(atom, env);
                lemma_eval_pow_wf(x, k as nat);
                lemma_rat_mul_congr(eval_math(&acc, env), eval_pow(x, k as nat), x, x);
            }
        }
        acc = next;
        k = k + 1;
    }
    acc
}

fn poly_term_to_expr(t: &CorePolyTerm) -> (res: CoreMathExpr)
    requires
        core_rat_wf(t.coeff),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && mono_factors_wf(t.mono.factors@, env) ==> (expr_wf(&res, env)
                && rat_eq(
                eval_math(&res, env),
                rat_mul(core_rat_to_spec(t.coeff), eval_mono_factors(t.mono.factors@, env)),
            )),
{
    if t.mono.factors.is_empty() {
        let c_expr = CoreMathExpr::Const(t.coeff);
        proof {
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(t.mono.factors@, env) implies (expr_wf(
                &c_expr,
                env,
            ) && rat_eq(
                eval_math(&c_expr, env),
                rat_mul(core_rat_to_spec(t.coeff), eval_mono_factors(t.mono.factors@, env)),
            )) by {
                lemma_rat_mul_one_zero(core_rat_to_spec(t.coeff));
                lemma_rat_eq_sym(
                    rat_mul(core_rat_to_spec(t.coeff), rat_one()),
                    core_rat_to_spec(t.coeff),
                );
            }
        }
        return c_expr;
    }
    let is_one = t.coeff.num == 1 && t.coeff.den == 1;
    let p0_expr = build_pow_expr(&t.mono.factors[0].atom, t.mono.factors[0].exp);
    let c_e = CoreMathExpr::Const(t.coeff);
    let mut acc = if is_one {
        dup_expr(&p0_expr)
    } else {
        CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(c_e), Box::new(dup_expr(&p0_expr)))
    };
    proof {
        assert(t.mono.factors@.subrange(0, 1) =~= Seq::<CoreMonoFactor>::empty().push(
            t.mono.factors@[0],
        ));
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && mono_factors_wf(t.mono.factors@, env) implies (expr_wf(&acc, env)
            && rat_eq(
            eval_math(&acc, env),
            rat_mul(
                core_rat_to_spec(t.coeff),
                eval_mono_factors(t.mono.factors@.subrange(0, 1), env),
            ),
        )) by {
            lemma_mono_factors_wf_get(t.mono.factors@, 0, env);
            lemma_eval_mono_push(Seq::empty(), t.mono.factors@[0], env);
            lemma_eval_math_wf(&t.mono.factors@[0].atom, env);
            lemma_eval_math_wf(&p0_expr, env);
            let p0 = eval_pow(
                eval_math(&t.mono.factors@[0].atom, env),
                t.mono.factors@[0].exp as nat,
            );
            lemma_eval_pow_wf(
                eval_math(&t.mono.factors@[0].atom, env),
                t.mono.factors@[0].exp as nat,
            );
            let vm1 = eval_mono_factors(t.mono.factors@.subrange(0, 1), env);
            lemma_rat_mul_one_zero(p0);
            lemma_rat_eq_sym(rat_mul(rat_one(), p0), p0);
            lemma_rat_eq_trans(eval_math(&p0_expr, env), p0, vm1);
            if is_one {
                assert(core_rat_to_spec(t.coeff) == rat_one());
                lemma_rat_mul_one_zero(vm1);
                lemma_rat_eq_sym(rat_mul(rat_one(), vm1), vm1);
                lemma_rat_eq_trans(eval_math(&acc, env), vm1, rat_mul(rat_one(), vm1));
            } else {
                assert(expr_wf(&c_e, env));
                assert(eval_math(&c_e, env) == core_rat_to_spec(t.coeff));
                lemma_rat_mul_congr(
                    core_rat_to_spec(t.coeff),
                    core_rat_to_spec(t.coeff),
                    eval_math(&p0_expr, env),
                    vm1,
                );
            }
        }
    }
    let mut i: usize = 1;
    while i < t.mono.factors.len()
        invariant
            core_rat_wf(t.coeff),
            1 <= i <= t.mono.factors@.len(),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(t.mono.factors@, env) ==> (expr_wf(&acc, env)
                    && rat_eq(
                    eval_math(&acc, env),
                    rat_mul(
                        core_rat_to_spec(t.coeff),
                        eval_mono_factors(t.mono.factors@.subrange(0, i as int), env),
                    ),
                )),
        decreases t.mono.factors@.len() - i,
    {
        let p_expr = build_pow_expr(&t.mono.factors[i].atom, t.mono.factors[i].exp);
        let next = CoreMathExpr::Binary(CoreBinOp::Mul, Box::new(acc), Box::new(p_expr));
        proof {
            let prev_sub = t.mono.factors@.subrange(0, i as int);
            assert(t.mono.factors@.subrange(0, (i + 1) as int) =~= prev_sub.push(
                t.mono.factors@[i as int],
            ));
            assert forall|env: MathEnv| #[trigger]
                math_env_wf(env) && mono_factors_wf(t.mono.factors@, env) implies (expr_wf(
                &next,
                env,
            ) && rat_eq(
                eval_math(&next, env),
                rat_mul(
                    core_rat_to_spec(t.coeff),
                    eval_mono_factors(t.mono.factors@.subrange(0, (i + 1) as int), env),
                ),
            )) by {
                lemma_mono_factors_wf_get(t.mono.factors@, i as int, env);
                lemma_mono_factors_wf_subrange(t.mono.factors@, 0, i as int, env);
                lemma_eval_math_wf(&acc, env);
                lemma_eval_math_wf(&p_expr, env);
                lemma_eval_math_wf(&t.mono.factors@[i as int].atom, env);
                lemma_eval_mono_push(prev_sub, t.mono.factors@[i as int], env);
                lemma_eval_mono_wf(prev_sub, env);
                let vc = core_rat_to_spec(t.coeff);
                let vmp = eval_mono_factors(prev_sub, env);
                let pi = eval_pow(
                    eval_math(&t.mono.factors@[i as int].atom, env),
                    t.mono.factors@[i as int].exp as nat,
                );
                lemma_eval_pow_wf(
                    eval_math(&t.mono.factors@[i as int].atom, env),
                    t.mono.factors@[i as int].exp as nat,
                );
                lemma_rat_mul_congr(
                    eval_math(&acc, env),
                    rat_mul(vc, vmp),
                    eval_math(&p_expr, env),
                    pi,
                );
                lemma_rat_mul_assoc(vc, vmp, pi);
                lemma_rat_eq_trans(
                    eval_math(&next, env),
                    rat_mul(rat_mul(vc, vmp), pi),
                    rat_mul(vc, rat_mul(vmp, pi)),
                );
            }
        }
        acc = next;
        i = i + 1;
    }
    proof {
        assert(t.mono.factors@.subrange(0, t.mono.factors@.len() as int) =~= t.mono.factors@);
    }
    acc
}

/// Reconstructs a canonical left-associated [`CoreMathExpr`] from a [`CoreRatPoly`].
pub(super) fn poly_to_expr(p: &CoreRatPoly) -> (res: CoreMathExpr)
    requires
        forall|i: int| 0 <= i < p.terms@.len() ==> core_rat_wf((#[trigger] p.terms@[i]).coeff),
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && poly_wf(p, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_poly(p, env),
            )),
{
    if p.terms.is_empty() {
        return CoreMathExpr::Const(core_rat_zero());
    }
    let mut acc = poly_term_to_expr(&p.terms[0]);
    proof {
        assert(p.terms@.subrange(0, 1) =~= Seq::<CorePolyTerm>::empty().push(p.terms@[0]));
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && poly_wf(p, env) implies (expr_wf(
            &acc,
            env,
        ) && rat_eq(eval_math(&acc, env), eval_poly_terms(p.terms@.subrange(0, 1), env))) by {
            lemma_poly_terms_wf_get(p.terms@, 0, env);
            lemma_eval_math_wf(&acc, env);
            lemma_eval_poly_push(Seq::empty(), p.terms@[0], env);
            lemma_eval_mono_wf(p.terms@[0].mono.factors@, env);
            let t0 = rat_mul(
                core_rat_to_spec(p.terms@[0].coeff),
                eval_mono_factors(p.terms@[0].mono.factors@, env),
            );
            lemma_rat_add_zero(t0);
            lemma_rat_eq_sym(rat_add(rat_zero(), t0), t0);
            lemma_rat_eq_trans(eval_math(&acc, env), t0, rat_add(rat_zero(), t0));
        }
    }
    let mut i: usize = 1;
    while i < p.terms.len()
        invariant
            1 <= i <= p.terms@.len(),
            forall|k: int| 0 <= k < p.terms@.len() ==> core_rat_wf((#[trigger] p.terms@[k]).coeff),
            forall|env: MathEnv| #[trigger]
                math_env_wf(env) && poly_wf(p, env) ==> (expr_wf(&acc, env) && rat_eq(
                    eval_math(&acc, env),
                    eval_poly_terms(p.terms@.subrange(0, i as int), env),
                )),
        decreases p.terms@.len() - i,
    {
        let te = poly_term_to_expr(&p.terms[i]);
        let next = CoreMathExpr::Binary(CoreBinOp::Add, Box::new(acc), Box::new(te));
        proof {
            let prev_sub = p.terms@.subrange(0, i as int);
            assert(p.terms@.subrange(0, (i + 1) as int) =~= prev_sub.push(p.terms@[i as int]));
            assert forall|env: MathEnv| #[trigger] math_env_wf(env) && poly_wf(p, env) implies (
            expr_wf(&next, env) && rat_eq(
                eval_math(&next, env),
                eval_poly_terms(p.terms@.subrange(0, (i + 1) as int), env),
            )) by {
                lemma_poly_terms_wf_get(p.terms@, i as int, env);
                lemma_poly_terms_wf_subrange(p.terms@, 0, i as int, env);
                lemma_eval_math_wf(&acc, env);
                lemma_eval_math_wf(&te, env);
                lemma_eval_poly_push(prev_sub, p.terms@[i as int], env);
                lemma_eval_poly_wf(prev_sub, env);
                lemma_eval_mono_wf(p.terms@[i as int].mono.factors@, env);
                lemma_rat_add_congr(
                    eval_math(&acc, env),
                    eval_poly_terms(prev_sub, env),
                    eval_math(&te, env),
                    rat_mul(
                        core_rat_to_spec(p.terms@[i as int].coeff),
                        eval_mono_factors(p.terms@[i as int].mono.factors@, env),
                    ),
                );
            }
        }
        acc = next;
        i = i + 1;
    }
    proof {
        assert(p.terms@.subrange(0, p.terms@.len() as int) =~= p.terms@);
    }
    acc
}

fn poly_all_coeffs_wf(p: &CoreRatPoly) -> (ok: bool)
    ensures
        ok ==> (forall|i: int|
            0 <= i < p.terms@.len() ==> core_rat_wf((#[trigger] p.terms@[i]).coeff)),
{
    let mut i: usize = 0;
    while i < p.terms.len()
        invariant
            0 <= i <= p.terms@.len(),
            forall|k: int| 0 <= k < i ==> core_rat_wf((#[trigger] p.terms@[k]).coeff),
        decreases p.terms@.len() - i,
    {
        if p.terms[i].coeff.den == 0 {
            return false;
        }
        i = i + 1;
    }
    true
}

/// Normalizes a polynomial expression via bounded sorted [`CoreRatPoly`], falling back to the
/// original expression on `i128`/`u128` overflow or when monomial count exceeds `MAX_CORE_POLY_TERMS`.
pub fn normalize_poly_expr(e: &CoreMathExpr) -> (res: CoreMathExpr)
    ensures
        forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&res, env) && rat_eq(
                eval_math(&res, env),
                eval_math(e, env),
            )),
{
    let p = match expr_to_poly(e) {
        Some(v) => v,
        None => return dup_expr(e),
    };
    if !poly_all_coeffs_wf(&p) {
        return dup_expr(e);
    }
    let res = poly_to_expr(&p);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(e, env) implies (expr_wf(
            &res,
            env,
        ) && rat_eq(eval_math(&res, env), eval_math(e, env))) by {
            lemma_eval_math_wf(&res, env);
            lemma_eval_poly_wf(p.terms@, env);
            lemma_eval_math_wf(e, env);
            lemma_rat_eq_trans(eval_math(&res, env), eval_poly(&p, env), eval_math(e, env));
        }
    }
    res
}

/// Returns `true` only when `a + b` cancels identically to `0` as a bounded [`CoreRatPoly`],
/// certifying `eval_math(a, env) == -eval_math(b, env)`.
pub(super) fn is_poly_neg_pair(a: &CoreMathExpr, b: &CoreMathExpr) -> (res: bool)
    ensures
        res ==> (forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(a, env) && expr_wf(b, env) ==> rat_eq(
                eval_math(a, env),
                rat_neg(eval_math(b, env)),
            )),
{
    let pa = match expr_to_poly(a) {
        Some(v) => v,
        None => return false,
    };
    let pb = match expr_to_poly(b) {
        Some(v) => v,
        None => return false,
    };
    let sum = match poly_add(&pa, &pb) {
        Some(v) => v,
        None => return false,
    };
    if !sum.terms.is_empty() {
        return false;
    }
    proof {
        assert forall|env: MathEnv| #[trigger]
            math_env_wf(env) && expr_wf(a, env) && expr_wf(b, env) implies rat_eq(
            eval_math(a, env),
            rat_neg(eval_math(b, env)),
        ) by {
            lemma_eval_poly_wf(pa.terms@, env);
            lemma_eval_poly_wf(pb.terms@, env);
            lemma_eval_math_wf(a, env);
            lemma_eval_math_wf(b, env);
            assert(eval_poly(&sum, env) == rat_zero());
            lemma_rat_add_congr(
                eval_poly(&pa, env),
                eval_math(a, env),
                eval_poly(&pb, env),
                eval_math(b, env),
            );
            lemma_rat_eq_trans(
                rat_zero(),
                rat_add(eval_poly(&pa, env), eval_poly(&pb, env)),
                rat_add(eval_math(a, env), eval_math(b, env)),
            );
            lemma_rat_eq_sym(rat_zero(), rat_add(eval_math(a, env), eval_math(b, env)));
            lemma_rat_add_zero_to_neg(eval_math(a, env), eval_math(b, env));
        }
    }
    true
}

/// If `e` is manifestly negated (either `Unary(Neg, pos)` or a non-empty polynomial whose terms
/// all have strictly negative coefficients), returns `Some(pos)` certifying `eval(e) == -eval(pos)`.
pub(super) fn extract_manifest_neg_core(e: &CoreMathExpr) -> (res: Option<CoreMathExpr>)
    ensures
        match res {
            Some(pos) => forall|env: MathEnv| #[trigger]
                math_env_wf(env) && expr_wf(e, env) ==> (expr_wf(&pos, env) && rat_eq(
                    eval_math(e, env),
                    rat_neg(eval_math(&pos, env)),
                )),
            None => true,
        },
{
    if let CoreMathExpr::Unary(CoreUnaryOp::Neg, b) = e {
        let pos = dup_expr(b);
        return Some(pos);
    }
    let p = match expr_to_poly(e) {
        Some(v) => v,
        None => return None,
    };
    if p.terms.is_empty() {
        return None;
    }
    let mut i: usize = 0;
    while i < p.terms.len()
        invariant
            0 <= i <= p.terms@.len(),
        decreases p.terms@.len() - i,
    {
        if p.terms[i].coeff.num >= 0 {
            return None;
        }
        i = i + 1;
    }
    let np = match poly_neg(&p) {
        Some(v) => v,
        None => return None,
    };
    if !poly_all_coeffs_wf(&np) {
        return None;
    }
    let pos = poly_to_expr(&np);
    proof {
        assert forall|env: MathEnv| #[trigger] math_env_wf(env) && expr_wf(e, env) implies (expr_wf(
            &pos,
            env,
        ) && rat_eq(eval_math(e, env), rat_neg(eval_math(&pos, env)))) by {
            lemma_eval_poly_wf(p.terms@, env);
            lemma_eval_poly_wf(np.terms@, env);
            lemma_eval_math_wf(&pos, env);
            lemma_eval_math_wf(e, env);
            lemma_rat_eq_trans(
                eval_math(&pos, env),
                eval_poly(&np, env),
                rat_neg(eval_poly(&p, env)),
            );
            lemma_rat_neg_congr(eval_math(&pos, env), rat_neg(eval_poly(&p, env)));
            lemma_rat_neg_props(eval_poly(&p, env), eval_poly(&p, env));
            lemma_rat_eq_trans(
                rat_neg(eval_math(&pos, env)),
                rat_neg(rat_neg(eval_poly(&p, env))),
                eval_poly(&p, env),
            );
            lemma_rat_eq_trans(
                rat_neg(eval_math(&pos, env)),
                eval_poly(&p, env),
                eval_math(e, env),
            );
            lemma_rat_eq_sym(rat_neg(eval_math(&pos, env)), eval_math(e, env));
        }
    }
    Some(pos)
}

} // verus!
