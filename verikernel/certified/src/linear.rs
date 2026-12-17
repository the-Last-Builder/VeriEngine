//! Verified checked affine expression algebra, interval bounds, Granlund-Montgomery
//! magic-division certification, and mixed-radix bounded equality folding.
pub use crate::ir_aux::{LinearExpr, LinearTerm, VarScope};
#[cfg(verus_only)]
use crate::lifting::{eval_linear_expr, eval_linear_terms};
use verikernel_spec_model::CmpOp;
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse};
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
    lemma_mul_is_distributive_sub_other_way,
};
#[cfg(verus_only)]
use vstd::arithmetic::power2::{
    lemma2_to64, lemma_pow2_pos, lemma_pow2_strictly_increases, lemma_pow2_unfold, pow2,
};
use vstd::prelude::*;

verus! {

/// Canonical normalized term-list invariant: all coefficients are non-zero and `var_id`s are
/// strictly ascending.
pub open spec fn terms_normalized(terms: Seq<LinearTerm>) -> bool {
    (forall|i: int| 0 <= i < terms.len() ==> (#[trigger] terms[i]).coeff != 0) && (forall|
        i: int,
        j: int,
    |
        0 <= i < j < terms.len() ==> (#[trigger] terms[i]).var_id < (#[trigger] terms[j]).var_id)
}

/// Conservative uniformity-scope combination preserving `WorldUniform` and `CtaUniform`.
pub open spec fn combine_var_scope_spec(a: VarScope, b: VarScope) -> VarScope {
    if matches!(a, VarScope::WorldUniform) && matches!(b, VarScope::WorldUniform) {
        VarScope::WorldUniform
    } else if a.spec_is_cta_uniform() && b.spec_is_cta_uniform() {
        VarScope::CtaUniform
    } else {
        VarScope::ThreadLocal
    }
}

fn combine_var_scope(a: VarScope, b: VarScope) -> (res: VarScope)
    ensures
        res == combine_var_scope_spec(a, b),
{
    if matches!(a, VarScope::WorldUniform) && matches!(b, VarScope::WorldUniform) {
        VarScope::WorldUniform
    } else if matches!(a, VarScope::WorldUniform | VarScope::CtaUniform)
        && matches!(
        b,
        VarScope::WorldUniform | VarScope::CtaUniform
    ) {
        VarScope::CtaUniform
    } else {
        VarScope::ThreadLocal
    }
}

pub(crate) proof fn lemma_eval_linear_terms_push(
    terms: Seq<LinearTerm>,
    t: LinearTerm,
    env: spec_fn(u32) -> int,
)
    ensures
        eval_linear_terms(terms.push(t), env) == eval_linear_terms(terms, env) + (t.coeff as int)
            * env(t.var_id),
{
    let pushed = terms.push(t);
    assert(pushed.len() == terms.len() + 1);
    assert(pushed.subrange(0, terms.len() as int) =~= terms);
    assert(pushed[terms.len() as int] == t);
}

proof fn lemma_eval_linear_terms_concat(
    a: Seq<LinearTerm>,
    b: Seq<LinearTerm>,
    env: spec_fn(u32) -> int,
)
    ensures
        eval_linear_terms(a + b, env) == eval_linear_terms(a, env) + eval_linear_terms(b, env),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        let last = b.len() - 1;
        let bp = b.subrange(0, last);
        assert((a + b).subrange(0, (a.len() + last) as int) =~= a + bp);
        assert((a + b)[(a.len() + last) as int] == b[last]);
        lemma_eval_linear_terms_concat(a, bp, env);
    }
}

proof fn lemma_eval_linear_terms_scale(
    terms: Seq<LinearTerm>,
    scaled: Seq<LinearTerm>,
    factor: int,
    env: spec_fn(u32) -> int,
)
    requires
        terms.len() == scaled.len(),
        forall|i: int|
            0 <= i < terms.len() ==> (#[trigger] scaled[i]).var_id == terms[i].var_id && (
            scaled[i].coeff as int) == (terms[i].coeff as int) * factor,
    ensures
        eval_linear_terms(scaled, env) == eval_linear_terms(terms, env) * factor,
    decreases terms.len(),
{
    if terms.len() == 0 {
        lemma_mul_basics(factor);
    } else {
        let last = terms.len() - 1;
        let tp = terms.subrange(0, last);
        let sp = scaled.subrange(0, last);
        assert forall|i: int| 0 <= i < tp.len() implies (#[trigger] sp[i]).var_id == tp[i].var_id
            && (sp[i].coeff as int) == (tp[i].coeff as int) * factor by {
            assert(sp[i] == scaled[i]);
            assert(tp[i] == terms[i]);
        }
        lemma_eval_linear_terms_scale(tp, sp, factor, env);
        let c = terms[last].coeff as int;
        let v = env(terms[last].var_id);
        lemma_mul_is_associative(c, factor, v);
        lemma_mul_is_commutative(factor, v);
        lemma_mul_is_associative(c, v, factor);
        lemma_mul_is_distributive_add_other_way(factor, eval_linear_terms(tp, env), c * v);
    }
}

fn dup_terms(terms: &Vec<LinearTerm>) -> (res: Vec<LinearTerm>)
    ensures
        res@ =~= terms@,
{
    let mut out: Vec<LinearTerm> = Vec::new();
    let mut i: usize = 0;
    while i < terms.len()
        invariant
            0 <= i <= terms@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == terms@[j],
        decreases terms@.len() - i,
    {
        out.push(terms[i]);
        i = i + 1;
    }
    out
}

proof fn lemma_insert_merge_terms_equiv(
    prefix: Seq<LinearTerm>,
    old_term: LinearTerm,
    mid_seq: Seq<LinearTerm>,
    suffix: Seq<LinearTerm>,
    t: LinearTerm,
    new_coeff: i64,
    merged_scope: VarScope,
    env: spec_fn(u32) -> int,
)
    requires
        old_term.var_id == t.var_id,
        (new_coeff as int) == (old_term.coeff as int) + (t.coeff as int),
        mid_seq =~= if new_coeff == 0 {
            Seq::<LinearTerm>::empty()
        } else {
            seq![LinearTerm { coeff: new_coeff, var_id: t.var_id, scope: merged_scope }]
        },
    ensures
        eval_linear_terms(prefix + mid_seq + suffix, env) == eval_linear_terms(
            prefix + seq![old_term] + suffix,
            env,
        ) + (t.coeff as int) * env(t.var_id),
{
    lemma_eval_linear_terms_concat(prefix, mid_seq, env);
    lemma_eval_linear_terms_concat(prefix + mid_seq, suffix, env);
    lemma_eval_linear_terms_concat(prefix, seq![old_term], env);
    lemma_eval_linear_terms_concat(prefix + seq![old_term], suffix, env);
    assert(seq![old_term] =~= Seq::<LinearTerm>::empty().push(old_term));
    lemma_eval_linear_terms_push(Seq::empty(), old_term, env);
    lemma_mul_is_distributive_add_other_way(env(t.var_id), old_term.coeff as int, t.coeff as int);
    if new_coeff == 0 {
        assert(eval_linear_terms(mid_seq, env) == 0);
        lemma_mul_basics(env(t.var_id));
    } else {
        let nt = LinearTerm { coeff: new_coeff, var_id: t.var_id, scope: merged_scope };
        assert(mid_seq =~= Seq::<LinearTerm>::empty().push(nt));
        lemma_eval_linear_terms_push(Seq::empty(), nt, env);
    }
}

proof fn lemma_insert_new_terms_equiv(
    prefix: Seq<LinearTerm>,
    suffix: Seq<LinearTerm>,
    t: LinearTerm,
    env: spec_fn(u32) -> int,
)
    ensures
        eval_linear_terms(prefix + seq![t] + suffix, env) == eval_linear_terms(prefix + suffix, env)
            + (t.coeff as int) * env(t.var_id),
{
    lemma_eval_linear_terms_concat(prefix, seq![t], env);
    lemma_eval_linear_terms_concat(prefix + seq![t], suffix, env);
    lemma_eval_linear_terms_concat(prefix, suffix, env);
    assert(seq![t] =~= Seq::<LinearTerm>::empty().push(t));
    lemma_eval_linear_terms_push(Seq::empty(), t, env);
}

proof fn lemma_merge_preserves_normalized(
    terms: Seq<LinearTerm>,
    pos: int,
    new_coeff: i64,
    merged_scope: VarScope,
    out: Seq<LinearTerm>,
)
    requires
        terms_normalized(terms),
        0 <= pos < terms.len(),
        out =~= terms.subrange(0, pos) + (if new_coeff == 0 {
            Seq::<LinearTerm>::empty()
        } else {
            seq![LinearTerm { coeff: new_coeff, var_id: terms[pos].var_id, scope: merged_scope }]
        }) + terms.subrange(pos + 1, terms.len() as int),
    ensures
        terms_normalized(out),
{
    let prefix = terms.subrange(0, pos);
    assert forall|i: int| 0 <= i < out.len() implies (#[trigger] out[i]).coeff != 0 by {
        if i < prefix.len() {
            assert(out[i] == terms[i]);
        } else if new_coeff != 0 && i == prefix.len() {
            assert(out[i].coeff == new_coeff);
        } else {
            let off = if new_coeff == 0 {
                i - prefix.len()
            } else {
                i - prefix.len() - 1
            };
            assert(out[i] == terms[pos + 1 + off]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < out.len() implies (#[trigger] out[i]).var_id < (
    #[trigger] out[j]).var_id by {
        let ti = if i < prefix.len() {
            i
        } else if new_coeff != 0 && i == prefix.len() {
            pos
        } else if new_coeff == 0 {
            pos + 1 + (i - prefix.len())
        } else {
            pos + 1 + (i - prefix.len() - 1)
        };
        let tj = if j < prefix.len() {
            j
        } else if new_coeff != 0 && j == prefix.len() {
            pos
        } else if new_coeff == 0 {
            pos + 1 + (j - prefix.len())
        } else {
            pos + 1 + (j - prefix.len() - 1)
        };
        assert(0 <= ti < tj < terms.len());
        assert(out[i].var_id == terms[ti].var_id);
        assert(out[j].var_id == terms[tj].var_id);
    }
}

proof fn lemma_insert_preserves_normalized(
    terms: Seq<LinearTerm>,
    pos: int,
    t: LinearTerm,
    out: Seq<LinearTerm>,
)
    requires
        terms_normalized(terms),
        0 <= pos <= terms.len(),
        t.coeff != 0,
        forall|j: int| 0 <= j < pos ==> (#[trigger] terms[j]).var_id < t.var_id,
        pos < terms.len() ==> t.var_id < terms[pos].var_id,
        out =~= terms.subrange(0, pos) + seq![t] + terms.subrange(pos, terms.len() as int),
    ensures
        terms_normalized(out),
{
    let prefix = terms.subrange(0, pos);
    assert forall|i: int| 0 <= i < out.len() implies (#[trigger] out[i]).coeff != 0 by {
        if i < prefix.len() {
            assert(out[i] == terms[i]);
        } else if i == prefix.len() {
            assert(out[i] == t);
        } else {
            assert(out[i] == terms[pos + (i - prefix.len() - 1)]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < out.len() implies (#[trigger] out[i]).var_id < (
    #[trigger] out[j]).var_id by {
        if i < prefix.len() && j < prefix.len() {
            assert(out[i] == terms[i] && out[j] == terms[j]);
        } else if i < prefix.len() && j == prefix.len() {
            assert(out[i] == terms[i] && out[j] == t);
        } else if i < prefix.len() && j > prefix.len() {
            let tj = pos + (j - prefix.len() - 1);
            assert(out[i] == terms[i] && out[j] == terms[tj]);
        } else if i == prefix.len() && j > prefix.len() {
            let tj = pos + (j - prefix.len() - 1);
            assert(out[i] == t && out[j] == terms[tj]);
            if tj > pos {
                assert(terms[pos].var_id < terms[tj].var_id);
            }
        } else {
            let ti = pos + (i - prefix.len() - 1);
            let tj = pos + (j - prefix.len() - 1);
            assert(out[i] == terms[ti] && out[j] == terms[tj]);
        }
    }
}

fn append_subrange(out: &mut Vec<LinearTerm>, src: &Vec<LinearTerm>, start: usize)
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
        out.push(src[s]);
        proof {
            assert(src@.subrange(start as int, (s + 1) as int) =~= prev_sub.push(src@[s as int]));
            assert(out@ =~= base + src@.subrange(start as int, (s + 1) as int));
        }
        s = s + 1;
    }
}

/// Inserts or merges a single term `t` into a strictly `var_id`-sorted non-zero term vector,
/// returning `None` on `i64` coefficient overflow.
fn insert_or_merge_term(terms: &Vec<LinearTerm>, t: LinearTerm) -> (res: Option<Vec<LinearTerm>>)
    requires
        terms_normalized(terms@),
    ensures
        match res {
            Some(out) => terms_normalized(out@) && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(out@, env) == eval_linear_terms(terms@, env) + (t.coeff as int)
                    * env(t.var_id)),
            None => true,
        },
{
    if t.coeff == 0 {
        let out = dup_terms(terms);
        proof {
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(out@, env) == eval_linear_terms(terms@, env) + (t.coeff as int)
                    * env(t.var_id) by {
                lemma_mul_basics(env(t.var_id));
            }
        }
        return Some(out);
    }
    let mut pos: usize = 0;
    while pos < terms.len() && terms[pos].var_id < t.var_id
        invariant
            0 <= pos <= terms@.len(),
            terms_normalized(terms@),
            forall|j: int| 0 <= j < pos ==> (#[trigger] terms@[j]).var_id < t.var_id,
        decreases terms@.len() - pos,
    {
        pos = pos + 1;
    }

    let mut out: Vec<LinearTerm> = Vec::new();
    let mut k: usize = 0;
    while k < pos
        invariant
            0 <= k <= pos <= terms@.len(),
            out@.len() == k,
            forall|j: int| 0 <= j < k ==> #[trigger] out@[j] == terms@[j],
        decreases pos - k,
    {
        out.push(terms[k]);
        k = k + 1;
    }

    let ghost prefix = terms@.subrange(0, pos as int);
    proof {
        assert(out@ =~= prefix);
    }

    if pos < terms.len() && terms[pos].var_id == t.var_id {
        let old_term = terms[pos];
        let new_coeff = match old_term.coeff.checked_add(t.coeff) {
            Some(v) => v,
            None => return None,
        };
        let merged_scope = combine_var_scope(old_term.scope, t.scope);
        let ghost mid_seq: Seq<LinearTerm> = if new_coeff == 0 {
            Seq::empty()
        } else {
            seq![LinearTerm { coeff: new_coeff, var_id: t.var_id, scope: merged_scope }]
        };
        if new_coeff != 0 {
            out.push(LinearTerm { coeff: new_coeff, var_id: t.var_id, scope: merged_scope });
        }
        proof {
            assert(out@ =~= prefix + mid_seq);
        }
        append_subrange(&mut out, terms, pos + 1);
        let ghost suffix = terms@.subrange((pos + 1) as int, terms@.len() as int);
        proof {
            assert(out@ =~= prefix + mid_seq + suffix);
            assert(terms@ =~= prefix + seq![old_term] + suffix);
            lemma_merge_preserves_normalized(terms@, pos as int, new_coeff, merged_scope, out@);
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(out@, env) == eval_linear_terms(terms@, env) + (t.coeff as int)
                    * env(t.var_id) by {
                lemma_insert_merge_terms_equiv(
                    prefix,
                    old_term,
                    mid_seq,
                    suffix,
                    t,
                    new_coeff,
                    merged_scope,
                    env,
                );
            }
        }
        Some(out)
    } else {
        out.push(t);
        proof {
            assert(out@ =~= prefix + seq![t]);
        }
        append_subrange(&mut out, terms, pos);
        let ghost suffix = terms@.subrange(pos as int, terms@.len() as int);
        proof {
            assert(out@ =~= prefix + seq![t] + suffix);
            assert(terms@ =~= prefix + suffix);
            lemma_insert_preserves_normalized(terms@, pos as int, t, out@);
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(out@, env) == eval_linear_terms(terms@, env) + (t.coeff as int)
                    * env(t.var_id) by {
                lemma_insert_new_terms_equiv(prefix, suffix, t, env);
            }
        }
        Some(out)
    }
}

/// Normalizes a `LinearExpr` by merging duplicate `var_id` terms in ascending `var_id` order and
/// dropping zero-coefficient terms, returning `None` if merging overflows `i64`.
pub fn expr_normalize(e: &LinearExpr) -> (res: Option<LinearExpr>)
    ensures
        match res {
            Some(r) => terms_normalized(r.terms@) && r.constant == e.constant && (forall|
                env: spec_fn(u32) -> int,
            | #[trigger]
                eval_linear_expr(r, env) == eval_linear_expr(*e, env)),
            None => true,
        },
{
    let mut out: Vec<LinearTerm> = Vec::new();
    let mut i: usize = 0;
    while i < e.terms.len()
        invariant
            0 <= i <= e.terms@.len(),
            terms_normalized(out@),
            forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(out@, env) == eval_linear_terms(
                    e.terms@.subrange(0, i as int),
                    env,
                ),
        decreases e.terms@.len() - i,
    {
        let t = e.terms[i];
        let next = match insert_or_merge_term(&out, t) {
            Some(v) => v,
            None => return None,
        };
        proof {
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(next@, env) == eval_linear_terms(
                    e.terms@.subrange(0, (i + 1) as int),
                    env,
                ) by {
                assert(e.terms@.subrange(0, (i + 1) as int) =~= e.terms@.subrange(0, i as int).push(
                    t,
                ));
                lemma_eval_linear_terms_push(e.terms@.subrange(0, i as int), t, env);
                assert(eval_linear_terms(out@, env) == eval_linear_terms(
                    e.terms@.subrange(0, i as int),
                    env,
                ));
            }
        }
        out = next;
        i = i + 1;
    }
    let res = LinearExpr { terms: out, constant: e.constant };
    proof {
        assert(e.terms@.subrange(0, e.terms@.len() as int) =~= e.terms@);
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(res, env) == eval_linear_expr(*e, env) by {
            assert(eval_linear_terms(res.terms@, env) == eval_linear_terms(e.terms@, env));
        }
    }
    Some(res)
}

/// Checked addition of two `LinearExpr`s with canonical normalization (`None` on `i64` overflow).
pub fn expr_add_checked(a: &LinearExpr, b: &LinearExpr) -> (res: Option<LinearExpr>)
    ensures
        match res {
            Some(r) => terms_normalized(r.terms@) && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(r, env) == eval_linear_expr(*a, env) + eval_linear_expr(*b, env)),
            None => true,
        },
{
    let constant = match a.constant.checked_add(b.constant) {
        Some(c) => c,
        None => return None,
    };
    let mut terms = dup_terms(&a.terms);
    let mut i: usize = 0;
    while i < b.terms.len()
        invariant
            0 <= i <= b.terms@.len(),
            terms@ =~= a.terms@ + b.terms@.subrange(0, i as int),
        decreases b.terms@.len() - i,
    {
        let ghost prev = b.terms@.subrange(0, i as int);
        terms.push(b.terms[i]);
        proof {
            assert(b.terms@.subrange(0, (i + 1) as int) =~= prev.push(b.terms@[i as int]));
            assert(terms@ =~= a.terms@ + b.terms@.subrange(0, (i + 1) as int));
        }
        i = i + 1;
    }
    let combined = LinearExpr { terms, constant };
    let norm = match expr_normalize(&combined) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert(b.terms@.subrange(0, b.terms@.len() as int) =~= b.terms@);
        assert(combined.terms@ =~= a.terms@ + b.terms@);
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(norm, env) == eval_linear_expr(*a, env) + eval_linear_expr(
                *b,
                env,
            ) by {
            assert(eval_linear_expr(norm, env) == eval_linear_expr(combined, env));
            lemma_eval_linear_terms_concat(a.terms@, b.terms@, env);
        }
    }
    Some(norm)
}

/// Checked subtraction `a - b` of two `LinearExpr`s with canonical normalization (`None` on `i64` overflow).
pub fn expr_sub_checked(a: &LinearExpr, b: &LinearExpr) -> (res: Option<LinearExpr>)
    ensures
        match res {
            Some(r) => terms_normalized(r.terms@) && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(r, env) == eval_linear_expr(*a, env) - eval_linear_expr(*b, env)),
            None => true,
        },
{
    let constant = match a.constant.checked_sub(b.constant) {
        Some(c) => c,
        None => return None,
    };
    let mut neg_b: Vec<LinearTerm> = Vec::new();
    let mut i: usize = 0;
    while i < b.terms.len()
        invariant
            0 <= i <= b.terms@.len(),
            neg_b@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] neg_b@[j]).var_id == b.terms@[j].var_id && (
                neg_b@[j].coeff as int) == (b.terms@[j].coeff as int) * (-1int),
        decreases b.terms@.len() - i,
    {
        let t = b.terms[i];
        if t.coeff == i64::MIN {
            return None;
        }
        let nc = -t.coeff;
        neg_b.push(LinearTerm { coeff: nc, var_id: t.var_id, scope: t.scope });
        i = i + 1;
    }
    let mut terms = dup_terms(&a.terms);
    let mut k: usize = 0;
    while k < neg_b.len()
        invariant
            0 <= k <= neg_b@.len(),
            terms@ =~= a.terms@ + neg_b@.subrange(0, k as int),
        decreases neg_b@.len() - k,
    {
        let ghost prev = neg_b@.subrange(0, k as int);
        terms.push(neg_b[k]);
        proof {
            assert(neg_b@.subrange(0, (k + 1) as int) =~= prev.push(neg_b@[k as int]));
            assert(terms@ =~= a.terms@ + neg_b@.subrange(0, (k + 1) as int));
        }
        k = k + 1;
    }
    let combined = LinearExpr { terms, constant };
    let norm = match expr_normalize(&combined) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert(neg_b@.subrange(0, neg_b@.len() as int) =~= neg_b@);
        assert(combined.terms@ =~= a.terms@ + neg_b@);
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(norm, env) == eval_linear_expr(*a, env) - eval_linear_expr(
                *b,
                env,
            ) by {
            assert(eval_linear_expr(norm, env) == eval_linear_expr(combined, env));
            lemma_eval_linear_terms_concat(a.terms@, neg_b@, env);
            lemma_eval_linear_terms_scale(b.terms@, neg_b@, -1int, env);
        }
    }
    Some(norm)
}

/// Checked scalar multiplication `e * factor` with canonical normalization (`None` on `i64` overflow).
pub fn expr_scale_checked(e: &LinearExpr, factor: i64) -> (res: Option<LinearExpr>)
    ensures
        match res {
            Some(r) => terms_normalized(r.terms@) && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(r, env) == eval_linear_expr(*e, env) * (factor as int)),
            None => true,
        },
{
    if factor == 0 {
        let zero = LinearExpr { terms: Vec::new(), constant: 0 };
        proof {
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(zero, env) == eval_linear_expr(*e, env) * 0int by {
                lemma_mul_basics(eval_linear_expr(*e, env));
            }
        }
        return Some(zero);
    }
    let constant = match e.constant.checked_mul(factor) {
        Some(c) => c,
        None => return None,
    };
    let mut scaled_terms: Vec<LinearTerm> = Vec::new();
    let mut i: usize = 0;
    while i < e.terms.len()
        invariant
            0 <= i <= e.terms@.len(),
            scaled_terms@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] scaled_terms@[j]).var_id == e.terms@[j].var_id && (
                scaled_terms@[j].coeff as int) == (e.terms@[j].coeff as int) * (factor as int),
        decreases e.terms@.len() - i,
    {
        let t = e.terms[i];
        let sc = match t.coeff.checked_mul(factor) {
            Some(v) => v,
            None => return None,
        };
        scaled_terms.push(LinearTerm { coeff: sc, var_id: t.var_id, scope: t.scope });
        i = i + 1;
    }
    let unnorm = LinearExpr { terms: scaled_terms, constant };
    let norm = match expr_normalize(&unnorm) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(norm, env) == eval_linear_expr(*e, env) * (factor as int) by {
            assert(eval_linear_expr(norm, env) == eval_linear_expr(unnorm, env));
            lemma_eval_linear_terms_scale(e.terms@, unnorm.terms@, factor as int, env);
            lemma_mul_is_distributive_add_other_way(
                factor as int,
                e.constant as int,
                eval_linear_terms(e.terms@, env),
            );
        }
    }
    Some(norm)
}

/// Checked exact division of `x` by `divisor != 0` (`q * divisor == x`).
pub(crate) fn checked_exact_div_i64(x: i64, divisor: i64) -> (res: Option<i64>)
    ensures
        match res {
            Some(q) => divisor != 0 && (q as int) * (divisor as int) == (x as int),
            None => true,
        },
{
    if divisor == 0 || (x == i64::MIN && divisor == -1) {
        return None;
    }
    let q = match x.checked_div(divisor) {
        Some(v) => v,
        None => return None,
    };
    match q.checked_mul(divisor) {
        Some(prod) if prod == x => Some(q),
        _ => None,
    }
}

/// Checked exact division of every coefficient and the constant of `e` by `divisor != 0`.
pub fn expr_div_exact_checked(e: &LinearExpr, divisor: i64) -> (res: Option<LinearExpr>)
    ensures
        match res {
            Some(r) => divisor != 0 && (forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(r, env) * (divisor as int) == eval_linear_expr(*e, env)),
            None => true,
        },
{
    let quot_c = match checked_exact_div_i64(e.constant, divisor) {
        Some(v) => v,
        None => return None,
    };
    let mut terms: Vec<LinearTerm> = Vec::new();
    let mut i: usize = 0;
    while i < e.terms.len()
        invariant
            divisor != 0,
            0 <= i <= e.terms@.len(),
            terms@.len() == i,
            forall|j: int|
                0 <= j < i ==> (#[trigger] terms@[j]).var_id == e.terms@[j].var_id && (
                terms@[j].coeff as int) * (divisor as int) == (e.terms@[j].coeff as int),
        decreases e.terms@.len() - i,
    {
        let t = e.terms[i];
        let quot_t = match checked_exact_div_i64(t.coeff, divisor) {
            Some(v) => v,
            None => return None,
        };
        terms.push(LinearTerm { coeff: quot_t, var_id: t.var_id, scope: t.scope });
        i = i + 1;
    }
    let res = LinearExpr { terms, constant: quot_c };
    proof {
        assert forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(res, env) * (divisor as int) == eval_linear_expr(*e, env) by {
            assert forall|j: int| 0 <= j < res.terms@.len() implies (#[trigger] e.terms@[j]).var_id
                == res.terms@[j].var_id && (e.terms@[j].coeff as int) == (
            res.terms@[j].coeff as int) * (divisor as int) by {
                assert(res.terms@[j].var_id == e.terms@[j].var_id);
            }
            lemma_eval_linear_terms_scale(res.terms@, e.terms@, divisor as int, env);
            lemma_mul_is_distributive_add_other_way(
                divisor as int,
                quot_c as int,
                eval_linear_terms(res.terms@, env),
            );
        }
    }
    Some(res)
}

/// Static interval bound `[lo, hi]` for a symbolic variable `var_id`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct VarIntervalBound {
    pub var_id: u32,
    pub scope: VarScope,
    pub lo: i64,
    pub hi: i64,
}

/// Partial static lower/upper bound for a symbolic variable `var_id`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct VarPartialBound {
    pub var_id: u32,
    pub scope: VarScope,
    pub lo: Option<i64>,
    pub hi: Option<i64>,
}

/// Valuation `env` satisfies every closed interval bound in `var_bounds`.
pub open spec fn vars_within_bounds(
    env: spec_fn(u32) -> int,
    var_bounds: Seq<VarIntervalBound>,
) -> bool {
    forall|k: int|
        0 <= k < var_bounds.len() ==> (var_bounds[k].lo as int) <= env(
            (#[trigger] var_bounds[k]).var_id,
        ) && env(var_bounds[k].var_id) <= (var_bounds[k].hi as int)
}

/// Valuation `env` satisfies every present lower/upper bound in `var_bounds`.
pub open spec fn vars_within_partial_bounds(
    env: spec_fn(u32) -> int,
    var_bounds: Seq<VarPartialBound>,
) -> bool {
    forall|k: int|
        0 <= k < var_bounds.len() ==> (match (#[trigger] var_bounds[k]).lo {
            Some(lo) => (lo as int) <= env(var_bounds[k].var_id),
            None => true,
        }) && (match var_bounds[k].hi {
            Some(hi) => env(var_bounds[k].var_id) <= (hi as int),
            None => true,
        })
}

proof fn lemma_mul_interval_bounds(c: int, lo: int, hi: int, x: int)
    requires
        lo <= x <= hi,
    ensures
        c >= 0 ==> c * lo <= c * x && c * x <= c * hi,
        c < 0 ==> c * hi <= c * x && c * x <= c * lo,
{
    if c >= 0 {
        lemma_mul_inequality(lo, x, c);
        lemma_mul_inequality(x, hi, c);
        lemma_mul_is_commutative(lo, c);
        lemma_mul_is_commutative(x, c);
        lemma_mul_is_commutative(hi, c);
    } else {
        let nc = -c;
        lemma_mul_inequality(lo, x, nc);
        lemma_mul_inequality(x, hi, nc);
        lemma_mul_is_commutative(lo, nc);
        lemma_mul_is_commutative(x, nc);
        lemma_mul_is_commutative(hi, nc);
        lemma_mul_is_distributive_add_other_way(lo, c, nc);
        lemma_mul_is_distributive_add_other_way(x, c, nc);
        lemma_mul_is_distributive_add_other_way(hi, c, nc);
        lemma_mul_basics(lo);
        lemma_mul_basics(x);
        lemma_mul_basics(hi);
    }
}

proof fn lemma_mul_one_sided_bounds(c: int, b: int, x: int)
    ensures
        c >= 0 && b <= x ==> c * b <= c * x,
        c >= 0 && x <= b ==> c * x <= c * b,
        c < 0 && x <= b ==> c * b <= c * x,
        c < 0 && b <= x ==> c * x <= c * b,
{
    if c >= 0 {
        if b <= x {
            lemma_mul_inequality(b, x, c);
            lemma_mul_is_commutative(b, c);
            lemma_mul_is_commutative(x, c);
        }
        if x <= b {
            lemma_mul_inequality(x, b, c);
            lemma_mul_is_commutative(x, c);
            lemma_mul_is_commutative(b, c);
        }
    } else {
        let nc = -c;
        if x <= b {
            lemma_mul_inequality(x, b, nc);
            lemma_mul_is_commutative(x, nc);
            lemma_mul_is_commutative(b, nc);
            lemma_mul_is_distributive_add_other_way(x, c, nc);
            lemma_mul_is_distributive_add_other_way(b, c, nc);
            lemma_mul_basics(x);
            lemma_mul_basics(b);
        }
        if b <= x {
            lemma_mul_inequality(b, x, nc);
            lemma_mul_is_commutative(b, nc);
            lemma_mul_is_commutative(x, nc);
            lemma_mul_is_distributive_add_other_way(b, c, nc);
            lemma_mul_is_distributive_add_other_way(x, c, nc);
            lemma_mul_basics(b);
            lemma_mul_basics(x);
        }
    }
}

spec fn spec_interval_term_lo(t: LinearTerm, var_bounds: Seq<VarIntervalBound>, idx: int) -> int {
    if t.coeff == 0 {
        0
    } else if t.coeff > 0 {
        (t.coeff as int) * (var_bounds[idx].lo as int)
    } else {
        (t.coeff as int) * (var_bounds[idx].hi as int)
    }
}

spec fn spec_interval_term_hi(t: LinearTerm, var_bounds: Seq<VarIntervalBound>, idx: int) -> int {
    if t.coeff == 0 {
        0
    } else if t.coeff > 0 {
        (t.coeff as int) * (var_bounds[idx].hi as int)
    } else {
        (t.coeff as int) * (var_bounds[idx].lo as int)
    }
}

spec fn spec_interval_sum_lo(
    terms: Seq<LinearTerm>,
    var_bounds: Seq<VarIntervalBound>,
    matched: Seq<int>,
) -> int
    decreases terms.len(),
{
    if terms.len() == 0 {
        0
    } else {
        let last = terms.len() - 1;
        spec_interval_sum_lo(terms.subrange(0, last), var_bounds, matched.subrange(0, last))
            + spec_interval_term_lo(terms[last], var_bounds, matched[last])
    }
}

spec fn spec_interval_sum_hi(
    terms: Seq<LinearTerm>,
    var_bounds: Seq<VarIntervalBound>,
    matched: Seq<int>,
) -> int
    decreases terms.len(),
{
    if terms.len() == 0 {
        0
    } else {
        let last = terms.len() - 1;
        spec_interval_sum_hi(terms.subrange(0, last), var_bounds, matched.subrange(0, last))
            + spec_interval_term_hi(terms[last], var_bounds, matched[last])
    }
}

proof fn lemma_interval_sum_sound(
    terms: Seq<LinearTerm>,
    var_bounds: Seq<VarIntervalBound>,
    matched: Seq<int>,
    env: spec_fn(u32) -> int,
)
    requires
        terms.len() == matched.len(),
        vars_within_bounds(env, var_bounds),
        forall|i: int|
            0 <= i < terms.len() && (#[trigger] terms[i]).coeff != 0 ==> 0 <= matched[i]
                < var_bounds.len() && var_bounds[matched[i]].var_id == terms[i].var_id,
    ensures
        spec_interval_sum_lo(terms, var_bounds, matched) <= eval_linear_terms(terms, env),
        eval_linear_terms(terms, env) <= spec_interval_sum_hi(terms, var_bounds, matched),
    decreases terms.len(),
{
    if terms.len() > 0 {
        let last = terms.len() - 1;
        let tp = terms.subrange(0, last);
        let mp = matched.subrange(0, last);
        assert forall|i: int| 0 <= i < tp.len() && (#[trigger] tp[i]).coeff != 0 implies 0 <= mp[i]
            < var_bounds.len() && var_bounds[mp[i]].var_id == tp[i].var_id by {
            assert(tp[i] == terms[i]);
            assert(mp[i] == matched[i]);
        }
        lemma_interval_sum_sound(tp, var_bounds, mp, env);
        let t = terms[last];
        if t.coeff == 0 {
            lemma_mul_basics(env(t.var_id));
        } else {
            let idx = matched[last];
            assert(0 <= idx < var_bounds.len());
            assert(var_bounds[idx].var_id == t.var_id);
            let b = var_bounds[idx];
            assert((b.lo as int) <= env(t.var_id) && env(t.var_id) <= (b.hi as int));
            lemma_mul_interval_bounds(t.coeff as int, b.lo as int, b.hi as int, env(t.var_id));
        }
    }
}

/// Computes sound static closed interval bounds `(lo, hi)` for `e` over `var_bounds`.
pub fn expr_interval_bounds(e: &LinearExpr, var_bounds: &Vec<VarIntervalBound>) -> (res: Option<
    (i64, i64),
>)
    ensures
        match res {
            Some((lo, hi)) => lo <= hi && (forall|env: spec_fn(u32) -> int|
                vars_within_bounds(env, var_bounds@) ==> (lo as int) <= #[trigger] eval_linear_expr(
                    *e,
                    env,
                ) && eval_linear_expr(*e, env) <= (hi as int)),
            None => true,
        },
{
    let mut lo: i64 = e.constant;
    let mut hi: i64 = e.constant;
    let ghost mut matched: Seq<int> = Seq::empty();
    let mut i: usize = 0;
    while i < e.terms.len()
        invariant
            0 <= i <= e.terms@.len(),
            matched.len() == i,
            lo <= hi,
            (lo as int) == (e.constant as int) + spec_interval_sum_lo(
                e.terms@.subrange(0, i as int),
                var_bounds@,
                matched,
            ),
            (hi as int) == (e.constant as int) + spec_interval_sum_hi(
                e.terms@.subrange(0, i as int),
                var_bounds@,
                matched,
            ),
            forall|j: int|
                0 <= j < i && (#[trigger] e.terms@[j]).coeff != 0 ==> 0 <= matched[j]
                    < var_bounds@.len() && var_bounds@[matched[j]].var_id == e.terms@[j].var_id,
        decreases e.terms@.len() - i,
    {
        let t = e.terms[i];
        let ghost prev_terms = e.terms@.subrange(0, i as int);
        let ghost next_terms = e.terms@.subrange(0, (i + 1) as int);
        if t.coeff == 0 {
            proof {
                let next_matched = matched.push(0int);
                assert(next_terms.subrange(0, i as int) =~= prev_terms);
                assert(next_matched.subrange(0, i as int) =~= matched);
                matched = next_matched;
            }
            i = i + 1;
            continue;
        }
        let mut found: Option<usize> = None;
        let mut k: usize = 0;
        while k < var_bounds.len()
            invariant
                0 <= k <= var_bounds@.len(),
                match found {
                    Some(idx) => 0 <= idx < var_bounds@.len() && var_bounds@[idx as int].var_id
                        == t.var_id,
                    None => true,
                },
            decreases var_bounds@.len() - k,
        {
            if var_bounds[k].var_id == t.var_id {
                found = Some(k);
                break;
            }
            k = k + 1;
        }
        let idx = match found {
            Some(v) => v,
            None => return None,
        };
        let b = var_bounds[idx];
        if b.lo > b.hi {
            return None;
        }
        let term_lo = if t.coeff > 0 {
            match t.coeff.checked_mul(b.lo) {
                Some(v) => v,
                None => return None,
            }
        } else {
            match t.coeff.checked_mul(b.hi) {
                Some(v) => v,
                None => return None,
            }
        };
        let term_hi = if t.coeff > 0 {
            match t.coeff.checked_mul(b.hi) {
                Some(v) => v,
                None => return None,
            }
        } else {
            match t.coeff.checked_mul(b.lo) {
                Some(v) => v,
                None => return None,
            }
        };
        proof {
            lemma_mul_interval_bounds(t.coeff as int, b.lo as int, b.hi as int, b.lo as int);
            assert(term_lo <= term_hi);
        }
        lo =
        match lo.checked_add(term_lo) {
            Some(v) => v,
            None => return None,
        };
        hi =
        match hi.checked_add(term_hi) {
            Some(v) => v,
            None => return None,
        };
        proof {
            let next_matched = matched.push(idx as int);
            assert(next_terms.subrange(0, i as int) =~= prev_terms);
            assert(next_matched.subrange(0, i as int) =~= matched);
            assert(next_terms[i as int] == t);
            assert(next_matched[i as int] == idx as int);
            matched = next_matched;
        }
        i = i + 1;
    }
    proof {
        assert(e.terms@.subrange(0, e.terms@.len() as int) =~= e.terms@);
        assert forall|env: spec_fn(u32) -> int| vars_within_bounds(env, var_bounds@) implies (
        lo as int) <= #[trigger] eval_linear_expr(*e, env) && eval_linear_expr(*e, env) <= (
        hi as int) by {
            lemma_interval_sum_sound(e.terms@, var_bounds@, matched, env);
        }
    }
    Some((lo, hi))
}

spec fn spec_partial_term_bound(
    t: LinearTerm,
    var_bounds: Seq<VarPartialBound>,
    idx: int,
    is_upper: bool,
) -> int {
    if t.coeff == 0 {
        0
    } else if (t.coeff > 0) != is_upper {
        match var_bounds[idx].lo {
            Some(v) => (t.coeff as int) * (v as int),
            None => 0,
        }
    } else {
        match var_bounds[idx].hi {
            Some(v) => (t.coeff as int) * (v as int),
            None => 0,
        }
    }
}

spec fn spec_partial_sum_bound(
    terms: Seq<LinearTerm>,
    var_bounds: Seq<VarPartialBound>,
    matched: Seq<int>,
    is_upper: bool,
) -> int
    decreases terms.len(),
{
    if terms.len() == 0 {
        0
    } else {
        let last = terms.len() - 1;
        spec_partial_sum_bound(
            terms.subrange(0, last),
            var_bounds,
            matched.subrange(0, last),
            is_upper,
        ) + spec_partial_term_bound(terms[last], var_bounds, matched[last], is_upper)
    }
}

proof fn lemma_partial_sum_sound(
    terms: Seq<LinearTerm>,
    var_bounds: Seq<VarPartialBound>,
    matched: Seq<int>,
    is_upper: bool,
    env: spec_fn(u32) -> int,
)
    requires
        terms.len() == matched.len(),
        vars_within_partial_bounds(env, var_bounds),
        forall|i: int|
            0 <= i < terms.len() && (#[trigger] terms[i]).coeff != 0 ==> 0 <= matched[i]
                < var_bounds.len() && var_bounds[matched[i]].var_id == terms[i].var_id && (if (
            terms[i].coeff > 0) != is_upper {
                var_bounds[matched[i]].lo is Some
            } else {
                var_bounds[matched[i]].hi is Some
            }),
    ensures
        !is_upper ==> spec_partial_sum_bound(terms, var_bounds, matched, false)
            <= eval_linear_terms(terms, env),
        is_upper ==> eval_linear_terms(terms, env) <= spec_partial_sum_bound(
            terms,
            var_bounds,
            matched,
            true,
        ),
    decreases terms.len(),
{
    if terms.len() > 0 {
        let last = terms.len() - 1;
        let tp = terms.subrange(0, last);
        let mp = matched.subrange(0, last);
        assert forall|i: int| 0 <= i < tp.len() && (#[trigger] tp[i]).coeff != 0 implies 0 <= mp[i]
            < var_bounds.len() && var_bounds[mp[i]].var_id == tp[i].var_id && (if (tp[i].coeff > 0)
            != is_upper {
            var_bounds[mp[i]].lo is Some
        } else {
            var_bounds[mp[i]].hi is Some
        }) by {
            assert(tp[i] == terms[i]);
            assert(mp[i] == matched[i]);
        }
        lemma_partial_sum_sound(tp, var_bounds, mp, is_upper, env);
        let t = terms[last];
        if t.coeff == 0 {
            lemma_mul_basics(env(t.var_id));
        } else {
            let b = var_bounds[matched[last]];
            if (t.coeff > 0) != is_upper {
                let lo_v = match b.lo {
                    Some(v) => v,
                    None => 0i64,
                };
                assert((lo_v as int) <= env(t.var_id));
                lemma_mul_one_sided_bounds(t.coeff as int, lo_v as int, env(t.var_id));
            } else {
                let hi_v = match b.hi {
                    Some(v) => v,
                    None => 0i64,
                };
                assert(env(t.var_id) <= (hi_v as int));
                lemma_mul_one_sided_bounds(t.coeff as int, hi_v as int, env(t.var_id));
            }
        }
    }
}

/// Computes a sound static one-sided lower (`is_upper == false`) or upper (`is_upper == true`)
/// bound for `e` over partial variable bounds `var_bounds`.
pub fn expr_partial_bound(
    e: &LinearExpr,
    var_bounds: &Vec<VarPartialBound>,
    is_upper: bool,
) -> (res: Option<i64>)
    ensures
        match res {
            Some(bound) => forall|env: spec_fn(u32) -> int|
                vars_within_partial_bounds(env, var_bounds@) ==> (if is_upper {
                    #[trigger] eval_linear_expr(*e, env) <= (bound as int)
                } else {
                    (bound as int) <= #[trigger] eval_linear_expr(*e, env)
                }),
            None => true,
        },
{
    let mut acc: i64 = e.constant;
    let ghost mut matched: Seq<int> = Seq::empty();
    let mut i: usize = 0;
    while i < e.terms.len()
        invariant
            0 <= i <= e.terms@.len(),
            matched.len() == i,
            (acc as int) == (e.constant as int) + spec_partial_sum_bound(
                e.terms@.subrange(0, i as int),
                var_bounds@,
                matched,
                is_upper,
            ),
            forall|j: int|
                0 <= j < i && (#[trigger] e.terms@[j]).coeff != 0 ==> 0 <= matched[j]
                    < var_bounds@.len() && var_bounds@[matched[j]].var_id == e.terms@[j].var_id && (
                if (e.terms@[j].coeff > 0) != is_upper {
                    var_bounds@[matched[j]].lo is Some
                } else {
                    var_bounds@[matched[j]].hi is Some
                }),
        decreases e.terms@.len() - i,
    {
        let t = e.terms[i];
        let ghost prev_terms = e.terms@.subrange(0, i as int);
        let ghost next_terms = e.terms@.subrange(0, (i + 1) as int);
        if t.coeff == 0 {
            proof {
                let next_matched = matched.push(0int);
                assert(next_terms.subrange(0, i as int) =~= prev_terms);
                assert(next_matched.subrange(0, i as int) =~= matched);
                matched = next_matched;
            }
            i = i + 1;
            continue;
        }
        let mut found: Option<usize> = None;
        let mut k: usize = 0;
        while k < var_bounds.len()
            invariant
                0 <= k <= var_bounds@.len(),
                match found {
                    Some(idx) => 0 <= idx < var_bounds@.len() && var_bounds@[idx as int].var_id
                        == t.var_id,
                    None => true,
                },
            decreases var_bounds@.len() - k,
        {
            if var_bounds[k].var_id == t.var_id {
                found = Some(k);
                break;
            }
            k = k + 1;
        }
        let idx = match found {
            Some(v) => v,
            None => return None,
        };
        let b = var_bounds[idx];
        let need_lo = (t.coeff > 0) != is_upper;
        let bound_v = if need_lo {
            match b.lo {
                Some(v) => v,
                None => return None,
            }
        } else {
            match b.hi {
                Some(v) => v,
                None => return None,
            }
        };
        let term_b = match t.coeff.checked_mul(bound_v) {
            Some(v) => v,
            None => return None,
        };
        acc =
        match acc.checked_add(term_b) {
            Some(v) => v,
            None => return None,
        };
        proof {
            let next_matched = matched.push(idx as int);
            assert(next_terms.subrange(0, i as int) =~= prev_terms);
            assert(next_matched.subrange(0, i as int) =~= matched);
            assert(next_terms[i as int] == t);
            assert(next_matched[i as int] == idx as int);
            matched = next_matched;
        }
        i = i + 1;
    }
    proof {
        assert(e.terms@.subrange(0, e.terms@.len() as int) =~= e.terms@);
        assert forall|env: spec_fn(u32) -> int|
            vars_within_partial_bounds(env, var_bounds@) implies (if is_upper {
            #[trigger] eval_linear_expr(*e, env) <= (acc as int)
        } else {
            (acc as int) <= #[trigger] eval_linear_expr(*e, env)
        }) by {
            lemma_partial_sum_sound(e.terms@, var_bounds@, matched, is_upper, env);
        }
    }
    Some(acc)
}

/// Computes `2^k` as `u128` using integer multiplication (zero bit-vector shifts).
pub(crate) fn pow2_u128_exec(k: u32) -> (p: u128)
    requires
        k <= 127,
    ensures
        p as nat == pow2(k as nat),
        p > 0,
{
    let mut p: u128 = 1;
    let mut i: u32 = 0;
    proof {
        lemma2_to64();
        assert(pow2(0) == 1);
    }
    while i < k
        invariant
            0 <= i <= k <= 127,
            p as nat == pow2(i as nat),
            p > 0,
        decreases k - i,
    {
        proof {
            lemma2_to64();
            lemma_pow2_unfold((i + 1) as nat);
            if i + 1 < 127 {
                lemma_pow2_strictly_increases((i + 1) as nat, 127nat);
            }
            assert(pow2(127) <= u128::MAX as nat) by {
                lemma_pow2_unfold(64);
                assert(pow2(64) == 0x1_0000_0000_0000_0000nat);
                assert(pow2(63) == 0x8000_0000_0000_0000nat);
                vstd::arithmetic::power2::lemma_pow2_adds(64, 63);
            }
        }
        p = p * 2;
        i = i + 1;
    }
    p
}

/// Named predicate witnessing exact Granlund-Montgomery unsigned division at dividend `x`.
pub open spec fn magic_div_u32_exact_at(magic: nat, shift: nat, divisor: nat, x: nat) -> bool {
    (x * magic) / pow2(32 + shift) == x / divisor
}

/// Named predicate witnessing exact Granlund-Montgomery signed division at non-negative dividend `x`.
pub open spec fn magic_div_s32_exact_at(magic: int, shift: nat, divisor: int, x: int) -> bool {
    0 <= x * magic && (x * magic) / (pow2(32 + shift) as int) == x / divisor
}

proof fn lemma_magic_div_u32_at_x(m: nat, p: nat, d: nat, max_x: nat, x: nat)
    requires
        d > 0,
        p > 0,
        m * d >= p,
        (m * d - p) * max_x < p,
        x <= max_x,
    ensures
        (x * m) / p == x / d,
{
    let err: int = (m * d) as int - (p as int);
    assert(err >= 0);
    lemma_fundamental_div_mod(x as int, d as int);
    let q: int = (x as int) / (d as int);
    let r: int = (x as int) % (d as int);
    assert(0 <= q && 0 <= r < (d as int));
    assert((x as int) == (d as int) * q + r);

    // Show `d * (x * m) == q * (d * p) + (r * p + x * err)`.
    lemma_mul_is_commutative(m as int, d as int);
    lemma_mul_is_associative(d as int, x as int, m as int);
    lemma_mul_is_commutative(d as int, x as int);
    lemma_mul_is_associative(x as int, d as int, m as int);
    assert((d as int) * ((x as int) * (m as int)) == (x as int) * ((m as int) * (d as int)));

    assert((m as int) * (d as int) == (p as int) + err);
    lemma_mul_is_distributive_add(x as int, p as int, err);
    assert((x as int) * ((m as int) * (d as int)) == (x as int) * (p as int) + (x as int) * err);

    lemma_mul_is_distributive_add_other_way(p as int, (d as int) * q, r);
    assert((x as int) * (p as int) == ((d as int) * q) * (p as int) + r * (p as int));
    lemma_mul_is_associative(d as int, q, p as int);
    assert(((d as int) * q) * (p as int) == (d as int) * (q * (p as int)));

    let rem: int = r * (p as int) + (x as int) * err;
    assert((d as int) * ((x as int) * (m as int)) == (d as int) * (q * (p as int)) + rem);

    // Bound `0 <= rem < d * p`.
    lemma_mul_inequality(0, r, p as int);
    lemma_mul_inequality(0, x as int, err);
    assert(0 <= rem);

    lemma_mul_inequality(r, (d as int) - 1, p as int);
    lemma_mul_is_distributive_sub_other_way(p as int, d as int, 1);
    assert(r * (p as int) <= (d as int) * (p as int) - (p as int));

    lemma_mul_inequality(x as int, max_x as int, err);
    lemma_mul_is_commutative(max_x as int, err);
    assert((x as int) * err < (p as int));
    assert(rem < (d as int) * (p as int));

    // Deduce `q * p <= x * m < (q + 1) * p`.
    if (x as int) * (m as int) < q * (p as int) {
        lemma_mul_inequality((x as int) * (m as int), q * (p as int) - 1, d as int);
        lemma_mul_is_commutative((x as int) * (m as int), d as int);
        lemma_mul_is_commutative(q * (p as int) - 1, d as int);
        lemma_mul_is_distributive_sub_other_way(d as int, q * (p as int), 1);
        lemma_mul_is_commutative(d as int, q * (p as int));
        assert(false);
    }
    lemma_mul_is_distributive_add_other_way(p as int, q, 1);
    lemma_mul_is_distributive_add(d as int, q * (p as int), p as int);
    if (x as int) * (m as int) >= (q + 1) * (p as int) {
        lemma_mul_inequality((q + 1) * (p as int), (x as int) * (m as int), d as int);
        lemma_mul_is_commutative((q + 1) * (p as int), d as int);
        lemma_mul_is_commutative((x as int) * (m as int), d as int);
        assert((d as int) * ((x as int) * (m as int)) >= (d as int) * (q * (p as int)) + (d as int)
            * (p as int));
        assert(false);
    }
    let xm_rem: int = (x as int) * (m as int) - (p as int) * q;
    lemma_mul_is_commutative(p as int, q);
    assert(0 <= xm_rem < (p as int));
    lemma_fundamental_div_mod_converse((x as int) * (m as int), p as int, q, xm_rem);
}

/// Verified Granlund-Montgomery unsigned 32-bit magic-division certifier.
/// Certifies that for all `x <= max_dividend`, `(x * magic) / 2^(32 + shift) == x / divisor`.
pub fn verify_magic_div_u32(magic: u64, shift: u32, divisor: u64, max_dividend: u64) -> (ok: bool)
    ensures
        ok ==> divisor >= 2 && shift < 32 && (forall|x: nat|
            x <= max_dividend as nat ==> #[trigger] magic_div_u32_exact_at(
                magic as nat,
                shift as nat,
                divisor as nat,
                x,
            )),
{
    if divisor < 2 || shift >= 32 {
        return false;
    }
    let total_shift: u32 = 32 + shift;
    let p: u128 = pow2_u128_exec(total_shift);
    let m: u128 = magic as u128;
    let d: u128 = divisor as u128;
    let max_x: u128 = max_dividend as u128;
    let md = match m.checked_mul(d) {
        Some(v) => v,
        None => return false,
    };
    if md < p {
        return false;
    }
    let err = md - p;
    let max_err = match err.checked_mul(max_x) {
        Some(v) => v,
        None => return false,
    };
    if max_err >= p {
        return false;
    }
    proof {
        lemma_pow2_pos((32 + shift) as nat);
        assert forall|x: nat| x <= max_dividend as nat implies #[trigger] magic_div_u32_exact_at(
            magic as nat,
            shift as nat,
            divisor as nat,
            x,
        ) by {
            lemma_magic_div_u32_at_x(
                magic as nat,
                pow2((32 + shift) as nat),
                divisor as nat,
                max_dividend as nat,
                x,
            );
        }
    }
    true
}

/// Verified Granlund-Montgomery signed 32-bit magic-division certifier for non-negative dividends
/// `0 <= x <= max_dividend <= i32::MAX` and positive 32-bit signed multipliers `magic <= i32::MAX`.
pub fn verify_magic_div_s32(magic: u64, shift: u32, divisor: u64, max_dividend: u64) -> (ok: bool)
    ensures
        ok ==> divisor >= 2 && shift < 32 && magic <= i32::MAX as u64 && max_dividend
            <= i32::MAX as u64 && (forall|x: int|
            0 <= x <= max_dividend as int ==> #[trigger] magic_div_s32_exact_at(
                magic as int,
                shift as nat,
                divisor as int,
                x,
            )),
{
    if magic > i32::MAX as u64 || max_dividend > i32::MAX as u64 {
        return false;
    }
    let ok = verify_magic_div_u32(magic, shift, divisor, max_dividend);
    if !ok {
        return false;
    }
    proof {
        assert forall|x: int|
            0 <= x <= max_dividend as int implies #[trigger] magic_div_s32_exact_at(
            magic as int,
            shift as nat,
            divisor as int,
            x,
        ) by {
            assert(magic_div_u32_exact_at(magic as nat, shift as nat, divisor as nat, x as nat));
            lemma_mul_inequality(0, x, magic as int);
        }
    }
    true
}

/// Linear guard predicate `lhs <op> rhs`.
#[derive(PartialEq, Eq, Debug)]
pub struct LinearCmp {
    pub lhs: LinearExpr,
    pub op: CmpOp,
    pub rhs: LinearExpr,
}

/// Evaluates a `LinearCmp` under symbolic variable valuation `env`.
pub open spec fn eval_linear_cmp(c: LinearCmp, env: spec_fn(u32) -> int) -> bool {
    let l = eval_linear_expr(c.lhs, env);
    let r = eval_linear_expr(c.rhs, env);
    match c.op {
        CmpOp::Eq => l == r,
        CmpOp::Ne => l != r,
        CmpOp::Lt => l < r,
        CmpOp::Le => l <= r,
        CmpOp::Gt => l > r,
        CmpOp::Ge => l >= r,
    }
}

/// Single bounded equality `var_id == target` over domain `0 <= var_id <= max_val`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct BoundedEqTerm {
    pub var_id: u32,
    pub scope: VarScope,
    pub target: i64,
    pub max_val: i64,
}

/// Valuation `env` keeps every variable in `eqs` within `[0, max_val]`.
pub open spec fn bounded_eq_vars_in_range(
    eqs: Seq<BoundedEqTerm>,
    env: spec_fn(u32) -> int,
) -> bool {
    forall|i: int|
        0 <= i < eqs.len() ==> 0 <= env((#[trigger] eqs[i]).var_id) && env(eqs[i].var_id) <= (
        eqs[i].max_val as int)
}

/// Valuation `env` satisfies `env(var_id) == target` for every entry in `eqs`.
pub open spec fn all_bounded_eqs_hold(eqs: Seq<BoundedEqTerm>, env: spec_fn(u32) -> int) -> bool {
    forall|i: int| 0 <= i < eqs.len() ==> env((#[trigger] eqs[i]).var_id) == (eqs[i].target as int)
}

spec fn mixed_radix_base(eqs: Seq<BoundedEqTerm>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        1
    } else {
        mixed_radix_base(eqs, n - 1) * ((eqs[n - 1].max_val as int) + 1)
    }
}

spec fn mixed_radix_target_sum(eqs: Seq<BoundedEqTerm>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        mixed_radix_target_sum(eqs, n - 1) + mixed_radix_base(eqs, n - 1) * (eqs[n
            - 1].target as int)
    }
}

proof fn lemma_mixed_radix_base_pos(eqs: Seq<BoundedEqTerm>, n: int)
    requires
        0 <= n <= eqs.len(),
        forall|i: int| 0 <= i < n ==> (#[trigger] eqs[i]).max_val >= 0,
    ensures
        mixed_radix_base(eqs, n) >= 1,
    decreases n,
{
    if n > 0 {
        lemma_mixed_radix_base_pos(eqs, n - 1);
        let prev = mixed_radix_base(eqs, n - 1);
        let base = (eqs[n - 1].max_val as int) + 1;
        lemma_mul_inequality(1, prev, base);
    }
}

proof fn lemma_mixed_radix_bounds_and_equiv(
    eqs: Seq<BoundedEqTerm>,
    terms: Seq<LinearTerm>,
    env: spec_fn(u32) -> int,
)
    requires
        terms.len() == eqs.len(),
        forall|i: int|
            0 <= i < eqs.len() ==> (#[trigger] eqs[i]).max_val >= 0 && 0 <= eqs[i].target
                <= eqs[i].max_val,
        forall|i: int|
            0 <= i < terms.len() ==> (#[trigger] terms[i]).var_id == eqs[i].var_id && (
            terms[i].coeff as int) == mixed_radix_base(eqs, i),
        bounded_eq_vars_in_range(eqs, env),
    ensures
        0 <= eval_linear_terms(terms, env) < mixed_radix_base(eqs, eqs.len() as int),
        0 <= mixed_radix_target_sum(eqs, eqs.len() as int) < mixed_radix_base(
            eqs,
            eqs.len() as int,
        ),
        eval_linear_terms(terms, env) == mixed_radix_target_sum(eqs, eqs.len() as int)
            <==> all_bounded_eqs_hold(eqs, env),
    decreases eqs.len(),
{
    if eqs.len() == 0 {
    } else {
        let last = eqs.len() - 1;
        let eqp = eqs.subrange(0, last);
        let tp = terms.subrange(0, last);
        assert forall|i: int| 0 <= i <= last implies mixed_radix_base(eqp, i) == mixed_radix_base(
            eqs,
            i,
        ) && mixed_radix_target_sum(eqp, i) == mixed_radix_target_sum(eqs, i) by {
            lemma_mixed_radix_prefix_eq(eqs, eqp, i);
        }
        assert forall|i: int| 0 <= i < eqp.len() implies (#[trigger] eqp[i]).max_val >= 0 && 0
            <= eqp[i].target <= eqp[i].max_val by {
            assert(eqp[i] == eqs[i]);
        }
        assert forall|i: int| 0 <= i < tp.len() implies (#[trigger] tp[i]).var_id == eqp[i].var_id
            && (tp[i].coeff as int) == mixed_radix_base(eqp, i) by {
            assert(tp[i] == terms[i]);
            assert(eqp[i] == eqs[i]);
        }
        assert forall|i: int| 0 <= i < eqp.len() implies 0 <= env((#[trigger] eqp[i]).var_id)
            && env(eqp[i].var_id) <= (eqp[i].max_val as int) by {
            assert(eqp[i] == eqs[i]);
        }
        lemma_mixed_radix_bounds_and_equiv(eqp, tp, env);
        let r = mixed_radix_base(eqs, last);
        lemma_mixed_radix_base_pos(eqs, last);
        let max_last = eqs[last].max_val as int;
        let x_last = env(eqs[last].var_id);
        let t_last = eqs[last].target as int;
        let pre_x = eval_linear_terms(tp, env);
        let pre_t = mixed_radix_target_sum(eqs, last);

        assert(0 <= pre_x < r);
        assert(0 <= pre_t < r);
        assert(0 <= x_last <= max_last);
        assert(0 <= t_last <= max_last);

        // Upper-bound both `pre_x + r * x_last` and `pre_t + r * t_last` by `r * (max_last + 1)`.
        lemma_mul_inequality(0, x_last, r);
        lemma_mul_is_commutative(x_last, r);
        lemma_mul_inequality(x_last, max_last, r);
        lemma_mul_is_commutative(max_last, r);
        lemma_mul_is_distributive_add(r, max_last, 1);
        assert(0 <= pre_x + r * x_last < r * (max_last + 1));

        lemma_mul_inequality(0, t_last, r);
        lemma_mul_is_commutative(t_last, r);
        lemma_mul_inequality(t_last, max_last, r);
        assert(0 <= pre_t + r * t_last < r * (max_last + 1));

        assert(eval_linear_terms(terms, env) == pre_x + r * x_last);
        assert(mixed_radix_target_sum(eqs, eqs.len() as int) == pre_t + r * t_last);

        if eval_linear_terms(terms, env) == mixed_radix_target_sum(eqs, eqs.len() as int) {
            lemma_mul_is_commutative(r, x_last);
            lemma_mul_is_commutative(r, t_last);
            crate::swizzle::lemma_flatten_2d_injective(x_last, pre_x, t_last, pre_t, r);
            assert(x_last == t_last);
            assert(pre_x == pre_t);
            assert(all_bounded_eqs_hold(eqp, env));
            assert forall|i: int| 0 <= i < eqs.len() implies env((#[trigger] eqs[i]).var_id) == (
            eqs[i].target as int) by {
                if i < last {
                    assert(eqp[i] == eqs[i]);
                }
            }
        }
        if all_bounded_eqs_hold(eqs, env) {
            assert forall|i: int| 0 <= i < eqp.len() implies env((#[trigger] eqp[i]).var_id) == (
            eqp[i].target as int) by {
                assert(eqp[i] == eqs[i]);
            }
            assert(pre_x == pre_t);
            assert(x_last == t_last);
        }
    }
}

proof fn lemma_mixed_radix_prefix_eq(eqs: Seq<BoundedEqTerm>, eqp: Seq<BoundedEqTerm>, k: int)
    requires
        0 <= k <= eqp.len() <= eqs.len(),
        forall|i: int| 0 <= i < eqp.len() ==> #[trigger] eqp[i] == eqs[i],
    ensures
        mixed_radix_base(eqp, k) == mixed_radix_base(eqs, k),
        mixed_radix_target_sum(eqp, k) == mixed_radix_target_sum(eqs, k),
    decreases k,
{
    if k > 0 {
        lemma_mixed_radix_prefix_eq(eqs, eqp, k - 1);
        assert(eqp[k - 1] == eqs[k - 1]);
    }
}

/// Folds a non-empty conjunction of bounded non-negative variable equalities `v_i == target_i`
/// (`0 <= v_i <= max_val_i`) into a single mathematically equivalent normalized `LinearCmp`.
pub fn fold_bounded_eq_conjunction_core(eqs: &Vec<BoundedEqTerm>) -> (res: Option<LinearCmp>)
    ensures
        match res {
            Some(cmp) => cmp.op == CmpOp::Eq && terms_normalized(cmp.lhs.terms@) && (forall|
                env: spec_fn(u32) -> int,
            |
                bounded_eq_vars_in_range(eqs@, env) ==> (#[trigger] eval_linear_cmp(cmp, env)
                    <==> all_bounded_eqs_hold(eqs@, env))),
            None => true,
        },
{
    if eqs.is_empty() {
        return None;
    }
    let mut terms: Vec<LinearTerm> = Vec::new();
    let mut rhs_val: i64 = 0;
    let mut radix: i64 = 1;
    let mut i: usize = 0;
    while i < eqs.len()
        invariant
            0 <= i <= eqs@.len(),
            terms@.len() == i,
            i < eqs@.len() ==> (radix as int) == mixed_radix_base(eqs@, i as int),
            (rhs_val as int) == mixed_radix_target_sum(eqs@, i as int),
            forall|j: int|
                0 <= j < i ==> (#[trigger] eqs@[j]).max_val >= 0 && 0 <= eqs@[j].target
                    <= eqs@[j].max_val,
            forall|j: int|
                0 <= j < i ==> (#[trigger] terms@[j]).var_id == eqs@[j].var_id && (
                terms@[j].coeff as int) == mixed_radix_base(eqs@, j),
        decreases eqs@.len() - i,
    {
        let item = eqs[i];
        if item.max_val < 0 || item.target < 0 || item.target > item.max_val {
            return None;
        }
        terms.push(LinearTerm { coeff: radix, var_id: item.var_id, scope: item.scope });
        let prod = match radix.checked_mul(item.target) {
            Some(v) => v,
            None => return None,
        };
        rhs_val =
        match rhs_val.checked_add(prod) {
            Some(v) => v,
            None => return None,
        };
        if i + 1 < eqs.len() {
            let base = match item.max_val.checked_add(1) {
                Some(v) => v,
                None => return None,
            };
            radix =
            match radix.checked_mul(base) {
                Some(v) => v,
                None => return None,
            };
        }
        i = i + 1;
    }
    let raw_lhs = LinearExpr { terms, constant: 0 };
    let lhs = match expr_normalize(&raw_lhs) {
        Some(v) => v,
        None => return None,
    };
    let rhs = LinearExpr { terms: Vec::new(), constant: rhs_val };
    let cmp = LinearCmp { lhs, op: CmpOp::Eq, rhs };
    proof {
        assert(i == eqs@.len());
        assert forall|env: spec_fn(u32) -> int| bounded_eq_vars_in_range(eqs@, env) implies (
        #[trigger] eval_linear_cmp(cmp, env) <==> all_bounded_eqs_hold(eqs@, env)) by {
            assert(eval_linear_expr(cmp.lhs, env) == eval_linear_expr(raw_lhs, env));
            assert(eval_linear_expr(cmp.rhs, env) == (rhs_val as int));
            lemma_mixed_radix_bounds_and_equiv(eqs@, raw_lhs.terms@, env);
        }
    }
    Some(cmp)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn var_expr(id: u32, coeff: i64, scope: VarScope) -> LinearExpr {
        LinearExpr {
            terms: vec![LinearTerm {
                coeff,
                var_id: id,
                scope,
            }],
            constant: 0,
        }
    }

    #[test]
    fn expr_normalize_and_algebra_exact() {
        let unsorted = LinearExpr {
            terms: vec![
                LinearTerm {
                    coeff: 3,
                    var_id: 2,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: 0,
                    var_id: 5,
                    scope: VarScope::CtaUniform,
                },
                LinearTerm {
                    coeff: -3,
                    var_id: 2,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: 4,
                    var_id: 1,
                    scope: VarScope::CtaUniform,
                },
                LinearTerm {
                    coeff: 2,
                    var_id: 1,
                    scope: VarScope::ThreadLocal,
                },
            ],
            constant: 7,
        };
        let norm = expr_normalize(&unsorted).expect("normalizes");
        assert_eq!(norm.constant, 7);
        assert_eq!(
            norm.terms,
            vec![LinearTerm {
                coeff: 6,
                var_id: 1,
                scope: VarScope::ThreadLocal
            }]
        );

        let a = LinearExpr {
            terms: vec![LinearTerm {
                coeff: 2,
                var_id: 0,
                scope: VarScope::CtaUniform,
            }],
            constant: 5,
        };
        let b = LinearExpr {
            terms: vec![
                LinearTerm {
                    coeff: -2,
                    var_id: 0,
                    scope: VarScope::CtaUniform,
                },
                LinearTerm {
                    coeff: 3,
                    var_id: 1,
                    scope: VarScope::ThreadLocal,
                },
            ],
            constant: -1,
        };
        let sum = expr_add_checked(&a, &b).expect("add");
        assert_eq!(sum.constant, 4);
        assert_eq!(sum.terms.len(), 1);
        assert_eq!(sum.terms[0].var_id, 1);
        assert_eq!(sum.terms[0].coeff, 3);

        let diff = expr_sub_checked(&a, &b).expect("sub");
        assert_eq!(diff.constant, 6);
        assert_eq!(diff.terms.len(), 2);
        assert_eq!(diff.terms[0].coeff, 4);
        assert_eq!(diff.terms[1].coeff, -3);

        let scaled = expr_scale_checked(&diff, 4).expect("scale");
        let div = expr_div_exact_checked(&scaled, 4).expect("div exact");
        assert_eq!(div, diff);
        assert!(expr_div_exact_checked(&diff, 4).is_none());
        assert!(expr_div_exact_checked(&diff, 0).is_none());

        // Overflow returns None cleanly.
        let big = var_expr(0, i64::MAX, VarScope::CtaUniform);
        let one = var_expr(0, 1, VarScope::CtaUniform);
        assert!(expr_add_checked(&big, &one).is_none());
        assert!(expr_scale_checked(&big, 2).is_none());
    }

    #[test]
    fn expr_interval_bounds_handles_mixed_signs_and_partial_bounds() {
        let e = LinearExpr {
            terms: vec![
                LinearTerm {
                    coeff: 3,
                    var_id: 0,
                    scope: VarScope::ThreadLocal,
                },
                LinearTerm {
                    coeff: -2,
                    var_id: 1,
                    scope: VarScope::CtaUniform,
                },
            ],
            constant: 10,
        };
        let bounds = vec![
            VarIntervalBound {
                var_id: 0,
                scope: VarScope::ThreadLocal,
                lo: 0,
                hi: 31,
            },
            VarIntervalBound {
                var_id: 1,
                scope: VarScope::CtaUniform,
                lo: -4,
                hi: 5,
            },
        ];
        // lo = 10 + 3*0 + (-2)*5 = 0; hi = 10 + 3*31 + (-2)*(-4) = 111
        assert_eq!(expr_interval_bounds(&e, &bounds), Some((0, 111)));

        let partial = vec![
            VarPartialBound {
                var_id: 0,
                scope: VarScope::ThreadLocal,
                lo: Some(0),
                hi: None,
            },
            VarPartialBound {
                var_id: 1,
                scope: VarScope::CtaUniform,
                lo: None,
                hi: Some(5),
            },
        ];
        assert_eq!(expr_partial_bound(&e, &partial, false), Some(0));
        assert_eq!(expr_partial_bound(&e, &partial, true), None);
    }

    #[test]
    fn magic_div_certifiers_accept_valid_and_reject_bad() {
        // Unsigned division by 3 over u32: magic = 0xAAAA_AAAB, shift = 1 (2^33 / 3 = 2863311530.66).
        assert!(verify_magic_div_u32(0xAAAA_AAAB, 1, 3, u32::MAX as u64));
        assert!(!verify_magic_div_u32(0xAAAA_AAAA, 1, 3, u32::MAX as u64));
        // Signed division by 3 over non-negative i32: magic = 0x5555_5556, shift = 0.
        assert!(verify_magic_div_s32(0x5555_5556, 0, 3, i32::MAX as u64));
        assert!(!verify_magic_div_s32(0xAAAA_AAAB, 1, 3, i32::MAX as u64));
    }

    #[test]
    fn fold_bounded_eq_conjunction_encodes_mixed_radix_uniquely() {
        let eqs = vec![
            BoundedEqTerm {
                var_id: 0,
                scope: VarScope::ThreadLocal,
                target: 3,
                max_val: 31,
            },
            BoundedEqTerm {
                var_id: 1,
                scope: VarScope::ThreadLocal,
                target: 2,
                max_val: 7,
            },
        ];
        let cmp = fold_bounded_eq_conjunction_core(&eqs).expect("folds");
        assert_eq!(cmp.op, CmpOp::Eq);
        assert_eq!(cmp.rhs.constant, 3 + 32 * 2);
        for x in 0..=31i64 {
            for y in 0..=7i64 {
                let lhs = cmp.lhs.terms[0].coeff * x + cmp.lhs.terms[1].coeff * y;
                assert_eq!(lhs == cmp.rhs.constant, x == 3 && y == 2);
            }
        }
    }
}
