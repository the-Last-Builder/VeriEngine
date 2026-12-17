//! Warp-local scale indexing, reducing all thread indices to the 32 lane residues.
use super::arith_cert::{check_rows, ArithProofCert};
use super::ir::*;
use super::shared::THREAD_ID;
use super::subst::{push, subst_expr, subst_rows};
#[cfg(verus_only)]
use super::{
    arith_cert::context_holds,
    farkas::holds,
    subst::instantiate,
    validation::{mma_sm120_sfa_row, mma_sm120_sfb_col},
};
#[cfg(verus_only)]
use crate::lifting::{eval_linear_expr, eval_linear_terms};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
use vstd::prelude::*;

verus! {

pub open spec fn scale_mapping(a: LinearExpr, b: LinearExpr, env: spec_fn(u32) -> int) -> bool {
    let lane = env(THREAD_ID) % 32;
    eval_linear_expr(a, env) == mma_sm120_sfa_row(lane) && eval_linear_expr(b, env)
        == mma_sm120_sfb_col(lane)
}

fn check_lane(
    guards: &Vec<LinearCmp>,
    a: &LinearExpr,
    b: &LinearExpr,
    lane: i64,
    cert: &ArithProofCert,
) -> (ok: bool)
    requires
        0 <= lane < 32,
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            holds(guards@, env) && env(THREAD_ID) % 32 == lane ==> #[trigger] scale_mapping(
                *a,
                *b,
                env,
            ),
{
    let mut terms = Vec::new();
    terms.push(LinearTerm { var_id: THREAD_ID, coeff: 32, scope: VarScope::WarpUniform });
    let thread = LinearExpr { terms, constant: lane };
    let mut subst = Vec::new();
    subst.push((THREAD_ID, thread));
    let Some(facts) = subst_rows(guards, &subst) else {
        return false;
    };
    let Some(row) = subst_expr(a, &subst) else {
        return false;
    };
    let Some(col) = subst_expr(b, &subst) else {
        return false;
    };
    let r = lane / 4 + 8 * (lane % 2);
    let c = lane / 4;
    let mut goals = Vec::new();
    push(
        &mut goals,
        LinearCmp { lhs: row.duplicate(), op: CmpOp::Le, rhs: LinearExpr::constant(r) },
    );
    push(&mut goals, LinearCmp { lhs: row, op: CmpOp::Ge, rhs: LinearExpr::constant(r) });
    push(
        &mut goals,
        LinearCmp { lhs: col.duplicate(), op: CmpOp::Le, rhs: LinearExpr::constant(c) },
    );
    push(&mut goals, LinearCmp { lhs: col, op: CmpOp::Ge, rhs: LinearExpr::constant(c) });
    let ctx = ArithContext {
        bounds: Vec::new(),
        definitions: Vec::new(),
        disjunctions: Vec::new(),
    };
    if !check_rows(&ctx, &facts, &goals, cert) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            holds(guards@, env) && env(THREAD_ID) % 32 == lane implies #[trigger] scale_mapping(
            *a,
            *b,
            env,
        ) by {
            let warp = |id: u32|
                if id == THREAD_ID {
                    env(id) / 32
                } else {
                    env(id)
                };
            lemma_fundamental_div_mod(env(THREAD_ID), 32);
            assert(eval_linear_expr(thread, warp) == env(THREAD_ID)) by {
                reveal_with_fuel(eval_linear_terms, 2);
            }
            assert(instantiate(subst@, warp) =~= env) by {
                assert(subst@.drop_last().len() == 0);
                reveal_with_fuel(super::subst::lookup, 2);
            }
            assert(context_holds(ctx, warp));
            assert(holds(facts@, warp));
            assert(holds(goals@, warp));
        }
    }
    true
}

pub(super) fn check_mapping(
    guards: &Vec<LinearCmp>,
    a: &LinearExpr,
    b: &LinearExpr,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            holds(guards@, env) ==> #[trigger] scale_mapping(*a, *b, env),
{
    let ArithProofCert::Conjunction { parts } = cert else {
        return false;
    };
    if parts.len() != 32 {
        return false;
    }
    let mut i = 0;
    while i < parts.len()
        invariant
            i <= 32,
            parts.len() == 32,
            forall|env: spec_fn(u32) -> int|
                holds(guards@, env) && 0 <= env(THREAD_ID) % 32 < i ==> #[trigger] scale_mapping(
                    *a,
                    *b,
                    env,
                ),
        decreases 32 - i,
    {
        if !check_lane(guards, a, b, i as i64, &parts[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            holds(guards@, env) implies #[trigger] scale_mapping(*a, *b, env) by {
            lemma_mod_bound(env(THREAD_ID), 32);
        }
    }
    true
}

} // verus!
