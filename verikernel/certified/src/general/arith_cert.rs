//! Arithmetic certificates are untrusted data. Replay never consults a solver.
use super::context::{linear_facts, program_domain, ProgramArithContext};
use super::farkas::check_farkas;
use super::fast_prove::var_bounds_valid;
use super::ir::*;
use super::pair;
use super::subst::{append, coverage_rows, push, witness_rows};
use super::{bounds, fast_prove, shared, vc_gen};
#[cfg(verus_only)]
use super::{
    farkas::holds,
    subst::{covers, exists_body, extends_env, instantiate},
};
#[cfg(verus_only)]
use crate::{
    lifting::{eval_linear_expr, eval_linear_terms},
    linear::{eval_linear_cmp, vars_within_bounds},
};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_mod_bound};
use vstd::prelude::*;

verus! {

/// Proof replay is positional. Every index is zero-based and every extra hypothesis is
/// appended after the existing linear facts. A node never supplies its own conclusion.
#[derive(Debug)]
pub enum ArithProofCert {
    /// Use the verified interval, modular and swizzle checker on a generated obligation.
    FastProve,
    /// Derive a positive constant from inequalities bounded above by zero. Premise
    /// indices select linear facts; bound weights select variable IDs, not indices.
    Farkas {
        premise_weights: Vec<(usize, u64)>,
        concl_weight: u64,
        var_lb_weights: Vec<(u32, u64)>,
        var_ub_weights: Vec<(u32, u64)>,
    },
    /// Append `expr <= bound` or `expr > bound` to the respective branch.
    CaseSplit {
        expr: LinearExpr,
        bound: i64,
        le_branch: Box<ArithProofCert>,
        gt_branch: Box<ArithProofCert>,
    },
    /// Match a declared quotient/remainder pair. Append the defining equality,
    /// lower and upper remainder bounds, then the reverse inequality.
    EuclideanDef {
        dividend: LinearExpr,
        divisor: u64,
        q_var: u32,
        r_var: u32,
        inner: Box<ArithProofCert>,
    },
    /// One proof per goal in order; a single equality takes proofs of `<=` and `>=`.
    /// At a linear shared read, one writer proof per equal-sized contiguous subread.
    Conjunction { parts: Vec<ArithProofCert> },
    /// Index context disjunctions, then linear facts. A disequality fact has
    /// two alternatives: strict less-than in each order. An equality branch
    /// appends both the equality and its reverse inequality.
    DisjElim { premise_idx: usize, branches: Vec<ArithProofCert> },
    /// Simultaneous binder-order substitution. Check the instantiated body first,
    /// followed by each lower/upper bound and any coverage comparisons.
    WitnessInst { subst: Vec<(u32, LinearExpr)>, inner: Box<ArithProofCert> },
}

pub open spec fn definition_holds(d: EuclideanBinding, env: spec_fn(u32) -> int) -> bool {
    let n = eval_linear_expr(d.dividend, env);
    d.divisor > 0 && env(d.q_var) == n / (d.divisor as int) && env(d.r_var) == n % (
    d.divisor as int)
}

pub open spec fn any_holds(choices: Seq<LinearCmp>, env: spec_fn(u32) -> int) -> bool {
    exists|j: int| 0 <= j < choices.len() && eval_linear_cmp(#[trigger] choices[j], env)
}

pub open spec fn context_holds(ctx: ArithContext, env: spec_fn(u32) -> int) -> bool {
    vars_within_bounds(env, ctx.bounds@) && (forall|i: int|
        0 <= i < ctx.definitions@.len() ==> definition_holds(#[trigger] ctx.definitions@[i], env))
        && (forall|i: int|
        0 <= i < ctx.disjunctions@.len() ==> any_holds((#[trigger] ctx.disjunctions@[i])@, env))
}

/// Definitions only enter the linear proof after the original binding was matched.
fn expand_division(
    ctx: &ArithContext,
    facts: &Vec<LinearCmp>,
    dividend: &LinearExpr,
    divisor: u64,
    q_var: u32,
    r_var: u32,
) -> (r: Option<Vec<LinearCmp>>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(facts@, env) ==> #[trigger] holds((r->Some_0)@, env),
{
    if divisor == 0 || divisor > i64::MAX as u64 || q_var == r_var {
        return None;
    }
    let mut i = 0;
    while i < ctx.definitions.len()
        invariant
            i <= ctx.definitions.len(),
            divisor > 0,
            divisor <= i64::MAX as u64,
        decreases ctx.definitions.len() - i,
    {
        let def = &ctx.definitions[i];
        if def.divisor == divisor && def.q_var == q_var && def.r_var == r_var
            && dividend.structural_eq(&def.dividend) {
            let mut terms = Vec::new();
            terms.push(
                LinearTerm { var_id: q_var, coeff: divisor as i64, scope: VarScope::ThreadLocal },
            );
            terms.push(LinearTerm { var_id: r_var, coeff: 1, scope: VarScope::ThreadLocal });
            let rhs = LinearExpr { terms, constant: 0 };
            let r = LinearExpr::single_var(r_var, VarScope::ThreadLocal);
            let mut out = append(
                facts,
                LinearCmp { lhs: dividend.duplicate(), op: CmpOp::Eq, rhs: rhs.duplicate() },
            );
            push(
                &mut out,
                LinearCmp { lhs: LinearExpr::constant(0), op: CmpOp::Le, rhs: r.duplicate() },
            );
            push(
                &mut out,
                LinearCmp {
                    lhs: r,
                    op: CmpOp::Le,
                    rhs: LinearExpr::constant((divisor - 1) as i64),
                },
            );
            // Both orientations of the equality are available with non-negative weights.
            push(&mut out, LinearCmp { lhs: rhs, op: CmpOp::Le, rhs: dividend.duplicate() });
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
                    out@,
                    env,
                ) by {
                    assert(definition_holds(*def, env));
                    let n = eval_linear_expr(*dividend, env);
                    lemma_fundamental_div_mod(n, divisor as int);
                    lemma_mod_bound(n, divisor as int);
                    let ts = rhs.terms@;
                    assert(ts =~= seq![ts[0], ts[1]]);
                    crate::linear::lemma_eval_linear_terms_push(Seq::empty(), ts[0], env);
                    crate::linear::lemma_eval_linear_terms_push(seq![ts[0]], ts[1], env);
                    assert(ts[0].var_id == q_var);
                    assert(ts[0].coeff as int == divisor as int);
                    assert(ts[1].var_id == r_var);
                    assert(ts[1].coeff == 1);
                    assert(eval_linear_terms(seq![ts[0]], env) == divisor * env(q_var));
                    assert(ts == seq![ts[0]].push(ts[1]));
                    vstd::arithmetic::mul::lemma_mul_basics(env(r_var));
                    assert((ts[1].coeff as int) * env(ts[1].var_id) == env(r_var));
                    assert(eval_linear_terms(ts, env) == eval_linear_terms(seq![ts[0]], env) + (
                    ts[1].coeff as int) * env(ts[1].var_id));
                    assert(eval_linear_terms(ts, env) == divisor * env(q_var) + env(r_var));
                    assert(eval_linear_expr(rhs, env) == divisor * env(q_var) + env(r_var));
                    assert(eval_linear_expr(r, env) == env(r_var)) by {
                        reveal_with_fuel(eval_linear_terms, 2);
                    }
                }
            }
            return Some(out);
        }
        i += 1;
    }
    None
}

/// The depth limit applies to untrusted proof trees, independently of program nesting.
const MAX_CERT_DEPTH: usize = 64;

fn prove(
    ctx: &ArithContext,
    facts: &Vec<LinearCmp>,
    goals: &Vec<LinearCmp>,
    cert: &ArithProofCert,
    depth: usize,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(facts@, env) ==> #[trigger] holds(goals@, env),
    decreases depth,
{
    if depth == 0 {
        return false;
    }
    match cert {
        ArithProofCert::Farkas {
            premise_weights,
            concl_weight,
            var_lb_weights,
            var_ub_weights,
        } => {
            if goals.len() != 1 {
                return false;
            }
            if !check_farkas(
                facts,
                &ctx.bounds,
                &goals[0],
                premise_weights,
                *concl_weight,
                var_lb_weights,
                var_ub_weights,
            ) {
                // A negated disequality is an equality, usable in either direction.
                let goal = &goals[0];
                if !matches!(goal.op, CmpOp::Ne) {
                    return false;
                }
                let reverse = LinearCmp {
                    lhs: goal.rhs.duplicate(),
                    op: CmpOp::Ne,
                    rhs: goal.lhs.duplicate(),
                };
                if !check_farkas(
                    facts,
                    &ctx.bounds,
                    &reverse,
                    premise_weights,
                    *concl_weight,
                    var_lb_weights,
                    var_ub_weights,
                ) {
                    return false;
                }
                proof {
                    assert forall|env: spec_fn(u32) -> int|
                        context_holds(*ctx, env) && holds(
                            facts@,
                            env,
                        ) implies #[trigger] eval_linear_cmp(*goal, env) by {
                        assert(eval_linear_cmp(reverse, env));
                    }
                }
            }
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
                    goals@,
                    env,
                ) by {
                    assert(eval_linear_cmp(goals@[0], env));
                }
            }
            true
        },
        ArithProofCert::CaseSplit { expr, bound, le_branch, gt_branch } => {
            let left = append(
                facts,
                LinearCmp {
                    lhs: expr.duplicate(),
                    op: CmpOp::Le,
                    rhs: LinearExpr::constant(*bound),
                },
            );
            // Integer `>` is exactly `>= bound + 1` even at i64::MAX.
            let right = append(
                facts,
                LinearCmp {
                    lhs: expr.duplicate(),
                    op: CmpOp::Gt,
                    rhs: LinearExpr::constant(*bound),
                },
            );
            if !prove(ctx, &left, goals, le_branch, depth - 1) || !prove(
                ctx,
                &right,
                goals,
                gt_branch,
                depth - 1,
            ) {
                return false;
            }
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
                    goals@,
                    env,
                ) by {
                    assert(holds(left@, env) || holds(right@, env));
                }
            }
            true
        },
        ArithProofCert::EuclideanDef { dividend, divisor, q_var, r_var, inner } => {
            let Some(rows) = expand_division(ctx, facts, dividend, *divisor, *q_var, *r_var) else {
                return false;
            };
            if !prove(ctx, &rows, goals, inner, depth - 1) {
                return false;
            }
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
                    goals@,
                    env,
                ) by {
                    assert(holds(rows@, env));
                }
            }
            true
        },
        ArithProofCert::Conjunction { parts } => {
            // Equality requires independent proofs of both weak inequalities.
            if goals.len() == 1 && matches!(goals[0].op,CmpOp::Eq) && parts.len() == 2 {
                let eq = &goals[0];
                let mut pair = Vec::new();
                push(
                    &mut pair,
                    LinearCmp { lhs: eq.lhs.duplicate(), op: CmpOp::Le, rhs: eq.rhs.duplicate() },
                );
                push(
                    &mut pair,
                    LinearCmp { lhs: eq.lhs.duplicate(), op: CmpOp::Ge, rhs: eq.rhs.duplicate() },
                );
                if !prove(ctx, facts, &pair, cert, depth - 1) {
                    return false;
                }
                proof {
                    assert forall|env: spec_fn(u32) -> int|
                        context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
                        goals@,
                        env,
                    ) by {
                        assert(holds(pair@, env));
                        assert(eval_linear_cmp(*eq, env));
                    }
                }
                return true;
            }
            if parts.len() != goals.len() {
                return false;
            }
            let mut i = 0;
            while i < parts.len()
                invariant
                    i <= parts.len(),
                    goals.len() == parts.len(),
                    depth > 0,
                    forall|j: int, env: spec_fn(u32) -> int|
                        0 <= j < i && context_holds(*ctx, env) && holds(facts@, env)
                            ==> #[trigger] eval_linear_cmp(goals@[j], env),
                decreases parts.len() - i,
            {
                let mut one = Vec::new();
                one.push(goals[i].duplicate());
                if !prove(ctx, facts, &one, &parts[i], depth - 1) {
                    return false;
                }
                proof {
                    assert forall|env: spec_fn(u32) -> int|
                        context_holds(*ctx, env) && holds(
                            facts@,
                            env,
                        ) implies #[trigger] eval_linear_cmp(goals@[i as int], env) by {
                        assert(holds(one@, env));
                        assert(eval_linear_cmp(one@[0], env));
                    }
                }
                i += 1;
            }
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
                    goals@,
                    env,
                ) by {
                    assert forall|j: int| 0 <= j < goals.len() implies eval_linear_cmp(
                        #[trigger] goals@[j],
                        env,
                    ) by {}
                }
            }
            true
        },
        ArithProofCert::DisjElim { premise_idx, branches } => {
            let mut orders = Vec::new();
            let choices = if *premise_idx < ctx.disjunctions.len() {
                &ctx.disjunctions[*premise_idx]
            } else {
                let idx = *premise_idx - ctx.disjunctions.len();
                if idx >= facts.len() || !matches!(facts[idx].op,CmpOp::Ne) {
                    return false;
                }
                let c = &facts[idx];
                orders.push(
                    LinearCmp { lhs: c.lhs.duplicate(), op: CmpOp::Lt, rhs: c.rhs.duplicate() },
                );
                orders.push(
                    LinearCmp { lhs: c.rhs.duplicate(), op: CmpOp::Lt, rhs: c.lhs.duplicate() },
                );
                proof {
                    assert forall|env: spec_fn(u32) -> int|
                        holds(facts@, env) implies #[trigger] any_holds(orders@, env) by {
                        assert(eval_linear_cmp(facts@[idx as int], env));
                        assert(eval_linear_cmp(orders@[0], env) || eval_linear_cmp(
                            orders@[1],
                            env,
                        ));
                    }
                }
                &orders
            };
            if choices.is_empty() || choices.len() != branches.len() {
                return false;
            }
            let mut i = 0;
            while i < branches.len()
                invariant
                    i <= branches.len(),
                    choices.len() == branches.len(),
                    depth > 0,
                    forall|j: int, env: spec_fn(u32) -> int|
                        0 <= j < i && context_holds(*ctx, env) && holds(facts@, env)
                            && #[trigger] eval_linear_cmp(choices@[j], env) ==> holds(goals@, env),
                decreases branches.len() - i,
            {
                let choice = &choices[i];
                let mut rows = append(facts, choice.duplicate());
                if matches!(choice.op, CmpOp::Eq) {
                    push(
                        &mut rows,
                        LinearCmp {
                            lhs: choice.rhs.duplicate(),
                            op: CmpOp::Le,
                            rhs: choice.lhs.duplicate(),
                        },
                    );
                }
                if !prove(ctx, &rows, goals, &branches[i], depth - 1) {
                    return false;
                }
                proof {
                    assert forall|env: spec_fn(u32) -> int|
                        context_holds(*ctx, env) && holds(facts@, env)
                            && #[trigger] eval_linear_cmp(choices@[i as int], env) implies holds(
                        goals@,
                        env,
                    ) by {
                        assert(holds(rows@, env));
                    }
                }
                i += 1;
            }
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
                    goals@,
                    env,
                ) by {
                    assert(any_holds(choices@, env));
                    assert(exists|j: int|
                        0 <= j < choices.len() && eval_linear_cmp(#[trigger] choices@[j], env));
                    let j = choose|j: int|
                        0 <= j < choices.len() && eval_linear_cmp(#[trigger] choices@[j], env);
                    assert(eval_linear_cmp(choices@[j], env));
                }
            }
            true
        },
        _ => false,
    }
}

pub(super) fn check_rows(
    ctx: &ArithContext,
    facts: &Vec<LinearCmp>,
    goals: &Vec<LinearCmp>,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(facts@, env) ==> #[trigger] holds(goals@, env),
{
    if !var_bounds_valid(&ctx.bounds) {
        return false;
    }
    let mut i = 0;
    while i < ctx.definitions.len()
        invariant
            i <= ctx.definitions.len(),
        decreases ctx.definitions.len() - i,
    {
        let d = &ctx.definitions[i];
        if d.divisor == 0 || d.q_var == d.r_var || !d.dividend.free_of_var(d.q_var)
            || !d.dividend.free_of_var(d.r_var) {
            return false;
        }
        i += 1;
    }
    let expanded = linear_facts(ctx, facts);
    if !prove(ctx, &expanded, goals, cert, MAX_CERT_DEPTH) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(facts@, env) implies #[trigger] holds(
            goals@,
            env,
        ) by {
            assert(holds(expanded@, env));
        }
    }
    true
}

/// Standalone obligations have no implicit variable bounds. For generated obligations only
/// the canonical thread index is bounded by the structurally checked launch.
pub open spec fn region_limits(ob: ArithObligation) -> Seq<(u32, u32)> {
    match ob {
        ArithObligation::SharedInBounds { region_id, smem_limit, .. } => seq![
            (region_id, smem_limit),
        ],
        _ => Seq::empty(),
    }
}

pub open spec fn valid_in(ob: ArithObligation, ctx: ArithContext) -> bool {
    match ob {
        ArithObligation::Formula { context, premises, conclusion } => forall|
            env: spec_fn(u32) -> int,
        |
            context_holds(context, env) && holds(premises@, env) ==> #[trigger] holds(
                conclusion@,
                env,
            ),
        ArithObligation::Exists { context, premises, vars, body } => forall|
            env: spec_fn(u32) -> int,
        |
            context_holds(context, env) && holds(premises@, env) ==> #[trigger] exists_body(
                vars@,
                body@,
                env,
            ),
        ArithObligation::OutputCoverage {
            context,
            premises,
            vars,
            guards,
            write_coords,
            target_coords,
        } => forall|env: spec_fn(u32) -> int|
            context_holds(context, env) && holds(premises@, env) ==> #[trigger] covers(
                vars@,
                guards@,
                write_coords@,
                target_coords@,
                env,
            ),
        ArithObligation::GlobalInBounds {
            dims,
            coords,
            box_dims,
            elem_strides,
            guards,
            ..
        } => bounds::global_in_bounds(ctx, guards@, dims@, coords@, box_dims@, elem_strides@),
        ArithObligation::SharedInBounds {
            byte_offset,
            width_bytes,
            smem_limit,
            guards,
            ..
        } => width_bytes > 0 && bounds::within(
            ctx,
            guards@,
            byte_offset,
            0,
            smem_limit - width_bytes,
        ),
        ArithObligation::U32OffsetNoOverflow {
            coords,
            dims,
            width_elems,
            elem_bytes,
            guards,
            ..
        } => bounds::offset_safe(ctx, guards@, coords@, dims@, width_elems, elem_bytes),
        ArithObligation::ElectOneUnique { guard, guards, .. } => shared::unique(
            ctx,
            guards@,
            guard,
        ),
        ArithObligation::LoopTerminates { loop_kind, bound, guards, .. } => forall|
            env: spec_fn(u32) -> int,
        |
            context_holds(ctx, env) && holds(guards@, env)
                ==> #[trigger] super::induction::terminates(loop_kind, bound, env),
        ArithObligation::MmaScaleMapping { sfa_row_expr, sfb_col_expr, guards, .. } => forall|
            env: spec_fn(u32) -> int,
        |
            holds(guards@, env) ==> #[trigger] super::lanes::scale_mapping(
                sfa_row_expr,
                sfb_col_expr,
                env,
            ),
        ArithObligation::Int32NoOverflow { expr, signed, guards, .. } => bounds::within(
            ctx,
            guards@,
            expr,
            if signed {
                -2147483648
            } else {
                0
            },
            if signed {
                2147483647
            } else {
                4294967295
            },
        ),
        ArithObligation::NullSlotExcluded { slot_expr, guards, .. } => forall|
            env: spec_fn(u32) -> int,
        |
            context_holds(ctx, env) && holds(guards@, env) ==> #[trigger] eval_linear_expr(
                slot_expr,
                env,
            ) != 0,
        ArithObligation::ClusterRankInBounds {
            dest_rank,
            cluster_ctas,
            guards,
            ..
        } => bounds::within(ctx, guards@, dest_rank, 0, cluster_ctas - 1),
        ArithObligation::SharedReadInitialized {
            byte_offset,
            width_bytes,
            guards,
            writers,
            swizzle,
            ..
        } => swizzle == SwizzleKind::Linear && shared::initialized(
            ctx,
            guards@,
            byte_offset,
            width_bytes,
            writers@,
        ),
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            swizzle,
            other_byte_offset,
            other_width_bytes,
            other_swizzle,
            require_distinct_threads,
            is_cluster,
            ..
        } => fast_prove::spec_fast_obligation_sound(ob, ctx.bounds@, region_limits(ob)) || (
        !is_cluster && require_distinct_threads && swizzle == SwizzleKind::Linear && other_swizzle
            == SwizzleKind::Linear && shared::separate(
            byte_offset,
            width_bytes,
            other_byte_offset,
            other_width_bytes,
        )),
        ArithObligation::TmaAligned { .. }
        | ArithObligation::GlobalAccessDisjoint { .. } => fast_prove::spec_fast_obligation_sound(
            ob,
            ctx.bounds@,
            region_limits(ob),
        ),
    }
}

pub open spec fn spec_arith_obligation_valid(ob: &ArithObligation) -> bool {
    exists|ctx: ArithContext|
        ctx.bounds@.len() == 0 && ctx.definitions@.len() == 0 && ctx.disjunctions@.len() == 0
            && #[trigger] valid_in(*ob, ctx)
}

fn check_fast(ob: &ArithObligation, ctx: &ArithContext) -> (ok: bool)
    ensures
        ok ==> valid_in(*ob, *ctx),
{
    let mut regions = Vec::new();
    if let ArithObligation::SharedInBounds { region_id, smem_limit, width_bytes, .. } = ob {
        if *width_bytes == 0 {
            return false;
        }
        regions.push((*region_id, *smem_limit));
    }
    if !fast_prove::fast_is_proved(ob, &ctx.bounds, &regions) {
        return false;
    }
    proof {
        assert(regions@ =~= region_limits(*ob));
        match ob {
            ArithObligation::GlobalInBounds {
                dims,
                coords,
                box_dims,
                elem_strides,
                guards,
                ..
            } => {
                assert forall|j: int, env: spec_fn(u32) -> int|
                    0 <= j < dims.len() && context_holds(*ctx, env) && holds(
                        guards@,
                        env,
                    ) implies #[trigger] bounds::axis_valid(
                    coords@[j],
                    dims@[j],
                    box_dims@[j],
                    elem_strides@[j],
                    env,
                ) by {
                    assert(vars_within_bounds(env, ctx.bounds@));
                    assert(box_dims@[j] >= 1 && elem_strides@[j] >= 1);
                    assert(eval_linear_expr(coords@[j], env) >= 0);
                }
            },
            ArithObligation::SharedInBounds { region_id, smem_limit, .. } => {
                assert(fast_prove::spec_region_limit(regions@, *region_id) == Some(*smem_limit));
            },
            _ => {},
        }
    }
    true
}

fn check_in(ob: &ArithObligation, ctx: &ArithContext, cert: &ArithProofCert) -> (ok: bool)
    ensures
        ok ==> valid_in(*ob, *ctx),
{
    if matches!(cert,ArithProofCert::FastProve) {
        return check_fast(ob, ctx);
    }
    match ob {
        ArithObligation::Formula { context, premises, conclusion } => check_rows(
            context,
            premises,
            conclusion,
            cert,
        ),
        ArithObligation::Exists { context, premises, vars, body } => {
            let ArithProofCert::WitnessInst { subst, inner } = cert else {
                return false;
            };
            let Some(rows) = witness_rows(vars, body, subst) else {
                return false;
            };
            if !check_rows(context, premises, &rows, inner) {
                return false;
            }
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*context, env) && holds(
                        premises@,
                        env,
                    ) implies #[trigger] exists_body(vars@, body@, env) by {
                    assert(holds(rows@, env));
                    assert(extends_env(vars@, env, instantiate(subst@, env)));
                }
            }
            true
        },
        ArithObligation::OutputCoverage {
            context,
            premises,
            vars,
            guards,
            write_coords,
            target_coords,
        } => {
            let ArithProofCert::WitnessInst { subst, inner } = cert else {
                return false;
            };
            let Some(rows) = coverage_rows(vars, guards, write_coords, target_coords, subst) else {
                return false;
            };
            if !check_rows(context, premises, &rows, inner) {
                return false;
            }
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*context, env) && holds(premises@, env) implies #[trigger] covers(
                    vars@,
                    guards@,
                    write_coords@,
                    target_coords@,
                    env,
                ) by {
                    assert(holds(rows@, env));
                }
            }
            true
        },
        ArithObligation::GlobalInBounds {
            dims,
            coords,
            box_dims,
            elem_strides,
            guards,
            ..
        } => bounds::check_global(ctx, guards, dims, coords, box_dims, elem_strides, cert),
        ArithObligation::SharedInBounds {
            byte_offset,
            width_bytes,
            smem_limit,
            guards,
            ..
        } => *width_bytes > 0 && bounds::check_range(
            ctx,
            guards,
            byte_offset,
            0,
            *smem_limit as i64 - *width_bytes as i64,
            cert,
        ),
        ArithObligation::U32OffsetNoOverflow {
            coords,
            dims,
            width_elems,
            elem_bytes,
            guards,
            ..
        } => bounds::check_offset(ctx, guards, coords, dims, *width_elems, *elem_bytes, cert),
        ArithObligation::ElectOneUnique { guard, guards, .. } => shared::check_unique(
            ctx,
            guards,
            guard,
            cert,
        ),
        ArithObligation::LoopTerminates {
            loop_kind,
            bound,
            guards,
            ..
        } => super::induction::check_loop(ctx, guards, *loop_kind, bound, cert),
        ArithObligation::MmaScaleMapping {
            sfa_row_expr,
            sfb_col_expr,
            guards,
            ..
        } => super::lanes::check_mapping(guards, sfa_row_expr, sfb_col_expr, cert),
        ArithObligation::Int32NoOverflow { expr, signed, guards, .. } => bounds::check_range(
            ctx,
            guards,
            expr,
            if *signed {
                -2147483648
            } else {
                0
            },
            if *signed {
                2147483647
            } else {
                4294967295
            },
            cert,
        ),
        ArithObligation::NullSlotExcluded { slot_expr, guards, .. } => bounds::check_nonzero(
            ctx,
            guards,
            slot_expr,
            cert,
        ),
        ArithObligation::ClusterRankInBounds {
            dest_rank,
            cluster_ctas,
            guards,
            ..
        } => bounds::check_range(ctx, guards, dest_rank, 0, *cluster_ctas as i64 - 1, cert),
        ArithObligation::SharedReadInitialized {
            byte_offset,
            width_bytes,
            guards,
            writers,
            swizzle,
            ..
        } => matches!(swizzle,SwizzleKind::Linear) && shared::check_initialized(
            ctx,
            guards,
            byte_offset,
            *width_bytes,
            writers,
            cert,
        ),
        ArithObligation::SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            swizzle,
            other_byte_offset,
            other_width_bytes,
            other_swizzle,
            require_distinct_threads,
            is_cluster,
            ..
        } => !*is_cluster && *require_distinct_threads && matches!(swizzle,SwizzleKind::Linear)
            && matches!(other_swizzle,SwizzleKind::Linear) && shared::check_separate(
            byte_offset,
            *width_bytes,
            other_byte_offset,
            *other_width_bytes,
            cert,
        ),
        ArithObligation::TmaAligned { .. } | ArithObligation::GlobalAccessDisjoint { .. } => false,
    }
}

/// Replay one certificate, without adding any implicit facts about unbound variables.
pub fn check_arith_obligation_cert(ob: &ArithObligation, cert: &ArithProofCert) -> (ok: bool)
    ensures
        ok ==> spec_arith_obligation_valid(ob),
{
    let ctx = ArithContext {
        bounds: Vec::new(),
        definitions: Vec::new(),
        disjunctions: Vec::new(),
    };
    check_in(ob, &ctx, cert)
}

#[derive(Debug,PartialEq,Eq)]
pub enum GeneralCheckErr {
    Structural(Violation),
    Rejected(crate::types::CheckRejection),
    InvalidContext,
    CertificateCount { expected: usize, actual: usize },
    Unproved { index: usize },
}

pub open spec fn valid_for_program(
    ob: ArithObligation,
    ctx: ArithContext,
    p: ProgramArithContext,
    threads: u32,
) -> bool {
    (if ob is SharedReadInitialized {
        super::writer::initialized(ob, p, threads, ctx)
    } else {
        valid_in(ob, ctx)
    }) || (pair::supported(ob) && forall|env: spec_fn(u32) -> int|
        !#[trigger] pair::collision(ob, p, threads, env))
}

fn check_program_obligation(
    ob: &ArithObligation,
    ctx: &ArithContext,
    p: &ProgramArithContext,
    threads: u32,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> valid_for_program(*ob, *ctx, *p, threads),
{
    if matches!(ob,ArithObligation::SharedReadInitialized{..}) {
        return super::writer::check(ob, p, threads, ctx, cert);
    }
    if !matches!(cert,ArithProofCert::FastProve)
        && matches!(ob,ArithObligation::GlobalAccessDisjoint{..}|ArithObligation::SharedAccessDisjoint{..}) {
        let Some((pair_ctx, rows)) = pair::collision_rows(ob, p, threads) else {
            return false;
        };
        let mut goals = Vec::new();
        push(
            &mut goals,
            LinearCmp { lhs: LinearExpr::constant(0), op: CmpOp::Lt, rhs: LinearExpr::constant(0) },
        );
        if !check_rows(&pair_ctx, &rows, &goals, cert) {
            return false;
        }
        proof {
            assert forall|env: spec_fn(u32) -> int|
                !#[trigger] pair::collision(*ob, *p, threads, env) by {
                assert(!holds(goals@, env));
            }
        }
        return true;
    }
    check_in(ob, ctx, cert)
}

/// Replay a single emitted VC in its program domain. This does not check the
/// program's structure or certify any other VC.
pub fn check_program_obligation_cert(
    ob: &ArithObligation,
    p: &ProgramArithContext,
    threads: u32,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> exists|ctx: ArithContext|
            (forall|env: spec_fn(u32) -> int|
                super::context::input_domain(*p, threads, env) ==> #[trigger] context_holds(
                    ctx,
                    env,
                )) && #[trigger] valid_for_program(*ob, ctx, *p, threads),
{
    let Some(ctx) = program_domain(p, threads) else {
        return false;
    };
    check_program_obligation(ob, &ctx, p, threads, cert)
}

fn check_all(
    p: &ProgramArithContext,
    threads: u32,
    obligations: &Vec<ArithObligation>,
    certs: &Vec<ArithProofCert>,
    ctx: &ArithContext,
) -> (res: Result<usize, GeneralCheckErr>)
    ensures
        res is Ok ==> res->Ok_0 == obligations.len() && obligations.len() == certs.len() && (forall|
            i: int,
        |
            0 <= i < obligations.len() ==> valid_for_program(
                #[trigger] obligations@[i],
                *ctx,
                *p,
                threads,
            )),
{
    if certs.len() != obligations.len() {
        return Err(
            GeneralCheckErr::CertificateCount { expected: obligations.len(), actual: certs.len() },
        );
    }
    let mut i = 0;
    while i < obligations.len()
        invariant
            i <= obligations.len(),
            obligations.len() == certs.len(),
            forall|j: int|
                0 <= j < i ==> valid_for_program(#[trigger] obligations@[j], *ctx, *p, threads),
        decreases obligations.len() - i,
    {
        if !check_program_obligation(&obligations[i], ctx, p, threads, &certs[i]) {
            return Err(GeneralCheckErr::Unproved { index: i });
        }
        i += 1;
    }
    Ok(i)
}

pub open spec fn valid_domain(
    ctx: ArithContext,
    p: ProgramArithContext,
    threads: u32,
    obligations: Seq<ArithObligation>,
) -> bool {
    &&& forall|env: spec_fn(u32) -> int|
        super::context::input_domain(p, threads, env) ==> #[trigger] context_holds(ctx, env)
    &&& forall|i: int|
        0 <= i < obligations.len() ==> #[trigger] valid_for_program(obligations[i], ctx, p, threads)
}

/// All returned obligations hold in a common arithmetic domain containing every
/// execution permitted by the declared input restrictions.
pub open spec fn checked_obligations(
    launch: LaunchContract,
    p: ProgramArithContext,
    obligations: Seq<ArithObligation>,
) -> bool {
    &&& vc_gen::launch_contract_valid(&launch)
    &&& vc_gen::writable_params_pairwise_disjoint(&launch)
    &&& super::arrays::read_only_contract(p, launch)
    &&& exists|ctx: ArithContext| #[trigger] valid_domain(ctx, p, launch.block_threads, obligations)
}

/// Return the generated obligations themselves so the composed checker can state
/// their validity, not just a count. No PTX decoder is part of this theorem.
pub(super) fn replay_obligations(
    prog: &CoreProgram,
    ctx: &ProgramArithContext,
    certs: &Vec<ArithProofCert>,
) -> (res: Result<Vec<ArithObligation>, GeneralCheckErr>)
    ensures
        res is Ok ==> res->Ok_0.len() == certs.len() && checked_obligations(
            prog.launch,
            *ctx,
            res->Ok_0@,
        ),
{
    let obligations = match vc_gen::emit_verified_obligations(&prog.body, &prog.launch) {
        Ok(v) => v,
        Err(e) => return Err(GeneralCheckErr::Structural(e)),
    };
    if !super::arrays::read_only_inputs(ctx, &prog.launch) {
        return Err(GeneralCheckErr::InvalidContext);
    }
    let Some(domain) = program_domain(ctx, prog.launch.block_threads) else {
        return Err(GeneralCheckErr::InvalidContext);
    };
    check_all(ctx, prog.launch.block_threads, &obligations, certs, &domain)?;
    proof {
        assert(valid_domain(domain, *ctx, prog.launch.block_threads, obligations@));
    }
    Ok(obligations)
}

/// Replay all obligations under the supplied IR contract and report their count.
pub fn check_general_program_with_context_and_certs(
    prog: &CoreProgram,
    ctx: &ProgramArithContext,
    certs: &Vec<ArithProofCert>,
) -> (res: Result<usize, GeneralCheckErr>)
    ensures
        res is Ok ==> res->Ok_0 == certs.len() && vc_gen::launch_contract_valid(&prog.launch)
            && vc_gen::writable_params_pairwise_disjoint(&prog.launch)
            && super::arrays::read_only_contract(*ctx, prog.launch),
{
    Ok(replay_obligations(prog, ctx, certs)?.len())
}

/// The context-free interface grants only the launch's flattened thread bound.
pub fn check_general_program_with_certs(prog: &CoreProgram, certs: &Vec<ArithProofCert>) -> (res:
    Result<usize, GeneralCheckErr>)
    ensures
        res is Ok ==> res->Ok_0 == certs.len() && vc_gen::launch_contract_valid(&prog.launch)
            && vc_gen::writable_params_pairwise_disjoint(&prog.launch),
{
    let ctx = ProgramArithContext {
        var_bounds: Vec::new(),
        euclidean_defs: Vec::new(),
        linear_defs: Vec::new(),
        thread_local_vars: Vec::new(),
        cta_local_vars: Vec::new(),
        cta_coord_vars: Vec::new(),
        dim_assumptions: Vec::new(),
        array_reads: Vec::new(),
        chunk_partitions: Vec::new(),
    };
    check_general_program_with_context_and_certs(prog, &ctx, certs)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use check_arith_obligation_cert as check;
    use ArithProofCert as Cert;

    fn c(n: i64) -> LinearExpr {
        LinearExpr::constant(n)
    }
    fn affine(id: u32, coeff: i64, constant: i64) -> LinearExpr {
        LinearExpr {
            terms: vec![LinearTerm {
                var_id: id,
                coeff,
                scope: VarScope::ThreadLocal,
            }],
            constant,
        }
    }
    fn x(id: u32) -> LinearExpr {
        affine(id, 1, 0)
    }
    fn cmp(lhs: LinearExpr, op: CmpOp, rhs: LinearExpr) -> LinearCmp {
        LinearCmp { lhs, op, rhs }
    }
    fn bound(var_id: u32, hi: i64) -> VarIntervalBound {
        VarIntervalBound {
            var_id,
            lo: 0,
            hi,
            scope: VarScope::ThreadLocal,
        }
    }
    fn ctx() -> ArithContext {
        ArithContext {
            bounds: vec![],
            definitions: vec![],
            disjunctions: vec![],
        }
    }
    fn formula(premises: Vec<LinearCmp>, goal: LinearCmp) -> ArithObligation {
        ArithObligation::Formula {
            context: ctx(),
            premises,
            conclusion: vec![goal],
        }
    }
    fn combine(weights: &[(usize, u64)], concl_weight: u64) -> Cert {
        Cert::Farkas {
            premise_weights: weights.to_vec(),
            concl_weight,
            var_lb_weights: vec![],
            var_ub_weights: vec![],
        }
    }
    fn f(weights: &[(usize, u64)]) -> Cert {
        combine(weights, 1)
    }
    fn range(upper: bool) -> Cert {
        Cert::Farkas {
            premise_weights: vec![],
            concl_weight: 1,
            var_lb_weights: if upper { vec![] } else { vec![(0, 1)] },
            var_ub_weights: if upper { vec![(0, 1)] } else { vec![] },
        }
    }
    fn all(parts: Vec<Cert>) -> Cert {
        Cert::Conjunction { parts }
    }

    #[test]
    fn farkas_guarded_strided_global_bounds() {
        for n in [2, 3] {
            let mut guards = vec![];
            let mut parts = vec![];
            for i in 0..n {
                guards.push(cmp(c(0), CmpOp::Le, x(i)));
                guards.push(cmp(x(i), CmpOp::Lt, c(10)));
                parts.push(f(&[(2 * i as usize, 1)]));
                parts.push(f(&[(2 * i as usize + 1, 1)]));
            }
            let mut ob = ArithObligation::GlobalInBounds {
                site_id: 0,
                buf_id: 0,
                dims: (0..n).map(|_| c(16)).collect(),
                coords: (0..n).map(x).collect(),
                box_dims: vec![8; n as usize],
                elem_strides: vec![3; n as usize],
                guards,
            };
            let cert = all(parts);
            assert!(!check(&ob, &Cert::FastProve));
            assert!(check(&ob, &cert));
            if let ArithObligation::GlobalInBounds { dims, .. } = &mut ob {
                dims[1] = c(15);
            }
            assert!(!check(&ob, &cert));
        }
    }

    #[test]
    fn farkas_residual_zero_constant_unknown_index_and_overflow() {
        let ob = formula(vec![cmp(x(0), CmpOp::Le, c(4))], cmp(x(0), CmpOp::Le, c(4)));
        assert!(check(&ob, &f(&[(0, 1)])));
        assert!(!check(&ob, &f(&[(0, 2)])));
        assert!(!check(&ob, &f(&[(1, 1)])));
        assert!(!check(&ob, &range(true)));
        assert!(!check(&ob, &combine(&[], 0)));
        let bad = formula(vec![cmp(x(0), CmpOp::Le, c(4))], cmp(x(0), CmpOp::Lt, c(4)));
        assert!(!check(&bad, &f(&[(0, 1)])));
        let huge = formula(
            vec![cmp(affine(0, i64::MAX, 0), CmpOp::Le, c(0))],
            cmp(x(0), CmpOp::Le, c(0)),
        );
        assert!(!check(&huge, &f(&[(0, u64::MAX), (0, u64::MAX)])));
        let wide = formula(
            vec![cmp(affine(0, i64::MAX, 0), CmpOp::Le, c(0))],
            cmp(affine(0, i64::MAX, 0), CmpOp::Le, c(0)),
        );
        assert!(check(&wide, &combine(&[(0, u64::MAX)], u64::MAX)));
    }

    #[test]
    fn farkas_equality_premise_and_negated_disequality() {
        let ob = formula(vec![cmp(c(7), CmpOp::Eq, x(0))], cmp(x(0), CmpOp::Ne, c(0)));
        assert!(check(&ob, &f(&[(0, 1)])));
        let negative = formula(vec![cmp(x(0), CmpOp::Lt, c(0))], cmp(x(0), CmpOp::Ne, c(0)));
        assert!(check(&negative, &f(&[(0, 1)])));
    }

    #[test]
    fn case_split_requires_two_complete_branch_proofs() {
        let ob = formula(vec![cmp(x(0), CmpOp::Le, c(0))], cmp(x(0), CmpOp::Lt, c(1)));
        let split = |gt| Cert::CaseSplit {
            expr: x(0),
            bound: 0,
            le_branch: Box::new(f(&[(1, 1)])),
            gt_branch: Box::new(gt),
        };
        assert!(check(&ob, &split(combine(&[(0, 1), (1, 1)], 0))));
        assert!(!check(&ob, &split(all(vec![]))));
    }

    #[test]
    fn euclidean_ceil_tile_bound_to_dividend_and_remainder() {
        let mut context = ctx();
        context.definitions.push(EuclideanBinding {
            dividend: affine(0, 1, 7),
            divisor: 8,
            q_var: 1,
            r_var: 2,
        });
        let ob = ArithObligation::Formula {
            context,
            premises: vec![],
            conclusion: vec![
                cmp(affine(1, 8, 0), CmpOp::Le, affine(0, 1, 7)),
                cmp(x(0), CmpOp::Le, affine(1, 8, 0)),
                cmp(x(2), CmpOp::Lt, c(8)),
            ],
        };
        let cert = |divisor, q_var, offset| Cert::EuclideanDef {
            dividend: affine(0, 1, offset),
            divisor,
            q_var,
            r_var: 2,
            inner: Box::new(all(vec![
                f(&[(1, 1), (3, 1)]),
                f(&[(0, 1), (2, 1)]),
                f(&[(2, 1)]),
            ])),
        };
        assert!(check(&ob, &cert(8, 1, 7)));
        assert!(!check(&ob, &cert(0, 1, 7)));
        assert!(!check(&ob, &cert(7, 1, 7)));
        assert!(!check(&ob, &cert(8, 3, 7)));
        assert!(!check(&ob, &cert(8, 1, 0)));
    }

    #[test]
    fn disjunction_requires_every_alternative() {
        let mut context = ctx();
        context
            .disjunctions
            .push(vec![cmp(x(0), CmpOp::Lt, c(5)), cmp(x(0), CmpOp::Le, c(5))]);
        let ob = ArithObligation::Formula {
            context,
            premises: vec![],
            conclusion: vec![cmp(x(0), CmpOp::Le, c(5))],
        };
        let cert = |n| Cert::DisjElim {
            premise_idx: 0,
            branches: (0..n).map(|_| f(&[(0, 1)])).collect(),
        };
        assert!(check(&ob, &cert(2)));
        assert!(!check(&ob, &cert(1)));
        assert!(!check(&ob, &cert(3)));
    }

    #[test]
    fn bounded_existential_substitution_rejects_wrong_id_capture_and_range() {
        let ob = ArithObligation::Exists {
            context: ctx(),
            premises: vec![],
            vars: vec![bound(3, 7)],
            body: vec![cmp(c(1), CmpOp::Le, x(3))],
        };
        let cert = |subst| Cert::WitnessInst {
            subst,
            inner: Box::new(all(vec![f(&[]), f(&[]), f(&[])])),
        };
        assert!(check(&ob, &cert(vec![(3, c(7))])));
        for subst in [
            vec![],
            vec![(4, c(7))],
            vec![(3, c(8))],
            vec![(3, c(0))],
            vec![(3, x(3))],
            vec![(3, c(4)), (3, c(5))],
        ] {
            assert!(!check(&ob, &cert(subst)));
        }
    }

    #[test]
    fn dense_and_scatter_coverage_use_bounded_writer_coordinates() {
        for scatter in [false, true] {
            let mut context = ctx();
            context.bounds.push(bound(0, 7));
            let address = |id| if scatter { affine(id, -1, 7) } else { x(id) };
            let ob = ArithObligation::OutputCoverage {
                context,
                premises: vec![],
                vars: vec![bound(1, 7)],
                guards: vec![],
                write_coords: vec![address(1)],
                target_coords: vec![x(0)],
            };
            let cert = |w| Cert::WitnessInst {
                subst: vec![(1, w)],
                inner: Box::new(all(vec![range(scatter), range(!scatter), f(&[]), f(&[])])),
            };
            assert!(check(&ob, &cert(address(0))));
            assert!(!check(&ob, &cert(c(8))));
            assert!(!check(&ob, &cert(c(3))));
        }
    }

    fn separation() -> Cert {
        Cert::DisjElim {
            premise_idx: 0,
            branches: vec![combine(&[(0, 1), (2, 4)], 0), combine(&[(1, 1), (2, 4)], 0)],
        }
    }
    fn same_thread() -> Cert {
        Cert::WitnessInst {
            subst: vec![],
            inner: Box::new(all(vec![f(&[]), f(&[])])),
        }
    }
    fn shared_program() -> CoreProgram {
        let launch = LaunchContract {
            target_sm: TargetArch::Sm120a,
            cuda_minor_version: 0,
            block_threads: 32,
            static_smem_bytes: 128,
            dynamic_smem_bytes: 0,
            max_smem_limit: 128,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl_enabled: false,
            buffers: vec![],
            entry_params: vec![],
            shared_regions: vec![SharedRegionContract {
                region_id: 1,
                size_bytes: 128,
                align_bytes: 16,
                is_dynamic: false,
            }],
            tensor_maps: vec![],
            warpgroup_id_var: None,
            warp_id_var: None,
            world_size: None,
            rank_var: None,
            sync_channels: vec![],
        };
        let store = CoreInst::SharedStore {
            region_id: 1,
            byte_offset: affine(0, 4, 0),
            width_bytes: 4,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
        };
        let load = CoreInst::SharedLoad {
            region_id: 1,
            byte_offset: affine(0, 4, 0),
            width_bytes: 4,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
        };
        CoreProgram {
            launch,
            body: vec![
                CoreStmt::Inst {
                    site_id: 1,
                    inst: store,
                },
                CoreStmt::Inst {
                    site_id: 2,
                    inst: CoreInst::BarSync,
                },
                CoreStmt::Inst {
                    site_id: 3,
                    inst: load,
                },
            ],
        }
    }
    #[test]
    fn shared_stride_separation_and_writer_witness() {
        let prog = shared_program();
        let mut obs = vc_gen::emit_verified_obligations(&prog.body, &prog.launch).unwrap();
        assert!(check(&obs[1], &separation()));
        if let ArithObligation::SharedAccessDisjoint { width_bytes, .. } = &mut obs[1] {
            *width_bytes = 5;
        }
        assert!(!check(&obs[1], &separation()));
        assert!(check(&obs[3], &same_thread()));
        if let ArithObligation::SharedReadInitialized { writers, .. } = &mut obs[3] {
            writers[0].width_bytes = 3;
        }
        assert!(!check(&obs[3], &same_thread()));
    }
    #[test]
    fn general_program_checks_every_obligation_after_bar_sync() {
        let mut prog = shared_program();
        let mut certs = vec![
            Cert::FastProve,
            separation(),
            Cert::FastProve,
            same_thread(),
        ];
        assert_eq!(check_general_program_with_certs(&prog, &certs), Ok(4));
        certs.pop();
        assert_eq!(
            check_general_program_with_certs(&prog, &certs),
            Err(GeneralCheckErr::CertificateCount {
                expected: 4,
                actual: 3
            })
        );
        certs.push(Cert::FastProve);
        assert_eq!(
            check_general_program_with_certs(&prog, &certs),
            Err(GeneralCheckErr::Unproved { index: 3 })
        );
        certs.push(same_thread());
        assert_eq!(
            check_general_program_with_certs(&prog, &certs),
            Err(GeneralCheckErr::CertificateCount {
                expected: 4,
                actual: 5
            })
        );
        prog.launch.block_threads = 0;
        assert!(matches!(
            check_general_program_with_certs(&prog, &certs),
            Err(GeneralCheckErr::Structural(_))
        ));
    }

    #[test]
    fn u32_offset_checks_the_exclusive_byte_end() {
        let make = |inner| ArithObligation::U32OffsetNoOverflow {
            site_id: 1,
            buf_id: 2,
            coords: vec![c(inner), c(32767)],
            dims: vec![c(32768), c(32768)],
            width_elems: 2,
            elem_bytes: 4,
            guards: vec![],
        };
        let cert = all((0..4).map(|_| f(&[])).collect());
        assert!(check(&make(32766), &cert));
        assert!(!check(&make(32767), &cert));
        assert!(!check(&make(-1), &cert));
    }

    #[test]
    fn election_requires_a_unique_thread() {
        let ob = |id| ArithObligation::ElectOneUnique {
            site_id: 1,
            guard: cmp(x(id), CmpOp::Eq, c(7)),
            guards: vec![],
        };
        let cert = all(vec![f(&[(1, 1)]), f(&[(0, 1)])]);
        assert!(check(&ob(0), &cert));
        assert!(!check(&ob(2), &cert));
    }

    #[test]
    fn loop_termination_includes_the_bottom_test_increment() {
        let make = |loop_kind, op, init, step, limit| ArithObligation::LoopTerminates {
            site_id: 2,
            loop_kind,
            bound: LoopBound {
                iv_var_id: 1,
                iv_scope: VarScope::ThreadLocal,
                iv_coeff: 1,
                op,
                bound: c(limit),
                init: c(init),
                step,
                min_repr: 0,
                max_repr: 10,
                body_guard: None,
                toggle_var_id: None,
                stage_var_shifts: vec![],
            },
            guards: vec![],
        };
        let cert = all(vec![f(&[]), f(&[]), f(&[])]);
        assert!(check(
            &make(GeneralLoopKind::While, CmpOp::Lt, 0, 1, 10),
            &cert
        ));
        assert!(check(
            &make(GeneralLoopKind::While, CmpOp::Gt, 10, -1, 0),
            &cert
        ));
        assert!(!check(
            &make(GeneralLoopKind::While, CmpOp::Lt, 0, -1, 10),
            &cert
        ));
        assert!(!check(
            &make(GeneralLoopKind::DoWhile, CmpOp::Lt, 0, 1, 10),
            &cert
        ));
        assert!(check(
            &make(GeneralLoopKind::DoWhile, CmpOp::Lt, 0, 1, 9),
            &cert
        ));
    }

    #[test]
    fn scale_mapping_checks_all_lane_residues() {
        let make = |row| ArithObligation::MmaScaleMapping {
            site_id: 1,
            kind: MmaKind::M16N8K32MxFp8,
            sfa_row_expr: c(row),
            sfb_col_expr: c(0),
            guards: vec![cmp(c(0), CmpOp::Le, x(0)), cmp(x(0), CmpOp::Le, c(0))],
        };
        let mut parts = vec![all((0..4).map(|_| f(&[])).collect())];
        for _ in 1..32 {
            let impossible =
                |index| all((0..4).map(|_| combine(&[(index, 1), (2, 32)], 0)).collect());
            parts.push(Cert::CaseSplit {
                expr: x(0),
                bound: -1,
                le_branch: Box::new(impossible(0)),
                gt_branch: Box::new(impossible(1)),
            });
        }
        let cert = all(parts);
        assert!(check(&make(0), &cert));
        assert!(!check(&make(1), &cert));
    }

    #[test]
    fn equality_requires_both_orders() {
        let ob = formula(
            vec![cmp(x(0), CmpOp::Le, c(4)), cmp(c(4), CmpOp::Le, x(0))],
            cmp(x(0), CmpOp::Eq, c(4)),
        );
        assert!(check(&ob, &all(vec![f(&[(0, 1)]), f(&[(1, 1)])])));
        assert!(!check(&ob, &all(vec![f(&[(0, 1)]), f(&[(0, 1)])])));
    }

    #[test]
    fn another_thread_can_supply_a_bounded_shared_writer() {
        let mut prog = shared_program();
        if let CoreStmt::Inst {
            inst: CoreInst::SharedLoad { byte_offset, .. },
            ..
        } = &mut prog.body[2]
        {
            *byte_offset = c(12);
        }
        let replay = |id| {
            check_general_program_with_certs(
                &prog,
                &vec![
                    Cert::FastProve,
                    separation(),
                    Cert::FastProve,
                    Cert::WitnessInst {
                        subst: vec![(0, c(id))],
                        inner: Box::new(all((0..4).map(|_| f(&[])).collect())),
                    },
                ],
            )
        };
        assert_eq!(replay(3), Ok(4));
        assert_eq!(replay(4), Err(GeneralCheckErr::Unproved { index: 3 }));
    }
}
