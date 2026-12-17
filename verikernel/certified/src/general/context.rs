//! The domain is a caller-supplied contract on the IR, not evidence about PTX bytes.
//! The upper half of the identifier space is reserved for the second execution.
use super::ir::*;
use super::shared::THREAD_ID;
use super::subst::push;
#[cfg(verus_only)]
use super::{
    arith_cert::{any_holds, context_holds, definition_holds},
    farkas::holds,
};
#[cfg(verus_only)]
use crate::{
    lifting::{eval_linear_expr, eval_linear_terms},
    linear::{eval_linear_cmp, vars_within_bounds},
};
use vstd::prelude::*;

verus! {

pub type ArithPred = LinearCmp;

/// An explicit restriction on an immutable input, not inferred from its uses.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ArrayElemInvariant {
    None,
    Unique,
    UniqueExcept { sentinel: i64 },
}

/// The value symbol denotes one element of the input at this flat element index.
#[derive(Debug)]
pub struct ArrayReadDef {
    pub val_var: u32,
    pub buf_id: u32,
    pub flat_index: LinearExpr,
    pub invariant: ArrayElemInvariant,
}

/// Paired sequence metadata describes nonempty, disjoint half-open chunk ranges.
#[derive(Copy, Clone, Debug)]
pub struct ChunkPartitionInvariant {
    pub starts_buf: u32,
    pub counts_buf: u32,
    pub total_chunks_var: u32,
}

/// Extra universally quantified input restrictions and definitions. Variables not
/// declared local are grid-uniform. Coordinates, unlike other CTA-local values,
/// determine the identity of a CTA. Omitted axes are singleton dimensions.
#[derive(Debug, Default)]
pub struct ProgramArithContext {
    pub var_bounds: Vec<(u32, i64, i64)>,
    pub euclidean_defs: Vec<(u32, u32, LinearExpr, u64)>,
    pub linear_defs: Vec<(u32, LinearExpr)>,
    pub thread_local_vars: Vec<u32>,
    pub cta_local_vars: Vec<u32>,
    pub cta_coord_vars: Vec<u32>,
    pub dim_assumptions: Vec<ArithPred>,
    pub array_reads: Vec<ArrayReadDef>,
    pub chunk_partitions: Vec<ChunkPartitionInvariant>,
}

pub const SHADOW: u32 = 2147483648;

pub open spec fn local(p: ProgramArithContext, id: u32, global: bool) -> bool {
    id == THREAD_ID || p.thread_local_vars@.contains(id) || (global && p.cta_local_vars@.contains(
        id,
    ))
}

pub open spec fn execution(
    p: ProgramArithContext,
    second: bool,
    global: bool,
    env: spec_fn(u32) -> int,
) -> spec_fn(u32) -> int {
    |id: u32|
        if second && local(p, id, global) {
            env((id + SHADOW) as u32)
        } else {
            env(id)
        }
}

pub open spec fn input_domain(
    p: ProgramArithContext,
    threads: u32,
    env: spec_fn(u32) -> int,
) -> bool {
    &&& 0 <= env(THREAD_ID) < threads
    &&& forall|i: int|
        0 <= i < p.var_bounds@.len() ==> {
            let b = #[trigger] p.var_bounds@[i];
            b.1 <= env(b.0) <= b.2
        }
    &&& forall|i: int|
        0 <= i < p.euclidean_defs@.len() ==> {
            let d = #[trigger] p.euclidean_defs@[i];
            let n = eval_linear_expr(d.2, env);
            d.3 > 0 && env(d.0) == n / (d.3 as int) && env(d.1) == n % (d.3 as int)
        }
    &&& forall|i: int|
        0 <= i < p.linear_defs@.len() ==> {
            let d = #[trigger] p.linear_defs@[i];
            env(d.0) == eval_linear_expr(d.1, env)
        }
    &&& holds(p.dim_assumptions@, env)
    &&& super::chunks::bounded(p, env)
}

pub(super) fn contains_id(ids: &Vec<u32>, id: u32) -> (yes: bool)
    ensures
        yes == ids@.contains(id),
{
    let mut i = 0;
    while i < ids.len()
        invariant
            i <= ids.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] ids@[j] != id,
        decreases ids.len() - i,
    {
        if ids[i] == id {
            return true;
        }
        i += 1;
    }
    false
}

pub(super) fn symbol(p: &ProgramArithContext, id: u32, second: bool, global: bool) -> (r: Option<
    u32,
>)
    ensures
        r is Some ==> id < SHADOW && forall|env: spec_fn(u32) -> int| #[trigger]
            env(r->Some_0) == execution(*p, second, global, env)(id),
{
    if id >= SHADOW {
        return None;
    }
    if second && (id == THREAD_ID || contains_id(&p.thread_local_vars, id) || (global
        && contains_id(&p.cta_local_vars, id))) {
        Some(id + SHADOW)
    } else {
        Some(id)
    }
}

pub(super) fn rename(p: &ProgramArithContext, e: &LinearExpr, second: bool, global: bool) -> (r:
    Option<LinearExpr>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_expr(r->Some_0, env) == eval_linear_expr(
                *e,
                execution(*p, second, global, env),
            ),
{
    let mut terms = Vec::new();
    let mut i = 0;
    while i < e.terms.len()
        invariant
            i <= e.terms.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(terms@, env) == eval_linear_terms(
                    e.terms@.take(i as int),
                    execution(*p, second, global, env),
                ),
        decreases e.terms.len() - i,
    {
        let t = e.terms[i];
        let var_id = symbol(p, t.var_id, second, global)?;
        if (!matches!(t.scope,VarScope::WorldUniform | VarScope::CtaUniform) && t.var_id
            != THREAD_ID && !contains_id(&p.thread_local_vars, t.var_id)) || (
        matches!(t.scope,VarScope::CtaUniform) && !contains_id(&p.cta_local_vars, t.var_id)
            && !contains_id(&p.thread_local_vars, t.var_id)) {
            return None;
        }
        let next = LinearTerm { var_id, coeff: t.coeff, scope: t.scope };
        let ghost before = terms@;
        terms.push(next);
        proof {
            assert(e.terms@.take(i + 1) =~= e.terms@.take(i as int).push(t));
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_terms(terms@, env) == eval_linear_terms(
                    e.terms@.take(i + 1),
                    execution(*p, second, global, env),
                ) by {
                crate::linear::lemma_eval_linear_terms_push(before, next, env);
                crate::linear::lemma_eval_linear_terms_push(
                    e.terms@.take(i as int),
                    t,
                    execution(*p, second, global, env),
                );
                assert(env(var_id) == execution(*p, second, global, env)(t.var_id));
            }
        }
        i += 1;
    }
    assert(e.terms@.take(i as int) =~= e.terms@);
    Some(LinearExpr { terms, constant: e.constant })
}

pub(super) fn comparison(p: &ProgramArithContext, c: &LinearCmp, second: bool, global: bool) -> (r:
    Option<LinearCmp>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            eval_linear_cmp(r->Some_0, env) == eval_linear_cmp(
                *c,
                execution(*p, second, global, env),
            ),
{
    Some(
        LinearCmp {
            lhs: rename(p, &c.lhs, second, global)?,
            op: c.op,
            rhs: rename(p, &c.rhs, second, global)?,
        },
    )
}

pub(super) fn variable(id: u32) -> (e: LinearExpr)
    ensures
        forall|env: spec_fn(u32) -> int| #[trigger] eval_linear_expr(e, env) == env(id),
{
    proof {
        reveal_with_fuel(eval_linear_terms, 2);
    }
    LinearExpr::single_var(id, VarScope::ThreadLocal)
}

fn add_bound(ctx: &mut ArithContext, b: VarIntervalBound)
    ensures
        forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && b.lo <= env(b.var_id) <= b.hi
                ==> #[trigger] context_holds(*final(ctx), env),
{
    ctx.bounds.push(b);
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && b.lo <= env(b.var_id)
                <= b.hi implies #[trigger] context_holds(*ctx, env) by {
            assert forall|i: int| 0 <= i < ctx.bounds.len() implies (#[trigger] ctx.bounds@[i]).lo
                <= env(ctx.bounds@[i].var_id) <= ctx.bounds@[i].hi by {
                if i < old(ctx).bounds.len() {
                    assert(ctx.bounds@[i] == old(ctx).bounds@[i]);
                }
            }
        }
    }
}

fn add_definition(ctx: &mut ArithContext, d: EuclideanBinding)
    ensures
        forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && definition_holds(d, env) ==> #[trigger] context_holds(
                *final(ctx),
                env,
            ),
{
    ctx.definitions.push(d);
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && definition_holds(
                d,
                env,
            ) implies #[trigger] context_holds(*ctx, env) by {
            assert forall|i: int| 0 <= i < ctx.definitions.len() implies definition_holds(
                #[trigger] ctx.definitions@[i],
                env,
            ) by {
                if i < old(ctx).definitions.len() {
                    assert(ctx.definitions@[i] == old(ctx).definitions@[i]);
                }
            }
        }
    }
}

pub(super) fn add_choices(ctx: &mut ArithContext, rows: Vec<LinearCmp>)
    ensures
        forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && any_holds(rows@, env) ==> #[trigger] context_holds(
                *final(ctx),
                env,
            ),
{
    ctx.disjunctions.push(rows);
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && any_holds(rows@, env) implies #[trigger] context_holds(
            *ctx,
            env,
        ) by {
            assert forall|i: int| 0 <= i < ctx.disjunctions.len() implies any_holds(
                (#[trigger] ctx.disjunctions@[i])@,
                env,
            ) by {
                if i < old(ctx).disjunctions.len() {
                    assert(ctx.disjunctions@[i] == old(ctx).disjunctions@[i]);
                }
            }
        }
    }
}

pub(super) fn add_fact(ctx: &mut ArithContext, c: LinearCmp)
    ensures
        forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && eval_linear_cmp(c, env) ==> #[trigger] context_holds(
                *final(ctx),
                env,
            ),
{
    let mut rows = Vec::new();
    rows.push(c);
    assert(rows@[0] == c);
    add_choices(ctx, rows);
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && eval_linear_cmp(
                c,
                env,
            ) implies #[trigger] context_holds(*ctx, env) by {
            assert(eval_linear_cmp(rows@[0], env));
        }
    }
}

pub(super) fn add_execution(
    ctx: &mut ArithContext,
    p: &ProgramArithContext,
    threads: u32,
    second: bool,
    global: bool,
) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            context_holds(*old(ctx), env) && input_domain(
                *p,
                threads,
                execution(*p, second, global, env),
            ) ==> #[trigger] context_holds(*final(ctx), env),
{
    let tid = symbol(p, THREAD_ID, second, global)?;
    add_bound(
        ctx,
        VarIntervalBound {
            var_id: tid,
            lo: 0,
            hi: threads as i64 - 1,
            scope: VarScope::ThreadLocal,
        },
    );
    let mut i = 0;
    while i < p.var_bounds.len()
        invariant
            i <= p.var_bounds.len(),
            forall|env: spec_fn(u32) -> int|
                context_holds(*old(ctx), env) && input_domain(
                    *p,
                    threads,
                    execution(*p, second, global, env),
                ) ==> #[trigger] context_holds(*ctx, env),
        decreases p.var_bounds.len() - i,
    {
        let (id, lo, hi) = p.var_bounds[i];
        if lo > hi || (id == THREAD_ID && (lo != 0 || hi != threads as i64 - 1)) {
            return None;
        }
        let var_id = symbol(p, id, second, global)?;
        let scope = if contains_id(&p.thread_local_vars, id) {
            VarScope::ThreadLocal
        } else if contains_id(&p.cta_local_vars, id) {
            VarScope::CtaUniform
        } else {
            VarScope::WorldUniform
        };
        if id != THREAD_ID && (!second || id != var_id) {
            add_bound(ctx, VarIntervalBound { var_id, lo, hi, scope });
        }
        i += 1;
    }
    i = 0;
    while i < p.euclidean_defs.len()
        invariant
            i <= p.euclidean_defs.len(),
            forall|env: spec_fn(u32) -> int|
                context_holds(*old(ctx), env) && input_domain(
                    *p,
                    threads,
                    execution(*p, second, global, env),
                ) ==> #[trigger] context_holds(*ctx, env),
        decreases p.euclidean_defs.len() - i,
    {
        let d = &p.euclidean_defs[i];
        if d.3 == 0 || d.3 > i64::MAX as u64 || d.0 == d.1 || !d.2.free_of_var(d.0)
            || !d.2.free_of_var(d.1) {
            return None;
        }
        let q_var = symbol(p, d.0, second, global)?;
        let r_var = symbol(p, d.1, second, global)?;
        let dividend = rename(p, &d.2, second, global)?;
        let def = EuclideanBinding { q_var, r_var, dividend, divisor: d.3 };
        proof {
            assert forall|env: spec_fn(u32) -> int|
                input_domain(
                    *p,
                    threads,
                    execution(*p, second, global, env),
                ) implies #[trigger] definition_holds(def, env) by {
                assert(p.euclidean_defs@[i as int] == *d);
                assert(env(q_var) == execution(*p, second, global, env)(d.0));
                assert(env(r_var) == execution(*p, second, global, env)(d.1));
            }
        }
        add_definition(ctx, def);
        i += 1;
    }
    i = 0;
    while i < p.linear_defs.len()
        invariant
            i <= p.linear_defs.len(),
            forall|env: spec_fn(u32) -> int|
                context_holds(*old(ctx), env) && input_domain(
                    *p,
                    threads,
                    execution(*p, second, global, env),
                ) ==> #[trigger] context_holds(*ctx, env),
        decreases p.linear_defs.len() - i,
    {
        let d = &p.linear_defs[i];
        let lhs = variable(symbol(p, d.0, second, global)?);
        let rhs = rename(p, &d.1, second, global)?;
        add_fact(ctx, LinearCmp { lhs, op: CmpOp::Eq, rhs });
        i += 1;
    }
    i = 0;
    while i < p.dim_assumptions.len()
        invariant
            i <= p.dim_assumptions.len(),
            forall|env: spec_fn(u32) -> int|
                context_holds(*old(ctx), env) && input_domain(
                    *p,
                    threads,
                    execution(*p, second, global, env),
                ) ==> #[trigger] context_holds(*ctx, env),
        decreases p.dim_assumptions.len() - i,
    {
        let c = comparison(p, &p.dim_assumptions[i], second, global)?;
        add_fact(ctx, c);
        i += 1;
    }
    super::chunks::add_bounds(ctx, p, second, global)
}

fn fresh(ids: &mut Vec<u32>, id: u32) -> bool {
    if id >= SHADOW || contains_id(ids, id) {
        return false;
    }
    ids.push(id);
    true
}

fn validate(p: &ProgramArithContext) -> bool {
    if p.cta_coord_vars.len() > 3 {
        return false;
    }
    let mut locals = Vec::new();
    let mut i = 0;
    while i < p.thread_local_vars.len()
        invariant
            i <= p.thread_local_vars.len(),
        decreases p.thread_local_vars.len() - i,
    {
        if !fresh(&mut locals, p.thread_local_vars[i]) {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < p.cta_local_vars.len()
        invariant
            i <= p.cta_local_vars.len(),
        decreases p.cta_local_vars.len() - i,
    {
        let id = p.cta_local_vars[i];
        if id == THREAD_ID || !fresh(&mut locals, id) {
            return false;
        }
        i += 1;
    }
    let mut bounds = Vec::new();
    i = 0;
    while i < p.var_bounds.len()
        invariant
            i <= p.var_bounds.len(),
        decreases p.var_bounds.len() - i,
    {
        if !fresh(&mut bounds, p.var_bounds[i].0) {
            return false;
        }
        i += 1;
    }
    let mut defined = Vec::new();
    defined.push(THREAD_ID);
    i = 0;
    while i < p.cta_coord_vars.len()
        invariant
            i <= p.cta_coord_vars.len(),
        decreases p.cta_coord_vars.len() - i,
    {
        let id = p.cta_coord_vars[i];
        if !contains_id(&p.cta_local_vars, id) || !contains_id(&bounds, id) || !fresh(
            &mut defined,
            id,
        ) {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < p.euclidean_defs.len()
        invariant
            i <= p.euclidean_defs.len(),
        decreases p.euclidean_defs.len() - i,
    {
        let d = &p.euclidean_defs[i];
        if !fresh(&mut defined, d.0) || !fresh(&mut defined, d.1) {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < p.linear_defs.len()
        invariant
            i <= p.linear_defs.len(),
        decreases p.linear_defs.len() - i,
    {
        let d = &p.linear_defs[i];
        if !fresh(&mut defined, d.0) || !d.1.free_of_var(d.0) {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < p.array_reads.len()
        invariant
            i <= p.array_reads.len(),
        decreases p.array_reads.len() - i,
    {
        let a = &p.array_reads[i];
        if !fresh(&mut defined, a.val_var) || !contains_id(&bounds, a.val_var) || !contains_id(
            &locals,
            a.val_var,
        ) || !a.flat_index.free_of_var(a.val_var) || rename(
            p,
            &a.flat_index,
            false,
            true,
        ).is_none() {
            return false;
        }
        let mut j = 0;
        while j < i
            invariant
                j <= i <= p.array_reads.len(),
            decreases i - j,
        {
            let b = &p.array_reads[j];
            if b.buf_id == a.buf_id && !super::arrays::same_invariant(a.invariant, b.invariant) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < p.chunk_partitions.len()
        invariant
            i <= p.chunk_partitions.len(),
        decreases p.chunk_partitions.len() - i,
    {
        let d = p.chunk_partitions[i];
        if d.starts_buf == d.counts_buf || d.total_chunks_var == THREAD_ID || !contains_id(
            &bounds,
            d.total_chunks_var,
        ) || contains_id(&locals, d.total_chunks_var) {
            return false;
        }
        i += 1;
    }
    true
}

pub fn program_domain(p: &ProgramArithContext, threads: u32) -> (r: Option<ArithContext>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            input_domain(*p, threads, env) ==> #[trigger] context_holds(r->Some_0, env),
{
    if threads == 0 || !validate(p) {
        return None;
    }
    let mut ctx = ArithContext {
        bounds: Vec::new(),
        definitions: Vec::new(),
        disjunctions: Vec::new(),
    };
    let ghost empty = ctx;
    add_execution(&mut ctx, p, threads, false, false)?;
    proof {
        assert forall|env: spec_fn(u32) -> int|
            input_domain(*p, threads, env) implies #[trigger] context_holds(ctx, env) by {
            assert(context_holds(empty, env));
            assert(execution(*p, false, false, env) =~= env);
        }
    }
    Some(ctx)
}

/// Materialize singleton context facts and the reverse direction of equalities.
pub fn linear_facts(ctx: &ArithContext, guards: &Vec<LinearCmp>) -> (rows: Vec<LinearCmp>)
    ensures
        forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) ==> #[trigger] holds(rows@, env),
{
    let mut rows = Vec::new();
    let mut i = 0;
    while i < guards.len()
        invariant
            i <= guards.len(),
            forall|env: spec_fn(u32) -> int| holds(guards@, env) ==> #[trigger] holds(rows@, env),
        decreases guards.len() - i,
    {
        push(&mut rows, guards[i].duplicate());
        i += 1;
    }
    i = 0;
    while i < ctx.disjunctions.len()
        invariant
            i <= ctx.disjunctions.len(),
            forall|env: spec_fn(u32) -> int|
                context_holds(*ctx, env) && holds(guards@, env) ==> #[trigger] holds(rows@, env),
        decreases ctx.disjunctions.len() - i,
    {
        let choices = &ctx.disjunctions[i];
        if choices.len() == 1 {
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) implies #[trigger] eval_linear_cmp(
                    choices@[0],
                    env,
                ) by {
                    assert(any_holds(choices@, env));
                }
            }
            push(&mut rows, choices[0].duplicate());
        }
        i += 1;
    }
    let n = rows.len();
    i = 0;
    while i < n
        invariant
            i <= n <= rows.len(),
            forall|env: spec_fn(u32) -> int|
                context_holds(*ctx, env) && holds(guards@, env) ==> #[trigger] holds(rows@, env),
        decreases n - i,
    {
        let c = &rows[i];
        if matches!(c.op,CmpOp::Eq) {
            let rev = LinearCmp { lhs: c.rhs.duplicate(), op: CmpOp::Le, rhs: c.lhs.duplicate() };
            proof {
                assert forall|env: spec_fn(u32) -> int|
                    context_holds(*ctx, env) && holds(
                        guards@,
                        env,
                    ) implies #[trigger] eval_linear_cmp(rev, env) by {
                    assert(holds(rows@, env));
                    assert(eval_linear_cmp(rows@[i as int], env));
                }
            }
            push(&mut rows, rev);
        }
        i += 1;
    }
    rows
}

} // verus!
