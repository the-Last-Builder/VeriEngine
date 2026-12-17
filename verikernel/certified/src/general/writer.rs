//! A writer substitution is simultaneous: its right-hand sides are reader
//! expressions. Only the writer's thread and its derived locals can change.
use super::arith_cert::{check_rows, ArithProofCert};
use super::context::{contains_id, ProgramArithContext};
use super::ir::*;
use super::shared::THREAD_ID;
use super::subst::{push, replacement, subst_expr, subst_rows};
#[cfg(verus_only)]
use super::{
    arith_cert::context_holds,
    context::{input_domain, local},
    farkas::holds,
    fast_prove::spec_swizzle_phys_offset,
    subst::{instantiate, lemma_unchanged},
};
use crate::linear::{expr_add_checked, expr_scale_checked};
#[cfg(verus_only)]
use crate::{lifting::eval_linear_expr, linear::eval_linear_cmp};
use vstd::prelude::*;

verus! {

type Subst = Vec<(u32, LinearExpr)>;

pub open spec fn assigned(s: Seq<(u32, LinearExpr)>, id: u32) -> bool {
    exists|i: int| 0 <= i < s.len() && (#[trigger] s[i]).0 == id
}

fn bound(s: &Subst, id: u32) -> (ok: bool)
    ensures
        ok == assigned(s@, id),
{
    let mut i = 0;
    while i < s.len()
        invariant
            i <= s.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] s@[j]).0 != id,
        decreases s.len() - i,
    {
        if s[i].0 == id {
            return true;
        }
        i += 1;
    }
    false
}

// Require a closed dependency cone. In particular a writer cannot borrow the
// reader's lane, warp, or loaded value as a free writer-local symbol.
fn closed(p: &ProgramArithContext, s: &Subst, e: &LinearExpr) -> bool {
    let mut i = 0;
    while i < e.terms.len()
        invariant
            i <= e.terms.len(),
        decreases e.terms.len() - i,
    {
        let t = e.terms[i];
        if (t.var_id == THREAD_ID || contains_id(&p.thread_local_vars, t.var_id)
            || !matches!(t.scope,VarScope::WorldUniform|VarScope::CtaUniform)) && !bound(
            s,
            t.var_id,
        ) {
            return false;
        }
        i += 1;
    }
    true
}

fn derived(p: &ProgramArithContext, id: u32) -> bool {
    if id == THREAD_ID {
        return true;
    }
    let mut i = 0;
    while i < p.euclidean_defs.len()
        invariant
            i <= p.euclidean_defs.len(),
        decreases p.euclidean_defs.len() - i,
    {
        let d = &p.euclidean_defs[i];
        if id == d.0 || id == d.1 {
            return true;
        }
        i += 1;
    }
    i = 0;
    while i < p.linear_defs.len()
        invariant
            i <= p.linear_defs.len(),
        decreases p.linear_defs.len() - i,
    {
        if id == p.linear_defs[i].0 {
            return true;
        }
        i += 1;
    }
    false
}

fn keys(p: &ProgramArithContext, s: &Subst) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int, id: u32|
            !local(*p, id, false) ==> #[trigger] instantiate(s@, env)(id) == env(id),
{
    if !bound(s, THREAD_ID) {
        return false;
    }
    let mut ids = Vec::new();
    let mut i = 0;
    while i < s.len()
        invariant
            i <= s.len(),
            forall|j: int| 0 <= j < i ==> local(*p, (#[trigger] s@[j]).0, false),
        decreases s.len() - i,
    {
        let id = s[i].0;
        if (id != THREAD_ID && !contains_id(&p.thread_local_vars, id)) || !derived(p, id)
            || contains_id(&ids, id) {
            return false;
        }
        ids.push(id);
        i += 1;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int, id: u32|
            !local(*p, id, false) implies #[trigger] instantiate(s@, env)(id) == env(id) by {
            assert forall|j: int| 0 <= j < s.len() implies (#[trigger] s@[j]).0 != id by {}
            lemma_unchanged(s@, id, env);
        }
    }
    true
}

pub open spec fn bounded(
    p: ProgramArithContext,
    threads: u32,
    s: Seq<(u32, LinearExpr)>,
    w: spec_fn(u32) -> int,
) -> bool {
    0 <= w(THREAD_ID) < threads && forall|i: int|
        0 <= i < p.var_bounds@.len() ==> {
            let b = #[trigger] p.var_bounds@[i];
            assigned(s, b.0) ==> b.1 <= w(b.0) <= b.2
        }
}

fn range(rows: &mut Vec<LinearCmp>, x: LinearExpr, lo: i64, hi: i64)
    ensures
        forall|env: spec_fn(u32) -> int| #[trigger]
            holds(final(rows)@, env) ==> holds(old(rows)@, env) && lo <= eval_linear_expr(x, env)
                <= hi,
{
    push(rows, LinearCmp { lhs: LinearExpr::constant(lo), op: CmpOp::Le, rhs: x.duplicate() });
    push(rows, LinearCmp { lhs: x, op: CmpOp::Le, rhs: LinearExpr::constant(hi) });
}

fn ranges(rows: &mut Vec<LinearCmp>, p: &ProgramArithContext, threads: u32, s: &Subst)
    ensures
        forall|env: spec_fn(u32) -> int| #[trigger]
            holds(final(rows)@, env) ==> holds(old(rows)@, env) && bounded(
                *p,
                threads,
                s@,
                instantiate(s@, env),
            ),
{
    range(rows, replacement(s, THREAD_ID, VarScope::ThreadLocal), 0, threads as i64 - 1);
    let mut i = 0;
    while i < p.var_bounds.len()
        invariant
            i <= p.var_bounds.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                holds(rows@, env) ==> holds(old(rows)@, env) && 0 <= instantiate(s@, env)(THREAD_ID)
                    < threads && (forall|j: int|
                    0 <= j < i ==> {
                        let b = #[trigger] p.var_bounds@[j];
                        assigned(s@, b.0) ==> b.1 <= instantiate(s@, env)(b.0) <= b.2
                    }),
        decreases p.var_bounds.len() - i,
    {
        let (id, lo, hi) = p.var_bounds[i];
        if bound(s, id) {
            range(rows, replacement(s, id, VarScope::ThreadLocal), lo, hi);
        }
        i += 1;
    }
}

pub open spec fn div_holds(
    d: (u32, u32, LinearExpr, u64),
    s: Seq<(u32, LinearExpr)>,
    w: spec_fn(u32) -> int,
) -> bool {
    (assigned(s, d.0) || assigned(s, d.1)) ==> d.3 > 0 && eval_linear_expr(d.2, w) == w(d.0) * d.3
        + w(d.1) && 0 <= w(d.1) < d.3
}

fn divisions(rows: &mut Vec<LinearCmp>, p: &ProgramArithContext, s: &Subst) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            holds(final(rows)@, env) ==> holds(old(rows)@, env) && (forall|i: int|
                0 <= i < p.euclidean_defs@.len() ==> div_holds(
                    #[trigger] p.euclidean_defs@[i],
                    s@,
                    instantiate(s@, env),
                )),
{
    let mut i = 0;
    while i < p.euclidean_defs.len()
        invariant
            i <= p.euclidean_defs.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                holds(rows@, env) ==> holds(old(rows)@, env) && (forall|j: int|
                    0 <= j < i ==> div_holds(
                        #[trigger] p.euclidean_defs@[j],
                        s@,
                        instantiate(s@, env),
                    )),
        decreases p.euclidean_defs.len() - i,
    {
        let d = &p.euclidean_defs[i];
        let q = bound(s, d.0);
        let rem = bound(s, d.1);
        if q || rem {
            if !q || !rem || d.3 == 0 || d.3 > i64::MAX as u64 || !closed(p, s, &d.2) {
                return None;
            }
            let x = replacement(s, d.0, VarScope::ThreadLocal);
            let y = replacement(s, d.1, VarScope::ThreadLocal);
            let scaled = expr_scale_checked(&x, d.3 as i64)?;
            let rhs = expr_add_checked(&scaled, &y)?;
            let lhs = subst_expr(&d.2, s)?;
            push(rows, LinearCmp { lhs, op: CmpOp::Eq, rhs });
            range(rows, y, 0, d.3 as i64 - 1);
            proof {
                assert forall|env: spec_fn(u32) -> int| #[trigger]
                    holds(rows@, env) implies div_holds(*d, s@, instantiate(s@, env)) by {
                    assert(eval_linear_expr(scaled, env) == eval_linear_expr(x, env) * d.3);
                }
            }
        }
        i += 1;
    }
    Some(())
}

pub open spec fn affine_holds(
    d: (u32, LinearExpr),
    s: Seq<(u32, LinearExpr)>,
    w: spec_fn(u32) -> int,
) -> bool {
    assigned(s, d.0) ==> w(d.0) == eval_linear_expr(d.1, w)
}

fn affine(rows: &mut Vec<LinearCmp>, p: &ProgramArithContext, s: &Subst) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int| #[trigger]
            holds(final(rows)@, env) ==> holds(old(rows)@, env) && (forall|i: int|
                0 <= i < p.linear_defs@.len() ==> affine_holds(
                    #[trigger] p.linear_defs@[i],
                    s@,
                    instantiate(s@, env),
                )),
{
    let mut i = 0;
    while i < p.linear_defs.len()
        invariant
            i <= p.linear_defs.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                holds(rows@, env) ==> holds(old(rows)@, env) && (forall|j: int|
                    0 <= j < i ==> affine_holds(
                        #[trigger] p.linear_defs@[j],
                        s@,
                        instantiate(s@, env),
                    )),
        decreases p.linear_defs.len() - i,
    {
        let d = &p.linear_defs[i];
        if bound(s, d.0) {
            if !closed(p, s, &d.1) {
                return None;
            }
            let lhs = replacement(s, d.0, VarScope::ThreadLocal);
            let rhs = subst_expr(&d.1, s)?;
            push(rows, LinearCmp { lhs, op: CmpOp::Eq, rhs });
        }
        i += 1;
    }
    Some(())
}

pub open spec fn writer_domain(
    p: ProgramArithContext,
    threads: u32,
    s: Seq<(u32, LinearExpr)>,
    env: spec_fn(u32) -> int,
) -> bool {
    let w = instantiate(s, env);
    &&& forall|id: u32| !local(p, id, false) ==> #[trigger] w(id) == env(id)
    &&& bounded(p, threads, s, w)
    &&& forall|i: int|
        0 <= i < p.euclidean_defs@.len() ==> div_holds(#[trigger] p.euclidean_defs@[i], s, w)
    &&& forall|i: int|
        0 <= i < p.linear_defs@.len() ==> affine_holds(#[trigger] p.linear_defs@[i], s, w)
}

fn contract(
    rows: &mut Vec<LinearCmp>,
    p: &ProgramArithContext,
    threads: u32,
    s: &Subst,
    w: &SharedWriteSpec,
) -> (r: Option<()>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            input_domain(*p, threads, env) && #[trigger] holds(final(rows)@, env) ==> holds(
                old(rows)@,
                env,
            ) && writer_domain(*p, threads, s@, env),
{
    if s.is_empty() {
        proof {
            assert forall|env: spec_fn(u32) -> int|
                input_domain(*p, threads, env) implies #[trigger] writer_domain(
                *p,
                threads,
                s@,
                env,
            ) by {
                assert(instantiate(s@, env) =~= env);
            }
        }
        return Some(());
    }
    if !keys(p, s) || !closed(p, s, &w.byte_offset) {
        return None;
    }
    if let Some(row) = &w.swizzle_row {
        if !closed(p, s, row) {
            return None;
        }
    }
    let mut i = 0;
    while i < w.guards.len()
        invariant
            i <= w.guards.len(),
        decreases w.guards.len() - i,
    {
        if !closed(p, s, &w.guards[i].lhs) || !closed(p, s, &w.guards[i].rhs) {
            return None;
        }
        i += 1;
    }
    ranges(rows, p, threads, s);
    divisions(rows, p, s)?;
    affine(rows, p, s)?;
    Some(())
}

pub open spec fn physical(
    e: LinearExpr,
    kind: SwizzleKind,
    row: Option<LinearExpr>,
    env: spec_fn(u32) -> int,
) -> int {
    spec_swizzle_phys_offset(
        eval_linear_expr(e, env),
        kind,
        match row {
            Some(x) => eval_linear_expr(x, env),
            None => 0,
        },
    )
}

pub open spec fn covers(
    ob: ArithObligation,
    p: ProgramArithContext,
    threads: u32,
    w: SharedWriteSpec,
    s: Seq<(u32, LinearExpr)>,
    env: spec_fn(u32) -> int,
) -> bool {
    let writer = instantiate(s, env);
    let base = physical(w.byte_offset, w.swizzle, w.swizzle_row, writer);
    match ob {
        ArithObligation::SharedReadInitialized {
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            ..
        } => {
            let read = physical(byte_offset, swizzle, swizzle_row, env);
            !w.is_cluster && w.dest_rank is None && width_bytes > 0 && writer_domain(
                p,
                threads,
                s,
                env,
            ) && holds(w.guards@, writer) && base <= read && read + width_bytes <= base
                + w.width_bytes
        },
        _ => false,
    }
}

/// Rows are shared with proof search so the checker alone determines the goals.
pub fn writer_rows(
    ob: &ArithObligation,
    p: &ProgramArithContext,
    threads: u32,
    w: &SharedWriteSpec,
    s: &Subst,
) -> (r: Option<Vec<LinearCmp>>)
    ensures
        r is Some ==> forall|env: spec_fn(u32) -> int|
            input_domain(*p, threads, env) && #[trigger] holds((r->Some_0)@, env) ==> covers(
                *ob,
                *p,
                threads,
                *w,
                s@,
                env,
            ),
{
    let ArithObligation::SharedReadInitialized {
        byte_offset,
        width_bytes,
        swizzle,
        swizzle_row,
        ..
    } = ob else {
        return None;
    };
    if w.is_cluster || w.dest_rank.is_some() || *width_bytes == 0 || w.width_bytes < *width_bytes {
        return None;
    }
    let mut rows = subst_rows(&w.guards, s)?;
    contract(&mut rows, p, threads, s, w)?;
    let ghost checked = rows@;
    let base = subst_expr(&w.byte_offset, s)?;
    match (swizzle, w.swizzle) {
        (SwizzleKind::Linear, SwizzleKind::Linear) => {
            let end = expr_add_checked(&base, &LinearExpr::constant(w.width_bytes as i64))?;
            let read_end = expr_add_checked(
                byte_offset,
                &LinearExpr::constant(*width_bytes as i64),
            )?;
            push(&mut rows, LinearCmp { lhs: base, op: CmpOp::Le, rhs: byte_offset.duplicate() });
            push(&mut rows, LinearCmp { lhs: read_end, op: CmpOp::Le, rhs: end });
        },
        (SwizzleKind::Xor32B, SwizzleKind::Xor32B)
        | (SwizzleKind::Xor64B, SwizzleKind::Xor64B)
        | (SwizzleKind::Xor128B, SwizzleKind::Xor128B) => {
            let (Some(row), Some(writer_row)) = (swizzle_row, &w.swizzle_row) else {
                return None;
            };
            let index = subst_expr(writer_row, s)?;
            push(&mut rows, LinearCmp { lhs: base, op: CmpOp::Eq, rhs: byte_offset.duplicate() });
            push(&mut rows, LinearCmp { lhs: index, op: CmpOp::Eq, rhs: row.duplicate() });
        },
        _ => return None,
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            input_domain(*p, threads, env) && #[trigger] holds(rows@, env) implies covers(
            *ob,
            *p,
            threads,
            *w,
            s@,
            env,
        ) by {
            assert(holds(checked, env));
            assert(writer_domain(*p, threads, s@, env));
        }
    }
    Some(rows)
}

pub open spec fn produced(
    ob: ArithObligation,
    p: ProgramArithContext,
    threads: u32,
    writers: Seq<SharedWriteSpec>,
    env: spec_fn(u32) -> int,
) -> bool {
    exists|j: int, s: Seq<(u32, LinearExpr)>|
        0 <= j < writers.len() && #[trigger] covers(ob, p, threads, writers[j], s, env)
}

pub open spec fn writes_byte(
    p: ProgramArithContext,
    threads: u32,
    w: SharedWriteSpec,
    s: Seq<(u32, LinearExpr)>,
    env: spec_fn(u32) -> int,
    addr: int,
) -> bool {
    let writer = instantiate(s, env);
    let start = physical(w.byte_offset, w.swizzle, w.swizzle_row, writer);
    !w.is_cluster && w.dest_rank is None && writer_domain(p, threads, s, env) && holds(
        w.guards@,
        writer,
    ) && start <= addr < start + w.width_bytes
}

pub open spec fn written(
    p: ProgramArithContext,
    threads: u32,
    writers: Seq<SharedWriteSpec>,
    env: spec_fn(u32) -> int,
    addr: int,
) -> bool {
    exists|j: int, s: Seq<(u32, LinearExpr)>|
        0 <= j < writers.len() && #[trigger] writes_byte(p, threads, writers[j], s, env, addr)
}

pub open spec fn prefix(
    p: ProgramArithContext,
    threads: u32,
    writers: Seq<SharedWriteSpec>,
    env: spec_fn(u32) -> int,
    base: int,
    length: int,
) -> bool {
    forall|addr: int|
        base <= addr < base + length ==> #[trigger] written(p, threads, writers, env, addr)
}

proof fn lemma_span(
    ob: ArithObligation,
    p: ProgramArithContext,
    threads: u32,
    writers: Seq<SharedWriteSpec>,
    env: spec_fn(u32) -> int,
)
    requires
        ob is SharedReadInitialized,
        produced(ob, p, threads, writers, env),
    ensures
        prefix(
            p,
            threads,
            writers,
            env,
            physical(
                ob->SharedReadInitialized_byte_offset,
                ob->SharedReadInitialized_swizzle,
                ob->SharedReadInitialized_swizzle_row,
                env,
            ),
            ob->SharedReadInitialized_width_bytes as int,
        ),
{
    let (j, s) = choose|j: int, s: Seq<(u32, LinearExpr)>|
        0 <= j < writers.len() && #[trigger] covers(ob, p, threads, writers[j], s, env);
    let base = physical(
        ob->SharedReadInitialized_byte_offset,
        ob->SharedReadInitialized_swizzle,
        ob->SharedReadInitialized_swizzle_row,
        env,
    );
    assert forall|addr: int|
        base <= addr < base + ob->SharedReadInitialized_width_bytes implies #[trigger] written(
        p,
        threads,
        writers,
        env,
        addr,
    ) by {
        assert(writes_byte(p, threads, writers[j], s, env, addr));
    }
}

pub open spec fn initialized(
    ob: ArithObligation,
    p: ProgramArithContext,
    threads: u32,
    ctx: ArithContext,
) -> bool {
    match ob {
        ArithObligation::SharedReadInitialized {
            guards,
            writers,
            byte_offset,
            width_bytes,
            swizzle,
            swizzle_row,
            ..
        } => width_bytes > 0 && forall|env: spec_fn(u32) -> int|
            input_domain(p, threads, env) && context_holds(ctx, env) && holds(guards@, env)
                ==> #[trigger] prefix(
                p,
                threads,
                writers@,
                env,
                physical(byte_offset, swizzle, swizzle_row, env),
                width_bytes as int,
            ),
        _ => false,
    }
}

fn check_branch(
    ob: &ArithObligation,
    p: &ProgramArithContext,
    threads: u32,
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    writers: &Vec<SharedWriteSpec>,
    cert: &ArithProofCert,
    depth: usize,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            input_domain(*p, threads, env) && context_holds(*ctx, env) && holds(guards@, env)
                ==> #[trigger] produced(*ob, *p, threads, writers@, env),
    decreases depth,
{
    if depth == 0 {
        return false;
    }
    if let ArithProofCert::CaseSplit { expr, bound, le_branch, gt_branch } = cert {
        let row = LinearCmp {
            lhs: expr.duplicate(),
            op: CmpOp::Le,
            rhs: LinearExpr::constant(*bound),
        };
        let left = super::subst::append(guards, row.duplicate());
        let right = super::subst::append(guards, row.negated());
        if !check_branch(ob, p, threads, ctx, &left, writers, le_branch, depth - 1)
            || !check_branch(ob, p, threads, ctx, &right, writers, gt_branch, depth - 1) {
            return false;
        }
        proof {
            assert forall|env: spec_fn(u32) -> int|
                input_domain(*p, threads, env) && context_holds(*ctx, env) && holds(
                    guards@,
                    env,
                ) implies #[trigger] produced(*ob, *p, threads, writers@, env) by {
                assert(holds(left@, env) || holds(right@, env));
            }
        }
        return true;
    }
    let ArithProofCert::WitnessInst { subst, inner } = cert else {
        return false;
    };
    let mut i = 0;
    while i < writers.len()
        invariant
            i <= writers.len(),
        decreases writers.len() - i,
    {
        if let Some(rows) = writer_rows(ob, p, threads, &writers[i], subst) {
            if check_rows(ctx, guards, &rows, inner) {
                proof {
                    assert forall|env: spec_fn(u32) -> int|
                        input_domain(*p, threads, env) && context_holds(*ctx, env) && holds(
                            guards@,
                            env,
                        ) implies #[trigger] produced(*ob, *p, threads, writers@, env) by {
                        assert(holds(rows@, env));
                        assert(covers(*ob, *p, threads, writers@[i as int], subst@, env));
                    }
                }
                return true;
            }
        }
        i += 1;
    }
    false
}

pub(super) fn check(
    ob: &ArithObligation,
    p: &ProgramArithContext,
    threads: u32,
    ctx: &ArithContext,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> initialized(*ob, *p, threads, *ctx),
{
    let ArithObligation::SharedReadInitialized {
        guards,
        writers,
        byte_offset,
        width_bytes,
        swizzle,
        swizzle_row,
        site_id,
        region_id,
        addr_lanes,
    } = ob else {
        return false;
    };
    if *width_bytes == 0 {
        return false;
    }
    let ArithProofCert::Conjunction { parts } = cert else {
        if !check_branch(ob, p, threads, ctx, guards, writers, cert, 16) {
            return false;
        }
        proof {
            assert forall|env: spec_fn(u32) -> int|
                input_domain(*p, threads, env) && context_holds(*ctx, env) && holds(
                    guards@,
                    env,
                ) implies #[trigger] prefix(
                *p,
                threads,
                writers@,
                env,
                physical(*byte_offset, *swizzle, *swizzle_row, env),
                *width_bytes as int,
            ) by {
                lemma_span(*ob, *p, threads, writers@, env);
            }
        }
        return true;
    };
    // For linear addresses, a conjunction partitions the read into equal-sized
    // contiguous subreads. The checker computes every offset and rejects tails.
    if !matches!(swizzle,SwizzleKind::Linear) || parts.len() < 2 || parts.len()
        > *width_bytes as usize {
        return false;
    }
    let size = *width_bytes / (parts.len() as u32);
    if size == 0 {
        return false;
    }
    let mut pos = 0u32;
    let mut i = 0;
    while i < parts.len()
        invariant
            i <= parts.len(),
            pos <= *width_bytes,
            size > 0,
            forall|env: spec_fn(u32) -> int|
                input_domain(*p, threads, env) && context_holds(*ctx, env) && holds(guards@, env)
                    ==> #[trigger] prefix(
                    *p,
                    threads,
                    writers@,
                    env,
                    eval_linear_expr(*byte_offset, env),
                    pos as int,
                ),
        decreases parts.len() - i,
    {
        if size > *width_bytes - pos {
            return false;
        }
        let Some(start) = expr_add_checked(byte_offset, &LinearExpr::constant(pos as i64)) else {
            return false;
        };
        let piece = ArithObligation::SharedReadInitialized {
            site_id: *site_id,
            region_id: *region_id,
            byte_offset: start,
            width_bytes: size,
            swizzle: SwizzleKind::Linear,
            swizzle_row: None,
            addr_lanes: *addr_lanes,
            guards: Vec::new(),
            writers: Vec::new(),
        };
        if !check_branch(&piece, p, threads, ctx, guards, writers, &parts[i], 16) {
            return false;
        }
        proof {
            assert forall|env: spec_fn(u32) -> int|
                input_domain(*p, threads, env) && context_holds(*ctx, env) && holds(
                    guards@,
                    env,
                ) implies #[trigger] prefix(
                *p,
                threads,
                writers@,
                env,
                eval_linear_expr(*byte_offset, env),
                pos + size,
            ) by {
                lemma_span(piece, *p, threads, writers@, env);
                let base = eval_linear_expr(*byte_offset, env);
                assert(eval_linear_expr(start, env) == base + pos);
                assert(prefix(*p, threads, writers@, env, base, pos as int));
                assert(prefix(*p, threads, writers@, env, base + pos, size as int));
            }
        }
        pos += size;
        i += 1;
    }
    pos == *width_bytes
}

} // verus!
