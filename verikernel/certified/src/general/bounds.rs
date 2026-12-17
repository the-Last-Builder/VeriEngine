//! Guarded affine range obligations in innermost-axis-first order.
use super::arith_cert::{check_rows, ArithProofCert};
use super::ir::*;
use super::subst::push;
#[cfg(verus_only)]
use super::{arith_cert::context_holds, farkas::holds};
use crate::linear::expr_add_checked;
#[cfg(verus_only)]
use crate::{lifting::eval_linear_expr, linear::eval_linear_cmp};
use vstd::prelude::*;

verus! {

pub open spec fn axis_valid(
    coord: LinearExpr,
    dim: LinearExpr,
    width: u32,
    stride: u32,
    env: spec_fn(u32) -> int,
) -> bool {
    width > 0 && stride > 0 && 0 <= eval_linear_expr(coord, env) && eval_linear_expr(coord, env) + (
    (width - 1) / (stride as int)) * stride < eval_linear_expr(dim, env)
}

pub open spec fn global_in_bounds(
    ctx: ArithContext,
    guards: Seq<LinearCmp>,
    dims: Seq<LinearExpr>,
    coords: Seq<LinearExpr>,
    widths: Seq<u32>,
    strides: Seq<u32>,
) -> bool {
    0 < dims.len() && dims.len() == coords.len() && dims.len() == widths.len() && dims.len()
        == strides.len() && forall|i: int, env: spec_fn(u32) -> int|
        0 <= i < dims.len() && context_holds(ctx, env) && holds(guards, env)
            ==> #[trigger] axis_valid(coords[i], dims[i], widths[i], strides[i], env)
}

pub(super) fn check_global(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    dims: &Vec<LinearExpr>,
    coords: &Vec<LinearExpr>,
    widths: &Vec<u32>,
    strides: &Vec<u32>,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> global_in_bounds(*ctx, guards@, dims@, coords@, widths@, strides@),
{
    if dims.is_empty() || dims.len() != coords.len() || dims.len() != widths.len() || dims.len()
        != strides.len() {
        return false;
    }
    let mut rows = Vec::new();
    let mut i = 0;
    while i < coords.len()
        invariant
            i <= coords.len(),
            dims.len() == coords.len() == widths.len() == strides.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                holds(rows@, env) ==> (forall|j: int|
                    0 <= j < i ==> axis_valid(
                        #[trigger] coords@[j],
                        dims@[j],
                        widths@[j],
                        strides@[j],
                        env,
                    )),
        decreases coords.len() - i,
    {
        let w = widths[i];
        let s = strides[i];
        if w == 0 || s == 0 {
            return false;
        }
        let Some(d) = ((w - 1) / s).checked_mul(s) else {
            return false;
        };
        let Some(last) = expr_add_checked(&coords[i], &LinearExpr::constant(d as i64)) else {
            return false;
        };
        let ghost before = rows@;
        push(
            &mut rows,
            LinearCmp { lhs: LinearExpr::constant(0), op: CmpOp::Le, rhs: coords[i].duplicate() },
        );
        push(&mut rows, LinearCmp { lhs: last, op: CmpOp::Lt, rhs: dims[i].duplicate() });
        proof {
            assert forall|env: spec_fn(u32) -> int| #[trigger] holds(rows@, env) implies (forall|
                j: int,
            |
                0 <= j < i + 1 ==> axis_valid(
                    #[trigger] coords@[j],
                    dims@[j],
                    widths@[j],
                    strides@[j],
                    env,
                )) by {
                assert(holds(before, env));
                assert(axis_valid(coords@[i as int], dims@[i as int], w, s, env));
            }
        }
        i += 1;
    }
    if !check_rows(ctx, guards, &rows, cert) {
        return false;
    }
    proof {
        assert forall|j: int, env: spec_fn(u32) -> int|
            0 <= j < dims.len() && context_holds(*ctx, env) && holds(
                guards@,
                env,
            ) implies #[trigger] axis_valid(coords@[j], dims@[j], widths@[j], strides@[j], env) by {
            assert(holds(rows@, env));
        }
    }
    true
}

pub open spec fn within(
    ctx: ArithContext,
    guards: Seq<LinearCmp>,
    expr: LinearExpr,
    lo: int,
    hi: int,
) -> bool {
    forall|env: spec_fn(u32) -> int|
        context_holds(ctx, env) && holds(guards, env) ==> lo <= #[trigger] eval_linear_expr(
            expr,
            env,
        ) <= hi
}

pub(super) fn check_range(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    expr: &LinearExpr,
    lo: i64,
    hi: i64,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> within(*ctx, guards@, *expr, lo as int, hi as int),
{
    let mut rows = Vec::new();
    push(
        &mut rows,
        LinearCmp { lhs: LinearExpr::constant(lo), op: CmpOp::Le, rhs: expr.duplicate() },
    );
    push(
        &mut rows,
        LinearCmp { lhs: expr.duplicate(), op: CmpOp::Le, rhs: LinearExpr::constant(hi) },
    );
    if !check_rows(ctx, guards, &rows, cert) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) implies lo
            <= #[trigger] eval_linear_expr(*expr, env) <= hi by {
            assert(holds(rows@, env));
        }
    }
    true
}

pub(super) fn check_nonzero(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    expr: &LinearExpr,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) ==> #[trigger] eval_linear_expr(
                *expr,
                env,
            ) != 0,
{
    let mut rows = Vec::new();
    push(
        &mut rows,
        LinearCmp { lhs: expr.duplicate(), op: CmpOp::Ne, rhs: LinearExpr::constant(0) },
    );
    if !check_rows(ctx, guards, &rows, cert) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) implies #[trigger] eval_linear_expr(
            *expr,
            env,
        ) != 0 by {
            assert(holds(rows@, env));
        }
    }
    true
}

/// Linearize innermost-first coordinates without assuming that intermediate products fit a word.
pub open spec fn offset(
    coords: Seq<LinearExpr>,
    dims: Seq<LinearExpr>,
    i: int,
    env: spec_fn(u32) -> int,
) -> int
    decreases coords.len() - i,
{
    if i >= coords.len() {
        0
    } else {
        eval_linear_expr(coords[i], env) + offset(coords, dims, i + 1, env) * eval_linear_expr(
            dims[i],
            env,
        )
    }
}

pub open spec fn byte_range(
    coords: Seq<LinearExpr>,
    dims: Seq<LinearExpr>,
    width: u32,
    bytes: u32,
    env: spec_fn(u32) -> int,
) -> bool {
    let start = offset(coords, dims, 0, env);
    (forall|j: int| 0 <= j < coords.len() ==> 0 <= eval_linear_expr(#[trigger] coords[j], env)) && 0
        <= start && (start + width) * bytes <= 4294967296int
}

pub open spec fn offset_safe(
    ctx: ArithContext,
    guards: Seq<LinearCmp>,
    coords: Seq<LinearExpr>,
    dims: Seq<LinearExpr>,
    width: u32,
    bytes: u32,
) -> bool {
    coords.len() > 0 && coords.len() == dims.len() && width > 0 && bytes > 0 && forall|
        env: spec_fn(u32) -> int,
    |
        context_holds(ctx, env) && holds(guards, env) ==> #[trigger] byte_range(
            coords,
            dims,
            width,
            bytes,
            env,
        )
}

/// Coordinates are checked from outermost to innermost, followed by the flattened start
/// and the exclusive byte end. Symbolic products that are not affine fail closed.
pub(super) fn check_offset(
    ctx: &ArithContext,
    guards: &Vec<LinearCmp>,
    coords: &Vec<LinearExpr>,
    dims: &Vec<LinearExpr>,
    width: u32,
    bytes: u32,
    cert: &ArithProofCert,
) -> (ok: bool)
    ensures
        ok ==> offset_safe(*ctx, guards@, coords@, dims@, width, bytes),
{
    if coords.is_empty() || coords.len() != dims.len() || width == 0 || bytes == 0 {
        return false;
    }
    let mut rows = Vec::new();
    let mut pos = LinearExpr::constant(0);
    let mut i = coords.len();
    while i > 0
        invariant
            i <= coords.len(),
            coords.len() == dims.len(),
            forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(pos, env) == offset(coords@, dims@, i as int, env),
            forall|env: spec_fn(u32) -> int| #[trigger]
                holds(rows@, env) ==> (forall|j: int|
                    i <= j < coords.len() ==> 0 <= eval_linear_expr(#[trigger] coords@[j], env)),
        decreases i,
    {
        let j = i - 1;
        let scaled = if pos.terms.is_empty() {
            crate::linear::expr_scale_checked(&dims[j], pos.constant)
        } else if dims[j].terms.is_empty() {
            crate::linear::expr_scale_checked(&pos, dims[j].constant)
        } else {
            return false;
        };
        let Some(product) = scaled else {
            return false;
        };
        let Some(next) = expr_add_checked(&coords[j], &product) else {
            return false;
        };
        proof {
            assert forall|env: spec_fn(u32) -> int| #[trigger]
                eval_linear_expr(next, env) == offset(coords@, dims@, j as int, env) by {
                assert(eval_linear_expr(pos, env) == offset(coords@, dims@, i as int, env));
                vstd::arithmetic::mul::lemma_mul_is_commutative(
                    eval_linear_expr(pos, env),
                    eval_linear_expr(dims@[j as int], env),
                );
                assert(eval_linear_expr(product, env) == eval_linear_expr(pos, env)
                    * eval_linear_expr(dims@[j as int], env));
            }
        }
        pos = next;
        push(
            &mut rows,
            LinearCmp { lhs: LinearExpr::constant(0), op: CmpOp::Le, rhs: coords[j].duplicate() },
        );
        i = j;
    }
    let Some(end) = expr_add_checked(&pos, &LinearExpr::constant(width as i64)) else {
        return false;
    };
    let Some(limit) = crate::linear::expr_scale_checked(&end, bytes as i64) else {
        return false;
    };
    let ghost axis_rows = rows@;
    push(&mut rows, LinearCmp { lhs: LinearExpr::constant(0), op: CmpOp::Le, rhs: pos });
    push(&mut rows, LinearCmp { lhs: limit, op: CmpOp::Le, rhs: LinearExpr::constant(4294967296) });
    if !check_rows(ctx, guards, &rows, cert) {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            context_holds(*ctx, env) && holds(guards@, env) implies #[trigger] byte_range(
            coords@,
            dims@,
            width,
            bytes,
            env,
        ) by {
            assert(holds(rows@, env));
            assert(holds(axis_rows, env));
        }
    }
    true
}

} // verus!
