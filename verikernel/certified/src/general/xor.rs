//! A row-indexed XOR permutes the aligned 16-byte chunks in each period.
//! Check the row relation on both sides before reducing to logical separation.
use super::context::{program_domain, ProgramArithContext};
use super::ir::*;
#[cfg(verus_only)]
use super::{
    arith_cert::context_holds,
    context::input_domain,
    fast_prove::{spec_spans_disjoint, spec_swizzle_phys_offset},
    writer::physical,
};
use crate::linear::{
    expr_div_exact_checked, expr_interval_bounds, expr_scale_checked, expr_sub_checked,
};
#[cfg(verus_only)]
use crate::{
    lifting::eval_linear_expr,
    linear::vars_within_bounds,
    swizzle::{lemma_xor1_bijective, lemma_xor2_bijective, lemma_xor3_bijective},
};
use vstd::prelude::*;

verus! {

spec fn layout(base: int, row: int, period: int) -> bool {
    base % 16 == 0 && row * period <= base < (row + 1) * period
}

fn aligned(bounds: &Vec<VarIntervalBound>, e: &LinearExpr, row: &LinearExpr, period: i64) -> (ok:
    bool)
    ensures
        ok ==> forall|env: spec_fn(u32) -> int|
            vars_within_bounds(env, bounds@) ==> #[trigger] layout(
                eval_linear_expr(*e, env),
                eval_linear_expr(*row, env),
                period as int,
            ),
{
    let Some(chunk) = expr_div_exact_checked(e, 16) else {
        return false;
    };
    let Some(start) = expr_scale_checked(row, period) else {
        return false;
    };
    let Some(delta) = expr_sub_checked(e, &start) else {
        return false;
    };
    let Some((lo, hi)) = expr_interval_bounds(&delta, bounds) else {
        return false;
    };
    if lo < 0 || hi >= period {
        return false;
    }
    proof {
        assert forall|env: spec_fn(u32) -> int|
            vars_within_bounds(env, bounds@) implies #[trigger] layout(
            eval_linear_expr(*e, env),
            eval_linear_expr(*row, env),
            period as int,
        ) by {
            assert(eval_linear_expr(chunk, env) * 16 == eval_linear_expr(*e, env));
            assert(0 <= eval_linear_expr(delta, env) < period);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                period as int,
                eval_linear_expr(*row, env),
                1,
            );
        }
    }
    true
}

proof fn injective(
    a: int,
    wa: u32,
    b: int,
    wb: u32,
    ra: int,
    rb: int,
    kind: SwizzleKind,
    period: int,
)
    requires
        0 < wa <= 16,
        0 < wb <= 16,
        layout(a, ra, period),
        layout(b, rb, period),
        (kind == SwizzleKind::Xor32B && period == 32) || (kind == SwizzleKind::Xor64B && period
            == 64) || (kind == SwizzleKind::Xor128B && period == 128),
        !spec_spans_disjoint(
            spec_swizzle_phys_offset(a, kind, ra),
            wa as int,
            spec_swizzle_phys_offset(b, kind, rb),
            wb as int,
        ),
    ensures
        a == b,
{
    match kind {
        SwizzleKind::Xor32B => {
            assert(a / 32 == ra && b / 32 == rb);
            lemma_xor1_bijective((a % 32) / 16, ra % 2);
            lemma_xor1_bijective((b % 32) / 16, rb % 2);
            assert(ra == rb);
            assert((a % 32) / 16 == (b % 32) / 16);
        },
        SwizzleKind::Xor64B => {
            assert(a / 64 == ra && b / 64 == rb);
            lemma_xor2_bijective((a % 64) / 16, ra % 4);
            lemma_xor2_bijective((b % 64) / 16, rb % 4);
            assert(ra == rb);
            assert((a % 64) / 16 == (b % 64) / 16);
        },
        SwizzleKind::Xor128B => {
            assert(a / 128 == ra && b / 128 == rb);
            lemma_xor3_bijective((a % 128) / 16, ra % 8);
            lemma_xor3_bijective((b % 128) / 16, rb % 8);
            assert(ra == rb);
            assert((a % 128) / 16 == (b % 128) / 16);
        },
        _ => {},
    }
}

pub(super) fn logical_overlap(
    p: &ProgramArithContext,
    threads: u32,
    a: &LinearExpr,
    wa: u32,
    sa: SwizzleKind,
    ra: &Option<LinearExpr>,
    b: &LinearExpr,
    wb: u32,
    sb: SwizzleKind,
    rb: &Option<LinearExpr>,
) -> (ok: bool)
    ensures
        ok ==> forall|x: spec_fn(u32) -> int, y: spec_fn(u32) -> int|
            input_domain(*p, threads, x) && input_domain(*p, threads, y) && !spec_spans_disjoint(
                #[trigger] physical(*a, sa, *ra, x),
                wa as int,
                #[trigger] physical(*b, sb, *rb, y),
                wb as int,
            ) ==> super::pair::overlap(*a, wa, *b, wb, x, y),
{
    let period = match (sa, sb) {
        (SwizzleKind::Linear, SwizzleKind::Linear) => return true,
        (SwizzleKind::Xor32B, SwizzleKind::Xor32B) => 32i64,
        (SwizzleKind::Xor64B, SwizzleKind::Xor64B) => 64i64,
        (SwizzleKind::Xor128B, SwizzleKind::Xor128B) => 128i64,
        _ => return false,
    };
    let (Some(row_a), Some(row_b)) = (ra, rb) else {
        return false;
    };
    let Some(ctx) = program_domain(p, threads) else {
        return false;
    };
    if wa == 0 || wb == 0 || wa > 16 || wb > 16 || !aligned(&ctx.bounds, a, row_a, period)
        || !aligned(&ctx.bounds, b, row_b, period) {
        return false;
    }
    proof {
        assert forall|x: spec_fn(u32) -> int, y: spec_fn(u32) -> int|
            input_domain(*p, threads, x) && input_domain(*p, threads, y) && !spec_spans_disjoint(
                #[trigger] physical(*a, sa, *ra, x),
                wa as int,
                #[trigger] physical(*b, sb, *rb, y),
                wb as int,
            ) implies super::pair::overlap(*a, wa, *b, wb, x, y) by {
            assert(context_holds(ctx, x) && context_holds(ctx, y));
            injective(
                eval_linear_expr(*a, x),
                wa,
                eval_linear_expr(*b, y),
                wb,
                eval_linear_expr(*row_a, x),
                eval_linear_expr(*row_b, y),
                sa,
                period as int,
            );
        }
    }
    true
}

} // verus!
