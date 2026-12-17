//! Untrusted structured PTX lifting and arithmetic proof search. Neither a lifted
//! program nor a certificate is a verdict: replay the pair in the certified checker.
#[cfg(test)]
mod corpus;
mod farkas;
mod lift;
mod shared;
#[cfg(test)]
mod tests;
mod witness;

use farkas::prove;
pub use lift::{LiftedSafetyContext, lift_ptx_with_context};
use verikernel_certified::general::{
    ArithProofCert as Cert, ProgramArithContext, THREAD_ID, context::program_domain,
    fast_prove::fast_is_proved, ir::*, pair::collision_rows, vc_gen::emit_verified_obligations,
};
use verikernel_certified::linear::{expr_add_checked as add, expr_scale_checked as scale};
use verikernel_spec_io::{LaunchBinding, OpSpec};

fn empty_context() -> ArithContext {
    ArithContext {
        bounds: vec![],
        definitions: vec![],
        disjunctions: vec![],
    }
}

fn program_context(program: &CoreProgram) -> ArithContext {
    // This is the only implicit bound installed by check_general_program_with_certs.
    let mut ctx = empty_context();
    ctx.bounds.push(VarIntervalBound {
        var_id: THREAD_ID,
        scope: VarScope::ThreadLocal,
        lo: 0,
        hi: i64::from(program.launch.block_threads) - 1,
    });
    ctx
}

fn variable(id: u32) -> LinearExpr {
    LinearExpr::single_var(id, VarScope::ThreadLocal)
}
fn constant(value: i64) -> LinearExpr {
    LinearExpr::constant(value)
}
fn cmp(lhs: LinearExpr, op: CmpOp, rhs: LinearExpr) -> LinearCmp {
    LinearCmp { lhs, op, rhs }
}
fn range(expr: &LinearExpr, lo: i64, hi: i64) -> [LinearCmp; 2] {
    [
        cmp(constant(lo), CmpOp::Le, expr.duplicate()),
        cmp(expr.duplicate(), CmpOp::Le, constant(hi)),
    ]
}

fn offset_rows(
    coords: &[LinearExpr],
    dims: &[LinearExpr],
    width: u32,
    bytes: u32,
) -> Option<Vec<LinearCmp>> {
    if coords.len() != dims.len() || coords.is_empty() || width == 0 || bytes == 0 {
        return None;
    }
    let mut pos = constant(0);
    let mut goals = vec![];
    for (x, dim) in coords.iter().zip(dims).rev() {
        let product = if pos.terms.is_empty() {
            scale(dim, pos.constant)?
        } else if dim.terms.is_empty() {
            scale(&pos, dim.constant)?
        } else {
            return None;
        };
        pos = add(x, &product)?;
        goals.push(cmp(constant(0), CmpOp::Le, x.duplicate()));
    }
    let end = scale(&add(&pos, &constant(width.into()))?, bytes.into())?;
    goals.push(cmp(constant(0), CmpOp::Le, pos));
    goals.push(cmp(end, CmpOp::Le, constant(1 << 32)));
    Some(goals)
}

fn loop_rows(kind: GeneralLoopKind, b: &LoopBound) -> Option<Vec<LinearCmp>> {
    if b.iv_coeff != 1
        || b.step == 0
        || !b.bound.free_of_var(b.iv_var_id)
        || !b.init.free_of_var(b.iv_var_id)
    {
        return None;
    }
    let up = b.step > 0;
    let delta = if kind == GeneralLoopKind::DoWhile {
        b.step
    } else {
        0
    };
    let low = b.min_repr.checked_sub(delta.min(0))?;
    let high = b.max_repr.checked_sub(delta.max(0))?;
    let mut rows = Vec::from(range(&b.init, low, high));
    let cap = match b.op {
        CmpOp::Lt if up => high.checked_sub(b.step - 1)?,
        CmpOp::Le if up => high.checked_sub(b.step)?,
        CmpOp::Gt if !up => low.checked_sub(b.step + 1)?,
        CmpOp::Ge if !up => low.checked_sub(b.step)?,
        CmpOp::Ne if b.step == 1 => high,
        CmpOp::Ne if b.step == -1 => low,
        _ => return None,
    };
    let direction = if up { CmpOp::Le } else { CmpOp::Ge };
    rows.push(cmp(b.bound.duplicate(), direction, constant(cap)));
    if b.op == CmpOp::Ne {
        rows.push(cmp(b.init.duplicate(), direction, b.bound.duplicate()));
    }
    if let Some(guard) = &b.body_guard {
        rows.push(cmp(b.init.duplicate(), b.op, guard.rhs.duplicate()));
    }
    Some(rows)
}

fn candidate(ob: &ArithObligation, ctx: &ArithContext) -> Option<Cert> {
    use ArithObligation::*;
    let mut regions = vec![];
    if let SharedInBounds {
        region_id,
        smem_limit,
        width_bytes,
        ..
    } = ob
    {
        if *width_bytes == 0 {
            return None;
        }
        regions.push((*region_id, *smem_limit));
    }
    if fast_is_proved(ob, &ctx.bounds, &regions) {
        return Some(Cert::FastProve);
    }
    match ob {
        Formula {
            context,
            premises,
            conclusion,
        } => prove(context, premises, conclusion),
        Exists {
            context,
            premises,
            vars,
            body,
        } => witness::existential(context, premises, vars, body, &[], &[]),
        OutputCoverage {
            context,
            premises,
            vars,
            guards,
            write_coords,
            target_coords,
        } if !write_coords.is_empty() => {
            witness::existential(context, premises, vars, guards, write_coords, target_coords)
        }
        GlobalInBounds {
            coords,
            dims,
            box_dims,
            elem_strides,
            guards,
            ..
        } => {
            let rank = dims.len();
            if rank == 0
                || coords.len() != rank
                || box_dims.len() != rank
                || elem_strides.len() != rank
            {
                return None;
            }
            let mut rows = vec![];
            for (((x, dim), &w), &stride) in coords.iter().zip(dims).zip(box_dims).zip(elem_strides)
            {
                let last = w.checked_sub(1)?.checked_div(stride)? * stride;
                rows.push(cmp(constant(0), CmpOp::Le, x.duplicate()));
                rows.push(cmp(
                    add(x, &constant(last.into()))?,
                    CmpOp::Lt,
                    dim.duplicate(),
                ));
            }
            prove(ctx, guards, &rows)
        }
        U32OffsetNoOverflow {
            coords,
            dims,
            width_elems,
            elem_bytes,
            guards,
            ..
        } => prove(
            ctx,
            guards,
            &offset_rows(coords, dims, *width_elems, *elem_bytes)?,
        ),
        SharedInBounds {
            byte_offset,
            width_bytes,
            smem_limit,
            guards,
            ..
        } => prove(
            ctx,
            guards,
            &range(
                byte_offset,
                0,
                i64::from(*smem_limit) - i64::from(*width_bytes),
            ),
        ),
        Int32NoOverflow {
            expr,
            signed,
            guards,
            ..
        } => {
            let (lo, hi) = if *signed {
                (i32::MIN.into(), i32::MAX.into())
            } else {
                (0, u32::MAX.into())
            };
            prove(ctx, guards, &range(expr, lo, hi))
        }
        ClusterRankInBounds {
            dest_rank,
            cluster_ctas,
            guards,
            ..
        } => prove(
            ctx,
            guards,
            &range(dest_rank, 0, i64::from(*cluster_ctas) - 1),
        ),
        NullSlotExcluded {
            slot_expr, guards, ..
        } => prove(
            ctx,
            guards,
            &[cmp(slot_expr.duplicate(), CmpOp::Ne, constant(0))],
        ),
        LoopTerminates {
            loop_kind,
            bound,
            guards,
            ..
        } => prove(ctx, guards, &loop_rows(*loop_kind, bound)?),
        ElectOneUnique { guard, guards, .. } => {
            let id = if guard.rhs.terms.is_empty() {
                guard.rhs.constant
            } else {
                guard.lhs.constant
            };
            let mut facts = duplicate_guards(guards);
            facts.push(guard.duplicate());
            if guard.op == CmpOp::Eq {
                facts.push(cmp(guard.rhs.duplicate(), CmpOp::Le, guard.lhs.duplicate()));
            }
            prove(ctx, &facts, &range(&variable(THREAD_ID), id, id))
        }
        SharedReadInitialized {
            byte_offset,
            width_bytes,
            guards,
            writers,
            swizzle: SwizzleKind::Linear,
            ..
        } => witness::initialized(ctx, guards, byte_offset, *width_bytes, writers),
        SharedAccessDisjoint {
            byte_offset,
            width_bytes,
            other_byte_offset,
            other_width_bytes,
            swizzle: SwizzleKind::Linear,
            other_swizzle: SwizzleKind::Linear,
            require_distinct_threads: true,
            is_cluster: false,
            ..
        } => witness::separate(
            byte_offset,
            *width_bytes,
            other_byte_offset,
            *other_width_bytes,
        ),
        MmaScaleMapping {
            sfa_row_expr,
            sfb_col_expr,
            guards,
            ..
        } => witness::mapping(guards, sfa_row_expr, sfb_col_expr),
        _ => None,
    }
}

fn describe(ob: &ArithObligation) -> (&'static str, u32) {
    use ArithObligation::*;
    match ob {
        Formula { .. } => ("Formula", 0),
        Exists { .. } => ("Exists", 0),
        OutputCoverage { .. } => ("OutputCoverage", 0),
        GlobalInBounds { site_id, .. } => ("GlobalInBounds", *site_id),
        GlobalAccessDisjoint { site_id, .. } => ("GlobalAccessDisjoint", *site_id),
        SharedInBounds { site_id, .. } => ("SharedInBounds", *site_id),
        SharedAccessDisjoint { site_id, .. } => ("SharedAccessDisjoint", *site_id),
        SharedReadInitialized { site_id, .. } => ("SharedReadInitialized", *site_id),
        Int32NoOverflow { site_id, .. } => ("Int32NoOverflow", *site_id),
        U32OffsetNoOverflow { site_id, .. } => ("U32OffsetNoOverflow", *site_id),
        NullSlotExcluded { site_id, .. } => ("NullSlotExcluded", *site_id),
        ClusterRankInBounds { site_id, .. } => ("ClusterRankInBounds", *site_id),
        LoopTerminates { site_id, .. } => ("LoopTerminates", *site_id),
        ElectOneUnique { site_id, .. } => ("ElectOneUnique", *site_id),
        TmaAligned { site_id, .. } => ("TmaAligned", *site_id),
        MmaScaleMapping { site_id, .. } => ("MmaScaleMapping", *site_id),
    }
}

fn synthesize_in(ob: &ArithObligation, ctx: &ArithContext) -> Result<Cert, String> {
    candidate(ob, ctx).ok_or_else(|| {
        let (kind, site) = describe(ob);
        format!("no replayable certificate found for {kind} at site {site}")
    })
}

/// Suggest a standalone proof, with no implicit launch assumptions.
pub fn synthesize_arith_cert(ob: &ArithObligation) -> Result<Cert, String> {
    synthesize_in(ob, &empty_context())
}

/// Recover a candidate structured memory, synchronization and control-flow program.
pub fn lift_ptx_to_general_program(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<CoreProgram, String> {
    lift_ptx_with_context(ptx, spec, launch).map(|(program, _)| program)
}

fn program_candidate(
    ob: &ArithObligation,
    ctx: &ArithContext,
    p: &ProgramArithContext,
    threads: u32,
) -> Option<Cert> {
    if matches!(ob, ArithObligation::SharedReadInitialized { .. }) {
        return shared::initialized(ob, ctx, p, threads);
    }
    if matches!(
        ob,
        ArithObligation::SharedAccessDisjoint { .. } | ArithObligation::GlobalAccessDisjoint { .. }
    ) {
        if fast_is_proved(ob, &ctx.bounds, &vec![]) {
            return Some(Cert::FastProve);
        }
        let (pair, rows) = collision_rows(ob, p, threads)?;
        return prove(&pair, &rows, &[cmp(constant(0), CmpOp::Lt, constant(0))]);
    }
    candidate(ob, ctx)
}

/// Replay with `check_general_program_with_context_and_certs` and the returned
/// metadata's `program_arith_context`, not the context-free checker.
pub fn synthesize_general_safety_certs_with_context(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<(CoreProgram, Vec<Cert>, LiftedSafetyContext), String> {
    let (program, metadata) = lift_ptx_with_context(ptx, spec, launch)?;
    let p = metadata.program_arith_context()?;
    let ctx =
        program_domain(&p, program.launch.block_threads).ok_or("invalid arithmetic context")?;
    let obligations =
        emit_verified_obligations(&program.body, &program.launch).map_err(|e| format!("{e:?}"))?;
    let certs = obligations
        .iter()
        .enumerate()
        .map(|(i, ob)| {
            program_candidate(ob, &ctx, &p, program.launch.block_threads).ok_or_else(|| {
                let (kind, site) = describe(ob);
                format!("obligation {i}: no replayable certificate found for {kind} at site {site}")
            })
        })
        .collect::<Result<_, _>>()?;
    Ok((program, certs, metadata))
}

/// Generate certificates in VC order. Only `check_general_program_with_certs`
/// can accept the returned pair, and its guarantee concerns the IR, not PTX bytes.
pub fn synthesize_general_safety_certs(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<(CoreProgram, Vec<Cert>), String> {
    let program = lift_ptx_to_general_program(ptx, spec, launch)?;
    let ctx = program_context(&program);
    let obligations =
        emit_verified_obligations(&program.body, &program.launch).map_err(|e| format!("{e:?}"))?;
    let certs = obligations
        .iter()
        .enumerate()
        .map(|(i, ob)| synthesize_in(ob, &ctx).map_err(|e| format!("obligation {i}: {e}")))
        .collect::<Result<_, _>>()?;
    Ok((program, certs))
}
