//! Shared OpSpec checks for StepGraph fusion and partitioning.

use super::{map_buffer_access_to_makos, map_spec_dtype_to_makos};
use makos_step::{Access, DimExpr, LaunchAction, OpDecl, ParamKind, VarDecl, eval_dim_vars};
use verikernel::spec::{DimBound, OpSpec, ParamSpec, SpecDType};

/// Rank-free graph dimensions are monotone in every variable. Evaluate both endpoints
/// with the same checked arithmetic used at execution time.
pub(crate) fn check_call_dim(
    expr: &DimExpr,
    vars: &[VarDecl],
    dim_name: &str,
    bound: &DimBound,
) -> Result<(u64, u64), String> {
    let eval = |values: Vec<_>| eval_dim_vars(expr, &values).map_err(|e| e.to_string());
    let lo = eval(vars.iter().map(|v| v.min).collect())?;
    let hi = eval(vars.iter().map(|v| v.max).collect())?;
    if let Some(eq) = bound.eq
        && (lo != eq || hi != eq)
    {
        return Err(format!(
            "dim range [{lo}, {hi}] violates OpSpec dim `{dim_name}` eq={eq}"
        ));
    }
    if let Some(min) = bound.min
        && lo < min
    {
        return Err(format!("min dim {lo} < OpSpec dim `{dim_name}` min={min}"));
    }
    if let Some(max) = bound.max
        && hi > max
    {
        return Err(format!("max dim {hi} > OpSpec dim `{dim_name}` max={max}"));
    }
    if let Some(mult) = bound.multiple_of
        && mult > 0
        && lo == hi
        && lo % mult != 0
    {
        return Err(format!(
            "constant dim {lo} is not divisible by OpSpec dim `{dim_name}` multiple_of={mult}"
        ));
    }
    Ok((lo, hi))
}

pub(crate) fn validate_op_spec_matches_op_decl(
    op_name: &str,
    op_decl: &OpDecl,
    spec: &OpSpec,
) -> Result<(), String> {
    spec.validate()
        .map_err(|e| format!("component OpSpec for `{op_name}` failed validation: {e}"))?;

    for (l_idx, launch) in op_decl.launches.iter().enumerate() {
        if matches!(
            launch.action,
            LaunchAction::Collective { .. } | LaunchAction::Send { .. } | LaunchAction::Recv { .. }
        ) {
            return Err(format!(
                "op `{op_name}` launch[{l_idx}] is a multi-GPU collective/P2P action, which is outside single-GPU scope"
            ));
        }
    }

    if spec.params.len() != op_decl.params.len() {
        return Err(format!(
            "op `{op_name}` parameter count mismatch: OpSpec has {}, StepGraph OpDecl has {}",
            spec.params.len(),
            op_decl.params.len()
        ));
    }

    for (idx, (sp, op_p)) in spec.params.iter().zip(op_decl.params.iter()).enumerate() {
        if sp.name() != op_p.name {
            return Err(format!(
                "op `{op_name}` param[{idx}] name mismatch: OpSpec `{}` vs StepGraph `{}`",
                sp.name(),
                op_p.name
            ));
        }
        match sp {
            ParamSpec::Buffer { dtype, access, .. } => {
                let expected_acc = map_buffer_access_to_makos(*access);
                if op_p.access != expected_acc {
                    return Err(format!(
                        "op `{op_name}` buffer param `{}` access mismatch: OpSpec `{expected_acc:?}` vs StepGraph `{:?}`",
                        op_p.name, op_p.access
                    ));
                }
                let expected_dt = map_spec_dtype_to_makos(*dtype);
                match op_p.kind {
                    ParamKind::Buffer { dtype: m_dt } if m_dt == expected_dt => {}
                    ParamKind::State => {}
                    other => {
                        return Err(format!(
                            "op `{op_name}` buffer param `{}` kind/dtype mismatch: OpSpec expects Buffer({expected_dt:?}) or State, StepGraph has `{other:?}`",
                            op_p.name
                        ));
                    }
                }
            }
            ParamSpec::Scalar {
                dtype,
                binds_dim: Some(_),
                ..
            } => {
                if !matches!(dtype, SpecDType::U32 | SpecDType::I32 | SpecDType::U64) {
                    return Err(format!(
                        "op `{op_name}` dim scalar `{}` has non-integer dtype `{dtype:?}`",
                        op_p.name
                    ));
                }
                if op_p.kind != ParamKind::Dim || op_p.access != Access::In {
                    return Err(format!(
                        "op `{op_name}` dim scalar `{}` mismatch: StepGraph has ({:?}, {:?}), expected (Dim, In)",
                        op_p.name, op_p.kind, op_p.access
                    ));
                }
            }
            ParamSpec::Scalar {
                dtype,
                binds_dim: None,
                ..
            } => {
                let expected_dt = map_spec_dtype_to_makos(*dtype);
                if op_p.kind != (ParamKind::Const { dtype: expected_dt })
                    || op_p.access != Access::In
                {
                    return Err(format!(
                        "op `{op_name}` const scalar `{}` mismatch: StepGraph has ({:?}, {:?}), expected (Const({expected_dt:?}), In)",
                        op_p.name, op_p.kind, op_p.access
                    ));
                }
            }
        }
    }
    Ok(())
}
