//! Bind the verified, positional kernel ABIs to one logical op and its local buffers.

use super::contract::{check_call_dim, validate_op_spec_matches_op_decl};
use super::{dim_params, map_spec_dtype_to_makos, translate_shape_dim_expr};
use makos_opt::{OpCandidate, OpPatch};
use makos_step::{
    BufferKind, CallArg, CallDecl, DimExpr, KernelArg, LaunchAction, LocalIdx, LocalTempDecl,
    ModuleId, OpResource, ParamIdx, StepGraph, StepGraphIr, graph_ir, substitute_dim_params,
};
use std::collections::BTreeMap;
use verikernel::graph::Partition;
use verikernel::spec::{BufferAccess, OpSpec, ParamSpec, ShapeDimExpr, SpecDType};

pub(super) fn shape_exprs(spec: &OpSpec, shape: &[String]) -> Result<Vec<DimExpr>, String> {
    let dims = dim_params(spec)?;
    shape
        .iter()
        .map(|d| {
            let expr = ShapeDimExpr::parse(d)?;
            translate_shape_dim_expr(&expr, spec, &dims)
        })
        .collect()
}

/// A patch replaces all occurrences. Check the entire call domain before compiling.
pub(crate) fn check_graph(graph: StepGraph, spec: &OpSpec) -> Result<StepGraph, String> {
    let verified = makos_step::verify(graph).map_err(|e| format!("invalid StepGraph: {e}"))?;
    let ir = graph_ir(verified.graph());
    let name = &spec.op_name;
    let id = ir
        .op_id(name)
        .ok_or_else(|| format!("StepGraph has no op `{name}`"))?;
    let op = ir
        .op(id)
        .ok_or_else(|| format!("missing OpDecl `{name}`"))?;
    validate_op_spec_matches_op_decl(name, op, spec)?;
    let mut errors = Vec::new();
    let mut called = false;
    for program in &ir.programs {
        for call in program.calls.iter().filter(|c| c.op == id) {
            called = true;
            let dims: Vec<_> = call
                .args
                .iter()
                .map(|arg| match arg {
                    CallArg::Dim(expr) => Some(expr),
                    _ => None,
                })
                .collect();
            for (param, arg) in spec.params.iter().zip(&call.args) {
                if let Err(e) = check_call_param(ir, call, spec, param, arg, &dims) {
                    errors.push(format!(
                        "{} call {} op `{name}` param `{}`: {e}",
                        program.name,
                        call.id,
                        param.name()
                    ));
                }
            }
        }
    }
    if !called {
        errors.push(format!("no calls to `{name}`"));
    }
    if errors.is_empty() {
        Ok(verified.into_inner())
    } else {
        Err(errors.join("; "))
    }
}

fn check_call_param(
    ir: &StepGraphIr,
    call: &CallDecl,
    spec: &OpSpec,
    param: &ParamSpec,
    arg: &CallArg,
    dims: &[Option<&DimExpr>],
) -> Result<(), String> {
    match (param, arg) {
        (
            ParamSpec::Buffer { shape, access, .. },
            CallArg::Buffer {
                buf,
                byte_offset: DimExpr::Const(0),
            },
        ) => {
            let buffer = ir
                .buf(*buf)
                .ok_or_else(|| format!("missing buffer {buf}"))?;
            if matches!(
                buffer.kind,
                BufferKind::Peer { .. } | BufferKind::Multicast { .. }
            ) {
                return Err(format!("unexpected multi-GPU buffer `{}`", buffer.name));
            }
            if *access == BufferAccess::Out
                && call
                    .args
                    .iter()
                    .filter(|a| matches!(a,CallArg::Buffer{buf:b,..} if b==buf))
                    .count()
                    > 1
            {
                return Err(format!("output aliases buffer `{}`", buffer.name));
            }
            let expected = shape_exprs(spec, shape)?
                .iter()
                .map(|d| substitute_dim_params(d, dims).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()?;
            if buffer.shape != expected {
                return Err(format!(
                    "expected shape {expected:?}, got {:?} for `{}`",
                    buffer.shape, buffer.name
                ));
            }
        }
        (
            ParamSpec::Scalar {
                binds_dim: Some(dim),
                dtype,
                positive,
                value_range,
                ..
            },
            CallArg::Dim(expr),
        ) => {
            let bound = spec
                .dims
                .get(dim)
                .ok_or_else(|| format!("missing dimension `{dim}`"))?;
            let (lo, hi) = check_call_dim(expr, &ir.vars, dim, bound)?;
            if lo != hi && bound.multiple_of.is_some_and(|m| m > 1) {
                return Err(format!(
                    "cannot establish multiple_of for dynamic dimension `{dim}`"
                ));
            }
            if *positive && lo == 0
                || matches!(dtype, SpecDType::U32) && hi > u64::from(u32::MAX)
                || matches!(dtype, SpecDType::I32) && hi > i32::MAX as u64
                || value_range.is_some_and(|r| (lo as f64) < r.min || hi as f64 > r.max)
            {
                return Err(format!("dimension [{lo}, {hi}] violates scalar {param:?}"));
            }
        }
        (
            ParamSpec::Scalar {
                binds_dim: None,
                positive: false,
                value_range: None,
                ..
            },
            CallArg::Const(_),
        ) => {}
        _ => {
            return Err(format!(
                "expected a full local buffer or supported scalar, got {arg:?}"
            ));
        }
    }
    Ok(())
}

pub(crate) fn combine(
    partition: &Partition<'_>,
    stages: [OpCandidate; 2],
) -> Result<OpCandidate, String> {
    let source = partition.source();
    let mut patch = OpPatch {
        provenance: stages[0].patch.provenance.clone(),
        modules: Vec::new(),
        launches: Vec::new(),
        locals: Vec::new(),
    };
    let mut resources = BTreeMap::new();
    for (i, p) in source.params.iter().enumerate() {
        let id = u16::try_from(i).map_err(|_| format!("parameter index {i} overflows u16"))?;
        resources.insert(p.name(), OpResource::Param(ParamIdx(id)));
    }
    for (i, wire) in partition.intermediates().enumerate() {
        let ParamSpec::Buffer {
            name, dtype, shape, ..
        } = wire
        else {
            return Err(format!("intermediate `{}` must be a buffer", wire.name()));
        };
        let id = u16::try_from(i).map_err(|_| format!("local index {i} overflows u16"))?;
        if resources
            .insert(name, OpResource::Local(LocalIdx(id)))
            .is_some()
        {
            return Err(format!("ambiguous intermediate `{name}`"));
        }
        patch.locals.push(LocalTempDecl {
            name: name.clone(),
            dtype: map_spec_dtype_to_makos(*dtype),
            shape: shape_exprs(source, shape)?,
        });
    }
    for ((spec, stage), id) in partition
        .stages()
        .iter()
        .zip(stages)
        .zip([ModuleId(0), ModuleId(1)])
    {
        let ([module], [original]) = (
            stage.patch.modules.as_slice(),
            stage.patch.launches.as_slice(),
        ) else {
            return Err(format!(
                "{} requires one module and one launch",
                spec.op_name
            ));
        };
        if stage.op != spec.op_name
            || !stage.patch.locals.is_empty()
            || module.target_sm != patch.provenance.target_sm
        {
            return Err(format!("invalid stage candidate for `{}`", spec.op_name));
        }
        let binding = |idx: ParamIdx| {
            let p = spec
                .params
                .get(idx.index())
                .ok_or_else(|| format!("invalid {} param {idx}", spec.op_name))?;
            resources
                .get(p.name())
                .copied()
                .ok_or_else(|| format!("unbound parameter `{}`", p.name()))
        };
        let mut launch = original.clone();
        let LaunchAction::Kernel {
            module: slot,
            grid,
            args,
            ..
        } = &mut launch.action
        else {
            return Err(format!("expected kernel launch for `{}`", spec.op_name));
        };
        *slot = id;
        let dims: Vec<_> = spec
            .params
            .iter()
            .map(|p| match resources.get(p.name()) {
                Some(OpResource::Param(idx))
                    if matches!(
                        p,
                        ParamSpec::Scalar {
                            binds_dim: Some(_),
                            ..
                        }
                    ) =>
                {
                    Some(DimExpr::Param(*idx))
                }
                _ => None,
            })
            .collect();
        let refs: Vec<_> = dims.iter().map(Option::as_ref).collect();
        for expr in grid {
            *expr = substitute_dim_params(expr, &refs).map_err(|e| e.to_string())?;
        }
        for arg in args.iter_mut() {
            match arg {
                KernelArg::Slice(slice) => {
                    let OpResource::Param(idx) = slice.resource else {
                        return Err("unexpected stage-local buffer".into());
                    };
                    slice.resource = binding(idx)?;
                }
                KernelArg::Dim { expr, .. } => {
                    *expr = substitute_dim_params(expr, &refs).map_err(|e| e.to_string())?;
                }
                KernelArg::ParamConst(idx) => {
                    let OpResource::Param(resolved) = binding(*idx)? else {
                        return Err("scalar cannot bind to local storage".into());
                    };
                    *idx = resolved;
                }
                _ => return Err(format!("unsupported kernel argument {arg:?}")),
            }
        }
        let LaunchAction::Kernel { args: expected, .. } = &original.action else {
            return Err("expected a kernel ABI".into());
        };
        check_args(spec, expected, source, &patch.locals, args)?;
        patch.modules.push(module.clone());
        patch.launches.push(launch);
    }
    Ok(OpCandidate {
        op: source.op_name.clone(),
        patch,
    })
}

// Resolve the emitted resource IDs back to names independently of the forward map.
// StepGraph type checking alone would allow two equal-shaped inputs to be swapped.
fn check_args(
    stage: &OpSpec,
    expected: &[KernelArg],
    source: &OpSpec,
    locals: &[LocalTempDecl],
    actual: &[KernelArg],
) -> Result<(), String> {
    if expected.len() != actual.len() {
        return Err(format!(
            "{} expects {} arguments, got {}",
            stage.op_name,
            expected.len(),
            actual.len()
        ));
    }
    let mut errors = Vec::new();
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        let (formal, resource) = match (a, b) {
            (KernelArg::Slice(x), KernelArg::Slice(y)) if x.byte_offset == y.byte_offset => {
                let OpResource::Param(idx) = x.resource else {
                    return Err("expected a stage parameter".into());
                };
                (idx, y.resource)
            }
            (KernelArg::ParamConst(x), KernelArg::ParamConst(y)) => (*x, OpResource::Param(*y)),
            (
                KernelArg::Dim {
                    expr: DimExpr::Param(x),
                    dtype: d,
                },
                KernelArg::Dim {
                    expr: DimExpr::Param(y),
                    dtype: e,
                },
            ) if d == e => (*x, OpResource::Param(*y)),
            (
                KernelArg::Dim {
                    expr: DimExpr::Const(0),
                    ..
                },
                _,
            ) if a == b => continue,
            _ => {
                errors.push(format!(
                    "{} argument {i} expected {a:?}, got {b:?}",
                    stage.op_name
                ));
                continue;
            }
        };
        let want = stage.params.get(formal.index()).map(ParamSpec::name);
        let got = match resource {
            OpResource::Param(idx) => source.params.get(idx.index()).map(ParamSpec::name),
            OpResource::Local(idx) => locals.get(idx.index()).map(|l| l.name.as_str()),
        };
        if want.is_none() || want != got {
            errors.push(format!(
                "{} argument {i} expected {want:?}, got {got:?}",
                stage.op_name
            ));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use verikernel::graph::partition_after;

    #[test]
    fn equal_dtypes_and_extents_do_not_make_two_inputs_interchangeable() {
        let source = OpSpec::from_json_str(include_str!(
            "../../../corpus/flagship/residual_rmsnorm_bf16/spec.json"
        ))
        .unwrap();
        let partition = partition_after(&source, "h", &BTreeMap::new()).unwrap();
        let stage = &partition.stages()[0];
        let arg = |i| KernelArg::param(ParamIdx(i));
        let expected = [arg(0), arg(1), arg(2), KernelArg::dim_u32(ParamIdx(3))];
        let locals = [LocalTempDecl {
            name: "h".into(),
            dtype: makos_step::DType::F32,
            shape: vec![DimExpr::Param(ParamIdx(4)), DimExpr::Const(32)],
        }];
        let mut actual = [
            arg(0),
            arg(1),
            KernelArg::local(LocalIdx(0)),
            KernelArg::dim_u32(ParamIdx(4)),
        ];
        check_args(stage, &expected, &source, &locals, &actual).unwrap();
        actual[1] = arg(0);
        let err = check_args(stage, &expected, &source, &locals, &actual).unwrap_err();
        assert!(
            err.contains("argument 1") && err.contains("\"r\"") && err.contains("\"x\""),
            "{err}"
        );
    }
}
