//! Read what a verified Step program actually dispatches. A candidate or fusion
//! plan is never consulted to find the intended operands of a kernel.

use super::{map_buffer_access_to_makos, map_spec_dtype_to_makos, partition::shape_exprs};
use makos_step::{
    Access, BufferKind, CallArg, DimExpr, LaunchAction, ModuleId, ProgramDecl, StepGraphIr,
    substitute_dim_params,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use verikernel::graph::{CompositionError, OutputComparison};
use verikernel::spec::{CastElisionPolicy, FusionStage, LaunchBinding, OpSpec, ParamSpec};
use verikernel::verify::{GraphNumerics, OutputBound, StateRange, Verdict};

mod binding;
mod dispatch;
pub(crate) use dispatch::cases;

fn invalid(reason: impl ToString) -> CompositionError {
    CompositionError::Invalid(vec![reason.to_string()])
}
fn unsupported(reason: impl ToString) -> CompositionError {
    CompositionError::Unproved(vec![reason.to_string()])
}

pub(crate) struct CheckedKernel {
    pub spec: OpSpec,
    pub action: LaunchAction,
    pub ptx: String,
    pub launch: LaunchBinding,
}

#[derive(Serialize)]
pub(crate) struct Invocation {
    pub call: u32,
    pub launch: usize,
    pub module: String,
    #[serde(skip)]
    pub module_id: ModuleId,
    pub arguments: BTreeMap<String, String>,
}

#[derive(Default, Serialize)]
pub(crate) struct Case {
    pub bounds: BTreeMap<String, (u64, u64)>,
    #[serde(skip)]
    pub active: Vec<Vec<usize>>,
    pub launches: Vec<Invocation>,
    pub outputs: BTreeMap<String, OutputComparison>,
    pub math_verdict: Option<Verdict>,
    pub direct_ptx_check: bool,
    pub cast_elision: Option<CastElisionPolicy>,
    pub budget_verdict: Option<Verdict>,
    pub error_bounds: BTreeMap<String, OutputBound>,
    pub state_ranges: BTreeMap<String, StateRange>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_transition: Option<GraphNumerics>,
}

impl Case {
    /// Restriction to a complete cell of the original domain, after splitting
    /// on every inclusive dispatch endpoint.
    pub fn restrict(&self, model: &OpSpec) -> OpSpec {
        let mut copy = model.clone();
        for (name, &(lo, hi)) in &self.bounds {
            if let Some(bound) = copy.dims.get_mut(name) {
                bound.min = Some(lo);
                bound.max = Some(hi);
            }
        }
        copy
    }
}

/// Names on the external Step interface are owned by the model. A temporary
/// can be renamed, reused or eliminated. It must never impersonate an input.
pub(crate) fn check_interface(
    ir: &StepGraphIr,
    program: &ProgramDecl,
    model: &OpSpec,
) -> Result<(), CompositionError> {
    let mut errors = Vec::new();
    let mut seen = BTreeSet::new();
    let mut scalar_dims = BTreeSet::new();
    let mut exprs = Vec::new();
    for p in &model.params {
        let expr = match p {
            ParamSpec::Scalar {
                name,
                binds_dim: Some(dim),
                ..
            } => {
                if !scalar_dims.insert(dim) {
                    errors.push(format!("duplicate model dimension binding `{dim}`"));
                }
                if let Some(id) = ir.var_id(dim) {
                    Some(DimExpr::Var(id))
                } else if let Some(value) = model.dims.get(dim).and_then(|b| b.eq) {
                    Some(DimExpr::Const(value))
                } else {
                    return Err(invalid(format!(
                        "model scalar `{name}` requires graph variable `{dim}`"
                    )));
                }
            }
            ParamSpec::Scalar { name, .. } => {
                return Err(unsupported(format!(
                    "unbound scalar `{name}` requires an external scalar contract"
                )));
            }
            _ => None,
        };
        exprs.push(expr);
    }
    let refs: Vec<_> = exprs.iter().map(Option::as_ref).collect();
    for call in &program.calls {
        for arg in &call.args {
            match arg {
                CallArg::State { .. } => {
                    return Err(unsupported(format!(
                        "call {} uses a pool state without a logical tensor view",
                        call.id
                    )));
                }
                CallArg::Buffer { buf, .. } => {
                    seen.insert(*buf);
                }
                _ => {}
            }
        }
    }
    for var in &ir.vars {
        let Some(d) = model.dims.get(&var.name) else {
            return Err(unsupported(format!(
                "unbound graph variable `{}`",
                var.name
            )));
        };
        let Some((min, max)) = d.admissible_bounds() else {
            errors.push(format!("empty dimension `{}`", var.name));
            continue;
        };
        if var.min > min || var.max < max {
            errors.push(format!(
                "variable `{}` expected coverage [{min}, {max}], got [{}, {}]",
                var.name, var.min, var.max
            ));
        }
    }
    for (name, bound) in &model.dims {
        if bound.eq.is_none() && !scalar_dims.contains(name) {
            return Err(unsupported(format!(
                "model dimension `{name}` has no scalar binding"
            )));
        }
    }
    let mut model_buffers = BTreeSet::new();
    for p in &model.params {
        let ParamSpec::Buffer {
            name,
            shape,
            dtype,
            access,
            ..
        } = p
        else {
            continue;
        };
        model_buffers.insert(name.as_str());
        let Some(id) = ir.buf_id(name) else {
            errors.push(format!("missing model buffer `{name}`"));
            continue;
        };
        let buffer = ir
            .buf(id)
            .ok_or_else(|| invalid(format!("unknown buffer {id}")))?;
        if !seen.contains(&id) {
            errors.push(format!(
                "model buffer `{name}` is unused by `{}`",
                program.name
            ));
        }
        let kind = match buffer.kind {
            BufferKind::Io(access) => access,
            BufferKind::Weight { .. } => Access::In,
            BufferKind::Carry => Access::InOut,
            BufferKind::Workspace if buffer.export => Access::Out,
            _ => {
                return Err(invalid(format!(
                    "model buffer `{name}` has incompatible kind {:?}",
                    buffer.kind
                )));
            }
        };
        let expected = bind_shape(shape_exprs(model, shape).map_err(invalid)?, &refs)?;
        if kind != map_buffer_access_to_makos(*access)
            || buffer.dtype != map_spec_dtype_to_makos(*dtype)
            || buffer.shape != expected
        {
            errors.push(format!(
                "model buffer `{name}` expected {access:?} {dtype:?} {expected:?}, got {kind:?} {:?} {:?}",
                buffer.dtype, buffer.shape
            ));
        }
    }
    for id in seen {
        let b = ir
            .buf(id)
            .ok_or_else(|| invalid(format!("unknown buffer {id}")))?;
        if (b.kind != BufferKind::Workspace || b.export) && !model_buffers.contains(b.name.as_str())
        {
            errors.push(format!("external buffer `{}` is absent from model", b.name));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(CompositionError::Invalid(errors))
    }
}

fn bind_shape(
    shape: Vec<DimExpr>,
    dims: &[Option<&DimExpr>],
) -> Result<Vec<DimExpr>, CompositionError> {
    shape
        .iter()
        .map(|d| substitute_dim_params(d, dims).map_err(invalid))
        .collect()
}

pub(crate) fn stages(
    ir: &StepGraphIr,
    program: &ProgramDecl,
    model: &OpSpec,
    case: &mut Case,
    modules: &BTreeMap<ModuleId, CheckedKernel>,
) -> Result<Vec<FusionStage>, CompositionError> {
    let mut stages = Vec::new();
    let mut issues = Vec::new();
    for (call, selected) in program.calls.iter().zip(&case.active) {
        let op = ir
            .op(call.op)
            .ok_or_else(|| invalid(format!("unknown op {}", call.op)))?;
        let mut written = BTreeSet::new();
        for &i in selected {
            let action = &op.launches[i].action;
            let LaunchAction::Kernel { module, .. } = action else {
                return Err(unsupported(format!(
                    "call {} launch {i} needs a non-PTX contract",
                    call.id
                )));
            };
            let kernel = modules
                .get(module)
                .ok_or_else(|| unsupported(format!("missing checked module {module}")))?;
            match binding::bind(ir, call, model, action, kernel, &mut written) {
                Ok(args) => {
                    case.launches.push(Invocation {
                        call: call.id.0,
                        launch: i,
                        module_id: *module,
                        module: ir.modules[module.index()].name.clone(),
                        arguments: args.clone(),
                    });
                    stages.push(FusionStage {
                        spec: kernel.spec.clone(),
                        args,
                    });
                }
                Err(CompositionError::Invalid(errors)) => {
                    issues.extend(
                        errors
                            .into_iter()
                            .map(|e| format!("call {} op `{}` launch {i}: {e}", call.id, op.name)),
                    );
                }
                Err(e) => return Err(e),
            }
        }
        for (idx, param) in op.params.iter().enumerate() {
            if param.access.is_write() && !written.contains(&idx) {
                issues.push(format!(
                    "call {} op `{}` never writes `{}`",
                    call.id, op.name, param.name
                ));
            }
        }
    }
    if !issues.is_empty() {
        return Err(CompositionError::Invalid(issues));
    }
    Ok(stages)
}
