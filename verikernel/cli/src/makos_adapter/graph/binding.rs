//! Recover logical arguments from the verified PTX parameter order and the
//! actual graph resources. Optimizer parameter names have no authority here.

use super::{
    BufferKind, CallArg, CheckedKernel, CompositionError, DimExpr, LaunchAction, OpSpec, ParamSpec,
    StepGraphIr, bind_shape, invalid, map_buffer_access_to_makos, map_spec_dtype_to_makos,
    shape_exprs, substitute_dim_params, unsupported,
};
use makos_step::{CallDecl, KernelArg, OpDecl, OpResource};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn bind(
    ir: &StepGraphIr,
    call: &CallDecl,
    model: &OpSpec,
    action: &LaunchAction,
    kernel: &CheckedKernel,
    written: &mut BTreeSet<usize>,
) -> Result<BTreeMap<String, String>, CompositionError> {
    let (
        LaunchAction::Kernel {
            entry,
            grid,
            block,
            shared_mem,
            cluster,
            pdl,
            args,
            ..
        },
        LaunchAction::Kernel {
            entry: want_entry,
            grid: want_grid,
            block: want_block,
            shared_mem: want_mem,
            cluster: want_cluster,
            pdl: want_pdl,
            args: formal,
            ..
        },
    ) = (action, &kernel.action)
    else {
        return Err(unsupported("expected a kernel launch"));
    };
    if (entry, block, shared_mem, cluster, pdl, args.len())
        != (
            want_entry,
            want_block,
            want_mem,
            want_cluster,
            want_pdl,
            formal.len(),
        )
    {
        return Err(invalid(format!(
            "expected {want_entry} block={want_block:?} smem={want_mem:?} cluster={want_cluster:?} pdl={want_pdl} argc={}, got {entry} block={block:?} smem={shared_mem:?} cluster={cluster:?} pdl={pdl} argc={}",
            formal.len(),
            args.len()
        )));
    }
    let op = ir.op(call.op).ok_or_else(|| invalid("missing op"))?;
    let exprs: Vec<_> = call
        .args
        .iter()
        .map(|a| match a {
            CallArg::Dim(d) => Some(d),
            _ => None,
        })
        .collect();
    let mut dims = vec![None; kernel.spec.params.len()];
    let mut bindings = BTreeMap::new();
    let mut resources = BTreeMap::new();
    for (slot, (a, b)) in formal.iter().zip(args).enumerate() {
        match (a, b) {
            (KernelArg::Slice(src), KernelArg::Slice(dst)) => {
                let OpResource::Param(p) = src.resource else {
                    return Err(invalid("invalid verified buffer argument"));
                };
                if dst.byte_offset != DimExpr::Const(0) {
                    return Err(unsupported(format!(
                        "argument {slot} has a kernel byte offset"
                    )));
                }
                if resources
                    .insert(p.index(), dst.resource)
                    .is_some_and(|old| old != dst.resource)
                {
                    return Err(invalid(format!(
                        "argument {slot} inconsistently binds parameter {p}"
                    )));
                }
            }
            (
                KernelArg::Dim {
                    expr: DimExpr::Param(p),
                    dtype,
                },
                KernelArg::Dim { expr, dtype: dt },
            ) if dtype == dt => {
                let dim = substitute_dim_params(expr, &exprs).map_err(invalid)?;
                let formal = &kernel.spec.params[p.index()];
                let logical = match &dim {
                    DimExpr::Var(id) => {
                        &ir.vars
                            .get(id.index())
                            .ok_or_else(|| invalid(format!("missing variable {id}")))?
                            .name
                    }
                    DimExpr::Const(value) => {
                        let ParamSpec::Scalar {
                            binds_dim: Some(name),
                            ..
                        } = formal
                        else {
                            return Err(invalid("expected a bound scalar"));
                        };
                        let required = model.dims.get(name).and_then(|d| d.eq);
                        if required != Some(*value) {
                            return Err(invalid(format!(
                                "argument {slot} binds `{name}` to {value}, expected model constant {required:?}"
                            )));
                        }
                        name
                    }
                    _ => {
                        return Err(unsupported(format!(
                            "argument {slot} requires a direct graph dimension, got {dim:?}"
                        )));
                    }
                };
                let scalar = model
                    .params
                    .iter()
                    .find(|s| matches!(s,ParamSpec::Scalar{binds_dim:Some(d),..} if d==logical))
                    .ok_or_else(|| invalid(format!("unbound model dimension `{logical}`")))?;
                if dims[p.index()]
                    .replace(dim.clone())
                    .is_some_and(|d| d != dim)
                {
                    return Err(invalid(format!(
                        "argument {slot} inconsistently binds dimension {p}"
                    )));
                }
                bindings.insert(formal.name().to_owned(), scalar.name().to_owned());
            }
            (
                KernelArg::Dim {
                    expr: DimExpr::Const(0),
                    ..
                },
                _,
            ) if a == b => {}
            (KernelArg::ParamConst(_) | KernelArg::TensorMap(_), _) => {
                return Err(unsupported(format!(
                    "argument {slot} requires additional ABI evidence"
                )));
            }
            _ => {
                return Err(invalid(format!(
                    "argument {slot} expected {a:?}, got {b:?}"
                )));
            }
        }
    }
    let dim_refs: Vec<_> = dims.iter().map(Option::as_ref).collect();
    let expected = bind_shape(want_grid.to_vec(), &dim_refs)?;
    let got = bind_shape(grid.to_vec(), &exprs)?;
    if expected != got {
        return Err(invalid(format!("expected grid {expected:?}, got {got:?}")));
    }
    let mut writes = BTreeSet::new();
    for (idx, resource) in resources {
        let p = &kernel.spec.params[idx];
        let (name, external) = buffer(ir, call, op, resource, written, &mut writes, p)?;
        let ParamSpec::Buffer {
            dtype,
            shape,
            elem_invariant,
            ..
        } = p
        else {
            return Err(invalid("expected a buffer"));
        };
        let expected = bind_shape(
            shape_exprs(&kernel.spec, shape).map_err(invalid)?,
            &dim_refs,
        )?;
        let (actual_dt, actual_shape) = match resource {
            OpResource::Param(i) => {
                let Some(CallArg::Buffer { buf, .. }) = call.args.get(i.index()) else {
                    return Err(invalid("missing call buffer"));
                };
                let b = ir.buf(*buf).ok_or_else(|| invalid("unknown buffer"))?;
                (b.dtype, b.shape.clone())
            }
            OpResource::Local(i) => {
                let b = &op.locals[i.index()];
                (b.dtype, bind_shape(b.shape.clone(), &exprs)?)
            }
        };
        if actual_dt != map_spec_dtype_to_makos(*dtype) || actual_shape != expected {
            return Err(invalid(format!(
                "parameter `{}` expected {dtype:?} {expected:?}, got {actual_dt:?} {actual_shape:?} for `{name}`",
                p.name()
            )));
        }
        if !external && elem_invariant.is_some() {
            return Err(unsupported(format!(
                "intermediate `{name}` requires an unproved value precondition"
            )));
        }
        if !external && model.params.iter().any(|x| x.name() == name) {
            return Err(invalid(format!(
                "temporary `{name}` shadows model parameter"
            )));
        }
        bindings.insert(p.name().to_owned(), name);
    }
    written.extend(writes);
    Ok(bindings)
}

fn buffer(
    ir: &StepGraphIr,
    call: &CallDecl,
    op: &OpDecl,
    resource: OpResource,
    written: &BTreeSet<usize>,
    writes: &mut BTreeSet<usize>,
    p: &ParamSpec,
) -> Result<(String, bool), CompositionError> {
    let ParamSpec::Buffer { access, .. } = p else {
        return Err(invalid("expected buffer in physical ABI"));
    };
    match resource {
        OpResource::Local(i) => {
            if op.locals.get(i.index()).is_none() {
                return Err(invalid(format!("missing local {i}")));
            }
            Ok((format!("local_{}_{}", call.id.0, i.0), false))
        }
        OpResource::Param(i) => {
            let id = i.index();
            let declared = op
                .params
                .get(id)
                .ok_or_else(|| invalid(format!("missing op parameter {i}")))?;
            let need = map_buffer_access_to_makos(*access);
            if need.is_read() && !declared.access.is_read() && !written.contains(&id)
                || need.is_write() && !declared.access.is_write()
            {
                return Err(invalid(format!(
                    "PTX parameter `{}` requires {need:?} access to `{}`, declared {:?}",
                    p.name(),
                    declared.name,
                    declared.access
                )));
            }
            let Some(CallArg::Buffer {
                buf,
                byte_offset: DimExpr::Const(0),
            }) = call.args.get(id)
            else {
                return Err(unsupported(format!(
                    "parameter `{}` requires a full zero-offset buffer",
                    declared.name
                )));
            };
            if need.is_write() {
                if call
                    .args
                    .iter()
                    .filter(|a| matches!(a,CallArg::Buffer{buf:b,..} if b==buf))
                    .count()
                    > 1
                {
                    return Err(invalid(format!(
                        "writable buffer {buf} aliases another call argument"
                    )));
                }
                writes.insert(id);
            }
            let b = ir.buf(*buf).ok_or_else(|| invalid("unknown buffer"))?;
            if b.kind == BufferKind::Workspace && !b.export {
                Ok((format!("workspace_{}", buf.0), false))
            } else {
                Ok((b.name.clone(), true))
            }
        }
    }
}
