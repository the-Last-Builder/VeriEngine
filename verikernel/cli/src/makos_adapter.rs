//! Sole `makos` `OpCandidate` adapter translating verified `(PTX, OpSpec, LaunchBinding)` +
//! compiled `.cubin` provenance into `makos_opt::OpCandidate` ready for `makos_opt::apply_patch`.
//!
//! Uses `verikernel::ptx::resolve_entry_params` as the single source of truth so emitted
//! `LaunchAction::Kernel.args` match the verified `.cubin` ABI in exact positional order.

use makos_opt::{OpCandidate, OpPatch, PatchProvenance};
use makos_step::{
    DimExpr, KernelArg, LaunchAction, LaunchSpec, ModuleDecl, ModuleId, ModuleKind, ParamIdx,
    is_valid_sha256, is_valid_target_sm,
};
use std::collections::BTreeMap;
use verikernel::ptx::{ResolvedParamTarget, parse_ptx, resolve_entry_params};
use verikernel::spec::{LaunchBinding, OpSpec, ParamSpec, SpecDType};

/// Verified inputs needed to emit a content-addressed `makos_opt::OpCandidate`.
#[derive(Clone, Debug)]
pub struct CandidateBuildInput<'a> {
    pub op_name: &'a str,
    pub module_name: &'a str,
    pub cubin_source: &'a str,
    pub cubin_sha256: &'a str,
    pub target_sm: &'a str,
    pub repro_cmd: &'a str,
    pub ptx_src: &'a str,
    pub spec: &'a OpSpec,
    pub launch: &'a LaunchBinding,
}

/// Builds a self-contained `makos_opt::OpCandidate` from verified `(PTX, OpSpec, LaunchBinding)`
/// and `.cubin` provenance.
pub fn build_op_candidate(input: &CandidateBuildInput<'_>) -> Result<OpCandidate, String> {
    if input.op_name.trim().is_empty() {
        return Err("op_name must not be empty".into());
    }
    if input.module_name.trim().is_empty() {
        return Err("module_name must not be empty".into());
    }
    if !is_valid_sha256(input.cubin_sha256) {
        return Err(format!(
            "invalid cubin SHA-256 digest `{}` (expected 64 lowercase hex chars)",
            input.cubin_sha256
        ));
    }
    if !is_valid_target_sm(input.target_sm) {
        return Err(format!("invalid NVIDIA target_sm `{}`", input.target_sm));
    }
    if input.repro_cmd.trim().is_empty() {
        return Err("repro_cmd must not be empty".into());
    }

    let module = parse_ptx(input.ptx_src)
        .map_err(|errs| format!("failed to parse PTX for OpCandidate ABI binding: {errs:?}"))?;
    let entry = module
        .entries
        .iter()
        .find(|e| e.name == input.launch.entry)
        .ok_or_else(|| format!("PTX module missing declared entry `{}`", input.launch.entry))?;
    let resolved_params = resolve_entry_params(entry, input.spec, input.launch)
        .map_err(|e| format!("ABI parameter resolution failed: {}", e.message))?;

    // Map symbolic dimension names bound to scalar `OpSpec.params` -> `ParamIdx(spec_idx)`.
    let mut dim_to_param: BTreeMap<&str, ParamIdx> = BTreeMap::new();
    for (spec_idx, param) in input.spec.params.iter().enumerate() {
        let p_idx = u16::try_from(spec_idx)
            .map(ParamIdx)
            .map_err(|_| format!("parameter index {spec_idx} overflows u16"))?;
        if let ParamSpec::Scalar {
            binds_dim: Some(dim_name),
            ..
        } = param
        {
            dim_to_param.entry(dim_name.as_str()).or_insert(p_idx);
        }
    }

    let grid = [
        resolve_grid_dim_expr(&input.launch.grid[0], input.spec, &dim_to_param)?,
        resolve_grid_dim_expr(&input.launch.grid[1], input.spec, &dim_to_param)?,
        resolve_grid_dim_expr(&input.launch.grid[2], input.spec, &dim_to_param)?,
    ];

    // Emit `KernelArg`s in exact positional `entry.params` (.cubin ABI) order, referencing
    // formal `makos` op parameters via `ParamIdx(spec_idx)`.
    let mut args = Vec::with_capacity(resolved_params.len());
    for rp in &resolved_params {
        match rp.target {
            ResolvedParamTarget::ZeroConst { width_bits } => match width_bits {
                32 => args.push(KernelArg::dim_u32(DimExpr::Const(0))),
                64 => args.push(KernelArg::dim_u64(DimExpr::Const(0))),
                other => {
                    return Err(format!(
                        "unsupported `zero` parameter width {other} bits for `{}`",
                        rp.ptx_name
                    ));
                }
            },
            ResolvedParamTarget::SpecParam { spec_idx } => {
                let p_idx = u16::try_from(spec_idx)
                    .map(ParamIdx)
                    .map_err(|_| format!("parameter index {spec_idx} overflows u16"))?;
                match &input.spec.params[spec_idx] {
                    ParamSpec::Buffer { .. } => {
                        args.push(KernelArg::param(p_idx));
                    }
                    ParamSpec::Scalar {
                        dtype, binds_dim, ..
                    } => {
                        if binds_dim.is_some() {
                            let arg = match dtype {
                                SpecDType::U32 => KernelArg::dim_u32(DimExpr::Param(p_idx)),
                                SpecDType::I32 => KernelArg::dim_i32(DimExpr::Param(p_idx)),
                                SpecDType::U64 => KernelArg::dim_u64(DimExpr::Param(p_idx)),
                                other => {
                                    return Err(format!(
                                        "bound scalar dim parameter `{spec_idx}` has non-integer dtype `{other:?}`"
                                    ));
                                }
                            };
                            args.push(arg);
                        } else {
                            args.push(KernelArg::ParamConst(p_idx));
                        }
                    }
                }
            }
        }
    }

    let cluster = (input.launch.cluster_ctas > 1).then_some([input.launch.cluster_ctas, 1, 1]);

    let module_decl = ModuleDecl {
        name: input.module_name.to_owned(),
        sha256: input.cubin_sha256.to_owned(),
        source: input.cubin_source.to_owned(),
        kind: ModuleKind::Cubin,
        target_sm: input.target_sm.to_owned(),
    };

    let launch_spec = LaunchSpec {
        when: None,
        action: LaunchAction::Kernel {
            module: ModuleId(0),
            entry: input.launch.entry.clone(),
            grid,
            block: input.launch.block,
            shared_mem: DimExpr::Const(u64::from(input.launch.dynamic_smem_bytes)),
            cluster,
            pdl: input.launch.pdl,
            args,
        },
    };

    Ok(OpCandidate {
        op: input.op_name.to_owned(),
        patch: OpPatch {
            provenance: PatchProvenance {
                target_sm: input.target_sm.to_owned(),
                repro_cmd: input.repro_cmd.to_owned(),
            },
            modules: vec![module_decl],
            locals: Vec::new(),
            launches: vec![launch_spec],
        },
    })
}

fn resolve_grid_dim_expr(
    tok: &str,
    spec: &OpSpec,
    dim_to_param: &BTreeMap<&str, ParamIdx>,
) -> Result<DimExpr, String> {
    let trimmed = tok.trim();
    if let Ok(v) = trimmed.parse::<u64>() {
        if v == 0 {
            return Err("grid dimension constant must be >= 1, got 0".into());
        }
        return Ok(DimExpr::Const(v));
    }
    if let Some(&param_idx) = dim_to_param.get(trimmed) {
        return Ok(DimExpr::Param(param_idx));
    }
    if let Some(bound) = spec.dims.get(trimmed)
        && let Some(eq) = bound.eq
    {
        if eq == 0 {
            return Err(format!("grid dimension `{trimmed}` has eq=0"));
        }
        return Ok(DimExpr::Const(eq));
    }
    Err(format!(
        "grid dimension `{trimmed}` is neither a positive integer, a bound scalar parameter, nor a constant spec dim"
    ))
}
