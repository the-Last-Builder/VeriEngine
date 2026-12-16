//! Re-verify the source, then rebuild it. A self-consistent set of hashes
//! supplied by an optimizer is not a proof that PTX produced a given cubin.

use super::super::{assemble, certificate, load_inputs, make_temp_sibling, verify_for_compile};
use super::{Case, Report, diagnostic, read};
use crate::makos_adapter::{graph::CheckedKernel, kernel_action};
use makos_step::{
    LaunchAction, ModuleDecl, ModuleId, ModuleKind, ProgramDecl, StepGraphIr, sha256_hex,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use verikernel::verify::{Domain, DomainStatus, FailureDiagnostic, Verdict};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Files {
    ptx: PathBuf,
    spec: PathBuf,
    launch: PathBuf,
}

#[derive(Serialize)]
pub(super) struct Summary {
    module: String,
    entry: String,
    target_sm: String,
    cubin_sha256: String,
    ptx_sha256: String,
    spec_sha256: String,
    launch_sha256: String,
    domains: BTreeMap<Domain, DomainStatus>,
    obligations_checked: usize,
    ptx_verdict: Verdict,
    artifact_verified: bool,
    certificate_verified: Option<bool>,
}

pub(super) fn modules(
    ir: &StepGraphIr,
    prog: &ProgramDecl,
    regions: &[Case],
    graph: &Path,
    manifest: Option<&Path>,
    timeout: u64,
    report: &mut Report,
) -> Result<BTreeMap<ModuleId, CheckedKernel>, FailureDiagnostic> {
    let mut required = BTreeSet::new();
    for region in regions {
        for (call, indices) in prog.calls.iter().zip(&region.active) {
            let op = &ir.ops[call.op.index()];
            for &i in indices {
                if let LaunchAction::Kernel { module, .. } = op.launches[i].action {
                    required.insert(module);
                } else {
                    report.unknown(
                        "UnsupportedGraphAction",
                        format!("call {} launch {i} is not a standalone PTX kernel", call.id),
                    );
                }
            }
        }
    }
    let sources: BTreeMap<String, Files> = manifest.map(read).transpose()?.unwrap_or_default();
    let dir = graph.parent().unwrap_or_else(|| Path::new("."));
    let evidence_dir = manifest
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."));
    let mut modules = BTreeMap::new();
    let mut targets = BTreeSet::new();
    for id in required {
        let module = &ir.modules[id.index()];
        targets.insert(&module.target_sm);
        match check_module(
            module,
            dir,
            sources.get(&module.name),
            evidence_dir,
            timeout,
            report,
        ) {
            Ok(Some(kernel)) => {
                modules.insert(id, kernel);
            }
            Ok(None) => {}
            Err(d) => report.add(Verdict::Fail, d),
        }
    }
    if targets.len() > 1 {
        return Err(diagnostic(
            "GraphTargetMismatch",
            format!("incompatible kernel targets {targets:?}"),
        ));
    }
    Ok(modules)
}

fn check_module(
    module: &ModuleDecl,
    dir: &Path,
    files: Option<&Files>,
    evidence_dir: &Path,
    timeout: u64,
    report: &mut Report,
) -> Result<Option<CheckedKernel>, FailureDiagnostic> {
    let cubin = dir.join(&module.source);
    let fail = |detail: String| {
        diagnostic(
            "GraphModuleMismatch",
            format!("module `{}`: {detail}", module.name),
        )
    };
    if module.kind != ModuleKind::Cubin {
        report.unknown(
            "UnsupportedGraphModule",
            format!("module `{}` is not a standalone cubin", module.name),
        );
        return Ok(None);
    }
    let bytes =
        fs::read(&cubin).map_err(|e| fail(format!("cannot read {}: {e}", cubin.display())))?;
    let digest = sha256_hex(&bytes);
    if digest != module.sha256 {
        return Err(fail(format!(
            "expected SHA-256 {}, got {digest}",
            module.sha256
        )));
    }
    let paths = match files {
        Some(files) => [&files.ptx, &files.spec, &files.launch].map(|p| evidence_dir.join(p)),
        None => ["ptx", "spec.json", "launch.json"].map(|suffix| cubin.with_extension(suffix)),
    };
    let mut incomplete = false;
    for missing in paths.iter().filter(|p| !p.is_file()) {
        incomplete = true;
        report.unknown(
            "MissingKernelEvidence",
            format!(
                "module `{}` lacks {}. Check the file or its --evidence mapping",
                module.name,
                missing.display()
            ),
        );
    }
    if incomplete {
        return Ok(None);
    }
    let [ptx, spec, launch] = paths;
    let loaded = load_inputs(&ptx, &spec, &launch)?;
    let kernel = loaded.kernel;
    let launch = &kernel.launch;
    if launch.target_sm != module.target_sm {
        return Err(fail(format!(
            "expected target {}, got {}",
            launch.target_sm, module.target_sm
        )));
    }
    if launch.multi_gpu.is_some()
        || !launch.tensor_maps.is_empty()
        || launch.pdl
        || !launch.pdl_dependent.is_empty()
    {
        report.unknown(
            "UnsupportedGraphKernel",
            format!(
                "module `{}` requires multi-GPU, tensor map or PDL evidence",
                module.name
            ),
        );
        return Ok(None);
    }
    let result = verify_for_compile(&kernel.ptx, &loaded.spec, launch, timeout);
    report.obligations_checked += result.obligations_checked;
    let index = report.modules.len();
    report.modules.push(Summary {
        module: module.name.clone(),
        entry: launch.entry.clone(),
        target_sm: launch.target_sm.clone(),
        cubin_sha256: digest.clone(),
        ptx_sha256: sha256_hex(kernel.ptx.as_bytes()),
        spec_sha256: sha256_hex(loaded.spec_raw.as_bytes()),
        launch_sha256: sha256_hex(kernel.launch_raw.as_bytes()),
        domains: result.domains,
        obligations_checked: result.obligations_checked,
        ptx_verdict: result.verdict,
        artifact_verified: false,
        certificate_verified: None,
    });
    if result.verdict != Verdict::Pass {
        report.kernel_issues(
            result.verdict,
            result.failures,
            &format!("module `{}`", module.name),
        );
        return Ok(None);
    }
    let temp = make_temp_sibling(&std::env::temp_dir().join("verigraph"));
    fs::create_dir(&temp).map_err(|e| fail(format!("cannot create {}: {e}", temp.display())))?;
    let replay = (|| {
        let ptx = temp.join("kernel.ptx");
        fs::write(&ptx, &kernel.ptx).map_err(|e| e.to_string())?;
        assemble(&ptx, &temp.join("kernel.cubin"), launch)
    })();
    let cleanup = fs::remove_dir_all(&temp);
    let built = replay.map_err(fail)?;
    cleanup.map_err(|e| fail(format!("cannot remove {}: {e}", temp.display())))?;
    if built.sha256 != digest {
        return Err(fail(format!(
            "assembled PTX SHA-256 {} does not match deployed cubin {digest}",
            built.sha256
        )));
    }
    let cert = cubin.with_extension("cubin.vkcert.json");
    if cert.try_exists().map_err(|e| fail(e.to_string()))? {
        report.modules[index].certificate_verified = Some(false);
        let expected = certificate(
            &kernel.ptx,
            &loaded.spec_raw,
            &kernel.launch_raw,
            launch,
            &built,
        )
        .map_err(fail)?;
        let data = fs::read(&cert).map_err(|e| fail(e.to_string()))?;
        let parse = |s: &[u8]| {
            serde_json::from_slice::<serde_json::Value>(s)
                .map_err(|e| fail(format!("invalid certificate: {e}")))
        };
        if parse(expected.as_bytes())? != parse(&data)? {
            return Err(fail(format!(
                "{} differs from the rebuilt certificate",
                cert.display()
            )));
        }
        report.modules[index].certificate_verified = Some(true);
    }
    report.modules[index].artifact_verified = true;
    let action = kernel_action(&kernel.ptx, &loaded.spec, launch).map_err(fail)?;
    Ok(Some(CheckedKernel {
        spec: loaded.spec,
        action,
        ptx: kernel.ptx,
        launch: kernel.launch,
    }))
}

/// With a single launch and an unchanged ABI, the PTX verifier can check
/// the model itself. This also diagnoses algorithm-specific attributes
/// (such as a different attention window) beyond pure DAG congruence.
pub(super) fn direct_spec(
    model: &verikernel::spec::OpSpec,
    arguments: &std::collections::BTreeMap<String, String>,
    kernel: &CheckedKernel,
) -> Option<verikernel::spec::OpSpec> {
    if !kernel
        .spec
        .params
        .iter()
        .map(|p| p.name())
        .eq(model.params.iter().map(|p| p.name()))
        || arguments.iter().any(|(k, v)| k != v)
        || kernel_action(&kernel.ptx, model, &kernel.launch).ok()? != kernel.action
    {
        return None;
    }
    let mut spec = model.clone();
    // Numerical budgets are discharged against the actual inputs during replay.
    spec.numerics.tolerance = None;
    for p in &mut spec.params {
        if let verikernel::spec::ParamSpec::Buffer { tolerance, .. } = p {
            *tolerance = None;
        }
    }
    Some(spec)
}
