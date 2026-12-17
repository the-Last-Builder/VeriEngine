//! Lower VKIR or lift PTX into the same untrusted candidate. Only the checker emits assembly.

use crate::certified::{Inputs, KernelSource, Timing, Verdict, measure_ms};
use serde::Serialize;
use verikernel_certified::{
    CheckDomain, CheckRejection, CheckedProgram, RejectCode, RejectVerdict,
    check_and_emit_certified_ptx,
    general::{
        GeneralCheckErr,
        projections::{LiftedProjections, check_lifted_projections},
    },
};
use verikernel_ptx_semantics::KernelProgram;
use verikernel_spec_io::{LaunchBinding, LoweringTables, OpSpec};
use verikernel_spec_model::{CoreLaunch, CoreOpSpec};
use verikernel_synth::ptx::parse_ptx;
use verikernel_synth::wire::{
    ParamKindJson, SharedElemKindJson, VkirParamJson, VkirProgramJson, VkirRegsJson, VkirSharedJson,
};
use verikernel_synth::{self as synth, PtxAttribution};

#[derive(Debug, Serialize)]
pub(crate) struct Reject {
    #[serde(skip)]
    pub verdict: Verdict,
    pub domain: &'static str,
    pub site_id: u32,
    pub code: String,
    pub message: String,
}

impl Reject {
    pub fn failure(code: &str, message: impl Into<String>) -> Self {
        Self {
            verdict: Verdict::Fail,
            domain: "contract",
            site_id: 0,
            code: code.into(),
            message: message.into(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct CheckedKernel {
    pub spec: OpSpec,
    pub launch: LaunchBinding,
    pub tables: LoweringTables,
    pub checked: CheckedProgram,
    pub proof_json: String,
    pub emitted_ptx: Vec<u8>,
    pub attribution: Option<PtxAttribution>,
    pub aligned_static_smem_bytes: u32,
}

impl Inputs {
    pub(crate) fn contract(&self) -> Result<(OpSpec, LaunchBinding), Reject> {
        let spec = OpSpec::from_json_str(&self.spec)
            .map_err(|e| Reject::failure("InvalidSpecJson", format!("invalid OpSpec: {e}")))?;
        let launch = LaunchBinding::from_json_str(&self.launch).map_err(|e| {
            Reject::failure("InvalidLaunchJson", format!("invalid LaunchBinding: {e}"))
        })?;
        Ok((spec, launch))
    }
}

pub(crate) fn check_and_emit(
    inputs: &Inputs,
    timing: &mut Timing,
) -> Result<CheckedKernel, Reject> {
    let (spec, launch) = inputs.contract()?;
    let (core_spec, core_launch, program, tables) = lower(&spec, &launch, &inputs.kernel)?;
    let (witness, proof_json) = match &inputs.proof {
        Some(raw) => {
            let witness = synth::parse_proof_json(raw)
                .and_then(|proof| synth::witness_from_json(&proof))
                .map_err(|e| Reject::failure("InvalidProofJson", e))?;
            (witness, raw.clone())
        }
        None => {
            let (result, ms) =
                measure_ms(|| synth::synthesize_witness(&core_spec, &core_launch, &program));
            timing.synth_ms = ms;
            let witness = result.map_err(|e| Reject {
                verdict: Verdict::Inconclusive,
                ..Reject::failure("WitnessSynthesisFailed", e)
            })?;
            let json = serde_json::to_string_pretty(&synth::witness_to_json(&witness))
                .map_err(|e| Reject::failure("ProofSerializationError", e.to_string()))?;
            (witness, json)
        }
    };
    let (result, ms) =
        measure_ms(|| check_and_emit_certified_ptx(core_spec, core_launch, program, witness));
    timing.check_emit_ms = ms;
    let (checked, emitted_ptx) = result?;
    let attribution = match &inputs.kernel {
        KernelSource::Ptx(ptx) => Some(synth::attribute_emitted_ptx(ptx, &emitted_ptx)),
        KernelSource::Ir(_) => None,
    };
    // ptxas counts padding before the external shared slab as static memory.
    let alignment = checked
        .launch()
        .shared_regions
        .iter()
        .filter(|r| r.is_extern)
        .map(|r| r.align_bytes)
        .max()
        .unwrap_or(1);
    let aligned_static_smem_bytes = checked
        .launch()
        .static_smem_bytes
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| {
            Reject::failure(
                "SmemExceedsLimit",
                "aligned static shared memory exceeds u32",
            )
        })?;
    Ok(CheckedKernel {
        spec,
        launch,
        tables,
        checked,
        proof_json,
        emitted_ptx,
        attribution,
        aligned_static_smem_bytes,
    })
}

/// A projection report deliberately contains neither PTX bytes nor an emission capability.
#[derive(Serialize)]
pub(crate) struct ProjectionCounts {
    pub safety_obligations: usize,
    pub cfg_blocks: usize,
    pub func_obligations: usize,
    pub binary32_literals: usize,
    pub pv_weight_pack_sites: Vec<u32>,
}

pub(crate) fn check_projections(
    inputs: &Inputs,
    spec: &OpSpec,
    launch: &LaunchBinding,
    timing: &mut Timing,
) -> Result<ProjectionCounts, Reject> {
    let KernelSource::Ptx(ptx) = &inputs.kernel else {
        return Err(Reject::failure("InvalidCliArg", "--lifted requires --ptx"));
    };
    let (candidate, elapsed) = measure_ms(|| {
        let missing = |domain, code, message| Reject {
            verdict: Verdict::Inconclusive,
            domain,
            ..Reject::failure(code, message)
        };
        let (program, safety, metadata) =
            synth::arith_synth::synthesize_general_safety_certs_with_context(ptx, spec, launch)
                .map_err(|e| missing("memory", "SafetyCertSynthesisFailed", e))?;
        let context = metadata
            .program_arith_context()
            .map_err(|e| Reject::failure("InvalidArithContext", e))?;
        let num = synth::num_synth::synthesize_cfg_numerics(ptx, spec, launch)
            .map_err(|e| missing("numerics", "NumericsCertSynthesisFailed", e))?;
        let func = synth::func_synth::synthesize_func_cert(ptx, spec, launch)
            .map_err(|e| missing("functional", "FunctionalCertSynthesisFailed", e))?;
        let projections = LiftedProjections {
            program,
            context,
            safety,
            buf_ranges: num.buf_ranges,
            cfg: num.prog,
            numerics: num.cert,
            literals: func.binary32_literals,
            functional: func.cert,
        };
        Ok::<_, Reject>((projections, func.pv_weight_pack_sites))
    });
    timing.synth_ms = elapsed;
    let (projections, pv_weight_pack_sites) = candidate?;
    let (replay, elapsed) =
        measure_ms(|| check_lifted_projections(&projections, spec.numerics.require_finite));
    timing.check_emit_ms = elapsed;
    let (obligations, func_obligations) = replay?;
    Ok(ProjectionCounts {
        safety_obligations: obligations.len(),
        cfg_blocks: projections.cfg.blocks.len(),
        func_obligations,
        binary32_literals: projections.literals.len(),
        pv_weight_pack_sites,
    })
}

impl From<GeneralCheckErr> for Reject {
    fn from(error: GeneralCheckErr) -> Self {
        match error {
            GeneralCheckErr::Rejected(e) => e.into(),
            GeneralCheckErr::InvalidContext => {
                Self::failure("InvalidArithContext", "invalid program arithmetic context")
            }
            GeneralCheckErr::Structural(v) => Self {
                verdict: Verdict::Fail,
                domain: domain_name(v.domain),
                site_id: v.site_id,
                code: format!("{:?}", v.kind),
                message: format!("structural violation: {:?}", v.kind),
            },
            GeneralCheckErr::CertificateCount { expected, actual } => Self::failure(
                "WitnessMismatch",
                format!("certificate count mismatch: expected {expected}, got {actual}"),
            ),
            GeneralCheckErr::Unproved { index } => Self {
                verdict: Verdict::Inconclusive,
                domain: "memory",
                ..Self::failure(
                    "SafetyObligationUnproved",
                    format!("general safety obligation {index} was not proved"),
                )
            },
        }
    }
}

fn domain_name(domain: CheckDomain) -> &'static str {
    match domain {
        CheckDomain::Contract => "contract",
        CheckDomain::Memory => "memory",
        CheckDomain::Sync => "sync",
        CheckDomain::Functional => "functional",
        CheckDomain::Numerics => "numerics",
    }
}

fn lower(
    spec: &OpSpec,
    launch: &LaunchBinding,
    source: &KernelSource,
) -> Result<(CoreOpSpec, CoreLaunch, KernelProgram, LoweringTables), Reject> {
    let ir = match source {
        KernelSource::Ir(raw) => {
            synth::parse_vkir_json(raw).map_err(|e| Reject::failure("InvalidVkirJson", e))?
        }
        KernelSource::Ptx(ptx) => {
            ptx_declarations(ptx, &launch.entry).map_err(|e| Reject::failure("InvalidPtx", e))?
        }
    };
    let (spec, launch, program, tables) = synth::lower_launch_and_vkir_to_core(spec, launch, &ir)
        .map_err(|e| Reject::failure("VkirLoweringError", e))?;
    let program = match source {
        KernelSource::Ir(_) => program,
        KernelSource::Ptx(ptx) => synth::lift_ptx_to_core_program(ptx, &launch)
            .map_err(|e| Reject::failure("PtxLiftError", e))?,
    };
    Ok((spec, launch, program, tables))
}

// The lifter needs the resolved launch first. Bind just the PTX declarations through
// the VKIR lowering path so parameter and region IDs follow the same declaration order.
fn ptx_declarations(ptx: &str, name: &str) -> Result<VkirProgramJson, String> {
    let module = parse_ptx(ptx).map_err(|errors| format!("invalid PTX: {errors:?}"))?;
    let entry = module
        .entry(name)
        .ok_or_else(|| format!("missing PTX entry `{name}`"))?;
    let mut params = Vec::with_capacity(entry.params.len());
    for param in &entry.params {
        params.push(VkirParamJson {
            name: param.name.clone(),
            kind: match (param.dtype.as_str(), param.align, param.array_len) {
                ("b8", Some(64), Some(128)) => ParamKindJson::TensorMap,
                ("u32", None, None) => ParamKindJson::U32,
                ("u64", None, None) => ParamKindJson::U64,
                _ => return Err(format!("unsupported PTX parameter {param:?}")),
            },
        });
    }
    let mut shared = Vec::new();
    for decl in module.extern_shared.iter().chain(&entry.shared) {
        let (elem_kind, elem_bytes) = match decl.elem_type.as_str() {
            "b8" => (SharedElemKindJson::B8, 1),
            "b64" => (SharedElemKindJson::B64, 8),
            "u32" => (SharedElemKindJson::U32, 4),
            "f32" => (SharedElemKindJson::F32, 4),
            _ => return Err(format!("unsupported shared declaration {decl:?}")),
        };
        shared.push(VkirSharedJson {
            name: decl.name.clone(),
            align: decl.align,
            elem_kind,
            elem_bytes,
            count: decl.count.unwrap_or_default(),
            is_extern: decl.is_extern,
        });
    }
    Ok(VkirProgramJson {
        format: "vkir-1".into(),
        entry: entry.name.clone(),
        target_sm: module.target.to_string(),
        maxnreg: entry.maxnreg,
        params,
        shared,
        regs: VkirRegsJson {
            p: 0,
            h: 0,
            r: 0,
            rd: 0,
            f: 0,
        },
        body: Vec::new(),
    })
}

impl From<CheckRejection> for Reject {
    fn from(error: CheckRejection) -> Self {
        Self {
            verdict: match error.verdict {
                RejectVerdict::Fail => Verdict::Fail,
                RejectVerdict::Inconclusive => Verdict::Inconclusive,
            },
            domain: domain_name(error.domain),
            site_id: error.site_id,
            code: format!("{:?}", error.code),
            message: reason(error.code).into(),
        }
    }
}

fn reason(code: RejectCode) -> &'static str {
    use RejectCode::*;
    match code {
        InvalidEntryName => "Invalid PTX entry name.",
        InvalidBlockDims => "Invalid thread block dimensions.",
        InvalidGridDims => "Invalid launch grid dimensions.",
        InvalidDimBound => "Invalid symbolic dimension bound or multiple.",
        InvalidBufferSpec => "The buffer does not match the operator contract.",
        WritableBufferAlias => "A writable buffer aliases another binding.",
        InvalidParamBinding => "Invalid kernel parameter binding.",
        InvalidTensorMap => "Invalid tensor map declaration or use.",
        InvalidSharedDecl => "Invalid shared memory declaration.",
        SmemExceedsLimit => "Shared memory usage exceeds the launch limit.",
        UnsupportedArchFeature => "The target architecture does not support this feature.",
        InvalidRegisterIndex => "A register index or count is out of range.",
        InvalidAxioms => "Invalid hardware numerics bounds for the target.",
        GlobalOutOfBounds => "Global memory access is not proven in bounds.",
        SharedOutOfBounds => "Shared memory access is not proven in bounds.",
        SharedAlignmentViolation => "Shared memory access violates alignment requirements.",
        SharedDataRace => "Conflicting shared memory accesses may race.",
        SharedUninitRead => "Shared memory may be read before initialization.",
        SwizzleLayoutMismatch => "The swizzle does not match the shared memory layout.",
        MbarrierProtocolViolation => "Invalid memory barrier handoff.",
        MbarrierTxBytesMismatch => "Barrier transaction bytes do not match the transfers.",
        MbarrierParityMismatch => "The barrier wait uses the wrong parity.",
        MissingAsyncProxyFence => "A required asynchronous proxy fence is missing.",
        WgmmaHazardBeforeWait => "A warpgroup matrix result may be used before its wait.",
        BulkGroupHazardBeforeWait => "A bulk transfer may still be pending at reuse.",
        UniformBarrierDivergence => "Not all required threads reach the barrier uniformly.",
        LoopNonTerminating => "Loop termination is not established.",
        LoopStepMismatch => "The loop increment does not match the expected step.",
        SpecKindMismatch => "The kernel does not match the specified operator kind.",
        FragmentCoordMismatch => "Matrix fragment coordinates do not match the expected tile.",
        ReductionCoverageGap => "The reduction may omit a term.",
        ReductionCoverageDuplicate => "The reduction may count a term twice.",
        CausalMaskMismatch => "The mask does not implement the specified causal restriction.",
        AttentionWeightValueMismatch => "Attention weights and values are not paired correctly.",
        AttentionLateRescale => "The attention accumulator is rescaled too late.",
        AttentionWrongDenominator => "The attention normalization denominator is incorrect.",
        OutputCoverageIncomplete => "The output partition may leave elements unwritten.",
        OutputCoverageOverlap => "The output partition may write an element more than once.",
        OutputValueMismatch => "The output value does not match the specified expression.",
        InsufficientAccumulatorPrecision => "Accumulator precision is below the required minimum.",
        DenominatorUnderflowRisk => "The normalization denominator may underflow.",
        OutputNotProvablyFinite => "The output is not proven finite.",
        ErrorExceedsTolerance => "The numerical error bound exceeds the specified tolerance.",
        WitnessMismatch => "The proof witness does not match the kernel or its contract.",
        UnsupportedInstructionPattern => "The checker does not support this instruction pattern.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: &str = r#"{
        "op_name":"copy", "dims":{"L":{"min":32,"max":4096,"multiple_of":32}},
        "params":[{"kind":"buffer","name":"x","dtype":"f32","shape":["L"],"access":"in",
                   "value_range":{"min":-1,"max":1}},
                  {"kind":"buffer","name":"y","dtype":"f32","shape":["L"],"access":"out"}],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32"},
        "math":[{"op":"pointwise","out":"y","func":"scale","inputs":["x"],"const_f64":1.0}]
    }"#;
    const LAUNCH: &str = r#"{
        "entry":"copy", "target_sm":"sm_120a", "block":[32,1,1],
        "grid":["cdiv(L,32)","1","1"], "arg_map":["x","y"]
    }"#;
    const IR: &str = r#"{
        "format":"vkir-1", "entry":"copy", "target_sm":"sm_120a", "maxnreg":null,
        "params":[{"name":"x","kind":"u64"},{"name":"y","kind":"u64"}],
        "shared":[], "regs":{"p":0,"h":0,"r":1,"rd":1,"f":1},
        "body":[
            {"stmt":"inst","site_id":17,"inst":{"op":"load_param_u64","dst_rd":0,"param_id":1}},
            {"stmt":"inst","site_id":19,"inst":{"op":"st_global_f32","addr_rd":0,"val_f":0}}
        ]
    }"#;
    const PROOF: &str = r#"{
        "kind":"elementwise","items_per_thread":1,"partition":{"out_buf_id":1,"axes":[]}
    }"#;

    fn rejected(ir: &str, spec: &str, launch: &str, proof: Option<&str>) -> (Reject, Timing) {
        let inputs = Inputs {
            kernel: KernelSource::Ir(ir.into()),
            spec: spec.into(),
            launch: launch.into(),
            proof: proof.map(str::to_owned),
        };
        let mut timing = Timing::default();
        (check_and_emit(&inputs, &mut timing).unwrap_err(), timing)
    }

    #[test]
    fn malformed_inputs_fail_before_checking() {
        let mismatched = IR.replace("copy", "other");
        for (ir, spec, launch, proof, code) in [
            (IR, "{}", LAUNCH, None, "InvalidSpecJson"),
            (IR, SPEC, "{}", None, "InvalidLaunchJson"),
            ("{}", SPEC, LAUNCH, None, "InvalidVkirJson"),
            (&mismatched, SPEC, LAUNCH, None, "VkirLoweringError"),
            (IR, SPEC, LAUNCH, Some("{}"), "InvalidProofJson"),
        ] {
            let (err, timing) = rejected(ir, spec, launch, proof);
            assert_eq!(err.code, code, "{err:?}");
            assert_eq!(err.verdict, Verdict::Fail);
            assert_eq!(err.domain, "contract");
            assert!(!err.message.is_empty());
            assert_eq!(timing.check_emit_ms, 0.0);
        }
    }

    #[test]
    fn explicit_witness_is_checked_as_supplied_even_when_synthesis_is_possible() {
        let (err, timing) = rejected(IR, SPEC, LAUNCH, Some(PROOF));
        assert_eq!(err.verdict, Verdict::Fail);
        assert_eq!(err.domain, "functional");
        assert_eq!(err.code, "WitnessMismatch");
        assert!(err.message.contains("witness"));
        assert_eq!(timing.synth_ms, 0.0);
    }

    #[test]
    fn inferred_witness_cannot_bypass_core_register_checks() {
        let ir = IR.replace("\"val_f\":0", "\"val_f\":1");
        let (err, timing) = rejected(&ir, SPEC, LAUNCH, None);
        assert_eq!(err.verdict, Verdict::Fail);
        assert_eq!(err.domain, "contract");
        assert_eq!(err.site_id, 19);
        assert_eq!(err.code, "InvalidRegisterIndex");
        assert!(timing.synth_ms > 0.0 && timing.check_emit_ms > 0.0);
    }

    #[test]
    fn missing_store_evidence_is_inconclusive_not_a_proof() {
        let ir = IR.replace("\"param_id\":1", "\"param_id\":0");
        let (err, timing) = rejected(&ir, SPEC, LAUNCH, None);
        assert_eq!(err.verdict, Verdict::Inconclusive);
        assert_eq!(err.code, "WitnessSynthesisFailed");
        assert!(timing.synth_ms > 0.0);
        assert_eq!(timing.check_emit_ms, 0.0);
    }
}
