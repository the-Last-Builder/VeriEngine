//! Top-level verification pipeline combining `verikernel-core`'s Verus-verified VC generator,
//! dual-SMT (`Z3 ∧ CVC5`) obligation discharge, numerical safety analysis, and functional
//! `OpSpec.math` verification.

pub mod functional;
pub mod numerics;

use crate::ptx::{lower_entry_to_core, parse_ptx};
use crate::smt::{
    ObligationContext, SmtResult, SolverMode, check_checked_smt2_with_witness,
    discharge_obligations, emit_var_preamble, fmt_linear_cmp, fmt_linear_expr,
};
use crate::spec::{LaunchBinding, OpSpec};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fmt::Write as _;
use verikernel_core::checker::emit_verified_obligations;
use verikernel_core::ir::{ArithObligation, CheckDomain, CoreProgram, ViolationKind};

/// Verification domain (strictly domain names, ordered deterministically and serializable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    Contract,
    Memory,
    Sync,
    Functional,
    Numerics,
}

impl From<CheckDomain> for Domain {
    fn from(d: CheckDomain) -> Self {
        match d {
            CheckDomain::Contract => Self::Contract,
            CheckDomain::Memory => Self::Memory,
            CheckDomain::Sync => Self::Sync,
            CheckDomain::Functional => Self::Functional,
            CheckDomain::Numerics => Self::Numerics,
        }
    }
}

impl fmt::Display for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract => write!(f, "contract"),
            Self::Memory => write!(f, "memory"),
            Self::Sync => write!(f, "sync"),
            Self::Functional => write!(f, "functional"),
            Self::Numerics => write!(f, "numerics"),
        }
    }
}

/// Overall verification verdict matching the repository CLI verdict protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    Pass,
    Fail,
    Inconclusive,
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pass => write!(f, "PASS"),
            Self::Fail => write!(f, "FAIL"),
            Self::Inconclusive => write!(f, "INCONCLUSIVE"),
        }
    }
}

/// Per-domain verification outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainStatus {
    Pass,
    Fail,
    Inconclusive,
    Skipped,
}

/// Configuration for `verify_ptx`.
#[derive(Clone, Debug)]
pub struct VerifyConfig {
    pub solver_mode: SolverMode,
    pub timeout_ms: u64,
    pub required_domains: BTreeSet<Domain>,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self::all_domains(SolverMode::Dual)
    }
}

impl VerifyConfig {
    pub fn all_domains(solver_mode: SolverMode) -> Self {
        Self {
            solver_mode,
            timeout_ms: 5_000,
            required_domains: BTreeSet::from([
                Domain::Contract,
                Domain::Memory,
                Domain::Sync,
                Domain::Functional,
                Domain::Numerics,
            ]),
        }
    }

    pub fn safety_only(solver_mode: SolverMode) -> Self {
        Self {
            solver_mode,
            timeout_ms: 5_000,
            required_domains: BTreeSet::from([
                Domain::Contract,
                Domain::Memory,
                Domain::Sync,
                Domain::Numerics,
            ]),
        }
    }
}

/// Actionable failure or inconclusive diagnostic with domain attribution, line number,
/// and concrete SMT counterexample witness when available.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureDiagnostic {
    pub domain: Domain,
    pub code: String,
    pub line: u32,
    pub message: String,
    pub witness: BTreeMap<String, i64>,
}

/// Complete verification report returned by `verify_ptx`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyReport {
    pub verdict: Verdict,
    pub domains: BTreeMap<Domain, DomainStatus>,
    pub obligations_checked: usize,
    pub failures: Vec<FailureDiagnostic>,
}

impl VerifyReport {
    pub fn domain_status(&self, d: Domain) -> DomainStatus {
        self.domains
            .get(&d)
            .copied()
            .unwrap_or(DomainStatus::Skipped)
    }
}

/// Verifies a raw canonical `sm_120`/`sm_120a` `.ptx` source string against an immutable
/// `OpSpec` and optimizer-owned `LaunchBinding`.
///
/// PTX is treated as the sole ground truth:
/// 1. Parse PTX (`parse_ptx`).
/// 2. Lower into `verikernel-core` structured IR (`lower_entry_to_core`).
/// 3. Run the Verus-verified VC generator (`emit_verified_obligations`).
/// 4. Discharge every certified `ArithObligation` via dual-SMT (`Z3 ∧ CVC5`).
/// 5. Check `numerics` (FP8/FP16 accumulator safety, positive denominators) and `functional`
///    (`OpSpec.math` DAG + ground `QF_UFNRA` online-softmax inductive soundness).
pub fn verify_ptx(
    ptx_src: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    cfg: &VerifyConfig,
) -> VerifyReport {
    let all_domains = [
        Domain::Contract,
        Domain::Memory,
        Domain::Sync,
        Domain::Functional,
        Domain::Numerics,
    ];
    let mut domains: BTreeMap<Domain, DomainStatus> = all_domains
        .iter()
        .map(|&d| {
            let st = if cfg.required_domains.contains(&d) {
                DomainStatus::Pass
            } else {
                DomainStatus::Skipped
            };
            (d, st)
        })
        .collect();
    let mut failures = Vec::new();

    // 1. Validate OpSpec.
    if let Err(e) = spec.validate() {
        record_failure(
            &mut domains,
            &mut failures,
            Domain::Contract,
            "InvalidOpSpec",
            1,
            e.message,
            BTreeMap::new(),
        );
        return finalize_report(domains, 0, failures, cfg);
    }

    // 2. Parse raw PTX.
    let module = match parse_ptx(ptx_src) {
        Ok(m) => m,
        Err(errs) => {
            for e in errs {
                record_failure(
                    &mut domains,
                    &mut failures,
                    Domain::Contract,
                    "PtxParseError",
                    e.line,
                    e.message,
                    BTreeMap::new(),
                );
            }
            return finalize_report(domains, 0, failures, cfg);
        }
    };

    // 3. Lower PTX entry into verikernel-core IR + single-source SiteLoweringTable.
    let lowered = match lower_entry_to_core(&module, spec, launch) {
        Ok(l) => l,
        Err(e) => {
            let dom = Domain::from(e.domain);
            record_failure(
                &mut domains,
                &mut failures,
                dom,
                "LowerError",
                e.line,
                e.message,
                BTreeMap::new(),
            );
            return finalize_report(domains, 0, failures, cfg);
        }
    };

    // 4. Execute Verus-verified certified VC generator.
    let obligations = match emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
    {
        Ok(obs) => obs,
        Err(v) => {
            record_failure(
                &mut domains,
                &mut failures,
                Domain::from(v.domain),
                format!("{:?}", v.kind),
                v.site_id,
                describe_violation(v.kind),
                BTreeMap::new(),
            );
            return finalize_report(domains, 0, failures, cfg);
        }
    };

    // 5. Discharge all certified `ArithObligation`s under configured SMT mode (`Z3 ∧ CVC5`).
    let smt_ctx = ObligationContext {
        var_table: &lowered.var_table,
        buffer_elem_bytes: &lowered.buffer_elem_bytes,
        region_limits: &lowered.region_limits,
        mode: cfg.solver_mode,
        timeout_ms: cfg.timeout_ms,
    };
    let smt_results = discharge_obligations(&obligations, &smt_ctx);
    let mut obligations_checked = obligations.len();

    for (ob, res) in obligations.iter().zip(smt_results) {
        let (dom, code, line, desc) = describe_obligation(ob, &lowered.buffer_names);
        if !cfg.required_domains.contains(&dom) {
            continue;
        }
        match res {
            SmtResult::Proved => {}
            SmtResult::Refuted { solver, witness } => {
                record_failure(
                    &mut domains,
                    &mut failures,
                    dom,
                    code,
                    line,
                    format!("{desc} (counterexample from {solver})"),
                    witness,
                );
            }
            SmtResult::Disagreement { z3, cvc5 } => {
                record_inconclusive(
                    &mut domains,
                    &mut failures,
                    dom,
                    "SolverDisagreement",
                    line,
                    format!("{desc}: dual-SMT disagreement (z3={z3}, cvc5={cvc5})"),
                );
            }
            SmtResult::Unknown { reason } => {
                record_inconclusive(&mut domains, &mut failures, dom, code, line, reason);
            }
        }
    }

    // 5b. Discharge `mapa.shared::cluster` target CTA rank bounds (`0 <= target_rank < cluster_ctas`).
    if cfg.required_domains.contains(&Domain::Memory) && !lowered.sites.mapa_sites.is_empty() {
        let cluster_ctas = i64::from(lowered.launch_contract.cluster_ctas.max(1));
        let preamble = emit_var_preamble(&lowered.var_table, "QF_LIA", false);
        for (&site_id, (rank_expr, guards)) in &lowered.sites.mapa_sites {
            obligations_checked += 1;
            let mut neg = String::new();
            for g in guards {
                let _ = writeln!(neg, "(assert {})", fmt_linear_cmp(g, ""));
            }
            let r_smt = fmt_linear_expr(rank_expr, "");
            let _ = writeln!(
                neg,
                "(assert (or (< {r_smt} 0) (>= {r_smt} {cluster_ctas})))"
            );
            match check_checked_smt2_with_witness(
                &preamble,
                &neg,
                &lowered.var_table,
                cfg.solver_mode,
                cfg.timeout_ms,
            ) {
                SmtResult::Proved => {}
                SmtResult::Refuted { solver, witness } => {
                    record_failure(
                        &mut domains,
                        &mut failures,
                        Domain::Memory,
                        "ClusterRankOutOfBounds",
                        site_id,
                        format!(
                            "mapa target CTA rank may fall outside 0..{cluster_ctas} (counterexample from {solver})"
                        ),
                        witness,
                    );
                }
                SmtResult::Disagreement { z3, cvc5 } => {
                    record_inconclusive(
                        &mut domains,
                        &mut failures,
                        Domain::Memory,
                        "SolverDisagreement",
                        site_id,
                        format!(
                            "mapa target CTA rank bounds: dual-SMT disagreement (z3={z3}, cvc5={cvc5})"
                        ),
                    );
                }
                SmtResult::Unknown { reason } => {
                    record_inconclusive(
                        &mut domains,
                        &mut failures,
                        Domain::Memory,
                        "ClusterRankOutOfBounds",
                        site_id,
                        reason,
                    );
                }
            }
        }
    }

    // 6. CFG fixed-point numerics checks (precision, ExactBitwise `.approx`, positive denominators).
    if cfg.required_domains.contains(&Domain::Numerics) {
        let num_diags = numerics::check_numerics(&lowered, spec);
        for d in num_diags {
            record_failure(
                &mut domains,
                &mut failures,
                d.domain,
                d.code,
                d.line,
                d.message,
                d.witness,
            );
        }
    }

    // 7. Coordinate-aware functional checks (`OpSpec.math` + QF_LIA coverage + lifted QF_UFNRA softmax).
    if cfg.required_domains.contains(&Domain::Functional) {
        let func_outcome =
            functional::check_functional(&lowered, spec, launch, cfg.solver_mode, cfg.timeout_ms);
        obligations_checked += func_outcome.extra_smt_checks;
        for d in func_outcome.failures {
            record_failure(
                &mut domains,
                &mut failures,
                d.domain,
                d.code,
                d.line,
                d.message,
                d.witness,
            );
        }
        for d in func_outcome.inconclusives {
            record_inconclusive(
                &mut domains,
                &mut failures,
                d.domain,
                d.code,
                d.line,
                d.message,
            );
        }
    }

    finalize_report(domains, obligations_checked, failures, cfg)
}

fn record_failure(
    domains: &mut BTreeMap<Domain, DomainStatus>,
    failures: &mut Vec<FailureDiagnostic>,
    domain: Domain,
    code: impl Into<String>,
    line: u32,
    message: String,
    witness: BTreeMap<String, i64>,
) {
    domains.insert(domain, DomainStatus::Fail);
    failures.push(FailureDiagnostic {
        domain,
        code: code.into(),
        line,
        message,
        witness,
    });
}

fn record_inconclusive(
    domains: &mut BTreeMap<Domain, DomainStatus>,
    failures: &mut Vec<FailureDiagnostic>,
    domain: Domain,
    code: impl Into<String>,
    line: u32,
    message: String,
) {
    if domains.get(&domain) != Some(&DomainStatus::Fail) {
        domains.insert(domain, DomainStatus::Inconclusive);
    }
    failures.push(FailureDiagnostic {
        domain,
        code: code.into(),
        line,
        message,
        witness: BTreeMap::new(),
    });
}

fn finalize_report(
    domains: BTreeMap<Domain, DomainStatus>,
    obligations_checked: usize,
    failures: Vec<FailureDiagnostic>,
    cfg: &VerifyConfig,
) -> VerifyReport {
    let mut has_fail = false;
    let mut has_inconclusive = false;
    for (&d, &st) in &domains {
        if !cfg.required_domains.contains(&d) {
            continue;
        }
        match st {
            DomainStatus::Fail => has_fail = true,
            DomainStatus::Inconclusive => has_inconclusive = true,
            DomainStatus::Pass | DomainStatus::Skipped => {}
        }
    }
    let verdict = if has_fail {
        Verdict::Fail
    } else if has_inconclusive {
        Verdict::Inconclusive
    } else {
        Verdict::Pass
    };
    VerifyReport {
        verdict,
        domains,
        obligations_checked,
        failures,
    }
}

fn describe_violation(kind: ViolationKind) -> String {
    match kind {
        ViolationKind::ControlNestingDepthExceeded => "control-flow nesting depth exceeds 64",
        ViolationKind::InvalidBlockThreads => {
            "block thread count must be in 32..=1024 and divisible by 32"
        }
        ViolationKind::ForbiddenTcgen05OnSm120 => {
            "tcgen05 / TMEM instructions do not exist on sm_120/sm_120a"
        }
        ViolationKind::BlockScaledMmaRequiresSm120a => {
            "block-scaled FP4/FP8 MMA requires `.target sm_120a`"
        }
        ViolationKind::UnsafeL2CacheHintPreCuda134 => {
            "L2::cache_hint / evict_first is unsafe before CUDA 13.4"
        }
        ViolationKind::ForbiddenDynamicAlloca => {
            "dynamic stack `alloca` is forbidden in canonical PTX"
        }
        ViolationKind::GenericPointerAmbiguity => {
            "ambiguous generic-space ld/st is forbidden; use explicit .global/.shared"
        }
        ViolationKind::SharedMemoryExceedsLimit => {
            "static + dynamic shared memory exceeds max_smem_limit"
        }
        ViolationKind::ClusterExceedsPortableLimit => {
            "cluster_ctas > 8 requires non_portable_cluster_optin"
        }
        ViolationKind::PdlReadBeforeWait => {
            "load from PDL-dependent buffer precedes griddepcontrol.wait"
        }
        ViolationKind::UnknownBufferParam => {
            "global memory access does not derive from a declared buffer param"
        }
        ViolationKind::ReadOnlyBufferWrite => "store targets a read-only (`in`) buffer parameter",
        ViolationKind::MissingNullSlotExpression => {
            "write to null_slot_protected buffer lacks an extractable slot expression"
        }
        ViolationKind::InvalidSwizzleGeometry => {
            "shared-memory tile layout is not provably bank-conflict-free for ldmatrix"
        }
        ViolationKind::BarrierDivergence => {
            "CTA or cluster barrier executed in a thread-divergent control-flow context"
        }
        ViolationKind::ElectOneRequiresUniformContext => {
            "ElectOne section requires CTA-uniform entry context"
        }
        ViolationKind::ElectOneLeaksCpAsync => {
            "ElectOne section leaked an uncommitted or unwaited cp.async group"
        }
        ViolationKind::MbarrierMutationInDivergentBranch => {
            "mbarrier mutation inside divergent branch outside ElectOne"
        }
        ViolationKind::ShuffleMaskMismatch => {
            "shfl.sync membermask disagrees with active warp lanes or sub-warp width"
        }
        ViolationKind::CollectiveMaskMismatch => {
            "warp collective (mma/ldmatrix) requires all 32 warp lanes active"
        }
        ViolationKind::CpAsyncUnbalancedOnExit => {
            "kernel exits with pending cp.async transfers still in flight"
        }
        ViolationKind::MbarrierUninitialized => {
            "mbarrier operation targets an uninitialized mbarrier"
        }
        ViolationKind::MbarrierMissingInitFence => {
            "mbarrier used before fence.mbarrier_init.release"
        }
        ViolationKind::MbarrierTxBytesOverflow => {
            "mbarrier expected or submitted tx_bytes overflowed u32"
        }
        ViolationKind::MbarrierTxBytesMismatch => {
            "mbarrier submitted tx_bytes disagrees with expected tx_bytes at wait"
        }
        ViolationKind::MbarrierParityMismatch => {
            "mbarrier.try_wait parity disagrees with current phase parity"
        }
        ViolationKind::MbarrierUnbalancedOnExit => {
            "kernel exits with unwaited mbarrier transaction bytes"
        }
        ViolationKind::SharedMemoryInFlightAccess => {
            "shared-memory region accessed while async DMA/mbarrier transfer is in flight"
        }
        ViolationKind::SharedMemoryNeedsBarrier => {
            "shared-memory region read/written after cp.async wait without CTA bar.sync"
        }
        ViolationKind::SharedMemoryDataRace => {
            "shared-memory RAW/WAR hazard without an intervening bar.sync"
        }
        ViolationKind::SharedMemoryUninitializedRead => {
            "shared-memory region read before must-initialization on all reaching control-flow paths"
        }
        ViolationKind::LoopStateNotInductive => {
            "async/shared-memory synchronization state is not inductive across loop iterations"
        }
        ViolationKind::LoopTerminationUnproved => {
            "loop lacks a verified monotonic induction variable and termination bound"
        }
        ViolationKind::InvalidMmaAccumulatorDtype => {
            "MMA accumulator dtype violates sm_120a precision requirements"
        }
    }
    .to_string()
}

fn describe_obligation(
    ob: &ArithObligation,
    buffer_names: &BTreeMap<u32, String>,
) -> (Domain, &'static str, u32, String) {
    let bname = |id: u32| {
        buffer_names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("buf#{id}"))
    };
    match ob {
        ArithObligation::GlobalInBounds2D {
            site_id, buf_id, ..
        } => (
            Domain::Memory,
            "GlobalInBounds2D",
            *site_id,
            format!("2D global access on `{}` may exceed bounds", bname(*buf_id)),
        ),
        ArithObligation::U32OffsetNoOverflow {
            site_id, buf_id, ..
        } => (
            Domain::Memory,
            "U32OffsetNoOverflow",
            *site_id,
            format!(
                "32-bit pointer offset on `{}` may overflow 4 GiB before widening",
                bname(*buf_id)
            ),
        ),
        ArithObligation::NullSlotExcluded {
            site_id, buf_id, ..
        } => (
            Domain::Memory,
            "NullSlotExcluded",
            *site_id,
            format!(
                "write to null_slot_protected buffer `{}` may target slot_id == 0",
                bname(*buf_id)
            ),
        ),
        ArithObligation::SharedInBounds {
            site_id, region_id, ..
        } => (
            Domain::Memory,
            "SharedInBounds",
            *site_id,
            format!("shared-memory access in region#{region_id} may exceed shared memory bounds"),
        ),
        ArithObligation::SharedWriteDisjoint {
            site_id, region_id, ..
        } => (
            Domain::Memory,
            "SharedWriteDisjoint",
            *site_id,
            format!(
                "concurrent shared-memory writes in region#{region_id} may overlap across threads"
            ),
        ),
        ArithObligation::SharedReadInitialized {
            site_id, region_id, ..
        } => (
            Domain::Memory,
            "SharedReadInitialized",
            *site_id,
            format!("shared-memory read in region#{region_id} may access uninitialized bytes"),
        ),
        ArithObligation::GlobalAccessDisjoint {
            site_id,
            buf_id,
            is_waw,
            ..
        } => (
            Domain::Memory,
            "GlobalAccessDisjoint",
            *site_id,
            format!(
                "concurrent global {} access on `{}` may race across threads/CTAs",
                if *is_waw { "write-write" } else { "read-write" },
                bname(*buf_id)
            ),
        ),
        ArithObligation::LoopTerminates { site_id, .. } => (
            Domain::Sync,
            "LoopTerminates",
            *site_id,
            "loop termination or non-wraparound bound failed dual-SMT verification".to_string(),
        ),
        ArithObligation::ElectOneUnique { site_id, .. } => (
            Domain::Sync,
            "ElectOneUnique",
            *site_id,
            "ElectOne guard may admit multiple threads in the CTA".to_string(),
        ),
        ArithObligation::MmaScaleMapping { site_id, kind, .. } => (
            Domain::Numerics,
            "MmaScaleMapping",
            *site_id,
            format!("block-scaled MMA ({kind:?}) sfa/sfb lane-to-coordinate mapping mismatch"),
        ),
    }
}

pub(crate) fn collect_core_accessed_buffers(prog: &CoreProgram) -> (BTreeSet<u32>, BTreeSet<u32>) {
    let mut read_bufs = BTreeSet::new();
    let mut written_bufs = BTreeSet::new();
    walk_stmts(&prog.body, &mut read_bufs, &mut written_bufs);
    (read_bufs, written_bufs)
}

fn walk_stmts(
    stmts: &[verikernel_core::ir::CoreStmt],
    read_bufs: &mut BTreeSet<u32>,
    written_bufs: &mut BTreeSet<u32>,
) {
    use verikernel_core::ir::{CoreInst, CoreStmt};
    for st in stmts {
        match st {
            CoreStmt::Inst { inst, .. } => match inst {
                CoreInst::GlobalLoad { buf_id, .. } | CoreInst::CpAsync { buf_id, .. } => {
                    read_bufs.insert(*buf_id);
                }
                CoreInst::GlobalStore { buf_id, .. } => {
                    written_bufs.insert(*buf_id);
                }
                _ => {}
            },
            CoreStmt::If {
                then_body,
                else_body,
                ..
            } => {
                walk_stmts(then_body, read_bufs, written_bufs);
                walk_stmts(else_body, read_bufs, written_bufs);
            }
            CoreStmt::Loop { body, .. } | CoreStmt::ElectOne { body, .. } => {
                walk_stmts(body, read_bufs, written_bufs);
            }
        }
    }
}
