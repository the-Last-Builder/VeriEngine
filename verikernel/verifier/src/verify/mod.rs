//! Top-level verification pipeline combining `verikernel-core`'s Verus-verified VC generator,
//! dual-SMT (`Z3 ∧ CVC5`) obligation discharge, numerical safety analysis, and functional
//! `OpSpec.math` verification.

pub(crate) mod functional;
pub(crate) mod numerics;

pub use functional::VerifiedOutputEquiv;
pub use numerics::{
    GraphNumerics, NumericsOutcome, OutputBound, StateRange, check_graph_numerics, check_numerics,
    check_state_transition,
};

/// Byte span `[start, end)` within a shared-memory region (`None` = whole region).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SmemSpan {
    pub(crate) range: Option<(i64, i64)>,
}

impl SmemSpan {
    pub(crate) fn whole() -> Self {
        Self { range: None }
    }

    pub(crate) fn bytes(start: i64, len: i64) -> Self {
        Self {
            range: Some((start, start.saturating_add(len.max(1)))),
        }
    }

    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        match (self.range, other.range) {
            (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
            _ => true,
        }
    }

    pub(crate) fn union_with(&self, other: &Self) -> Self {
        match (self.range, other.range) {
            (Some((a0, a1)), Some((b0, b1))) => Self {
                range: Some((a0.min(b0), a1.max(b1))),
            },
            _ => Self::whole(),
        }
    }
}

use crate::ptx::{SiteOriginTable, lower_entry_to_core_with_externs, parse_ptx};
use crate::smt::{ObligationContext, SmtResult, SolverMode, discharge_obligations};
use crate::spec::{LaunchBinding, OpSpec};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use verikernel_core::checker::emit_verified_obligations;
use verikernel_core::ir::{
    ArithObligation, CheckDomain, CoreProgram, LaunchContract, SharedHazardKind, TmaGlobalSpan,
    ViolationKind,
};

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

/// Declarative contract for an external `.extern .func` device transport call in RDC PTX
/// (decoupling inter-node communication verification from vendor NIC MMIO details).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExternTransportContract {
    /// Non-blocking remote put copying `bytes_arg` bytes from local buffer pointer `src_ptr_arg`
    /// to destination symmetric buffer `dst_buf` at rank `dst_rank_arg` and byte offset `dst_byte_off_arg`.
    PutNbi {
        dst_buf: String,
        dst_rank_arg: usize,
        dst_byte_off_arg: usize,
        src_ptr_arg: usize,
        bytes_arg: usize,
    },
    /// System-wide transport completion flush (`quiet`) ensuring all prior `PutNbi` writes are
    /// globally visible before a cross-rank `.release.sys` signal or kernel exit.
    Quiet,
}

/// Configuration for `verify_ptx`.
#[derive(Clone, Debug)]
pub struct VerifyConfig {
    pub solver_mode: SolverMode,
    pub timeout_ms: u64,
    pub required_domains: BTreeSet<Domain>,
    /// Optional symbol-keyed contracts for external device transport `.extern .func` calls in RDC PTX.
    pub extern_transports: BTreeMap<String, ExternTransportContract>,
}

impl Default for VerifyConfig {
    fn default() -> Self {
        Self::all_domains(SolverMode::Dual)
    }
}

impl VerifyConfig {
    pub fn all_domains(solver_mode: SolverMode) -> Self {
        Self::with_domains(
            solver_mode,
            [
                Domain::Contract,
                Domain::Memory,
                Domain::Sync,
                Domain::Functional,
                Domain::Numerics,
            ],
        )
    }

    pub fn safety_only(solver_mode: SolverMode) -> Self {
        Self::with_domains(
            solver_mode,
            [
                Domain::Contract,
                Domain::Memory,
                Domain::Sync,
                Domain::Numerics,
            ],
        )
    }

    pub fn with_domains(
        solver_mode: SolverMode,
        domains: impl IntoIterator<Item = Domain>,
    ) -> Self {
        Self {
            solver_mode,
            timeout_ms: 5_000,
            required_domains: domains.into_iter().collect(),
            extern_transports: BTreeMap::new(),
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
/// 5. Check `functional` (`OpSpec.math` DAG + ground `QF_UFNRA` online-softmax inductive soundness)
///    before `numerics` so quantitative `ErrorTolerance` certification consumes `VerifiedOutputEquiv`,
///    then check `numerics` (accumulator precision, interval & finiteness safety, error bounds).
pub fn verify_ptx(
    ptx_src: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    cfg: &VerifyConfig,
) -> VerifyReport {
    verify_ptx_impl(ptx_src, spec, launch, cfg, None)
}

fn verify_ptx_impl(
    ptx_src: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    cfg: &VerifyConfig,
    graph: Option<&mut numerics::StageBounds>,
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

    // 1. Validate OpSpec and multi-GPU LaunchBinding contracts.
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
        abort_unverified_domains(&mut domains, Domain::Contract);
        return finalize_report(domains, 0, failures, cfg);
    }
    if let Err(e) = launch.validate_multi_gpu(spec) {
        record_failure(
            &mut domains,
            &mut failures,
            Domain::Contract,
            "InvalidLaunchBinding",
            1,
            e.message,
            BTreeMap::new(),
        );
        abort_unverified_domains(&mut domains, Domain::Contract);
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
            abort_unverified_domains(&mut domains, Domain::Contract);
            return finalize_report(domains, 0, failures, cfg);
        }
    };

    // 3. Lower PTX entry into verikernel-core IR + single-source SiteLoweringTable.
    let lowered =
        match lower_entry_to_core_with_externs(&module, spec, launch, &cfg.extern_transports) {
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
                abort_unverified_domains(&mut domains, dom);
                return finalize_report(domains, 0, failures, cfg);
            }
        };

    // 4. Execute Verus-verified certified VC generator.
    let obligations = match emit_verified_obligations(&lowered.core_prog, &lowered.launch_contract)
    {
        Ok(obs) => obs,
        Err(v) => {
            let dom = Domain::from(v.domain);
            record_failure(
                &mut domains,
                &mut failures,
                dom,
                format!("{:?}", v.kind),
                lowered.origins.source_line(v.site_id),
                describe_violation(v.kind),
                BTreeMap::new(),
            );
            abort_unverified_domains(&mut domains, dom);
            return finalize_report(domains, 0, failures, cfg);
        }
    };

    // 5. Discharge all certified `ArithObligation`s under configured SMT mode (`Z3 ∧ CVC5`).
    let smt_ctx = ObligationContext {
        var_table: &lowered.var_table,
        region_limits: &lowered.region_limits,
        mode: cfg.solver_mode,
        timeout_ms: cfg.timeout_ms,
    };
    let smt_results = discharge_obligations(&obligations, &smt_ctx);
    let mut obligations_checked = obligations.len();
    let mut sync_all_proved = true;
    let mut unverified_regions: BTreeSet<u32> = BTreeSet::new();

    for (ob, res) in obligations.iter().zip(smt_results) {
        let (dom, code, line, desc) =
            describe_obligation(ob, &lowered.buffer_names, &lowered.origins);
        let is_proved = matches!(res, SmtResult::Proved);
        if dom == Domain::Sync && !is_proved {
            sync_all_proved = false;
        }
        if !is_proved
            && let ArithObligation::SharedInBounds { region_id, .. }
            | ArithObligation::SharedAccessDisjoint { region_id, .. }
            | ArithObligation::SharedReadInitialized { region_id, .. } = ob
        {
            unverified_regions.insert(*region_id);
        }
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

    let verified_smem_regions: BTreeSet<u32> = if sync_all_proved {
        lowered
            .region_limits
            .keys()
            .copied()
            .filter(|id| !unverified_regions.contains(id))
            .collect()
    } else {
        BTreeSet::new()
    };

    // 6. Coordinate-aware functional checks (`OpSpec.math` + QF_LIA coverage + lifted QF_UFNRA softmax).
    //    Runs before `numerics` so quantitative `ErrorTolerance` certification consumes verified
    //    `OpSpec.math` equivalence and cancellation-free magnitude non-inflation proofs.
    let functional_ran = cfg.required_domains.contains(&Domain::Functional);
    let mut verified_outputs = BTreeMap::new();
    let mut nonempty_tile_max = None;
    if functional_ran {
        let func_outcome =
            functional::check_functional(&lowered, spec, launch, cfg.solver_mode, cfg.timeout_ms);
        obligations_checked += func_outcome.extra_smt_checks;
        verified_outputs = func_outcome.verified_outputs;
        if func_outcome.failures.is_empty() && func_outcome.inconclusives.is_empty() {
            nonempty_tile_max = func_outcome.nonempty_tile_max;
        }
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

    // 7. CFG fixed-point numerics checks (precision, ExactBitwise `.approx`, interval & finiteness,
    //    and quantitative `ErrorTolerance` certification).
    if cfg.required_domains.contains(&Domain::Numerics) {
        let num_outcome = numerics::check_numerics_with_tile_max(
            &lowered,
            spec,
            launch,
            &verified_smem_regions,
            functional_ran,
            &verified_outputs,
            nonempty_tile_max,
            graph,
        );
        for d in num_outcome.failures {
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
        for d in num_outcome.inconclusives {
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

fn abort_unverified_domains(domains: &mut BTreeMap<Domain, DomainStatus>, failing_domain: Domain) {
    for (&d, st) in domains.iter_mut() {
        if d == failing_domain {
            *st = DomainStatus::Fail;
        } else if *st == DomainStatus::Pass {
            *st = DomainStatus::Skipped;
        }
    }
}

fn finalize_report(
    domains: BTreeMap<Domain, DomainStatus>,
    obligations_checked: usize,
    failures: Vec<FailureDiagnostic>,
    cfg: &VerifyConfig,
) -> VerifyReport {
    let mut has_fail = false;
    let mut has_inconclusive = false;
    let has_prereq_failure = !failures.is_empty();
    for (&d, &st) in &domains {
        if !cfg.required_domains.contains(&d) {
            continue;
        }
        match st {
            DomainStatus::Fail => has_fail = true,
            DomainStatus::Skipped if has_prereq_failure => has_fail = true,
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
        ViolationKind::ForbiddenSm100aTmaOnSm120 => {
            "sm_100a-only 2-CTA / tcgen05 TMA feature is forbidden on sm_120/sm_120a"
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
        ViolationKind::UnknownSharedRegion => {
            "shared-memory access targets an undeclared shared region"
        }
        ViolationKind::UnknownTensorMap => {
            "TMA transfer references an undeclared CUtensorMap parameter"
        }
        ViolationKind::InvalidTmaDescriptor => {
            "TMA descriptor geometry, alignment, or swizzle violates sm_120 hardware limits"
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
        ViolationKind::DuplicateBufferId => {
            "launch contract declares duplicate buffer IDs"
        }
        ViolationKind::WritableBufferAlias => {
            "launch contract aliases a writable buffer across multiple entry parameters"
        }
        ViolationKind::ReadOnlyBufferWrite => "store targets a read-only (`in`) buffer parameter",
        ViolationKind::IncompatibleGlobalView => {
            "global buffer access or tensor-map rank disagrees with declared buffer dimensions"
        }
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
        ViolationKind::TmaRequiresElectOne => {
            "TMA transfer or bulk group control requires an ElectOne single-thread context"
        }
        ViolationKind::MissingAsyncProxyFence => {
            "TMA shared-to-global store requires fence.proxy.async.shared::cta after shared writes"
        }
        ViolationKind::BulkGroupIssuerMismatch => {
            "cp.async.bulk commit/wait group issuer disagrees with TMA store ElectOne guard"
        }
        ViolationKind::BulkAsyncUnbalancedOnExit => {
            "kernel exits with uncommitted or unwaited TMA bulk async store groups"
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
        ViolationKind::MbarrierArriveBeforeWgmmaWait => {
            "mbarrier.arrive executed inside a warpgroup role before draining in-flight wgmma shared-memory reads"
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
            "MMA/WGMMA shape or accumulator dtype violates target precision requirements"
        }
        ViolationKind::WgmmaRequiresSm90a => {
            "wgmma warpgroup MMA instructions are only supported on target sm_90a"
        }
        ViolationKind::WgmmaMissingFence => {
            "wgmma.mma_async requires a preceding wgmma.fence.sync.aligned"
        }
        ViolationKind::WgmmaUnbalancedOnExit => {
            "kernel exits with uncommitted or unwaited wgmma.mma_async groups"
        }
        ViolationKind::TmaMulticastRequiresSm90aCluster => {
            "TMA .multicast::cluster requires target sm_90a, cluster_ctas > 1, and a valid non-zero CTA mask"
        }
        ViolationKind::InvalidNamedBarrier => {
            "named barrier requires bar_id < 16 and warp-aligned thread count in 32..=block_threads"
        }
        ViolationKind::InvalidSetMaxNReg => {
            "setmaxnreg requires sm_90a/sm_120a, warpgroup-aligned block_threads, and 24..=256 (multiple of 8)"
        }
        ViolationKind::MixedPeerAndMulticastViews => {
            "cannot mix PeerTable/PeerMailbox and Multicast/MulticastCounter views in the same kernel entry"
        }
        ViolationKind::MultimemRequiresSm90a => {
            "NVSwitch multimem instructions and multicast sync channels require target sm_90a"
        }
        ViolationKind::MultimemRequiresMulticastView => {
            "multimem instruction targets a buffer without a declared Multicast view"
        }
        ViolationKind::CrossRankSyncRequiresSysReleaseAcquire => {
            "cross-rank barrier signaling requires .sys scope with .release arrival and .acquire spin-wait"
        }
        ViolationKind::CrossRankBarrierDivergence => {
            "cross-rank barrier or epoch commit executed in rank-tainted or lane-incomplete control flow"
        }
        ViolationKind::CrossRankBarrierMissingPreCtaSync => {
            "cross-rank barrier arrival requires a preceding full-CTA bar.sync after CTA memory accesses"
        }
        ViolationKind::CrossRankBarrierMissingPostCtaSync => {
            "cross-rank barrier wait requires a full-CTA bar.sync before subsequent memory accesses or return"
        }
        ViolationKind::CrossRankEpochAlias => {
            "cross-rank barrier epoch step failed strict monotonic progression or arrive/wait match"
        }
        ViolationKind::MissingOrMismatchedEpochCommit => {
            "kernel exits without committing the final monotonic step epoch for an active sync channel"
        }
        ViolationKind::UnsynchronizedCrossRankAccessOnEntry => {
            "cross-rank peer or multimem access executed before an entry cross-rank .sys barrier"
        }
        ViolationKind::UnsynchronizedCrossRankAccessOnExit => {
            "kernel exits with unbarriered cross-rank peer or multimem reads/writes (requires exit .sys barrier)"
        }
        ViolationKind::MissingProxyAliasFence => {
            "mixing multicast and unicast buffer views or exiting after multimem writes requires fence.proxy.alias"
        }
        ViolationKind::UnflushedAsyncRemoteWrite => {
            "cross-rank release barrier or kernel exit reached with unflushed async remote puts"
        }
    }
    .to_string()
}

fn describe_obligation(
    ob: &ArithObligation,
    buffer_names: &BTreeMap<u32, String>,
    origins: &SiteOriginTable,
) -> (Domain, &'static str, u32, String) {
    let bname = |id: u32| {
        if (id & 0x8000_0000) != 0 {
            format!("sync_channel#{}", id & 0x7FFF_FFFF)
        } else {
            buffer_names
                .get(&id)
                .cloned()
                .unwrap_or_else(|| format!("buf#{id}"))
        }
    };
    match ob {
        ArithObligation::GlobalInBounds {
            site_id, buf_id, ..
        } => (
            Domain::Memory,
            "GlobalInBounds",
            origins.source_line(*site_id),
            format!(
                "global access on `{}` may exceed tensor bounds",
                bname(*buf_id)
            ),
        ),
        ArithObligation::U32OffsetNoOverflow {
            site_id, buf_id, ..
        } => (
            Domain::Memory,
            "U32OffsetNoOverflow",
            origins.source_line(*site_id),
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
            origins.source_line(*site_id),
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
            origins.source_line(*site_id),
            format!("shared-memory access in region#{region_id} may exceed shared memory bounds"),
        ),
        ArithObligation::SharedAccessDisjoint {
            site_id,
            hazard,
            region_id,
            ..
        } => {
            let line = origins.source_line(*site_id);
            match hazard {
                SharedHazardKind::WriteDisjoint => (
                    Domain::Memory,
                    "SharedWriteDisjoint",
                    line,
                    format!(
                        "concurrent shared-memory writes in region#{region_id} may overlap across threads"
                    ),
                ),
                SharedHazardKind::InFlightAccess => (
                    Domain::Sync,
                    "SharedMemoryInFlightAccess",
                    line,
                    format!(
                        "shared-memory region#{region_id} accessed while async DMA/mbarrier transfer is in flight"
                    ),
                ),
                SharedHazardKind::NeedsBarrier => (
                    Domain::Sync,
                    "SharedMemoryNeedsBarrier",
                    line,
                    format!(
                        "shared-memory region#{region_id} read/written after async wait without CTA bar.sync"
                    ),
                ),
                SharedHazardKind::DataRace => (
                    Domain::Sync,
                    "SharedMemoryDataRace",
                    line,
                    format!(
                        "shared-memory RAW/WAR hazard in region#{region_id} without an intervening bar.sync"
                    ),
                ),
                SharedHazardKind::MbarrierOverlap => (
                    Domain::Memory,
                    "SharedMbarrierOverlap",
                    line,
                    format!(
                        "shared-memory access in region#{region_id} may overlap an active mbarrier state word"
                    ),
                ),
            }
        }
        ArithObligation::SharedReadInitialized {
            site_id, region_id, ..
        } => (
            Domain::Memory,
            "SharedReadInitialized",
            origins.source_line(*site_id),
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
            origins.source_line(*site_id),
            format!(
                "concurrent global {} access on `{}` may race across threads/CTAs",
                if *is_waw { "write-write" } else { "read-write" },
                bname(*buf_id)
            ),
        ),
        ArithObligation::ClusterRankInBounds {
            site_id,
            cluster_ctas,
            ..
        } => (
            Domain::Memory,
            "ClusterRankOutOfBounds",
            origins.source_line(*site_id),
            format!(
                "cluster target CTA rank may fall outside 0..{}",
                (*cluster_ctas).max(1)
            ),
        ),
        ArithObligation::Int32NoOverflow {
            site_id, signed, ..
        } => (
            Domain::Memory,
            "Int32AddressOverflow",
            origins.source_line(*site_id),
            format!(
                "32-bit {} integer operand may overflow prior to 64-bit widening",
                if *signed { "signed" } else { "unsigned" }
            ),
        ),
        ArithObligation::TmaAligned {
            site_id,
            align_bytes,
            ..
        } => (
            Domain::Memory,
            "TmaAligned",
            origins.source_line(*site_id),
            format!(
                "TMA address or coordinate violates {align_bytes}-byte hardware alignment requirement"
            ),
        ),
        ArithObligation::LoopTerminates { site_id, .. } => (
            Domain::Sync,
            "LoopTerminates",
            origins.source_line(*site_id),
            "loop termination or non-wraparound bound failed dual-SMT verification".to_string(),
        ),
        ArithObligation::ElectOneUnique { site_id, .. } => (
            Domain::Sync,
            "ElectOneUnique",
            origins.source_line(*site_id),
            "ElectOne guard may admit multiple threads in the CTA".to_string(),
        ),
        ArithObligation::MmaScaleMapping { site_id, kind, .. } => (
            Domain::Numerics,
            "MmaScaleMapping",
            origins.source_line(*site_id),
            format!("block-scaled MMA ({kind:?}) sfa/sfb lane-to-coordinate mapping mismatch"),
        ),
    }
}

pub(crate) fn collect_core_accessed_buffers(
    prog: &CoreProgram,
    contract: &LaunchContract,
) -> (BTreeSet<u32>, BTreeSet<u32>) {
    let tmap_to_buf: BTreeMap<u32, u32> = contract
        .tensor_maps
        .iter()
        .map(|tm| (tm.map_id, tm.buf_id))
        .collect();
    let mut read_bufs = BTreeSet::new();
    let mut written_bufs = BTreeSet::new();
    walk_stmts(&prog.body, &tmap_to_buf, &mut read_bufs, &mut written_bufs);
    (read_bufs, written_bufs)
}

fn span_buf_id(span: &TmaGlobalSpan, tmap_to_buf: &BTreeMap<u32, u32>) -> Option<u32> {
    match span {
        TmaGlobalSpan::Linear { buf_id, .. } => Some(*buf_id),
        TmaGlobalSpan::TensorMap { map_id, .. } => tmap_to_buf.get(map_id).copied(),
    }
}

fn walk_stmts(
    stmts: &[verikernel_core::ir::CoreStmt],
    tmap_to_buf: &BTreeMap<u32, u32>,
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
                CoreInst::GlobalStore { buf_id, atomic, .. } => {
                    if atomic.is_some() {
                        read_bufs.insert(*buf_id);
                    }
                    written_bufs.insert(*buf_id);
                }
                CoreInst::TmaLoad { span, .. } => {
                    if let Some(buf_id) = span_buf_id(span, tmap_to_buf) {
                        read_bufs.insert(buf_id);
                    }
                }
                CoreInst::TmaStore { span, .. } => {
                    if let Some(buf_id) = span_buf_id(span, tmap_to_buf) {
                        written_bufs.insert(buf_id);
                    }
                }
                _ => {}
            },
            CoreStmt::If {
                then_body,
                else_body,
                ..
            } => {
                walk_stmts(then_body, tmap_to_buf, read_bufs, written_bufs);
                walk_stmts(else_body, tmap_to_buf, read_bufs, written_bufs);
            }
            CoreStmt::Loop { body, .. } | CoreStmt::ElectOne { body, .. } => {
                walk_stmts(body, tmap_to_buf, read_bufs, written_bufs);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{
        BufferAccess, DimBound, LaunchBinding, NumericsMode, NumericsPolicy, OpSpec, ParamSpec,
        PointwiseOp, SpecDType, TensorNode,
    };

    fn minimal_spec_and_launch() -> (OpSpec, LaunchBinding) {
        let mut dims = BTreeMap::new();
        dims.insert(
            "N".to_string(),
            DimBound {
                min: Some(32),
                max: Some(32),
                eq: Some(32),
                multiple_of: None,
            },
        );
        let spec = OpSpec {
            op_name: "copy_unit".to_string(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "x".to_string(),
                    dtype: SpecDType::F32,
                    shape: vec!["N".to_string()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Buffer {
                    name: "y".to_string(),
                    dtype: SpecDType::F32,
                    shape: vec!["N".to_string()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
            ],
            math: vec![TensorNode::Pointwise {
                out: "y".to_string(),
                func: PointwiseOp::Neg,
                inputs: vec!["x".to_string()],
                const_f64: None,
            }],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactBitwise,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
        };
        let launch = LaunchBinding {
            entry: "k_copy".to_string(),
            target_sm: "sm_120a".to_string(),
            cuda_minor_version: 130,
            block: [32, 1, 1],
            grid: ["1".to_string(), "1".to_string(), "1".to_string()],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 98304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: Vec::new(),
            tensor_maps: BTreeMap::new(),
            multi_gpu: None,
        };
        (spec, launch)
    }

    #[test]
    fn early_abort_fails_closed_when_required_domains_omit_failing_stage() {
        let (spec, launch) = minimal_spec_and_launch();
        assert!(spec.validate().is_ok(), "base spec must be valid");
        let cfg = VerifyConfig {
            solver_mode: SolverMode::Z3,
            timeout_ms: 2000,
            required_domains: BTreeSet::from([Domain::Memory]),
            extern_transports: BTreeMap::new(),
        };

        // 1. Invalid PTX (Contract failure) with `--require memory`: must FAIL with memory=Skipped.
        let r_parse = verify_ptx("not valid ptx at all {{{", &spec, &launch, &cfg);
        assert_eq!(r_parse.verdict, Verdict::Fail);
        assert_eq!(r_parse.domain_status(Domain::Contract), DomainStatus::Fail);
        assert_eq!(r_parse.domain_status(Domain::Memory), DomainStatus::Skipped);
        assert_eq!(r_parse.failures[0].code, "PtxParseError");

        // 2. Invalid OpSpec (Contract failure) with `--require memory`: must FAIL with memory=Skipped.
        let mut bad_spec = spec.clone();
        bad_spec.op_name.clear();
        let r_spec = verify_ptx("", &bad_spec, &launch, &cfg);
        assert_eq!(r_spec.verdict, Verdict::Fail);
        assert_eq!(r_spec.domain_status(Domain::Contract), DomainStatus::Fail);
        assert_eq!(r_spec.domain_status(Domain::Memory), DomainStatus::Skipped);
        assert_eq!(r_spec.failures[0].code, "InvalidOpSpec");

        // 3. Sync-failing VC generation (divergent bar.sync) with `--require memory`: must FAIL
        //    with sync=Fail and memory=Skipped, never Pass.
        let div_bar_ptx = "\
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_copy(.param .u64 x, .param .u64 y)
{
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    mov.u32 %r0, %tid.x;
    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra L_END;
    bar.sync 0;
L_END:
    ret;
}
";
        let r_sync = verify_ptx(div_bar_ptx, &spec, &launch, &cfg);
        assert_eq!(r_sync.verdict, Verdict::Fail);
        assert_eq!(r_sync.domain_status(Domain::Sync), DomainStatus::Fail);
        assert_eq!(r_sync.domain_status(Domain::Memory), DomainStatus::Skipped);
        assert_eq!(r_sync.failures[0].code, "BarrierDivergence");
    }
}
