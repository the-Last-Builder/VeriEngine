//! Model-agnostic serving driver projection from [`VerifiedStepGraph`] + external
//! [`ServingBindings`].
//!
//! Keeping serving-domain roles (`InputRole`, `OutputRole`, `BatchRole`) outside
//! [`veriengine_step::StepGraph`] keeps the execution IR domain-agnostic while allowing serving drivers
//! to discover buffer bindings, compute programs, and [`Capabilities`] mechanically.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use veriengine_step::{
    Access, BufferDecl, BufferKind, CallArg, DType, Diagnostic, DimExpr, ProgramKind, StateKind,
    StepGraphIr, VarId, VerifiedStepGraph, VerifyErrors, graph_ir,
};

use crate::types::Capabilities;

/// Semantic input buffer role projected by the model-agnostic serving/CLI driver.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum InputRole {
    TokenIds,
    Positions,
    TokenSeqIndices,
    PageTable { state: String },
    SlotIds { state: String },
    SeqLens,
    QueryLens,
    SamplingSeeds,
    SamplingTemps,
    LogitMask,
    Custom(String),
}

/// Semantic output buffer role projected by the model-agnostic serving/CLI driver.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OutputRole {
    Logits,
    SampledTokens,
    Logprobs,
    DraftTokens,
    DraftLogits,
    Custom(String),
}

/// Statically resolved layout of an `OutputRole::DraftTokens` (and optional `DraftLogits`) buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DraftLayout {
    /// Output stores `k` draft proposals for every active token position (`[tokens, k]`).
    PerToken { k: usize },
    /// Output stores `k` draft proposals per active sequence (`[seqs, k]`).
    PerSeq { k: usize },
}

impl DraftLayout {
    /// Number of speculative draft tokens proposed per row (`k >= 1`).
    #[must_use]
    pub const fn k(self) -> usize {
        match self {
            Self::PerToken { k } | Self::PerSeq { k } => k,
        }
    }

    /// Returns `true` when rows are indexed per active token (`PerToken`), `false` for `PerSeq`.
    #[must_use]
    pub const fn is_per_token(self) -> bool {
        matches!(self, Self::PerToken { .. })
    }
}

fn match_var_factor(
    expr: &DimExpr,
    tokens_var: VarId,
    seqs_var: Option<VarId>,
) -> Option<(bool, u64)> {
    match expr {
        DimExpr::Var(v) if *v == tokens_var => Some((true, 1)),
        DimExpr::Var(v) if seqs_var == Some(*v) => Some((false, 1)),
        DimExpr::Mul(lhs, rhs) => match (lhs.as_ref(), rhs.as_ref()) {
            (DimExpr::Var(v), DimExpr::Const(c)) | (DimExpr::Const(c), DimExpr::Var(v))
                if *v == tokens_var && *c >= 1 =>
            {
                Some((true, *c))
            }
            (DimExpr::Var(v), DimExpr::Const(c)) | (DimExpr::Const(c), DimExpr::Var(v))
                if seqs_var == Some(*v) && *c >= 1 =>
            {
                Some((false, *c))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Static buffer layout of an optional `OutputRole::SampledTokens` buffer for one `Step` program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SampledTokensLayout {
    /// Shape `[Var(tokens)]`: one argmax token per active token row (enables zero-logits greedy
    /// speculative verification across all `draft_tokens.len() + 1` tail positions).
    PerToken,
    /// Shape `[Var(seqs)]`: one argmax token per active sequence (fast-path for non-drafted steps).
    PerSeq,
}

/// Statically resolves [`SampledTokensLayout`] from a `SampledTokens` buffer declaration and a
/// `Step` program's [`BatchRole`].
pub fn resolve_sampled_tokens_layout(
    graph: &StepGraphIr,
    decl: &BufferDecl,
    batch_role: &BatchRole,
) -> Result<SampledTokensLayout, Diagnostic> {
    let tokens_var = graph.var_id(&batch_role.tokens_var).ok_or_else(|| {
        Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "declared tokens_var in BatchRole",
            &batch_role.tokens_var,
            "BatchRole.tokens_var not declared in StepGraph",
        )
    })?;
    let seqs_var = batch_role
        .seqs_var
        .as_deref()
        .and_then(|name| graph.var_id(name));

    match decl.shape.as_slice() {
        [d0] => match match_var_factor(d0, tokens_var, seqs_var) {
            Some((true, 1)) => Ok(SampledTokensLayout::PerToken),
            Some((false, 1)) => Ok(SampledTokensLayout::PerSeq),
            _ => Err(Diagnostic::verify(
                format!("buffers.{}.shape", decl.name),
                "[Var(tokens)] or [Var(seqs)]",
                format!("{:?}", decl.shape),
                "OutputRole::SampledTokens buffer shape must match [Var(tokens)] or [Var(seqs)]",
            )),
        },
        _ => Err(Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "[Var(tokens)] or [Var(seqs)]",
            format!("{:?}", decl.shape),
            "OutputRole::SampledTokens buffer must be 1D over tokens or seqs",
        )),
    }
}

/// Statically resolves [`DraftLayout`] from a `DraftTokens` buffer declaration and a `Step`
/// program's [`BatchRole`], eliminating runtime byte-size ambiguity.
pub fn resolve_draft_tokens_layout(
    graph: &StepGraphIr,
    decl: &BufferDecl,
    batch_role: &BatchRole,
) -> Result<DraftLayout, Diagnostic> {
    let tokens_var = graph.var_id(&batch_role.tokens_var).ok_or_else(|| {
        Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "declared tokens_var in BatchRole",
            &batch_role.tokens_var,
            "BatchRole.tokens_var not declared in StepGraph",
        )
    })?;
    let seqs_var = batch_role
        .seqs_var
        .as_deref()
        .and_then(|name| graph.var_id(name));

    let resolved = match decl.shape.as_slice() {
        [d0, DimExpr::Const(k)] if *k >= 1 => match_var_factor(d0, tokens_var, seqs_var)
            .and_then(|(is_tok, mult)| (mult == 1).then_some((is_tok, *k))),
        [d0] => match_var_factor(d0, tokens_var, seqs_var),
        _ => None,
    };

    match resolved {
        Some((true, k)) => Ok(DraftLayout::PerToken {
            k: usize::try_from(k).unwrap_or(1),
        }),
        Some((false, k)) => Ok(DraftLayout::PerSeq {
            k: usize::try_from(k).unwrap_or(1),
        }),
        None => Err(Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "[Var(tokens|seqs), Const(K >= 1)] or [Var(tokens|seqs) * Const(K >= 1)]",
            format!("{:?}", decl.shape),
            "OutputRole::DraftTokens buffer shape must statically identify PerToken or PerSeq layout and K >= 1",
        )),
    }
}

/// Statically validates an optional `OutputRole::DraftLogits` buffer declaration against the
/// resolved [`DraftLayout`] and `BatchRole`, returning the trailing constant vocabulary width if
/// statically known.
pub fn validate_draft_logits_layout(
    graph: &StepGraphIr,
    decl: &BufferDecl,
    batch_role: &BatchRole,
    expected: DraftLayout,
) -> Result<usize, Diagnostic> {
    let tokens_var = graph.var_id(&batch_role.tokens_var).ok_or_else(|| {
        Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "declared tokens_var in BatchRole",
            &batch_role.tokens_var,
            "BatchRole.tokens_var not declared in StepGraph",
        )
    })?;
    let seqs_var = batch_role
        .seqs_var
        .as_deref()
        .and_then(|name| graph.var_id(name));
    let expected_k = u64::try_from(expected.k()).unwrap_or(u64::MAX);
    let expected_tok = expected.is_per_token();

    let matched_vocab = match decl.shape.as_slice() {
        [d0, DimExpr::Const(k), DimExpr::Const(v)] if *k == expected_k && *v >= 1 => {
            match_var_factor(d0, tokens_var, seqs_var)
                .filter(|&(is_tok, mult)| is_tok == expected_tok && mult == 1)
                .map(|_| *v)
        }
        [d0, DimExpr::Const(v)] if *v >= 1 => match_var_factor(d0, tokens_var, seqs_var)
            .filter(|&(is_tok, mult)| is_tok == expected_tok && mult == expected_k)
            .map(|_| *v),
        _ => None,
    };

    match matched_vocab {
        Some(v) => Ok(usize::try_from(v).unwrap_or(1)),
        None => Err(Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            format!(
                "[{}, Const({expected_k}), Const(vocab >= 1)] or [{} * Const({expected_k}), Const(vocab >= 1)]",
                if expected_tok {
                    "Var(tokens)"
                } else {
                    "Var(seqs)"
                },
                if expected_tok {
                    "Var(tokens)"
                } else {
                    "Var(seqs)"
                },
            ),
            format!("{:?}", decl.shape),
            "OutputRole::DraftLogits buffer shape must match OutputRole::DraftTokens layout and K",
        )),
    }
}

/// Batch role metadata attached to a `Step` program for model-agnostic driver projection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRole {
    /// Dynamic `var` representing total active tokens in the step.
    pub tokens_var: String,
    /// Optional dynamic `var` representing active sequence count in the step.
    pub seqs_var: Option<String>,
}

impl BatchRole {
    /// Declares a batch role tracked solely by a token-count variable.
    #[must_use]
    pub fn tokens(tokens_var: impl Into<String>) -> Self {
        Self {
            tokens_var: tokens_var.into(),
            seqs_var: None,
        }
    }

    /// Declares a batch role tracked by both token-count and sequence-count variables.
    #[must_use]
    pub fn tokens_and_seqs(tokens_var: impl Into<String>, seqs_var: impl Into<String>) -> Self {
        Self {
            tokens_var: tokens_var.into(),
            seqs_var: Some(seqs_var.into()),
        }
    }
}

/// External serving-role binding map pairing a model package's `StepGraph` buffer and program
/// names with northbound serving roles.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServingBindings {
    /// Maps each declared [`InputRole`] to an `Io(In | InOut)` buffer name in the graph.
    pub inputs: BTreeMap<InputRole, String>,
    /// Maps each declared [`OutputRole`] to an `Io(Out | InOut)` buffer name in the graph.
    pub outputs: BTreeMap<OutputRole, String>,
    /// Maps each `Step` program name to its [`BatchRole`].
    pub program_batches: BTreeMap<String, BatchRole>,
}

impl ServingBindings {
    /// Creates an empty [`ServingBindings`] table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds an [`InputRole`] to buffer `buffer_name`.
    pub fn input(mut self, role: InputRole, buffer_name: impl Into<String>) -> Self {
        self.inputs.insert(role, buffer_name.into());
        self
    }

    /// Binds an [`OutputRole`] to buffer `buffer_name`.
    pub fn output(mut self, role: OutputRole, buffer_name: impl Into<String>) -> Self {
        self.outputs.insert(role, buffer_name.into());
        self
    }

    /// Binds a `Step` program `program_name` to `batch_role`.
    pub fn program_batch(mut self, program_name: impl Into<String>, batch_role: BatchRole) -> Self {
        self.program_batches.insert(program_name.into(), batch_role);
        self
    }
}

/// Projected compute program discovered from a verified graph and [`ServingBindings`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramRoleBindings {
    pub name: String,
    pub graph_capture: bool,
    pub batch_role: BatchRole,
    pub reads_inputs: BTreeSet<InputRole>,
    pub writes_outputs: BTreeSet<OutputRole>,
    pub accesses_states: BTreeSet<String>,
    pub supports_sampling: bool,
    pub supports_logprobs: bool,
    pub supports_logit_mask: bool,
    /// Number of speculative draft tokens emitted per row (`0` when this program does not write
    /// `OutputRole::DraftTokens`).
    pub draft_tokens_k: usize,
    /// When `draft_tokens_k > 0`, `true` for per-token (`[tokens, K]`) and `false` for per-seq
    /// (`[seqs, K]`) draft layout.
    pub draft_per_token: bool,
}

/// Driver bindings, persistent state specs, and capabilities projected mechanically from a
/// [`VerifiedStepGraph`] and [`ServingBindings`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphRoleBindings {
    pub inputs: BTreeMap<InputRole, String>,
    pub outputs: BTreeMap<OutputRole, String>,
    pub states: BTreeMap<String, StateKind>,
    pub step_programs: Vec<ProgramRoleBindings>,
    pub capabilities: Capabilities,
}

/// Per-stage required serving roles for [`GraphRoleBindings::project_for_stage`].
///
/// Single-graph and homogeneous SPMD deployments require both `InputRole::TokenIds` and an
/// output role (`OutputRole::Logits` or `OutputRole::SampledTokens`). Heterogeneous pipeline
/// stages may omit `OutputRole::Logits` on upstream stages and `InputRole::TokenIds` on
/// downstream stages receiving activations via `LaunchAction::Recv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageRoleRequirements {
    pub require_token_ids: bool,
    pub require_output_logits: bool,
}

impl Default for StageRoleRequirements {
    fn default() -> Self {
        Self {
            require_token_ids: true,
            require_output_logits: true,
        }
    }
}

impl GraphRoleBindings {
    /// Projects driver buffer bindings, persistent states, step programs, and [`Capabilities`]
    /// from `verified` and `serving`, collecting all projection diagnostics in a single pass.
    pub fn project(
        verified: &VerifiedStepGraph,
        serving: &ServingBindings,
        max_context_tokens: usize,
        tool_parser_hint: Option<String>,
    ) -> Result<Self, VerifyErrors> {
        Self::project_for_stage(
            verified,
            serving,
            max_context_tokens,
            tool_parser_hint,
            StageRoleRequirements::default(),
        )
    }

    /// Projects driver buffer bindings for a specific pipeline stage under `reqs`, collecting all
    /// projection diagnostics in a single pass.
    pub fn project_for_stage(
        verified: &VerifiedStepGraph,
        serving: &ServingBindings,
        max_context_tokens: usize,
        tool_parser_hint: Option<String>,
        reqs: StageRoleRequirements,
    ) -> Result<Self, VerifyErrors> {
        let graph = graph_ir(verified.graph());
        let mut errors = VerifyErrors::new();
        let mut inputs: BTreeMap<InputRole, String> = BTreeMap::new();
        let mut outputs: BTreeMap<OutputRole, String> = BTreeMap::new();

        if max_context_tokens == 0 {
            errors.push(Diagnostic::verify(
                "serving.max_context_tokens",
                ">= 1",
                "0",
                "max_context_tokens must be >= 1",
            ));
        }

        let mut step_read_buffers: BTreeSet<String> = BTreeSet::new();
        let mut step_written_buffers: BTreeSet<String> = BTreeSet::new();
        let mut per_prog_reads: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut per_prog_writes: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut per_prog_states: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for prog in &graph.programs {
            if !matches!(prog.kind, ProgramKind::Step { .. }) {
                continue;
            }
            let reads = per_prog_reads.entry(prog.name.clone()).or_default();
            let writes = per_prog_writes.entry(prog.name.clone()).or_default();
            let accessed_states = per_prog_states.entry(prog.name.clone()).or_default();
            for call in &prog.calls {
                let Some(op_decl) = graph.op(call.op) else {
                    continue;
                };
                for (param, arg) in op_decl.params.iter().zip(call.args.iter()) {
                    match arg {
                        CallArg::Buffer { buf, .. } => {
                            if let Some(b) = graph.buf(*buf) {
                                if param.access.is_read() {
                                    step_read_buffers.insert(b.name.clone());
                                    reads.insert(b.name.clone());
                                }
                                if param.access.is_write() {
                                    step_written_buffers.insert(b.name.clone());
                                    writes.insert(b.name.clone());
                                }
                            }
                        }
                        CallArg::State { state, .. } => {
                            if let Some(s) = graph.state(*state) {
                                accessed_states.insert(s.name.clone());
                            }
                        }
                        CallArg::Dim(_) | CallArg::Const(_) => {}
                    }
                }
            }
        }

        for (role, buf_name) in &serving.inputs {
            let Some(buf_id) = graph.buf_id(buf_name) else {
                errors.push(Diagnostic::verify(
                    format!("serving.inputs.{role:?}"),
                    "declared StepGraph buffer",
                    buf_name,
                    format!("role {role:?} references undeclared buffer `{buf_name}`"),
                ));
                continue;
            };
            let decl = &graph.buffers[buf_id.index()];
            if !matches!(decl.kind, BufferKind::Io(Access::In | Access::InOut)) {
                errors.push(Diagnostic::verify(
                    format!("serving.inputs.{role:?}"),
                    "BufferKind::Io(In | InOut)",
                    format!("{:?}", decl.kind),
                    format!("role {role:?} bound to buffer `{buf_name}` has invalid buffer kind"),
                ));
            }
            if let Some(expected) = expected_input_role_dtype(role, decl.dtype) {
                errors.push(Diagnostic::verify(
                    format!("serving.inputs.{role:?}"),
                    expected,
                    format!("{:?}", decl.dtype),
                    format!("role {role:?} bound to buffer `{buf_name}` has invalid dtype"),
                ));
            }
            if !step_read_buffers.contains(buf_name) {
                errors.push(Diagnostic::verify(
                    format!("serving.inputs.{role:?}"),
                    "read by at least one Step program",
                    buf_name,
                    format!("role {role:?} bound to buffer `{buf_name}` is never read by any Step program"),
                ));
            }
            inputs.insert(role.clone(), buf_name.clone());
        }

        for (role, buf_name) in &serving.outputs {
            let Some(buf_id) = graph.buf_id(buf_name) else {
                errors.push(Diagnostic::verify(
                    format!("serving.outputs.{role:?}"),
                    "declared StepGraph buffer",
                    buf_name,
                    format!("role {role:?} references undeclared buffer `{buf_name}`"),
                ));
                continue;
            };
            let decl = &graph.buffers[buf_id.index()];
            if !matches!(decl.kind, BufferKind::Io(Access::Out | Access::InOut)) {
                errors.push(Diagnostic::verify(
                    format!("serving.outputs.{role:?}"),
                    "BufferKind::Io(Out | InOut)",
                    format!("{:?}", decl.kind),
                    format!("role {role:?} bound to buffer `{buf_name}` has invalid buffer kind"),
                ));
            }
            if let Some(expected) = expected_output_role_dtype(role, decl.dtype) {
                errors.push(Diagnostic::verify(
                    format!("serving.outputs.{role:?}"),
                    expected,
                    format!("{:?}", decl.dtype),
                    format!("role {role:?} bound to buffer `{buf_name}` has invalid dtype"),
                ));
            }
            if !step_written_buffers.contains(buf_name) {
                errors.push(Diagnostic::verify(
                    format!("serving.outputs.{role:?}"),
                    "written by at least one Step program",
                    buf_name,
                    format!("role {role:?} bound to buffer `{buf_name}` is never written by any Step program"),
                ));
            }
            outputs.insert(role.clone(), buf_name.clone());
        }

        if reqs.require_token_ids && !inputs.contains_key(&InputRole::TokenIds) {
            errors.push(Diagnostic::verify(
                "serving.inputs.TokenIds",
                "InputRole::TokenIds binding",
                "missing",
                "no Input buffer bound to InputRole::TokenIds",
            ));
        }
        if reqs.require_output_logits
            && !outputs.contains_key(&OutputRole::Logits)
            && !outputs.contains_key(&OutputRole::SampledTokens)
        {
            errors.push(Diagnostic::verify(
                "serving.outputs",
                "OutputRole::Logits or OutputRole::SampledTokens binding",
                "missing",
                "no Output buffer bound to OutputRole::Logits or OutputRole::SampledTokens",
            ));
        }

        let mut states = BTreeMap::new();
        for state_decl in &graph.states {
            states.insert(state_decl.name.clone(), state_decl.kind);
            match state_decl.kind {
                StateKind::Paged { .. } => {
                    if !inputs.contains_key(&InputRole::PageTable {
                        state: state_decl.name.clone(),
                    }) {
                        errors.push(Diagnostic::verify(
                            format!("serving.states.{}", state_decl.name),
                            "InputRole::PageTable binding",
                            "missing",
                            format!(
                                "paged state `{}` has no InputRole::PageTable binding",
                                state_decl.name
                            ),
                        ));
                    }
                }
                StateKind::PerSeq { .. } => {
                    if !inputs.contains_key(&InputRole::SlotIds {
                        state: state_decl.name.clone(),
                    }) {
                        errors.push(Diagnostic::verify(
                            format!("serving.states.{}", state_decl.name),
                            "InputRole::SlotIds binding",
                            "missing",
                            format!(
                                "per-sequence state `{}` has no InputRole::SlotIds binding",
                                state_decl.name
                            ),
                        ));
                    }
                }
            }
        }

        let mut step_programs = Vec::new();
        let mut saw_step_program = false;
        let mut input_buf_to_role: BTreeMap<String, InputRole> = BTreeMap::new();
        for (role, buf) in &inputs {
            input_buf_to_role.insert(buf.clone(), role.clone());
        }
        let mut output_buf_to_role: BTreeMap<String, OutputRole> = BTreeMap::new();
        for (role, buf) in &outputs {
            output_buf_to_role.insert(buf.clone(), role.clone());
        }

        for prog in &graph.programs {
            if let ProgramKind::Step { graph_capture } = prog.kind {
                saw_step_program = true;
                match serving.program_batches.get(&prog.name) {
                    Some(role) => {
                        match graph.var_id(&role.tokens_var).and_then(|id| graph.var(id)) {
                            None => {
                                errors.push(Diagnostic::verify(
                                    format!("serving.programs.{}.tokens_var", prog.name),
                                    "declared StepGraph var",
                                    &role.tokens_var,
                                    format!(
                                        "Step program `{}` batch_role references undeclared var `{}`",
                                        prog.name, role.tokens_var
                                    ),
                                ));
                            }
                            Some(decl) if decl.min == 0 => {
                                errors.push(Diagnostic::verify(
                                    format!("serving.programs.{}.tokens_var", prog.name),
                                    "var with min >= 1",
                                    format!("{} (min=0)", role.tokens_var),
                                    "BatchRole.tokens_var must not allow zero-valued steps",
                                ));
                            }
                            Some(_) => {}
                        }
                        if let Some(ref sv) = role.seqs_var {
                            match graph.var_id(sv).and_then(|id| graph.var(id)) {
                                None => {
                                    errors.push(Diagnostic::verify(
                                        format!("serving.programs.{}.seqs_var", prog.name),
                                        "declared StepGraph var",
                                        sv,
                                        format!(
                                            "Step program `{}` batch_role references undeclared var `{sv}`",
                                            prog.name
                                        ),
                                    ));
                                }
                                Some(decl) if decl.min == 0 => {
                                    errors.push(Diagnostic::verify(
                                        format!("serving.programs.{}.seqs_var", prog.name),
                                        "var with min >= 1",
                                        format!("{sv} (min=0)"),
                                        "BatchRole.seqs_var must not allow zero-valued steps",
                                    ));
                                }
                                Some(_) => {}
                            }
                        }
                        let reads_inputs: BTreeSet<InputRole> = per_prog_reads
                            .get(&prog.name)
                            .into_iter()
                            .flatten()
                            .filter_map(|buf| input_buf_to_role.get(buf).cloned())
                            .collect();
                        let writes_outputs: BTreeSet<OutputRole> = per_prog_writes
                            .get(&prog.name)
                            .into_iter()
                            .flatten()
                            .filter_map(|buf| output_buf_to_role.get(buf).cloned())
                            .collect();
                        let accesses_states =
                            per_prog_states.get(&prog.name).cloned().unwrap_or_default();
                        let prog_has_seeds = reads_inputs.contains(&InputRole::SamplingSeeds);
                        let prog_has_temps = reads_inputs.contains(&InputRole::SamplingTemps);
                        let prog_supports_sampling = prog_has_seeds && prog_has_temps;
                        let prog_supports_logprobs = writes_outputs.contains(&OutputRole::Logprobs);
                        let prog_supports_logit_mask = reads_inputs.contains(&InputRole::LogitMask);
                        let mut draft_tokens_k = 0usize;
                        let mut draft_per_token = false;
                        if writes_outputs.contains(&OutputRole::DraftTokens)
                            && let Some(draft_buf) = outputs.get(&OutputRole::DraftTokens)
                            && let Some(buf_id) = graph.buf_id(draft_buf)
                        {
                            let decl = &graph.buffers[buf_id.index()];
                            match resolve_draft_tokens_layout(graph, decl, role) {
                                Ok(layout) => {
                                    draft_tokens_k = layout.k();
                                    draft_per_token = layout.is_per_token();
                                    if writes_outputs.contains(&OutputRole::DraftLogits)
                                        && let Some(dl_buf) = outputs.get(&OutputRole::DraftLogits)
                                        && let Some(dl_id) = graph.buf_id(dl_buf)
                                        && let Err(diag) = validate_draft_logits_layout(
                                            graph,
                                            &graph.buffers[dl_id.index()],
                                            role,
                                            layout,
                                        )
                                    {
                                        errors.push(diag);
                                    }
                                }
                                Err(diag) => errors.push(diag),
                            }
                        } else if writes_outputs.contains(&OutputRole::DraftLogits) {
                            errors.push(Diagnostic::verify(
                                format!("serving.programs.{}.DraftLogits", prog.name),
                                "OutputRole::DraftTokens written alongside OutputRole::DraftLogits",
                                "DraftTokens missing",
                                "OutputRole::DraftLogits requires OutputRole::DraftTokens in the same Step program",
                            ));
                        }
                        step_programs.push(ProgramRoleBindings {
                            name: prog.name.clone(),
                            graph_capture,
                            batch_role: role.clone(),
                            reads_inputs,
                            writes_outputs,
                            accesses_states,
                            supports_sampling: prog_supports_sampling,
                            supports_logprobs: prog_supports_logprobs,
                            supports_logit_mask: prog_supports_logit_mask,
                            draft_tokens_k,
                            draft_per_token,
                        });
                    }
                    None => {
                        errors.push(Diagnostic::verify(
                            format!("serving.programs.{}", prog.name),
                            "BatchRole entry in ServingBindings",
                            "missing",
                            format!(
                                "Step program `{}` has no BatchRole entry in ServingBindings",
                                prog.name
                            ),
                        ));
                    }
                }
            }
        }
        if !saw_step_program {
            errors.push(Diagnostic::verify(
                "serving.programs",
                "at least one ProgramKind::Step program",
                "0 Step programs",
                "verified StepGraph declares no Step program",
            ));
        }

        let has_seeds = inputs.contains_key(&InputRole::SamplingSeeds);
        let has_temps = inputs.contains_key(&InputRole::SamplingTemps);
        if has_seeds != has_temps {
            errors.push(Diagnostic::verify(
                "serving.sampling",
                "both SamplingSeeds and SamplingTemps, or neither",
                format!("SamplingSeeds={has_seeds}, SamplingTemps={has_temps}"),
                "incomplete sampling role bindings",
            ));
        }

        for prog in &step_programs {
            let empty = BTreeSet::new();
            let reads = per_prog_reads.get(&prog.name).unwrap_or(&empty);
            let prog_states = per_prog_states.get(&prog.name).unwrap_or(&empty);

            if let Some(tok_buf) = inputs.get(&InputRole::TokenIds)
                && !reads.contains(tok_buf)
            {
                errors.push(Diagnostic::verify(
                    format!("serving.programs.{}.TokenIds", prog.name),
                    format!("read buffer `{tok_buf}`"),
                    "not read",
                    format!(
                        "Step program `{}` does not read projected role TokenIds buffer `{tok_buf}`",
                        prog.name
                    ),
                ));
            }

            let prog_seeds = prog.reads_inputs.contains(&InputRole::SamplingSeeds);
            let prog_temps = prog.reads_inputs.contains(&InputRole::SamplingTemps);
            if prog_seeds != prog_temps {
                let missing_role = if prog_seeds {
                    InputRole::SamplingTemps
                } else {
                    InputRole::SamplingSeeds
                };
                if let Some(buf) = inputs.get(&missing_role) {
                    errors.push(Diagnostic::verify(
                        format!("serving.programs.{}.{missing_role:?}", prog.name),
                        format!("read buffer `{buf}`"),
                        "not read",
                        format!(
                            "Step program `{}` does not read projected role {missing_role:?} buffer `{buf}`",
                            prog.name
                        ),
                    ));
                }
            }

            for state_name in prog_states {
                match states.get(state_name) {
                    Some(StateKind::Paged { .. }) => {
                        let role = InputRole::PageTable {
                            state: state_name.clone(),
                        };
                        if let Some(buf) = inputs.get(&role)
                            && !reads.contains(buf)
                        {
                            errors.push(Diagnostic::verify(
                                format!("serving.programs.{}.{role:?}", prog.name),
                                format!("read buffer `{buf}`"),
                                "not read",
                                format!(
                                    "Step program `{}` does not read projected role {role:?} buffer `{buf}`",
                                    prog.name
                                ),
                            ));
                        }
                    }
                    Some(StateKind::PerSeq { .. }) => {
                        let role = InputRole::SlotIds {
                            state: state_name.clone(),
                        };
                        if let Some(buf) = inputs.get(&role)
                            && !reads.contains(buf)
                        {
                            errors.push(Diagnostic::verify(
                                format!("serving.programs.{}.{role:?}", prog.name),
                                format!("read buffer `{buf}`"),
                                "not read",
                                format!(
                                    "Step program `{}` does not read projected role {role:?} buffer `{buf}`",
                                    prog.name
                                ),
                            ));
                        }
                    }
                    None => {}
                }
            }
        }

        if !errors.is_empty() {
            return Err(errors);
        }

        let supports_sampling = has_seeds && has_temps;
        let supports_logprobs = outputs.contains_key(&OutputRole::Logprobs);
        let supports_logit_mask = inputs.contains_key(&InputRole::LogitMask);
        let requires_turn_boundaries = states
            .values()
            .any(|kind| matches!(kind, StateKind::PerSeq { .. }));
        let max_speculative_tokens = step_programs
            .iter()
            .map(|p| p.draft_tokens_k)
            .max()
            .unwrap_or(0);

        let capabilities = Capabilities {
            supports_sampling,
            supports_logprobs,
            supports_logit_mask,
            max_context_tokens,
            tool_parser_hint,
            requires_turn_boundaries,
            max_speculative_tokens,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        };

        Ok(Self {
            inputs,
            outputs,
            states,
            step_programs,
            capabilities,
        })
    }
}

fn expected_input_role_dtype(role: &InputRole, actual: DType) -> Option<&'static str> {
    match role {
        InputRole::TokenIds
        | InputRole::Positions
        | InputRole::TokenSeqIndices
        | InputRole::PageTable { .. }
        | InputRole::SlotIds { .. }
        | InputRole::SeqLens
        | InputRole::QueryLens => {
            if matches!(actual, DType::U32 | DType::I32) {
                None
            } else {
                Some("U32 or I32")
            }
        }
        InputRole::SamplingSeeds => {
            if matches!(actual, DType::U64 | DType::I64) {
                None
            } else {
                Some("U64 or I64")
            }
        }
        InputRole::SamplingTemps => {
            if matches!(actual, DType::F32 | DType::F16 | DType::BF16) {
                None
            } else {
                Some("F32, F16, or BF16")
            }
        }
        InputRole::LogitMask => {
            if matches!(
                actual,
                DType::U8 | DType::U32 | DType::F32 | DType::F16 | DType::BF16
            ) {
                None
            } else {
                Some("U8, U32, F32, F16, or BF16")
            }
        }
        InputRole::Custom(_) => None,
    }
}

fn expected_output_role_dtype(role: &OutputRole, actual: DType) -> Option<&'static str> {
    match role {
        OutputRole::Logits | OutputRole::Logprobs | OutputRole::DraftLogits => {
            if matches!(actual, DType::F32 | DType::F16 | DType::BF16) {
                None
            } else {
                Some("F32, F16, or BF16")
            }
        }
        OutputRole::SampledTokens | OutputRole::DraftTokens => {
            if matches!(actual, DType::U32 | DType::I32) {
                None
            } else {
                Some("U32 or I32")
            }
        }
        OutputRole::Custom(_) => None,
    }
}

#[cfg(test)]
mod tests;
