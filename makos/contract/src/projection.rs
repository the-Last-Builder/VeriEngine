//! Model-agnostic serving driver projection from [`VerifiedStepGraph`] role tags.
//!
//! Discovers buffer bindings, compute programs, and [`Capabilities`] purely from
//! declared `InputRole`, `OutputRole`, and `BatchRole` annotations with zero hardcoded
//! model, buffer, or program string literals.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use makos_step::{
    BatchRole, BufferKind, CallArg, DType, InputRole, OutputRole, ProgramKind, StateKind,
    VerifiedStepGraph,
};

use crate::types::Capabilities;

/// Projected compute program discovered from a verified graph, including the exact subset
/// of semantic roles and capabilities exercised by this program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedProgram {
    pub name: String,
    pub graph_capture: bool,
    pub batch_role: BatchRole,
    pub reads_inputs: BTreeSet<InputRole>,
    pub writes_outputs: BTreeSet<OutputRole>,
    pub accesses_states: BTreeSet<String>,
    pub supports_sampling: bool,
    pub supports_logprobs: bool,
    pub supports_logit_mask: bool,
}

/// Errors reported when a [`VerifiedStepGraph`] lacks required driver roles or has ambiguous duplicates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectionError {
    InvalidMaxContextTokens {
        actual: usize,
    },
    DuplicateInputRole {
        role: InputRole,
        first_buffer: String,
        second_buffer: String,
    },
    DuplicateOutputRole {
        role: OutputRole,
        first_buffer: String,
        second_buffer: String,
    },
    MissingRequiredRole {
        detail: String,
    },
    IncompleteSamplingRoles {
        has_seeds: bool,
        has_temps: bool,
    },
    InvalidRoleDType {
        role: String,
        buffer: String,
        expected: &'static str,
        actual: DType,
    },
    InactiveProjectedRole {
        role: String,
        buffer: String,
        expected_access: &'static str,
    },
    ProgramMissingRole {
        program: String,
        role: String,
        buffer: String,
        expected_access: &'static str,
    },
    MissingBatchRole {
        program: String,
    },
    NoStepProgram,
}

impl fmt::Display for ProjectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProjectionError::InvalidMaxContextTokens { actual } => {
                write!(f, "max_context_tokens must be >= 1, got {actual}")
            }
            ProjectionError::DuplicateInputRole {
                role,
                first_buffer,
                second_buffer,
            } => write!(
                f,
                "ambiguous input role {role:?} bound to both `{first_buffer}` and `{second_buffer}`"
            ),
            ProjectionError::DuplicateOutputRole {
                role,
                first_buffer,
                second_buffer,
            } => write!(
                f,
                "ambiguous output role {role:?} bound to both `{first_buffer}` and `{second_buffer}`"
            ),
            ProjectionError::MissingRequiredRole { detail } => {
                write!(f, "missing required driver role: {detail}")
            }
            ProjectionError::IncompleteSamplingRoles {
                has_seeds,
                has_temps,
            } => write!(
                f,
                "incomplete sampling roles: SamplingSeeds={has_seeds}, SamplingTemps={has_temps} (declare both or neither)"
            ),
            ProjectionError::InvalidRoleDType {
                role,
                buffer,
                expected,
                actual,
            } => write!(
                f,
                "role {role} bound to buffer `{buffer}` has invalid dtype {actual:?} (expected {expected})"
            ),
            ProjectionError::InactiveProjectedRole {
                role,
                buffer,
                expected_access,
            } => write!(
                f,
                "role {role} bound to buffer `{buffer}` is never {expected_access} by any Step program"
            ),
            ProjectionError::ProgramMissingRole {
                program,
                role,
                buffer,
                expected_access,
            } => write!(
                f,
                "Step program `{program}` does not {expected_access} projected role {role} buffer `{buffer}`"
            ),
            ProjectionError::MissingBatchRole { program } => {
                write!(
                    f,
                    "Step program `{program}` must declare batch_role for model-agnostic projection"
                )
            }
            ProjectionError::NoStepProgram => {
                write!(f, "verified StepGraph declares no Step program")
            }
        }
    }
}

impl std::error::Error for ProjectionError {}

/// Single-pass collection of all projection diagnostics discovered on a [`VerifiedStepGraph`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectionErrors {
    pub errors: Vec<ProjectionError>,
}

impl fmt::Display for ProjectionErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "driver projection failed with {} error(s):",
            self.errors.len()
        )?;
        for err in &self.errors {
            writeln!(f, "  - {err}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ProjectionErrors {}

/// Driver bindings, persistent state specs, and capabilities projected mechanically from a
/// [`VerifiedStepGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedDriver {
    pub inputs: BTreeMap<InputRole, String>,
    pub outputs: BTreeMap<OutputRole, String>,
    pub states: BTreeMap<String, StateKind>,
    pub step_programs: Vec<ProjectedProgram>,
    pub capabilities: Capabilities,
}

impl ProjectedDriver {
    /// Projects driver buffer bindings, persistent states, step programs, and [`Capabilities`]
    /// from `verified`, collecting all projection errors in a single pass.
    pub fn from_verified(
        verified: &VerifiedStepGraph,
        max_context_tokens: usize,
        tool_parser_hint: Option<String>,
    ) -> Result<Self, ProjectionErrors> {
        let graph = verified.graph();
        let mut errors: Vec<ProjectionError> = Vec::new();
        let mut inputs: BTreeMap<InputRole, String> = BTreeMap::new();
        let mut outputs: BTreeMap<OutputRole, String> = BTreeMap::new();

        if max_context_tokens == 0 {
            errors.push(ProjectionError::InvalidMaxContextTokens {
                actual: max_context_tokens,
            });
        }

        let mut step_read_buffers: BTreeSet<String> = BTreeSet::new();
        let mut step_written_buffers: BTreeSet<String> = BTreeSet::new();
        let mut per_prog_reads: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut per_prog_writes: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut per_prog_states: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (prog_name, prog) in &graph.programs {
            if !matches!(prog.kind, ProgramKind::Step { .. }) {
                continue;
            }
            let reads = per_prog_reads.entry(prog_name.clone()).or_default();
            let writes = per_prog_writes.entry(prog_name.clone()).or_default();
            let accessed_states = per_prog_states.entry(prog_name.clone()).or_default();
            for call in &prog.calls {
                let Some(op_decl) = graph.ops.get(&call.op) else {
                    continue;
                };
                for param in &op_decl.params {
                    match call.args.get(&param.name) {
                        Some(CallArg::Buffer { name, .. }) => {
                            if param.access.is_read() {
                                step_read_buffers.insert(name.clone());
                                reads.insert(name.clone());
                            }
                            if param.access.is_write() {
                                step_written_buffers.insert(name.clone());
                                writes.insert(name.clone());
                            }
                        }
                        Some(CallArg::State { name, .. }) => {
                            accessed_states.insert(name.clone());
                        }
                        _ => {}
                    }
                }
            }
        }

        for (buf_name, decl) in &graph.buffers {
            match &decl.kind {
                BufferKind::Input { fill: Some(role) } => {
                    if let Some(expected) = expected_input_role_dtype(role, decl.dtype) {
                        errors.push(ProjectionError::InvalidRoleDType {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected,
                            actual: decl.dtype,
                        });
                    }
                    if !step_read_buffers.contains(buf_name) {
                        errors.push(ProjectionError::InactiveProjectedRole {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected_access: "read",
                        });
                    }
                    if let Some(first) = inputs.insert(role.clone(), buf_name.clone()) {
                        errors.push(ProjectionError::DuplicateInputRole {
                            role: role.clone(),
                            first_buffer: first,
                            second_buffer: buf_name.clone(),
                        });
                    }
                }
                BufferKind::Output { role: Some(role) } => {
                    if let Some(expected) = expected_output_role_dtype(role, decl.dtype) {
                        errors.push(ProjectionError::InvalidRoleDType {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected,
                            actual: decl.dtype,
                        });
                    }
                    if !step_written_buffers.contains(buf_name) {
                        errors.push(ProjectionError::InactiveProjectedRole {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected_access: "written",
                        });
                    }
                    if let Some(first) = outputs.insert(role.clone(), buf_name.clone()) {
                        errors.push(ProjectionError::DuplicateOutputRole {
                            role: role.clone(),
                            first_buffer: first,
                            second_buffer: buf_name.clone(),
                        });
                    }
                }
                _ => {}
            }
        }

        if !inputs.contains_key(&InputRole::TokenIds) {
            errors.push(ProjectionError::MissingRequiredRole {
                detail: "no Input buffer declares InputRole::TokenIds".to_owned(),
            });
        }
        if !outputs.contains_key(&OutputRole::Logits)
            && !outputs.contains_key(&OutputRole::SampledTokens)
        {
            errors.push(ProjectionError::MissingRequiredRole {
                detail: "no Output buffer declares OutputRole::Logits or OutputRole::SampledTokens"
                    .to_owned(),
            });
        }

        let mut states = BTreeMap::new();
        for (state_name, state_decl) in &graph.states {
            states.insert(state_name.clone(), state_decl.kind.clone());
            match state_decl.kind {
                StateKind::Paged { .. } => {
                    if !inputs.contains_key(&InputRole::PageTable {
                        state: state_name.clone(),
                    }) {
                        errors.push(ProjectionError::MissingRequiredRole {
                            detail: format!(
                                "paged state `{state_name}` has no InputRole::PageTable binding"
                            ),
                        });
                    }
                }
                StateKind::PerSeq { .. } => {
                    if !inputs.contains_key(&InputRole::SlotIds {
                        state: state_name.clone(),
                    }) {
                        errors.push(ProjectionError::MissingRequiredRole {
                            detail: format!(
                                "per-sequence state `{state_name}` has no InputRole::SlotIds binding"
                            ),
                        });
                    }
                }
                StateKind::Fixed { .. } => {}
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
        for (prog_name, prog) in &graph.programs {
            if let ProgramKind::Step {
                graph_capture,
                batch_role,
            } = &prog.kind
            {
                saw_step_program = true;
                match batch_role {
                    Some(role) => {
                        let reads_inputs: BTreeSet<InputRole> = per_prog_reads
                            .get(prog_name)
                            .into_iter()
                            .flatten()
                            .filter_map(|buf| input_buf_to_role.get(buf).cloned())
                            .collect();
                        let writes_outputs: BTreeSet<OutputRole> = per_prog_writes
                            .get(prog_name)
                            .into_iter()
                            .flatten()
                            .filter_map(|buf| output_buf_to_role.get(buf).cloned())
                            .collect();
                        let accesses_states =
                            per_prog_states.get(prog_name).cloned().unwrap_or_default();
                        let prog_has_seeds = reads_inputs.contains(&InputRole::SamplingSeeds);
                        let prog_has_temps = reads_inputs.contains(&InputRole::SamplingTemps);
                        let prog_supports_sampling = prog_has_seeds && prog_has_temps;
                        let prog_supports_logprobs = writes_outputs.contains(&OutputRole::Logprobs);
                        let prog_supports_logit_mask = reads_inputs.contains(&InputRole::LogitMask);
                        step_programs.push(ProjectedProgram {
                            name: prog_name.clone(),
                            graph_capture: *graph_capture,
                            batch_role: role.clone(),
                            reads_inputs,
                            writes_outputs,
                            accesses_states,
                            supports_sampling: prog_supports_sampling,
                            supports_logprobs: prog_supports_logprobs,
                            supports_logit_mask: prog_supports_logit_mask,
                        });
                    }
                    None => {
                        errors.push(ProjectionError::MissingBatchRole {
                            program: prog_name.clone(),
                        });
                    }
                }
            }
        }
        if !saw_step_program {
            errors.push(ProjectionError::NoStepProgram);
        }

        let has_seeds = inputs.contains_key(&InputRole::SamplingSeeds);
        let has_temps = inputs.contains_key(&InputRole::SamplingTemps);
        if has_seeds != has_temps {
            errors.push(ProjectionError::IncompleteSamplingRoles {
                has_seeds,
                has_temps,
            });
        }

        // Enforce per-Step-program soundness without forcing heterogeneous Step programs (e.g.,
        // chunked state-update/logits ingestion vs CUDA-Graph sampled single-token step) to
        // declare identical optional capability roles:
        // - every Step program must read `InputRole::TokenIds`;
        // - every Step program reading one sampling input must read both seeds and temperatures;
        // - every state accessed by a Step program must have its matching PageTable/SlotIds read.
        for prog in &step_programs {
            let empty = BTreeSet::new();
            let reads = per_prog_reads.get(&prog.name).unwrap_or(&empty);
            let prog_states = per_prog_states.get(&prog.name).unwrap_or(&empty);

            if let Some(tok_buf) = inputs.get(&InputRole::TokenIds)
                && !reads.contains(tok_buf)
            {
                errors.push(ProjectionError::ProgramMissingRole {
                    program: prog.name.clone(),
                    role: format!("{:?}", InputRole::TokenIds),
                    buffer: tok_buf.clone(),
                    expected_access: "read",
                });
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
                    errors.push(ProjectionError::ProgramMissingRole {
                        program: prog.name.clone(),
                        role: format!("{missing_role:?}"),
                        buffer: buf.clone(),
                        expected_access: "read",
                    });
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
                            errors.push(ProjectionError::ProgramMissingRole {
                                program: prog.name.clone(),
                                role: format!("{role:?}"),
                                buffer: buf.clone(),
                                expected_access: "read",
                            });
                        }
                    }
                    Some(StateKind::PerSeq { .. }) => {
                        let role = InputRole::SlotIds {
                            state: state_name.clone(),
                        };
                        if let Some(buf) = inputs.get(&role)
                            && !reads.contains(buf)
                        {
                            errors.push(ProjectionError::ProgramMissingRole {
                                program: prog.name.clone(),
                                role: format!("{role:?}"),
                                buffer: buf.clone(),
                                expected_access: "read",
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        if !errors.is_empty() {
            return Err(ProjectionErrors { errors });
        }

        let supports_sampling = has_seeds && has_temps;
        let supports_logprobs = outputs.contains_key(&OutputRole::Logprobs);
        let supports_logit_mask = inputs.contains_key(&InputRole::LogitMask);

        let capabilities = Capabilities {
            supports_sampling,
            supports_logprobs,
            supports_logit_mask,
            max_context_tokens,
            tool_parser_hint,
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
        OutputRole::Logits | OutputRole::Logprobs => {
            if matches!(actual, DType::F32 | DType::F16 | DType::BF16) {
                None
            } else {
                Some("F32, F16, or BF16")
            }
        }
        OutputRole::SampledTokens => {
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
mod tests {
    use std::collections::BTreeMap;

    use makos_step::{
        BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, InputRole, LaunchArg,
        LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl, OpParam, OutputRole,
        ParamAccess, ParamKind, ProgramDecl, ProgramKind, ScalarExpr, StepBuilder,
    };

    use super::*;

    #[test]
    fn driver_projects_arbitrary_buffer_and_program_names_by_role() {
        let sha: String = std::iter::repeat_n('c', 64).collect();
        let verified = StepBuilder::new()
            .var("n_tok", 64)
            .buffer(
                "arbitrary_in_a",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::TokenIds),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "arbitrary_seeds",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::SamplingSeeds),
                    },
                    dtype: DType::U64,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 8),
                    export: false,
                },
            )
            .buffer(
                "arbitrary_temps",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::SamplingTemps),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "arbitrary_out_z",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 128),
                    export: false,
                },
            )
            .module(
                "m_exec",
                ModuleDecl {
                    sha256: sha,
                    source: "blobs/exec.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "step_kernel",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "a".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "seeds".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U64 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "temps".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "z".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m_exec".to_owned(),
                                entry: "run".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [64, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "seeds".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "temps".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "z".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "custom_entry_prog",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "step_kernel".to_owned(),
                        args: BTreeMap::from([
                            (
                                "a".to_owned(),
                                CallArg::Buffer {
                                    name: "arbitrary_in_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "seeds".to_owned(),
                                CallArg::Buffer {
                                    name: "arbitrary_seeds".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "temps".to_owned(),
                                CallArg::Buffer {
                                    name: "arbitrary_temps".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "z".to_owned(),
                                CallArg::Buffer {
                                    name: "arbitrary_out_z".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .verify()
            .unwrap();

        let projected =
            ProjectedDriver::from_verified(&verified, 4096, Some("json-tools".to_owned())).unwrap();
        assert_eq!(
            projected
                .inputs
                .get(&InputRole::TokenIds)
                .map(String::as_str),
            Some("arbitrary_in_a")
        );
        assert_eq!(
            projected
                .outputs
                .get(&OutputRole::Logits)
                .map(String::as_str),
            Some("arbitrary_out_z")
        );
        assert_eq!(projected.step_programs.len(), 1);
        assert_eq!(projected.step_programs[0].name, "custom_entry_prog");
        assert!(projected.capabilities.supports_sampling);
        assert!(!projected.capabilities.supports_logprobs);
        assert!(!projected.capabilities.supports_logit_mask);
        assert_eq!(projected.capabilities.max_context_tokens, 4096);
    }

    #[test]
    fn projection_collects_all_errors_in_single_pass_including_states_sampling_and_batch_role() {
        let sha: String = std::iter::repeat_n('d', 64).collect();
        let verified = StepBuilder::new()
            .var("n_tok", 32)
            .buffer(
                "only_temps",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::SamplingTemps),
                    },
                    dtype: DType::U32, // invalid dtype for SamplingTemps (expects F32/F16/BF16)
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "raw_out",
                BufferDecl {
                    kind: BufferKind::Output { role: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .state(
                "kv_pages",
                makos_step::StateDecl {
                    kind: StateKind::Paged {
                        bytes_per_token: 64,
                        tokens_per_page: 16,
                    },
                    export: false,
                    shard: None,
                },
            )
            .module(
                "m",
                ModuleDecl {
                    sha256: sha,
                    source: "blobs/m.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "op1",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "t".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "st".to_owned(),
                            kind: ParamKind::State,
                            access: ParamAccess::InOut,
                        },
                        OpParam {
                            name: "o".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m".to_owned(),
                                entry: "k".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [64, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "t".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "st".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "o".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "p_no_role",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: false,
                        batch_role: None,
                    },
                    calls: vec![CallDecl {
                        op: "op1".to_owned(),
                        args: BTreeMap::from([
                            (
                                "t".to_owned(),
                                CallArg::Buffer {
                                    name: "only_temps".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "kv_pages".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "o".to_owned(),
                                CallArg::Buffer {
                                    name: "raw_out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .verify()
            .unwrap();

        let errs = ProjectedDriver::from_verified(&verified, 0, None).unwrap_err();
        let text = errs.to_string();
        for expected in [
            "max_context_tokens must be >= 1",
            "InputRole::TokenIds",
            "OutputRole::Logits or OutputRole::SampledTokens",
            "paged state `kv_pages` has no InputRole::PageTable binding",
            "Step program `p_no_role` must declare batch_role",
            "incomplete sampling roles",
            "has invalid dtype U32 (expected F32, F16, or BF16)",
        ] {
            assert!(text.contains(expected), "missing `{expected}` in:\n{text}");
        }
    }

    #[test]
    fn projection_rejects_second_step_program_missing_required_roles() {
        let sha: String = std::iter::repeat_n('e', 64).collect();
        let verified = StepBuilder::new()
            .var("n_tok", 32)
            .buffer(
                "in_a",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::TokenIds),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "aux_in",
                BufferDecl {
                    kind: BufferKind::Input { fill: None },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "out_logits",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 64),
                    export: false,
                },
            )
            .buffer(
                "aux_out",
                BufferDecl {
                    kind: BufferKind::Output { role: None },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 64),
                    export: false,
                },
            )
            .module(
                "m",
                ModuleDecl {
                    sha256: sha,
                    source: "blobs/m.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "op_step",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "x".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "y".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m".to_owned(),
                                entry: "k".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [64, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "x".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "prog_primary",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "op_step".to_owned(),
                        args: BTreeMap::from([
                            (
                                "x".to_owned(),
                                CallArg::Buffer {
                                    name: "in_a".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "y".to_owned(),
                                CallArg::Buffer {
                                    name: "out_logits".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .program(
                "prog_incomplete",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: false,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "op_step".to_owned(),
                        args: BTreeMap::from([
                            (
                                "x".to_owned(),
                                CallArg::Buffer {
                                    name: "aux_in".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "y".to_owned(),
                                CallArg::Buffer {
                                    name: "aux_out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .verify()
            .unwrap();

        let err = ProjectedDriver::from_verified(&verified, 2048, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Step program `prog_incomplete` does not read projected role TokenIds")
        );
    }

    #[test]
    fn projection_supports_heterogeneous_multi_step_programs() {
        let sha: String = std::iter::repeat_n('f', 64).collect();
        let verified = StepBuilder::new()
            .var("n_tok", 64)
            .buffer(
                "ids_buf",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::TokenIds),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "pt_buf",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::PageTable {
                            state: "kv_pool".to_owned(),
                        }),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "seeds_buf",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::SamplingSeeds),
                    },
                    dtype: DType::U64,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 8),
                    export: false,
                },
            )
            .buffer(
                "temps_buf",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::SamplingTemps),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "mask_buf",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::LogitMask),
                    },
                    dtype: DType::U8,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 16),
                    export: false,
                },
            )
            .buffer(
                "sampled_buf",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::SampledTokens),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .buffer(
                "lp_buf",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logprobs),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("n_tok"), 4),
                    export: false,
                },
            )
            .state(
                "kv_pool",
                makos_step::StateDecl {
                    kind: StateKind::Paged {
                        bytes_per_token: 64,
                        tokens_per_page: 16,
                    },
                    export: false,
                    shard: None,
                },
            )
            .module(
                "m",
                ModuleDecl {
                    sha256: sha,
                    source: "blobs/m.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "ingest_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "ids".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "pt".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "st".to_owned(),
                            kind: ParamKind::State,
                            access: ParamAccess::InOut,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m".to_owned(),
                                entry: "ingest".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [64, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "pt".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "st".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .op(
                "sample_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "ids".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "pt".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "st".to_owned(),
                            kind: ParamKind::State,
                            access: ParamAccess::InOut,
                        },
                        OpParam {
                            name: "seeds".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U64 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "temps".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "mask".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U8 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out_tok".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::Out,
                        },
                        OpParam {
                            name: "out_lp".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::F32 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m".to_owned(),
                                entry: "sample".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("n_tok"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [64, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "ids".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "pt".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "st".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "seeds".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "temps".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "mask".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out_tok".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out_lp".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            // Program 1: state-only chunk ingestion (no sampling/mask/logprobs/output buffer).
            .program(
                "prog_chunk_ingest",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: false,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "ingest_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "ids".to_owned(),
                                CallArg::Buffer {
                                    name: "ids_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "pt".to_owned(),
                                CallArg::Buffer {
                                    name: "pt_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "kv_pool".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            // Program 2: graph-captured sampling step with full optional capability roles.
            .program(
                "prog_sample_step",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![CallDecl {
                        op: "sample_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "ids".to_owned(),
                                CallArg::Buffer {
                                    name: "ids_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "pt".to_owned(),
                                CallArg::Buffer {
                                    name: "pt_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "st".to_owned(),
                                CallArg::State {
                                    name: "kv_pool".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "seeds".to_owned(),
                                CallArg::Buffer {
                                    name: "seeds_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "temps".to_owned(),
                                CallArg::Buffer {
                                    name: "temps_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "mask".to_owned(),
                                CallArg::Buffer {
                                    name: "mask_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out_tok".to_owned(),
                                CallArg::Buffer {
                                    name: "sampled_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "out_lp".to_owned(),
                                CallArg::Buffer {
                                    name: "lp_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .verify()
            .unwrap();

        let projected = ProjectedDriver::from_verified(&verified, 4096, None).unwrap();
        assert_eq!(projected.step_programs.len(), 2);
        assert!(projected.capabilities.supports_sampling);
        assert!(projected.capabilities.supports_logprobs);
        assert!(projected.capabilities.supports_logit_mask);

        let ingest = projected
            .step_programs
            .iter()
            .find(|p| p.name == "prog_chunk_ingest")
            .unwrap();
        assert!(!ingest.supports_sampling);
        assert!(!ingest.supports_logit_mask);
        assert!(ingest.writes_outputs.is_empty());

        let sample = projected
            .step_programs
            .iter()
            .find(|p| p.name == "prog_sample_step")
            .unwrap();
        assert!(sample.supports_sampling);
        assert!(sample.supports_logprobs);
        assert!(sample.supports_logit_mask);
        assert!(sample.writes_outputs.contains(&OutputRole::SampledTokens));
    }
}
