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
}

/// Errors reported when a [`VerifiedStepGraph`] lacks required driver roles or has ambiguous duplicates.
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoleBindingError {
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
    InactiveBoundRole {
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

impl fmt::Display for RoleBindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RoleBindingError::InvalidMaxContextTokens { actual } => {
                write!(f, "max_context_tokens must be >= 1, got {actual}")
            }
            RoleBindingError::DuplicateInputRole {
                role,
                first_buffer,
                second_buffer,
            } => write!(
                f,
                "ambiguous input role {role:?} bound to both `{first_buffer}` and `{second_buffer}`"
            ),
            RoleBindingError::DuplicateOutputRole {
                role,
                first_buffer,
                second_buffer,
            } => write!(
                f,
                "ambiguous output role {role:?} bound to both `{first_buffer}` and `{second_buffer}`"
            ),
            RoleBindingError::MissingRequiredRole { detail } => {
                write!(f, "missing required driver role: {detail}")
            }
            RoleBindingError::IncompleteSamplingRoles {
                has_seeds,
                has_temps,
            } => write!(
                f,
                "incomplete sampling roles: SamplingSeeds={has_seeds}, SamplingTemps={has_temps} (declare both or neither)"
            ),
            RoleBindingError::InvalidRoleDType {
                role,
                buffer,
                expected,
                actual,
            } => write!(
                f,
                "role {role} bound to buffer `{buffer}` has invalid dtype {actual:?} (expected {expected})"
            ),
            RoleBindingError::InactiveBoundRole {
                role,
                buffer,
                expected_access,
            } => write!(
                f,
                "role {role} bound to buffer `{buffer}` is never {expected_access} by any Step program"
            ),
            RoleBindingError::ProgramMissingRole {
                program,
                role,
                buffer,
                expected_access,
            } => write!(
                f,
                "Step program `{program}` does not {expected_access} projected role {role} buffer `{buffer}`"
            ),
            RoleBindingError::MissingBatchRole { program } => {
                write!(
                    f,
                    "Step program `{program}` must declare batch_role for model-agnostic projection"
                )
            }
            RoleBindingError::NoStepProgram => {
                write!(f, "verified StepGraph declares no Step program")
            }
        }
    }
}

impl std::error::Error for RoleBindingError {}

/// Single-pass collection of all projection diagnostics discovered on a [`VerifiedStepGraph`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoleBindingErrors {
    pub errors: Vec<RoleBindingError>,
}

impl fmt::Display for RoleBindingErrors {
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

impl std::error::Error for RoleBindingErrors {}

/// Driver bindings, persistent state specs, and capabilities projected mechanically from a
/// [`VerifiedStepGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphRoleBindings {
    pub inputs: BTreeMap<InputRole, String>,
    pub outputs: BTreeMap<OutputRole, String>,
    pub states: BTreeMap<String, StateKind>,
    pub step_programs: Vec<ProgramRoleBindings>,
    pub capabilities: Capabilities,
}

impl GraphRoleBindings {
    /// Projects driver buffer bindings, persistent states, step programs, and [`Capabilities`]
    /// from `verified`, collecting all projection errors in a single pass.
    pub fn from_verified(
        verified: &VerifiedStepGraph,
        max_context_tokens: usize,
        tool_parser_hint: Option<String>,
    ) -> Result<Self, RoleBindingErrors> {
        let graph = verified.graph();
        let mut errors: Vec<RoleBindingError> = Vec::new();
        let mut inputs: BTreeMap<InputRole, String> = BTreeMap::new();
        let mut outputs: BTreeMap<OutputRole, String> = BTreeMap::new();

        if max_context_tokens == 0 {
            errors.push(RoleBindingError::InvalidMaxContextTokens {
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
                        errors.push(RoleBindingError::InvalidRoleDType {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected,
                            actual: decl.dtype,
                        });
                    }
                    if !step_read_buffers.contains(buf_name) {
                        errors.push(RoleBindingError::InactiveBoundRole {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected_access: "read",
                        });
                    }
                    if let Some(first) = inputs.insert(role.clone(), buf_name.clone()) {
                        errors.push(RoleBindingError::DuplicateInputRole {
                            role: role.clone(),
                            first_buffer: first,
                            second_buffer: buf_name.clone(),
                        });
                    }
                }
                BufferKind::Output { role: Some(role) } => {
                    if let Some(expected) = expected_output_role_dtype(role, decl.dtype) {
                        errors.push(RoleBindingError::InvalidRoleDType {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected,
                            actual: decl.dtype,
                        });
                    }
                    if !step_written_buffers.contains(buf_name) {
                        errors.push(RoleBindingError::InactiveBoundRole {
                            role: format!("{role:?}"),
                            buffer: buf_name.clone(),
                            expected_access: "written",
                        });
                    }
                    if let Some(first) = outputs.insert(role.clone(), buf_name.clone()) {
                        errors.push(RoleBindingError::DuplicateOutputRole {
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
            errors.push(RoleBindingError::MissingRequiredRole {
                detail: "no Input buffer declares InputRole::TokenIds".to_owned(),
            });
        }
        if !outputs.contains_key(&OutputRole::Logits)
            && !outputs.contains_key(&OutputRole::SampledTokens)
        {
            errors.push(RoleBindingError::MissingRequiredRole {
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
                        errors.push(RoleBindingError::MissingRequiredRole {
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
                        errors.push(RoleBindingError::MissingRequiredRole {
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
                        step_programs.push(ProgramRoleBindings {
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
                        errors.push(RoleBindingError::MissingBatchRole {
                            program: prog_name.clone(),
                        });
                    }
                }
            }
        }
        if !saw_step_program {
            errors.push(RoleBindingError::NoStepProgram);
        }

        let has_seeds = inputs.contains_key(&InputRole::SamplingSeeds);
        let has_temps = inputs.contains_key(&InputRole::SamplingTemps);
        if has_seeds != has_temps {
            errors.push(RoleBindingError::IncompleteSamplingRoles {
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
                errors.push(RoleBindingError::ProgramMissingRole {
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
                    errors.push(RoleBindingError::ProgramMissingRole {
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
                            errors.push(RoleBindingError::ProgramMissingRole {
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
                            errors.push(RoleBindingError::ProgramMissingRole {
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
            return Err(RoleBindingErrors { errors });
        }

        let supports_sampling = has_seeds && has_temps;
        let supports_logprobs = outputs.contains_key(&OutputRole::Logprobs);
        let supports_logit_mask = inputs.contains_key(&InputRole::LogitMask);
        let requires_turn_boundaries = states
            .values()
            .any(|kind| matches!(kind, StateKind::PerSeq { .. }));

        let capabilities = Capabilities {
            supports_sampling,
            supports_logprobs,
            supports_logit_mask,
            max_context_tokens,
            tool_parser_hint,
            requires_turn_boundaries,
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
mod tests;
