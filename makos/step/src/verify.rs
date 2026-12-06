//! Single-pass exhaustive static verifier and proof-carrying [`VerifiedStepGraph`].

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::ir::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, Diagnostic, ExternOp, InputRole,
    LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, OpDecl, OpParam, PackStruct, ParamAccess,
    ParamKind, ProgramDecl, ProgramKind, ScalarExpr, ScratchDecl, StateDecl, StateKind,
    StateShardDecl, StepGraph, TensorMapBase, TensorMapDecl, VerifyErrors, WeightBind,
};

const MAX_THREADS_PER_BLOCK: u64 = 1024;
const MAX_BLOCK_DIM_Z: u32 = 64;
const MAX_GRID_DIM_X: u64 = (1u64 << 31) - 1;
const MAX_GRID_DIM_YZ: u64 = 65_535;
const MAX_CLUSTER_SIZE: u64 = 16;
const TMA_ALIGNMENT_BYTES: u64 = 16;
const PAGE_PLANE_ALIGN_BYTES: u64 = 128;
const MERGED_FRAME_ALIGN_BYTES: u64 = 4096;
const TMA_MAX_RANK: usize = 5;
const TMA_MAX_BOX_DIM: u32 = 256;
const TMA_MAX_GLOBAL_DIM: u64 = 1u64 << 32;
const TMA_MAX_GLOBAL_STRIDE: u64 = (1u64 << 40) - 1;
const TMA_DESCRIPTOR_BYTES: u32 = 128;
const TMA_DESCRIPTOR_ALIGN: u32 = 64;
const GRAPH_DIGEST_DOMAIN: &[u8] = b"makos.step.graph\0";

/// Proof-carrying wrapper around a [`StepGraph`] that has passed full static verification.
///
/// Downstream runtimes accept only `VerifiedStepGraph` and skip redundant static validation
/// on hot execution paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedStepGraph(StepGraph);

impl VerifiedStepGraph {
    /// Borrows the verified underlying [`StepGraph`].
    pub fn graph(&self) -> &StepGraph {
        &self.0
    }

    /// Consumes the proof wrapper and returns the inner [`StepGraph`].
    pub fn into_inner(self) -> StepGraph {
        self.0
    }

    /// Deterministic SHA-256 content digest over the canonical JSON serialization of the graph.
    ///
    /// Because all maps in [`StepGraph`] are [`BTreeMap`]s, this digest is identical across
    /// processes and ranks for peer handshake verification.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(GRAPH_DIGEST_DOMAIN);
        // Serialization of `StepGraph` only involves standard deterministic primitives and BTreeMaps.
        if let Ok(bytes) = serde_json::to_vec(&self.0) {
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
        hasher.finalize().into()
    }

    /// Lowercase 64-character hex encoding of [`VerifiedStepGraph::digest`].
    pub fn digest_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = self.digest();
        let mut out = String::with_capacity(64);
        for &byte in &digest {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }
}

/// Runs exhaustive single-pass static verification over `graph`, collecting every error
/// rather than stopping at the first failure.
pub fn verify(graph: StepGraph) -> Result<VerifiedStepGraph, VerifyErrors> {
    let mut ctx = VerifyCtx::new(&graph);
    ctx.check_vars();
    ctx.check_topology();
    ctx.check_modules();
    ctx.check_states();
    ctx.check_buffers();
    ctx.check_ops();
    ctx.check_programs();
    ctx.check_unused();

    if ctx.errors.is_empty() {
        Ok(VerifiedStepGraph(graph))
    } else {
        Err(ctx.errors)
    }
}

struct VerifyCtx<'a> {
    graph: &'a StepGraph,
    errors: VerifyErrors,
    buffer_max_bytes: BTreeMap<String, u64>,
    buffer_has_vars: BTreeSet<String>,
    used_vars: BTreeSet<String>,
    used_topology_groups: BTreeSet<String>,
    used_states: BTreeSet<String>,
    used_modules: BTreeSet<String>,
    used_ops: BTreeSet<String>,
    used_buffers: BTreeSet<String>,
    step_written_buffers: BTreeSet<String>,
    per_step_has_observable_write: BTreeMap<String, bool>,
    load_written_weights: BTreeSet<String>,
    written_carry_buffers: BTreeSet<String>,
    op_is_collective: BTreeMap<String, bool>,
    op_uses_vars: BTreeMap<String, BTreeSet<String>>,
    op_param_max_offsets: BTreeMap<String, BTreeMap<String, u64>>,
    op_param_launch_offsets: BTreeMap<String, BTreeMap<String, Option<BTreeSet<u64>>>>,
}

impl<'a> VerifyCtx<'a> {
    fn new(graph: &'a StepGraph) -> Self {
        Self {
            graph,
            errors: VerifyErrors::new(),
            buffer_max_bytes: BTreeMap::new(),
            buffer_has_vars: BTreeSet::new(),
            used_vars: BTreeSet::new(),
            used_topology_groups: BTreeSet::new(),
            used_states: BTreeSet::new(),
            used_modules: BTreeSet::new(),
            used_ops: BTreeSet::new(),
            used_buffers: BTreeSet::new(),
            step_written_buffers: BTreeSet::new(),
            per_step_has_observable_write: BTreeMap::new(),
            load_written_weights: BTreeSet::new(),
            written_carry_buffers: BTreeSet::new(),
            op_is_collective: BTreeMap::new(),
            op_uses_vars: BTreeMap::new(),
            op_param_max_offsets: BTreeMap::new(),
            op_param_launch_offsets: BTreeMap::new(),
        }
    }

    fn check_expr(&mut self, subject: &str, expr: &ScalarExpr) -> Option<u64> {
        expr.collect_vars(&mut self.used_vars);
        match expr.max_bound(&self.graph.vars) {
            Ok(bound) => Some(bound),
            Err(err) => {
                self.errors.push(Diagnostic::verify(
                    subject,
                    "valid scalar expression over declared vars without overflow",
                    err.clone(),
                    err,
                ));
                None
            }
        }
    }

    fn check_vars(&mut self) {
        for (name, decl) in &self.graph.vars {
            if name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "vars.<empty>",
                    "non-empty var name",
                    "empty string",
                    "var name must not be empty",
                ));
            }
            if decl.max == 0 {
                self.errors.push(Diagnostic::verify(
                    format!("vars.{name}"),
                    "max >= 1",
                    "0",
                    "var upper bound must be at least 1",
                ));
            }
        }
    }

    fn check_topology(&mut self) {
        for (group, &size) in &self.graph.topology.groups {
            if group.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "topology.groups.<empty>",
                    "non-empty group name",
                    "empty string",
                    "topology group name must not be empty",
                ));
            }
            if size == 0 {
                self.errors.push(Diagnostic::verify(
                    format!("topology.groups.{group}"),
                    "group size >= 1",
                    "0",
                    "topology group size must be at least 1",
                ));
            }
        }
    }

    fn check_modules(&mut self) {
        let mut valid_sms: BTreeSet<&str> = BTreeSet::new();
        for (name, module) in &self.graph.modules {
            if name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "modules.<empty>",
                    "non-empty module name",
                    "empty string",
                    "module name must not be empty",
                ));
            }
            self.check_module_decl(&format!("modules.{name}"), module);
            if is_valid_target_sm(&module.target_sm) {
                valid_sms.insert(module.target_sm.as_str());
            }
        }
        if valid_sms.len() > 1 && !target_sms_compatible(valid_sms.iter().copied()) {
            self.errors.push(Diagnostic::verify(
                "modules.target_sm",
                "mutually compatible NVIDIA SM architectures runnable on a single GPU",
                format!("{valid_sms:?}"),
                "declared modules target incompatible NVIDIA SM architectures",
            ));
        }
    }

    fn check_module_decl(&mut self, subject: &str, module: &ModuleDecl) {
        if !is_valid_sha256_hex(&module.sha256) {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.sha256"),
                "64 lowercase hex characters",
                &module.sha256,
                "module sha256 must be a 64-character lowercase hexadecimal digest",
            ));
        }
        if module.source.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.source"),
                "non-empty module source path",
                "empty string",
                "module source must not be empty",
            ));
        }
        if !is_valid_target_sm(&module.target_sm) {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.target_sm"),
                "valid NVIDIA SM tag such as sm_86, sm_90a, or sm_120",
                &module.target_sm,
                "module target_sm must begin with `sm_` followed by architecture digits",
            ));
        }
    }

    fn check_states(&mut self) {
        let mut expected_tpp: Option<(String, u32)> = None;
        let mut merged_cursor: u64 = 0;
        let mut has_paged = false;
        for (name, state) in &self.graph.states {
            if name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "states.<empty>",
                    "non-empty state name",
                    "empty string",
                    "state name must not be empty",
                ));
            }
            self.check_state_decl(name, state);
            if let StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } = state.kind
            {
                has_paged = true;
                if let Some((ref first_name, first_tpp)) = expected_tpp {
                    if tokens_per_page != first_tpp {
                        self.errors.push(Diagnostic::verify(
                            format!("states.{name}.tokens_per_page"),
                            format!("{first_tpp} (matching `{first_name}`)"),
                            tokens_per_page.to_string(),
                            "all Paged states in a StepGraph must share the same tokens_per_page",
                        ));
                    }
                } else if tokens_per_page > 0 {
                    expected_tpp = Some((name.clone(), tokens_per_page));
                }
                if let Some(page_bytes) = bytes_per_token.checked_mul(u64::from(tokens_per_page)) {
                    let aligned_plane = page_bytes
                        .checked_add(PAGE_PLANE_ALIGN_BYTES - 1)
                        .map(|v| (v / PAGE_PLANE_ALIGN_BYTES) * PAGE_PLANE_ALIGN_BYTES);
                    match aligned_plane.and_then(|sz| merged_cursor.checked_add(sz)) {
                        Some(next) => merged_cursor = next,
                        None => self.errors.push(Diagnostic::verify(
                            format!("states.{name}"),
                            "merged paged frame byte size fitting in u64",
                            "overflow",
                            "sum of 128-byte aligned Paged state planes overflows u64",
                        )),
                    }
                }
            }
        }
        if has_paged
            && merged_cursor
                .checked_add(MERGED_FRAME_ALIGN_BYTES - 1)
                .map(|v| (v / MERGED_FRAME_ALIGN_BYTES) * MERGED_FRAME_ALIGN_BYTES)
                .is_none()
        {
            self.errors.push(Diagnostic::verify(
                "states",
                "4096-byte aligned merged paged frame size fitting in u64",
                "overflow",
                "merged paged frame size overflows u64 when aligned to 4096 bytes",
            ));
        }
    }

    fn check_state_decl(&mut self, name: &str, state: &StateDecl) {
        let subject = format!("states.{name}");
        match state.kind {
            StateKind::Paged {
                bytes_per_token,
                tokens_per_page,
            } => {
                if bytes_per_token == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes_per_token"),
                        ">= 1",
                        "0",
                        "paged state bytes_per_token must be positive",
                    ));
                }
                if tokens_per_page == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.tokens_per_page"),
                        ">= 1",
                        "0",
                        "paged state tokens_per_page must be positive",
                    ));
                }
                if bytes_per_token
                    .checked_mul(u64::from(tokens_per_page))
                    .is_none()
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes_per_page"),
                        "fits in u64",
                        "overflow",
                        "paged state bytes_per_token * tokens_per_page overflows u64",
                    ));
                }
            }
            StateKind::PerSeq { bytes_per_seq } => {
                if bytes_per_seq == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes_per_seq"),
                        ">= 1",
                        "0",
                        "per-sequence state bytes_per_seq must be positive",
                    ));
                }
            }
            StateKind::Fixed { bytes } => {
                if bytes == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.bytes"),
                        ">= 1",
                        "0",
                        "fixed state bytes must be positive",
                    ));
                }
            }
        }

        if let Some(ref shard) = state.shard {
            match shard {
                StateShardDecl::ByPosition { group } => {
                    if !self.graph.topology.groups.contains_key(group) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.shard"),
                            "declared topology group",
                            group,
                            "state ByPosition shard references undeclared topology group",
                        ));
                    } else {
                        self.used_topology_groups.insert(group.clone());
                    }
                }
                StateShardDecl::ByHeads { group, segments } => {
                    match self.graph.topology.groups.get(group) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.shard"),
                                "declared topology group",
                                group,
                                "state ByHeads shard references undeclared topology group",
                            ));
                        }
                        Some(&world_size) => {
                            self.used_topology_groups.insert(group.clone());
                            if world_size > 0
                                && (*segments == 0 || !segments.is_multiple_of(world_size))
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.shard.segments"),
                                    format!("positive multiple of group `{group}` size {world_size}"),
                                    segments.to_string(),
                                    "ByHeads segment count must be evenly divisible by topology group size",
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    fn check_buffers(&mut self) {
        for (name, decl) in &self.graph.buffers {
            if name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "buffers.<empty>",
                    "non-empty buffer name",
                    "empty string",
                    "buffer name must not be empty",
                ));
            }
            let subject = format!("buffers.{name}");
            if !decl.size_bytes.is_const() {
                self.buffer_has_vars.insert(name.clone());
            }
            if let Some(bound) = self.check_expr(&format!("{subject}.size_bytes"), &decl.size_bytes)
            {
                let min_elem_bytes = decl.dtype.bytes_for_elements(1).unwrap_or(1);
                if bound == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.size_bytes"),
                        ">= 1 byte",
                        "0",
                        "buffer maximum byte size must be at least 1",
                    ));
                } else if bound < min_elem_bytes {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.size_bytes"),
                        format!(">= {min_elem_bytes} bytes for {:?}", decl.dtype),
                        format!("{bound} bytes"),
                        "buffer maximum byte size is smaller than one element of its dtype",
                    ));
                }
                self.buffer_max_bytes.insert(name.clone(), bound);
            }

            match &decl.kind {
                BufferKind::Input { fill: Some(role) } => match role {
                    InputRole::PageTable { state } => match self.graph.states.get(state) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "declared paged state name",
                                state,
                                "buffer input role references undeclared state",
                            ));
                        }
                        Some(st) if !matches!(st.kind, StateKind::Paged { .. }) => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "StateKind::Paged",
                                format!("{:?}", st.kind),
                                "PageTable input role must reference a Paged state",
                            ));
                        }
                        Some(_) => {}
                    },
                    InputRole::SlotIds { state } => match self.graph.states.get(state) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "declared per-sequence state name",
                                state,
                                "buffer input role references undeclared state",
                            ));
                        }
                        Some(st) if !matches!(st.kind, StateKind::PerSeq { .. }) => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.fill"),
                                "StateKind::PerSeq",
                                format!("{:?}", st.kind),
                                "SlotIds input role must reference a PerSeq state",
                            ));
                        }
                        Some(_) => {}
                    },
                    _ => {}
                },
                BufferKind::Weight { bind } => {
                    let mut size_vars = BTreeSet::new();
                    decl.size_bytes.collect_vars(&mut size_vars);
                    if !size_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            "constant load-time byte size",
                            format!("depends on vars {size_vars:?}"),
                            "Weight and Source buffer size_bytes must be constant",
                        ));
                    }
                    if let Some(wb) = bind {
                        self.check_weight_bind(&format!("{subject}.bind"), wb);
                    }
                }
                BufferKind::Source { bind } => {
                    let mut size_vars = BTreeSet::new();
                    decl.size_bytes.collect_vars(&mut size_vars);
                    if !size_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            "constant load-time byte size",
                            format!("depends on vars {size_vars:?}"),
                            "Weight and Source buffer size_bytes must be constant",
                        ));
                    }
                    self.check_weight_bind(&format!("{subject}.bind"), bind);
                }
                BufferKind::Peer { group } => {
                    if decl.dtype != crate::ir::DType::U64 {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.dtype"),
                            "DType::U64",
                            format!("{:?}", decl.dtype),
                            "peer base-address table buffer must have dtype U64",
                        ));
                    }
                    let mut size_vars = BTreeSet::new();
                    decl.size_bytes.collect_vars(&mut size_vars);
                    if !size_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.size_bytes"),
                            "constant 8 * group_size bytes",
                            format!("depends on vars {size_vars:?}"),
                            "peer base-address table buffer size must be constant",
                        ));
                    }
                    match self.graph.topology.groups.get(group) {
                        None => {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.group"),
                                "declared topology group",
                                group,
                                "peer buffer references undeclared topology group",
                            ));
                        }
                        Some(&group_size) => {
                            self.used_topology_groups.insert(group.clone());
                            let expected_bytes = u64::from(group_size).saturating_mul(8);
                            if let Some(&actual_bytes) = self.buffer_max_bytes.get(name)
                                && actual_bytes != expected_bytes
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.size_bytes"),
                                    format!("{expected_bytes} bytes (8 * group `{group}` size {group_size})"),
                                    format!("{actual_bytes} bytes"),
                                    "peer base-address table buffer size must equal 8 * group_size",
                                ));
                            }
                        }
                    }
                }
                BufferKind::Input { fill: None }
                | BufferKind::Output { .. }
                | BufferKind::InOut
                | BufferKind::Workspace
                | BufferKind::Carry => {}
            }
        }
    }

    fn check_weight_bind(&mut self, subject: &str, bind: &WeightBind) {
        match bind {
            WeightBind::Tensor { source_name, shard } => {
                if source_name.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "non-empty checkpoint tensor name",
                        "empty string",
                        "weight tensor source_name must not be empty",
                    ));
                }
                if let Some(s) = shard {
                    if !self.graph.topology.groups.contains_key(&s.group) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.shard.group"),
                            "declared topology group",
                            &s.group,
                            "weight shard references undeclared topology group",
                        ));
                    } else {
                        self.used_topology_groups.insert(s.group.clone());
                    }
                }
            }
            WeightBind::Concat { sources, .. } => {
                if sources.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "at least 1 source in Concat",
                        "0 sources",
                        "Concat weight binding must list at least one source",
                    ));
                }
                for (i, src) in sources.iter().enumerate() {
                    self.check_weight_bind(&format!("{subject}.concat[{i}]"), src);
                }
            }
            WeightBind::Interleave {
                sources,
                group_size,
            } => {
                if sources.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "at least 1 source in Interleave",
                        "0 sources",
                        "Interleave weight binding must list at least one source",
                    ));
                }
                if *group_size == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.group_size"),
                        ">= 1",
                        "0",
                        "Interleave group_size must be positive",
                    ));
                }
                for (i, src) in sources.iter().enumerate() {
                    self.check_weight_bind(&format!("{subject}.interleave[{i}]"), src);
                }
            }
            WeightBind::ByGroup { group, per_rank } => {
                match self.graph.topology.groups.get(group) {
                    None => {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.group"),
                            "declared topology group",
                            group,
                            "ByGroup weight binding references undeclared topology group",
                        ));
                    }
                    Some(&expected_ranks) => {
                        self.used_topology_groups.insert(group.clone());
                        if per_rank.len() != expected_ranks as usize {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.per_rank"),
                                format!("{expected_ranks} bindings for group `{group}`"),
                                per_rank.len().to_string(),
                                "ByGroup per_rank length must match topology group size",
                            ));
                        }
                    }
                }
                for (i, src) in per_rank.iter().enumerate() {
                    self.check_weight_bind(&format!("{subject}.per_rank[{i}]"), src);
                }
            }
        }
    }

    fn check_ops(&mut self) {
        for (op_name, op) in &self.graph.ops {
            if op_name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "ops.<empty>",
                    "non-empty op name",
                    "empty string",
                    "op name must not be empty",
                ));
            }
            self.check_op_decl(op_name, op);
        }
    }

    fn check_op_decl(&mut self, op_name: &str, op: &OpDecl) {
        let subject = format!("ops.{op_name}");
        let mut param_map: BTreeMap<&str, &OpParam> = BTreeMap::new();
        for param in &op.params {
            if param.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.params"),
                    "non-empty param name",
                    "empty string",
                    "op parameter name must not be empty",
                ));
                continue;
            }
            if param_map.insert(param.name.as_str(), param).is_some() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.params.{}", param.name),
                    "unique parameter name",
                    &param.name,
                    "duplicate op parameter name",
                ));
            }
            if let ParamKind::Scalar { dtype } = param.kind {
                if param.access != ParamAccess::In {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.params.{}", param.name),
                        "ParamAccess::In",
                        format!("{:?}", param.access),
                        "scalar op parameters must be read-only (In)",
                    ));
                }
                if dtype.max_int_value().is_none() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.params.{}.dtype", param.name),
                        "byte-addressable integer dtype (U8/U16/U32/U64/I8/I32/I64)",
                        format!("{dtype:?}"),
                        "scalar op parameters bound by ScalarExpr must have an integer dtype",
                    ));
                }
            }
        }

        let mut op_vars: BTreeSet<String> = BTreeSet::new();
        let mut scratch_bounds: BTreeMap<&str, u64> = BTreeMap::new();
        for (scratch_name, scratch) in &op.implementation.scratch {
            if scratch_name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.scratch.<empty>"),
                    "non-empty scratch name",
                    "empty string",
                    "op scratch name must not be empty",
                ));
            }
            let s_subj = format!("{subject}.scratch.{scratch_name}");
            scratch.size_bytes.collect_vars(&mut op_vars);
            if let Some(bound) =
                self.check_expr(&format!("{s_subj}.size_bytes"), &scratch.size_bytes)
            {
                if bound == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{s_subj}.size_bytes"),
                        ">= 1 byte",
                        "0",
                        "op scratch size must be at least 1 byte",
                    ));
                }
                scratch_bounds.insert(scratch_name.as_str(), bound);
            }
        }

        if op.implementation.launches.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.launches"),
                "at least 1 launch",
                "0 launches",
                "op implementation must contain at least one launch",
            ));
        }

        let mut is_collective = false;
        let mut used_scratches: BTreeSet<String> = BTreeSet::new();
        let mut used_params: BTreeSet<String> = BTreeSet::new();
        let mut per_launch_params: Vec<BTreeSet<String>> =
            Vec::with_capacity(op.implementation.launches.len());
        let mut param_max_offsets: BTreeMap<String, u64> = BTreeMap::new();
        let mut param_launch_offsets: BTreeMap<String, Option<BTreeSet<u64>>> = BTreeMap::new();
        for (idx, launch) in op.implementation.launches.iter().enumerate() {
            let l_subj = format!("{subject}.launches[{idx}]");
            let mut launch_params = BTreeSet::new();
            if self.check_launch_decl(
                &l_subj,
                launch,
                &param_map,
                &op.implementation.scratch,
                &scratch_bounds,
                &mut op_vars,
                &mut used_scratches,
                &mut launch_params,
                &mut param_max_offsets,
                &mut param_launch_offsets,
            ) {
                is_collective = true;
            }
            used_params.extend(launch_params.iter().cloned());
            per_launch_params.push(launch_params);
        }
        for scratch_name in op.implementation.scratch.keys() {
            if !used_scratches.contains(scratch_name) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.scratch.{scratch_name}"),
                    "referenced by at least one launch in this op",
                    "unused",
                    "declared op-private scratch buffer is never used",
                ));
            }
        }
        if !op.implementation.launches.is_empty() {
            for param in &op.params {
                if !param.name.is_empty() && !used_params.contains(&param.name) {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.params.{}", param.name),
                        "referenced by at least one launch in this op",
                        "unused",
                        "declared op parameter is never bound by any launch",
                    ));
                }
            }
            // If all launches are when-guarded, every distinct when tile must bind every Out/InOut param
            // so no active runtime shape interval can silently skip writing declared output resources.
            let all_guarded = op.implementation.launches.iter().all(|l| l.when.is_some());
            if all_guarded {
                let mut tile_groups: Vec<((u64, u64), BTreeSet<String>)> = Vec::new();
                for (launch, l_params) in op
                    .implementation
                    .launches
                    .iter()
                    .zip(per_launch_params.iter())
                {
                    if let Some(ref w) = launch.when {
                        let iv = (w.min, w.max);
                        if let Some((last_iv, last_set)) = tile_groups.last_mut()
                            && *last_iv == iv
                        {
                            last_set.extend(l_params.iter().cloned());
                        } else {
                            tile_groups.push((iv, l_params.clone()));
                        }
                    }
                }
                for ((min, max), tile_params) in tile_groups {
                    for param in &op.params {
                        if !param.name.is_empty()
                            && param.access.is_write()
                            && !tile_params.contains(&param.name)
                        {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.when({min}..={max}).params.{}", param.name),
                                "Out/InOut parameter bound by at least one launch in tile",
                                "missing",
                                "when-dispatch tile does not bind declared writable op parameter",
                            ));
                        }
                    }
                }
            }
        }
        self.op_is_collective
            .insert(op_name.to_owned(), is_collective);
        self.op_uses_vars.insert(op_name.to_owned(), op_vars);
        self.op_param_max_offsets
            .insert(op_name.to_owned(), param_max_offsets);
        self.op_param_launch_offsets
            .insert(op_name.to_owned(), param_launch_offsets);

        self.check_when_coverage(&subject, &op.implementation.launches);
    }

    /// Validates a single launch and returns `true` if it invokes a cross-GPU collective.
    #[allow(clippy::too_many_arguments)]
    fn check_launch_decl(
        &mut self,
        subject: &str,
        launch: &LaunchDecl,
        param_map: &BTreeMap<&str, &OpParam>,
        scratches: &BTreeMap<String, ScratchDecl>,
        scratch_bounds: &BTreeMap<&str, u64>,
        op_vars: &mut BTreeSet<String>,
        used_scratches: &mut BTreeSet<String>,
        launch_params: &mut BTreeSet<String>,
        param_max_offsets: &mut BTreeMap<String, u64>,
        param_launch_offsets: &mut BTreeMap<String, Option<BTreeSet<u64>>>,
    ) -> bool {
        let mut is_collective = false;
        let mut kernel_sm_arch: Option<(u32, &str)> = None;
        match &launch.target {
            LaunchTarget::Kernel { module, entry } => {
                match self.graph.modules.get(module) {
                    None => {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.target.module"),
                            "declared module name",
                            module,
                            "launch references undeclared module",
                        ));
                    }
                    Some(mod_decl) => {
                        self.used_modules.insert(module.clone());
                        if let Some((arch, _)) = parse_target_sm(&mod_decl.target_sm) {
                            kernel_sm_arch = Some((arch, mod_decl.target_sm.as_str()));
                        }
                    }
                }
                if entry.is_empty() {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.target.entry"),
                        "non-empty kernel entry symbol",
                        "empty string",
                        "kernel launch entry symbol must not be empty",
                    ));
                }
            }
            LaunchTarget::Extern(ext) => {
                if let Some(group) = ext.collective_group() {
                    is_collective = true;
                    if !self.graph.topology.groups.contains_key(group) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.target.extern"),
                            "declared topology group",
                            group,
                            "collective extern launch references undeclared topology group",
                        ));
                    } else {
                        self.used_topology_groups.insert(group.to_owned());
                    }
                }
            }
        }

        if is_collective && launch.when.is_some() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.when"),
                "unconditional launch (when = None) for cross-GPU collective",
                format!("{:?}", launch.when),
                "cross-GPU collective launches must execute unconditionally without host-side when predicates",
            ));
        }

        let mut var_mins: BTreeMap<String, u64> = BTreeMap::new();
        if let Some(ref when) = launch.when
            && when.min >= 1
            && when.min <= when.max
        {
            var_mins.insert(when.var.clone(), when.min);
        }

        for (dim_idx, expr) in launch.grid.iter().enumerate() {
            expr.collect_vars(op_vars);
            if let Some(bound) = self.check_expr(&format!("{subject}.grid[{dim_idx}]"), expr) {
                let max_grid = if dim_idx == 0 {
                    MAX_GRID_DIM_X
                } else {
                    MAX_GRID_DIM_YZ
                };
                if bound == 0 {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.grid[{dim_idx}]"),
                        "max bound >= 1",
                        "0",
                        "CUDA launch grid dimension upper bound must be positive",
                    ));
                } else {
                    if bound > max_grid {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.grid[{dim_idx}]"),
                            format!("<= {max_grid}"),
                            bound.to_string(),
                            "CUDA launch grid dimension exceeds hardware limit",
                        ));
                    }
                    if matches!(expr.min_bound(&self.graph.vars, &var_mins), Ok(0)) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.grid[{dim_idx}]"),
                            "runtime minimum >= 1",
                            "0",
                            "CUDA launch grid dimension can evaluate to 0 at runtime",
                        ));
                    }
                }
            }
        }

        let block_threads = u64::from(launch.block[0])
            .saturating_mul(u64::from(launch.block[1]))
            .saturating_mul(u64::from(launch.block[2]));
        if launch.block.contains(&0)
            || block_threads > MAX_THREADS_PER_BLOCK
            || launch.block[2] > MAX_BLOCK_DIM_Z
        {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.block"),
                format!(
                    "non-zero dims with product <= {MAX_THREADS_PER_BLOCK} and block[2] <= {MAX_BLOCK_DIM_Z}"
                ),
                format!("{:?} (product={block_threads})", launch.block),
                "invalid CUDA thread block dimensions",
            ));
        }

        launch.shared_mem.collect_vars(op_vars);
        let _ = self.check_expr(&format!("{subject}.shared_mem"), &launch.shared_mem);

        if let Some(cluster) = launch.cluster {
            let cluster_size = u64::from(cluster[0])
                .saturating_mul(u64::from(cluster[1]))
                .saturating_mul(u64::from(cluster[2]));
            if cluster.contains(&0) || cluster_size > MAX_CLUSTER_SIZE {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.cluster"),
                    format!("all cluster dims >= 1 with product <= {MAX_CLUSTER_SIZE}"),
                    format!("{cluster:?} (product={cluster_size})"),
                    "invalid CUDA thread-block cluster dimensions",
                ));
            } else {
                for (dim_idx, (&cdim, grid_expr)) in
                    cluster.iter().zip(launch.grid.iter()).enumerate()
                {
                    let c = u64::from(cdim);
                    if let Ok(max_g) = grid_expr.max_bound(&self.graph.vars)
                        && max_g > 0
                    {
                        if grid_expr.is_const() && !max_g.is_multiple_of(c) {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.grid[{dim_idx}]"),
                                format!("multiple of cluster[{dim_idx}] ({c})"),
                                max_g.to_string(),
                                "constant CUDA grid dimension must be a multiple of cluster dimension",
                            ));
                        } else if max_g < c {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.grid[{dim_idx}]"),
                                format!(">= cluster[{dim_idx}] ({c})"),
                                max_g.to_string(),
                                "CUDA grid dimension upper bound is smaller than cluster dimension",
                            ));
                        }
                    }
                }
            }
        }

        if let Some((arch, sm_tag)) = kernel_sm_arch
            && arch < 90
        {
            if launch.cluster.is_some() {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.cluster"),
                    "sm_90 or newer for thread-block clusters",
                    sm_tag,
                    "thread-block clusters require sm_90 or newer",
                ));
            }
            if launch.pdl {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.pdl"),
                    "sm_90 or newer for programmatic dependent launch (PDL)",
                    sm_tag,
                    "programmatic dependent launch (PDL) requires sm_90 or newer",
                ));
            }
            if launch_args_have_tensormap(&launch.args) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.args"),
                    "sm_90 or newer for TMA TensorMap descriptors",
                    sm_tag,
                    "TMA tensor map descriptors require sm_90 or newer",
                ));
            }
        }

        if let Some(ref when) = launch.when {
            self.used_vars.insert(when.var.clone());
            op_vars.insert(when.var.clone());
            match self.graph.vars.get(&when.var) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.when.var"),
                        "declared var name",
                        &when.var,
                        "when predicate references undeclared var",
                    ));
                }
                Some(var_decl) => {
                    if when.min == 0 || when.min > when.max || when.max > var_decl.max {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.when"),
                            format!("1 <= min <= max <= {}", var_decl.max),
                            format!("min={}, max={}", when.min, when.max),
                            "when range is out of bounds or inverted",
                        ));
                    }
                }
            }
        }

        for (arg_idx, arg) in launch.args.iter().enumerate() {
            self.check_launch_arg(
                &format!("{subject}.args[{arg_idx}]"),
                arg,
                param_map,
                scratches,
                scratch_bounds,
                op_vars,
                used_scratches,
                launch_params,
                param_max_offsets,
                param_launch_offsets,
            );
        }

        if let LaunchTarget::Extern(ExternOp::CublasLtGemm { accumulate, .. }) = launch.target {
            self.check_cublaslt_gemm_launch(
                subject,
                accumulate,
                &launch.args,
                param_map,
                scratches,
                &var_mins,
            );
        }

        is_collective
    }

    fn check_cublaslt_gemm_launch(
        &mut self,
        subject: &str,
        accumulate: bool,
        args: &[LaunchArg],
        param_map: &BTreeMap<&str, &OpParam>,
        scratches: &BTreeMap<String, ScratchDecl>,
        var_mins: &BTreeMap<String, u64>,
    ) {
        if args.len() != 6 {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.args"),
                "6 arguments [A, B, D, m, n, k] for ExternOp::CublasLtGemm",
                format!("{} arguments", args.len()),
                "ExternOp::CublasLtGemm requires exactly 6 launch arguments [A, B, D, m, n, k]",
            ));
            return;
        }

        let matrix_labels = ["A", "B", "D"];
        let mut matrix_dtypes: [Option<DType>; 3] = [None, None, None];
        for (idx, label) in matrix_labels.iter().enumerate() {
            let a_subj = format!("{subject}.args[{idx}]({label})");
            match &args[idx] {
                LaunchArg::Param { name, .. } => {
                    if let Some(param) = param_map.get(name.as_str()) {
                        match param.kind {
                            ParamKind::Buffer { dtype } => {
                                if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                                    self.errors.push(Diagnostic::verify(
                                        format!("{a_subj}.dtype"),
                                        "F32, F16, or BF16",
                                        format!("{dtype:?}"),
                                        "CublasLtGemm matrix buffer must be F32, F16, or BF16",
                                    ));
                                } else {
                                    matrix_dtypes[idx] = Some(dtype);
                                }
                                if idx < 2 && !param.access.is_read() {
                                    self.errors.push(Diagnostic::verify(
                                        format!("{a_subj}.access"),
                                        "readable (In or InOut)",
                                        format!("{:?}", param.access),
                                        "CublasLtGemm input matrix parameter must be readable",
                                    ));
                                }
                                if idx == 2 {
                                    if accumulate && param.access != ParamAccess::InOut {
                                        self.errors.push(Diagnostic::verify(
                                            format!("{a_subj}.access"),
                                            "ParamAccess::InOut when accumulate = true",
                                            format!("{:?}", param.access),
                                            "CublasLtGemm with accumulate = true requires D parameter to be InOut",
                                        ));
                                    } else if !param.access.is_write() {
                                        self.errors.push(Diagnostic::verify(
                                            format!("{a_subj}.access"),
                                            "writable (Out or InOut)",
                                            format!("{:?}", param.access),
                                            "CublasLtGemm output matrix parameter must be writable",
                                        ));
                                    }
                                }
                            }
                            _ => {
                                self.errors.push(Diagnostic::verify(
                                    a_subj,
                                    "Buffer parameter or Scratch",
                                    format!("{:?}", param.kind),
                                    "CublasLtGemm matrix argument must reference a Buffer parameter",
                                ));
                            }
                        }
                    }
                }
                LaunchArg::Scratch { name, .. } => {
                    if let Some(scratch) = scratches.get(name) {
                        if !matches!(scratch.dtype, DType::F32 | DType::F16 | DType::BF16) {
                            self.errors.push(Diagnostic::verify(
                                format!("{a_subj}.dtype"),
                                "F32, F16, or BF16",
                                format!("{:?}", scratch.dtype),
                                "CublasLtGemm scratch matrix must be F32, F16, or BF16",
                            ));
                        } else {
                            matrix_dtypes[idx] = Some(scratch.dtype);
                        }
                    }
                }
                other => {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        "Buffer Param or Scratch",
                        format!("{other:?}"),
                        "CublasLtGemm matrix argument must be a Buffer Param or Scratch",
                    ));
                }
            }
        }

        if let (Some(dt_a), Some(dt_b)) = (matrix_dtypes[0], matrix_dtypes[1])
            && dt_a != dt_b
        {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.args[0,1]"),
                format!("matching A and B dtypes ({dt_a:?})"),
                format!("A={dt_a:?}, B={dt_b:?}"),
                "CublasLtGemm A and B matrices must share the same dtype",
            ));
        }
        if let (Some(dt_a), Some(dt_d)) = (matrix_dtypes[0], matrix_dtypes[2])
            && dt_d != dt_a
            && dt_d != DType::F32
        {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.args[2](D).dtype"),
                format!("{dt_a:?} or F32"),
                format!("{dt_d:?}"),
                "CublasLtGemm output matrix D dtype must match A/B or be F32",
            ));
        }

        for (dim_offset, dim_label) in [(3usize, "m"), (4usize, "n"), (5usize, "k")] {
            let d_subj = format!("{subject}.args[{dim_offset}]({dim_label})");
            match &args[dim_offset] {
                LaunchArg::Scalar { expr, dtype } => {
                    if dtype.max_int_value().is_none() {
                        self.errors.push(Diagnostic::verify(
                            format!("{d_subj}.dtype"),
                            "integer scalar dtype",
                            format!("{dtype:?}"),
                            "CublasLtGemm dimension argument must have an integer dtype",
                        ));
                    }
                    if matches!(expr.min_bound(&self.graph.vars, var_mins), Ok(0)) {
                        self.errors.push(Diagnostic::verify(
                            d_subj,
                            "runtime minimum >= 1",
                            "0",
                            "CublasLtGemm dimension can evaluate to 0 at runtime",
                        ));
                    }
                }
                LaunchArg::Param { name, .. } => {
                    if let Some(param) = param_map.get(name.as_str()) {
                        match param.kind {
                            ParamKind::Scalar { dtype } if dtype.max_int_value().is_some() => {}
                            _ => {
                                self.errors.push(Diagnostic::verify(
                                    d_subj,
                                    "integer Scalar op parameter",
                                    format!("{:?}", param.kind),
                                    "CublasLtGemm dimension parameter must be an integer scalar",
                                ));
                            }
                        }
                    }
                }
                other => {
                    self.errors.push(Diagnostic::verify(
                        d_subj,
                        "integer Scalar or Scalar Param",
                        format!("{other:?}"),
                        "CublasLtGemm dimension argument must be an integer scalar",
                    ));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_launch_arg(
        &mut self,
        subject: &str,
        arg: &LaunchArg,
        param_map: &BTreeMap<&str, &OpParam>,
        scratches: &BTreeMap<String, ScratchDecl>,
        scratch_bounds: &BTreeMap<&str, u64>,
        op_vars: &mut BTreeSet<String>,
        used_scratches: &mut BTreeSet<String>,
        launch_params: &mut BTreeSet<String>,
        param_max_offsets: &mut BTreeMap<String, u64>,
        param_launch_offsets: &mut BTreeMap<String, Option<BTreeSet<u64>>>,
    ) {
        match arg {
            LaunchArg::Param { name, byte_offset } => {
                byte_offset.collect_vars(op_vars);
                let off_max = self.check_expr(&format!("{subject}.byte_offset"), byte_offset);
                match param_map.get(name.as_str()) {
                    None => {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            "declared op parameter name",
                            name,
                            "launch argument references undeclared op parameter",
                        ));
                    }
                    Some(param) => {
                        launch_params.insert(name.clone());
                        let is_offsettable =
                            matches!(param.kind, ParamKind::Buffer { .. } | ParamKind::State);
                        if let Some(off) = off_max {
                            if !is_offsettable && off > 0 {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.byte_offset"),
                                    "0 for Scalar parameter",
                                    format!("{off} bytes on {:?}", param.kind),
                                    "non-zero byte_offset is only valid for Buffer or State op parameters",
                                ));
                            } else if is_offsettable {
                                let entry = param_max_offsets.entry(name.clone()).or_insert(0);
                                if off > *entry {
                                    *entry = off;
                                }
                                if byte_offset.is_const() {
                                    let slot = param_launch_offsets
                                        .entry(name.clone())
                                        .or_insert_with(|| Some(BTreeSet::new()));
                                    if let Some(set) = slot {
                                        set.insert(off);
                                    }
                                } else {
                                    param_launch_offsets.insert(name.clone(), None);
                                }
                            }
                        } else if is_offsettable {
                            param_launch_offsets.insert(name.clone(), None);
                        }
                    }
                }
            }
            LaunchArg::Scratch { name, byte_offset } => {
                byte_offset.collect_vars(op_vars);
                let offset_max = self.check_expr(&format!("{subject}.byte_offset"), byte_offset);
                if !scratches.contains_key(name) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "declared op scratch name",
                        name,
                        "launch argument references undeclared op scratch buffer",
                    ));
                } else {
                    used_scratches.insert(name.clone());
                    if let (Some(off), Some(&cap)) = (offset_max, scratch_bounds.get(name.as_str()))
                        && off >= cap
                    {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.byte_offset"),
                            format!("< {cap} bytes"),
                            format!("{off} bytes"),
                            "scratch byte_offset reaches or exceeds scratch buffer size",
                        ));
                    }
                }
            }
            LaunchArg::Scalar { expr, dtype } => {
                expr.collect_vars(op_vars);
                let bound = self.check_expr(subject, expr);
                if let Some(max_val) = dtype.max_int_value() {
                    if let Some(b) = bound
                        && b > max_val
                    {
                        self.errors.push(Diagnostic::verify(
                            subject,
                            format!("<= {max_val} for {dtype:?}"),
                            b.to_string(),
                            "scalar launch expression upper bound exceeds declared dtype range",
                        ));
                    }
                } else if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                    let bits_mask = if *dtype == DType::F32 {
                        u64::from(u32::MAX)
                    } else {
                        u64::from(u16::MAX)
                    };
                    match expr {
                        ScalarExpr::Const(bits) if *bits <= bits_mask => {}
                        ScalarExpr::Const(bits) => {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                format!("raw IEEE-754 bit pattern <= {bits_mask:#x} for {dtype:?}"),
                                format!("{bits:#x}"),
                                "float constant scalar launch bits exceed dtype width",
                            ));
                        }
                        _ => {
                            self.errors.push(Diagnostic::verify(
                                subject,
                                format!("ScalarExpr::Const raw bits for float dtype {dtype:?}"),
                                format!("{expr:?}"),
                                "float scalar launch arguments must be constant raw IEEE-754 bit patterns",
                            ));
                        }
                    }
                } else {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dtype"),
                        "integer scalar dtype or constant F32/F16/BF16",
                        format!("{dtype:?}"),
                        "unsupported scalar launch argument dtype",
                    ));
                }
            }
            LaunchArg::Pack(pack) => {
                self.check_pack_struct(
                    subject,
                    pack,
                    param_map,
                    scratches,
                    scratch_bounds,
                    op_vars,
                    used_scratches,
                    launch_params,
                    param_max_offsets,
                    param_launch_offsets,
                );
            }
            LaunchArg::TensorMap(tm) => {
                self.check_tensormap_decl(
                    subject,
                    tm,
                    param_map,
                    scratches,
                    scratch_bounds,
                    used_scratches,
                    launch_params,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_pack_struct(
        &mut self,
        subject: &str,
        pack: &PackStruct,
        param_map: &BTreeMap<&str, &OpParam>,
        scratches: &BTreeMap<String, ScratchDecl>,
        scratch_bounds: &BTreeMap<&str, u64>,
        op_vars: &mut BTreeSet<String>,
        used_scratches: &mut BTreeSet<String>,
        launch_params: &mut BTreeSet<String>,
        param_max_offsets: &mut BTreeMap<String, u64>,
        param_launch_offsets: &mut BTreeMap<String, Option<BTreeSet<u64>>>,
    ) {
        if pack.total_bytes == 0 {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.total_bytes"),
                ">= 1 byte",
                "0",
                "packed parameter struct must have positive total_bytes",
            ));
        }

        let mut spans: Vec<(u32, u32, usize)> = Vec::with_capacity(pack.fields.len());
        for (idx, field) in pack.fields.iter().enumerate() {
            let f_subj = format!("{subject}.fields[{idx}]");
            if field.width_bytes == 0 {
                self.errors.push(Diagnostic::verify(
                    format!("{f_subj}.width_bytes"),
                    ">= 1 byte",
                    "0",
                    "packed struct field width must be positive",
                ));
            }
            let end = field.byte_offset.checked_add(field.width_bytes);
            match end {
                Some(end_byte) if end_byte <= pack.total_bytes => {
                    spans.push((field.byte_offset, end_byte, idx));
                }
                _ => {
                    self.errors.push(Diagnostic::verify(
                        f_subj.clone(),
                        format!("byte range within 0..{}", pack.total_bytes),
                        format!("{}..+{}", field.byte_offset, field.width_bytes),
                        "packed struct field exceeds total_bytes",
                    ));
                }
            }
            match field.value.as_ref() {
                LaunchArg::Param { name, .. } => {
                    if let Some(param) = param_map.get(name.as_str()) {
                        match param.kind {
                            ParamKind::Buffer { .. } | ParamKind::State
                                if field.width_bytes != 8 =>
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{f_subj}.width_bytes"),
                                    "8 bytes for 64-bit device pointer",
                                    field.width_bytes.to_string(),
                                    "packed pointer parameter field width must be 8 bytes",
                                ));
                            }
                            ParamKind::Scalar { dtype }
                                if dtype.scalar_bytes() != Some(field.width_bytes) =>
                            {
                                self.errors.push(Diagnostic::verify(
                                    format!("{f_subj}.width_bytes"),
                                    format!("{:?} bytes for {dtype:?}", dtype.scalar_bytes()),
                                    field.width_bytes.to_string(),
                                    "packed scalar parameter field width does not match scalar dtype",
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                LaunchArg::Scratch { .. } if field.width_bytes != 8 => {
                    self.errors.push(Diagnostic::verify(
                        format!("{f_subj}.width_bytes"),
                        "8 bytes for 64-bit scratch pointer",
                        field.width_bytes.to_string(),
                        "packed scratch pointer field width must be 8 bytes",
                    ));
                }
                LaunchArg::Scalar { dtype, .. } => {
                    if !matches!(field.width_bytes, 1 | 2 | 4 | 8) {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.width_bytes"),
                            "1, 2, 4, or 8 bytes for scalar",
                            field.width_bytes.to_string(),
                            "packed scalar expression field width must be 1, 2, 4, or 8 bytes",
                        ));
                    } else if dtype.scalar_bytes() != Some(field.width_bytes) {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.width_bytes"),
                            format!("{:?} bytes for {dtype:?}", dtype.scalar_bytes()),
                            field.width_bytes.to_string(),
                            "packed scalar expression field width does not match scalar dtype",
                        ));
                    }
                }
                LaunchArg::TensorMap(_) => {
                    if field.width_bytes != TMA_DESCRIPTOR_BYTES {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.width_bytes"),
                            format!("{TMA_DESCRIPTOR_BYTES} bytes for CUtensorMap"),
                            field.width_bytes.to_string(),
                            "packed TensorMap field width must be exactly 128 bytes",
                        ));
                    }
                    if !field.byte_offset.is_multiple_of(TMA_DESCRIPTOR_ALIGN) {
                        self.errors.push(Diagnostic::verify(
                            format!("{f_subj}.byte_offset"),
                            format!("multiple of {TMA_DESCRIPTOR_ALIGN} bytes for CUtensorMap"),
                            field.byte_offset.to_string(),
                            "packed TensorMap field byte_offset must be 64-byte aligned",
                        ));
                    }
                }
                LaunchArg::Pack(_) => {
                    self.errors.push(Diagnostic::verify(
                        f_subj.clone(),
                        "flat non-nested LaunchArg",
                        "nested Pack",
                        "nested PackStruct inside PackField is not supported",
                    ));
                }
                _ => {}
            }
            self.check_launch_arg(
                &f_subj,
                &field.value,
                param_map,
                scratches,
                scratch_bounds,
                op_vars,
                used_scratches,
                launch_params,
                param_max_offsets,
                param_launch_offsets,
            );
        }

        spans.sort_unstable();
        for pair in spans.windows(2) {
            let (s0, e0, idx0) = pair[0];
            let (s1, e1, idx1) = pair[1];
            if s1 < e0 {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.fields[{idx0},{idx1}]"),
                    "disjoint byte ranges",
                    format!("[{s0}..{e0}) overlaps [{s1}..{e1})"),
                    "packed parameter struct fields overlap",
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_tensormap_decl(
        &mut self,
        subject: &str,
        tm: &TensorMapDecl,
        param_map: &BTreeMap<&str, &OpParam>,
        scratches: &BTreeMap<String, ScratchDecl>,
        scratch_bounds: &BTreeMap<&str, u64>,
        used_scratches: &mut BTreeSet<String>,
        launch_params: &mut BTreeSet<String>,
    ) {
        let rank = tm.dims.len();
        let mut structurally_valid = true;
        if rank == 0 || rank > TMA_MAX_RANK {
            structurally_valid = false;
            self.errors.push(Diagnostic::verify(
                format!("{subject}.dims"),
                format!("rank in 1..={TMA_MAX_RANK}"),
                rank.to_string(),
                "TMA tensor map rank must be between 1 and 5",
            ));
        }
        if tm.box_dims.len() != rank {
            structurally_valid = false;
            self.errors.push(Diagnostic::verify(
                format!("{subject}.box_dims"),
                format!("{rank} entries matching dims"),
                tm.box_dims.len().to_string(),
                "TMA box_dims length must equal dims length",
            ));
        }
        if rank >= 1 && tm.strides.len() + 1 != rank {
            structurally_valid = false;
            self.errors.push(Diagnostic::verify(
                format!("{subject}.strides"),
                format!("{} outer strides", rank - 1),
                tm.strides.len().to_string(),
                "TMA strides length must equal dims.len() - 1",
            ));
        }

        for (i, &dim) in tm.dims.iter().enumerate() {
            if dim == 0 {
                structurally_valid = false;
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.dims[{i}]"),
                    ">= 1",
                    "0",
                    "TMA global dimension must be positive",
                ));
            } else if dim > TMA_MAX_GLOBAL_DIM {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.dims[{i}]"),
                    format!("<= {TMA_MAX_GLOBAL_DIM}"),
                    dim.to_string(),
                    "TMA global dimension exceeds hardware limit (2^32)",
                ));
            }
            if let Some(&bdim) = tm.box_dims.get(i)
                && (bdim == 0 || bdim > TMA_MAX_BOX_DIM || u64::from(bdim) > dim)
            {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.box_dims[{i}]"),
                    format!(
                        "1..={} (and <= {TMA_MAX_BOX_DIM})",
                        dim.min(u64::from(TMA_MAX_BOX_DIM))
                    ),
                    bdim.to_string(),
                    "TMA box dimension is zero, exceeds 256, or exceeds global dimension",
                ));
            }
        }

        if let Some(&b0) = tm.box_dims.first()
            && b0 > 0
        {
            match u64::from(b0).checked_mul(tm.dtype.element_bits()) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.box_dims[0]"),
                        "innermost box bits fitting in u64",
                        format!("{b0} * {} bits overflow", tm.dtype.element_bits()),
                        "TMA innermost box width overflows u64",
                    ));
                }
                Some(bits) => {
                    if !bits.is_multiple_of(8) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.box_dims[0]"),
                            "byte-aligned innermost box width",
                            format!("{b0} elements ({bits} bits)"),
                            "TMA innermost box dimension must be an integer number of bytes",
                        ));
                    } else {
                        let box0_bytes = bits / 8;
                        let swizzle_max = match tm.swizzle {
                            crate::ir::SwizzleMode::None => None,
                            crate::ir::SwizzleMode::B32 => Some(32u64),
                            crate::ir::SwizzleMode::B64 => Some(64u64),
                            crate::ir::SwizzleMode::B128 => Some(128u64),
                        };
                        if let Some(max_bytes) = swizzle_max
                            && (!box0_bytes.is_multiple_of(TMA_ALIGNMENT_BYTES)
                                || box0_bytes > max_bytes)
                        {
                            self.errors.push(Diagnostic::verify(
                                format!("{subject}.box_dims[0]"),
                                format!(
                                    "16-byte aligned and <= {max_bytes} bytes for swizzle {:?}",
                                    tm.swizzle
                                ),
                                format!("{box0_bytes} bytes"),
                                "TMA innermost box byte width is incompatible with declared swizzle mode",
                            ));
                        }
                    }
                }
            }
        }

        let row0_bytes = tm
            .dims
            .first()
            .and_then(|&d0| tm.dtype.bytes_for_elements(d0));
        if let Some(&d0) = tm.dims.first() {
            match d0.checked_mul(tm.dtype.element_bits()) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.dims[0]"),
                        "innermost row bits fitting in u64",
                        format!("{d0} * {} bits overflow", tm.dtype.element_bits()),
                        "TMA innermost row width overflows u64",
                    ));
                }
                Some(bits) => {
                    if !bits.is_multiple_of(8) {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.dims[0]"),
                            "byte-aligned innermost row",
                            format!("{d0} elements ({bits} bits)"),
                            "TMA innermost row must be an integer number of bytes",
                        ));
                    } else if let Some(r0) = row0_bytes
                        && r0 > 0
                        && !r0.is_multiple_of(TMA_ALIGNMENT_BYTES)
                    {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.dims[0]"),
                            format!("multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                            format!("{r0} bytes"),
                            "TMA innermost row byte width must be 16-byte aligned",
                        ));
                    }
                }
            }
        }

        for (i, &stride) in tm.strides.iter().enumerate() {
            if stride == 0 || !stride.is_multiple_of(TMA_ALIGNMENT_BYTES) {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    format!("positive multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                    stride.to_string(),
                    "TMA global stride must be a positive multiple of 16 bytes",
                ));
            } else if stride > TMA_MAX_GLOBAL_STRIDE {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    format!("<= {TMA_MAX_GLOBAL_STRIDE}"),
                    stride.to_string(),
                    "TMA global stride exceeds hardware 40-bit limit",
                ));
            }
            if let Some(r0) = row0_bytes
                && stride > 0
                && stride < r0
            {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.strides[{i}]"),
                    format!(">= innermost row bytes ({r0})"),
                    stride.to_string(),
                    "TMA outer stride is smaller than innermost row byte width",
                ));
            }
        }

        let footprint = tensormap_footprint_bytes(tm);
        if structurally_valid && footprint.is_none() {
            self.errors.push(Diagnostic::verify(
                format!("{subject}.footprint"),
                "total byte footprint fitting in u64",
                "u64 overflow",
                "TMA tensor map byte footprint overflows u64",
            ));
        }

        match &tm.base {
            TensorMapBase::Param(name) => match param_map.get(name.as_str()) {
                None => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.base"),
                        "declared Buffer op parameter",
                        name,
                        "TMA base references undeclared op parameter",
                    ));
                }
                Some(param) if !matches!(param.kind, ParamKind::Buffer { .. }) => {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.base"),
                        "ParamKind::Buffer",
                        format!("{:?}", param.kind),
                        "TMA tensor map base parameter must be a Buffer parameter",
                    ));
                }
                Some(_) => {
                    launch_params.insert(name.clone());
                }
            },
            TensorMapBase::Scratch(name) => {
                if !scratches.contains_key(name) {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.base"),
                        "declared op scratch",
                        name,
                        "TMA base references undeclared op scratch buffer",
                    ));
                } else {
                    used_scratches.insert(name.clone());
                    if let (Some(fp), Some(&cap)) = (footprint, scratch_bounds.get(name.as_str()))
                        && fp > cap
                    {
                        self.errors.push(Diagnostic::verify(
                            format!("{subject}.footprint"),
                            format!("<= scratch `{name}` size ({cap} bytes)"),
                            format!("{fp} bytes"),
                            "TMA tensor map footprint exceeds scratch buffer capacity",
                        ));
                    }
                }
            }
        }
    }

    fn check_when_coverage(&mut self, op_subject: &str, launches: &[LaunchDecl]) {
        if launches.is_empty() {
            return;
        }
        let guarded_count = launches.iter().filter(|l| l.when.is_some()).count();
        if guarded_count == 0 {
            return;
        }
        if guarded_count != launches.len() {
            self.errors.push(Diagnostic::verify(
                format!("{op_subject}.when"),
                "all launches guarded by `when` or all unconditional",
                format!("{guarded_count}/{} launches guarded", launches.len()),
                "op cannot mix unconditional launches with when-guarded launches",
            ));
            return;
        }

        let mut dispatch_var: Option<&str> = None;
        let mut mixed_vars = false;
        // Consecutive launches sharing an identical `(min, max)` form one multi-launch tile.
        let mut distinct_tiles: Vec<(u64, u64)> = Vec::new();
        let mut seen_tiles: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut prev_interval: Option<(u64, u64)> = None;

        for launch in launches {
            let Some(ref when) = launch.when else {
                continue;
            };
            match dispatch_var {
                None => dispatch_var = Some(when.var.as_str()),
                Some(v) if v != when.var.as_str() => {
                    mixed_vars = true;
                }
                Some(_) => {}
            }
            if when.min >= 1 && when.min <= when.max {
                let iv = (when.min, when.max);
                if prev_interval == Some(iv) {
                    continue;
                }
                if !seen_tiles.insert(iv) {
                    self.errors.push(Diagnostic::verify(
                        format!("{op_subject}.when({})", when.var),
                        "contiguous launch groups per when interval",
                        format!("repeated non-contiguous interval {}..={}", iv.0, iv.1),
                        "launches sharing the same when interval must be grouped contiguously",
                    ));
                } else {
                    distinct_tiles.push(iv);
                }
                prev_interval = Some(iv);
            }
        }

        if mixed_vars {
            self.errors.push(Diagnostic::verify(
                format!("{op_subject}.when"),
                "single uniform dispatch var across all launches",
                "multiple distinct when.var names",
                "all when-guarded launches in an op must dispatch on the same var",
            ));
            return;
        }

        let Some(var_name) = dispatch_var else {
            return;
        };
        let Some(var_decl) = self.graph.vars.get(var_name) else {
            return;
        };
        if var_decl.max == 0 || distinct_tiles.is_empty() {
            return;
        }

        distinct_tiles.sort_unstable();
        let mut covered_end = 0u64;
        for (min, max) in distinct_tiles {
            if covered_end < u64::MAX && min > covered_end + 1 {
                self.errors.push(Diagnostic::verify(
                    format!("{op_subject}.when({var_name})"),
                    format!("seamless coverage of 1..={}", var_decl.max),
                    format!("uncovered gap {}..={}", covered_end + 1, min - 1),
                    "op when-dispatch intervals leave an uncovered shape gap",
                ));
            } else if min <= covered_end {
                self.errors.push(Diagnostic::verify(
                    format!("{op_subject}.when({var_name})"),
                    "disjoint non-overlapping when intervals",
                    format!("overlap at {}..={}", min, covered_end.min(max)),
                    "op when-dispatch intervals overlap ambiguously",
                ));
            }
            if max > covered_end {
                covered_end = max;
            }
        }
        if covered_end < var_decl.max {
            self.errors.push(Diagnostic::verify(
                format!("{op_subject}.when({var_name})"),
                format!("seamless coverage through {}", var_decl.max),
                format!("uncovered tail {}..={}", covered_end + 1, var_decl.max),
                "op when-dispatch intervals do not reach var.max",
            ));
        }
    }

    fn check_programs(&mut self) {
        if self.graph.programs.is_empty() {
            self.errors.push(Diagnostic::verify(
                "programs",
                "at least 1 declared program",
                "0 programs",
                "StepGraph must declare at least one program",
            ));
            return;
        }
        for (prog_name, prog) in &self.graph.programs {
            if prog_name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    "programs.<empty>",
                    "non-empty program name",
                    "empty string",
                    "program name must not be empty",
                ));
            }
            self.check_program_decl(prog_name, prog);
        }
    }

    fn check_program_decl(&mut self, prog_name: &str, prog: &ProgramDecl) {
        let p_subj = format!("programs.{prog_name}");
        if prog.calls.is_empty() {
            self.errors.push(Diagnostic::verify(
                format!("{p_subj}.calls"),
                "at least 1 call",
                "0 calls",
                "program must contain at least one call",
            ));
        }
        if let ProgramKind::Step {
            batch_role:
                Some(BatchRole {
                    tokens_var,
                    seqs_var,
                }),
            ..
        } = &prog.kind
        {
            self.used_vars.insert(tokens_var.clone());
            if !self.graph.vars.contains_key(tokens_var) {
                self.errors.push(Diagnostic::verify(
                    format!("{p_subj}.batch_role.tokens_var"),
                    "declared var name",
                    tokens_var,
                    "program batch_role tokens_var references undeclared var",
                ));
            }
            if let Some(sv) = seqs_var {
                self.used_vars.insert(sv.clone());
                if !self.graph.vars.contains_key(sv) {
                    self.errors.push(Diagnostic::verify(
                        format!("{p_subj}.batch_role.seqs_var"),
                        "declared var name",
                        sv,
                        "program batch_role seqs_var references undeclared var",
                    ));
                }
            }
        }

        // Buffers written so far in serial program order (for read-before-write in Step programs).
        let mut written_buffers: BTreeSet<String> = BTreeSet::new();
        // Per-call resource accesses for vector-clock race detection.
        let mut call_accesses: Vec<CallAccessSummary> = Vec::with_capacity(prog.calls.len());
        // Vector clocks: vc[i] maps lane_id -> 1-based call index of latest happens-before event.
        let mut clocks: Vec<BTreeMap<u32, usize>> = Vec::with_capacity(prog.calls.len());
        let mut last_on_lane: BTreeMap<u32, usize> = BTreeMap::new();

        for (call_idx, call) in prog.calls.iter().enumerate() {
            let c_subj = format!("{p_subj}.calls[{call_idx}]");
            let mut summary = CallAccessSummary {
                op: call.op.clone(),
                lane: call.lane,
                resources: Vec::new(),
            };

            // Build vector clock from same-lane predecessor and explicit `after` edges.
            let mut vc: BTreeMap<u32, usize> = BTreeMap::new();
            if let Some(&prev_idx) = last_on_lane.get(&call.lane) {
                merge_clock(&mut vc, &clocks[prev_idx]);
            }
            for &dep in &call.after {
                if dep >= call_idx {
                    self.errors.push(Diagnostic::verify(
                        format!("{c_subj}.after"),
                        format!("call index < {call_idx}"),
                        dep.to_string(),
                        "call `after` dependency must reference an earlier call index",
                    ));
                } else {
                    merge_clock(&mut vc, &clocks[dep]);
                }
            }
            vc.insert(call.lane, call_idx + 1);
            clocks.push(vc);
            last_on_lane.insert(call.lane, call_idx);

            let Some(op_decl) = self.graph.ops.get(&call.op) else {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.op"),
                    "declared op name",
                    &call.op,
                    "call references undeclared op",
                ));
                call_accesses.push(summary);
                continue;
            };
            self.used_ops.insert(call.op.clone());

            let is_collective = self
                .op_is_collective
                .get(&call.op)
                .copied()
                .unwrap_or(false);
            if is_collective && call.lane != 0 {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.lane"),
                    "lane 0 for cross-GPU collectives",
                    format!("lane {}", call.lane),
                    "all cross-GPU collective ops must execute on lane 0",
                ));
            }

            let is_load_time = matches!(prog.kind, ProgramKind::Derive | ProgramKind::Once);
            if is_collective && is_load_time {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.op"),
                    "cross-GPU collectives only in ProgramKind::Step",
                    format!("collective op `{}` in {:?}", call.op, prog.kind),
                    "cross-GPU collective ops are not available in load-time Derive/Once programs",
                ));
            }
            if is_load_time
                && let Some(op_vars) = self.op_uses_vars.get(&call.op)
                && !op_vars.is_empty()
            {
                self.errors.push(Diagnostic::verify(
                    format!("{c_subj}.op"),
                    "no runtime step vars in load-time Derive/Once program",
                    format!("op `{}` references vars {op_vars:?}", call.op),
                    "load-time Derive and Once programs cannot depend on runtime step vars",
                ));
            }

            let mut expected_params: BTreeSet<&str> = BTreeSet::new();
            let mut param_bound_buf_bounds: BTreeMap<&str, (String, bool, u64, u64)> =
                BTreeMap::new();
            let mut param_bound_state_bounds: BTreeMap<&str, (String, bool, u64, u64)> =
                BTreeMap::new();
            let mut seen_bindings: Vec<CallBinding> = Vec::new();

            for param in &op_decl.params {
                expected_params.insert(param.name.as_str());
                let Some(arg) = call.args.get(&param.name) else {
                    self.errors.push(Diagnostic::verify(
                        format!("{c_subj}.args.{}", param.name),
                        format!("argument for param `{}`", param.name),
                        "missing",
                        "call is missing a required op parameter",
                    ));
                    continue;
                };
                self.check_call_arg(
                    &c_subj,
                    &prog.kind,
                    call,
                    param,
                    arg,
                    &mut written_buffers,
                    &mut summary,
                    &mut param_bound_buf_bounds,
                    &mut param_bound_state_bounds,
                    &mut seen_bindings,
                );
            }

            // Detect intra-call write aliasing on the same resource: both call-site base
            // offsets (op-interface contract) and effective `call_offset + launch_offset` sets
            // (implementation shifts), plus any dynamic offset, must remain disjoint.
            for i in 0..seen_bindings.len() {
                for j in (i + 1)..seen_bindings.len() {
                    let b_i = &seen_bindings[i];
                    let b_j = &seen_bindings[j];
                    let base_overlap = b_i.base_offset.is_none()
                        || b_j.base_offset.is_none()
                        || b_i.base_offset == b_j.base_offset;
                    let eff_overlap = match (&b_i.effective_offsets, &b_j.effective_offsets) {
                        (Some(s1), Some(s2)) => !s1.is_disjoint(s2),
                        _ => true,
                    };
                    let may_overlap = b_i.resource == b_j.resource && (base_overlap || eff_overlap);
                    if may_overlap && (b_i.access.is_write() || b_j.access.is_write()) {
                        self.errors.push(Diagnostic::verify(
                            format!("{c_subj}.args[{},{}]", b_i.param_name, b_j.param_name),
                            "non-aliasing bindings when writing (use ParamAccess::InOut for in-place)",
                            format!(
                                "{:?} bound as {:?} and {:?}",
                                b_i.resource, b_i.access, b_j.access
                            ),
                            "call aliases the same resource across multiple parameters with write access",
                        ));
                    }
                }
            }

            for arg_name in call.args.keys() {
                if !expected_params.contains(arg_name.as_str()) {
                    self.errors.push(Diagnostic::verify(
                        format!("{c_subj}.args.{arg_name}"),
                        "declared parameter on target op",
                        arg_name,
                        "call supplies unexpected argument not declared on op",
                    ));
                }
            }

            // Call-site TMA footprint checks and CublasLtGemm capacity checks.
            for (l_idx, launch) in op_decl.implementation.launches.iter().enumerate() {
                let l_call_subj = format!("{c_subj} (op `{}` launch[{l_idx}])", call.op);
                self.check_call_tensormap_bounds(
                    &l_call_subj,
                    &launch.args,
                    &param_bound_buf_bounds,
                    &param_bound_state_bounds,
                );
                if matches!(
                    launch.target,
                    LaunchTarget::Extern(ExternOp::CublasLtGemm { .. })
                ) {
                    self.check_call_cublaslt_bounds(
                        &l_call_subj,
                        call,
                        op_decl,
                        launch,
                        &param_bound_buf_bounds,
                    );
                }
            }

            // Record writes performed by this call for subsequent read-before-write checks.
            for (res, access) in &summary.resources {
                if !access.is_write() {
                    continue;
                }
                match res {
                    ResourceId::Buffer(buf_name) => {
                        written_buffers.insert(buf_name.clone());
                        if let Some(buf) = self.graph.buffers.get(buf_name) {
                            if matches!(buf.kind, BufferKind::Carry) {
                                self.written_carry_buffers.insert(buf_name.clone());
                            }
                            if is_load_time && matches!(buf.kind, BufferKind::Weight { .. }) {
                                self.load_written_weights.insert(buf_name.clone());
                            }
                            if matches!(prog.kind, ProgramKind::Step { .. }) {
                                self.step_written_buffers.insert(buf_name.clone());
                                if matches!(
                                    buf.kind,
                                    BufferKind::Output { .. }
                                        | BufferKind::InOut
                                        | BufferKind::Carry
                                ) {
                                    self.per_step_has_observable_write
                                        .insert(prog_name.to_owned(), true);
                                }
                            }
                        } else if matches!(prog.kind, ProgramKind::Step { .. }) {
                            self.step_written_buffers.insert(buf_name.clone());
                        }
                    }
                    ResourceId::State(_) => {
                        if matches!(prog.kind, ProgramKind::Step { .. }) {
                            self.per_step_has_observable_write
                                .insert(prog_name.to_owned(), true);
                        }
                    }
                }
            }

            call_accesses.push(summary);
        }

        if matches!(prog.kind, ProgramKind::Step { .. }) {
            self.per_step_has_observable_write
                .entry(prog_name.to_owned())
                .or_insert(false);
        }

        // Vector-clock data-race detection across every pair of calls `(a, b)` with `a < b`.
        for a in 0..call_accesses.len() {
            for b in (a + 1)..call_accesses.len() {
                let lane_a = call_accesses[a].lane;
                let a_hb_b = clocks[b].get(&lane_a).copied().unwrap_or(0) > a;
                if a_hb_b {
                    continue;
                }

                // Concurrent calls across distinct lanes without transitive happens-before!
                let mut reported_res: BTreeSet<ResourceId> = BTreeSet::new();
                for (res_a, acc_a) in &call_accesses[a].resources {
                    for (res_b, acc_b) in &call_accesses[b].resources {
                        if res_a == res_b
                            && (acc_a.is_write() || acc_b.is_write())
                            && reported_res.insert(res_a.clone())
                        {
                            self.errors.push(Diagnostic::verify(
                                format!("{p_subj}.calls[{a},{b}]"),
                                "ordered via same lane or `after` dependency",
                                format!(
                                    "concurrent access to {res_a:?} on lane {} ({acc_a:?}) and lane {} ({acc_b:?})",
                                    call_accesses[a].lane, call_accesses[b].lane
                                ),
                                "multi-lane data race detected without happens-before ordering",
                            ));
                        }
                    }
                }

                // Concurrent calls to the same op with non-empty op-private scratch race on scratch.
                if call_accesses[a].op == call_accesses[b].op
                    && let Some(op_decl) = self.graph.ops.get(&call_accesses[a].op)
                    && !op_decl.implementation.scratch.is_empty()
                {
                    self.errors.push(Diagnostic::verify(
                        format!("{p_subj}.calls[{a},{b}]"),
                        "ordered invocations when op declares private scratch",
                        format!(
                            "concurrent calls to op `{}` on lane {} and lane {}",
                            call_accesses[a].op, call_accesses[a].lane, call_accesses[b].lane
                        ),
                        "multi-lane op-private scratch race detected",
                    ));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_call_arg(
        &mut self,
        c_subj: &str,
        prog_kind: &ProgramKind,
        call: &CallDecl,
        param: &'a OpParam,
        arg: &CallArg,
        written_buffers: &mut BTreeSet<String>,
        summary: &mut CallAccessSummary,
        param_bound_buf_bounds: &mut BTreeMap<&'a str, (String, bool, u64, u64)>,
        param_bound_state_bounds: &mut BTreeMap<&'a str, (String, bool, u64, u64)>,
        seen_bindings: &mut Vec<CallBinding>,
    ) {
        let a_subj = format!("{c_subj}.args.{}", param.name);
        let is_load_time = matches!(prog_kind, ProgramKind::Derive | ProgramKind::Once);
        match (&param.kind, arg) {
            (ParamKind::Buffer { dtype: expected_dt }, CallArg::Buffer { name, byte_offset }) => {
                if is_load_time {
                    let mut arg_vars = BTreeSet::new();
                    byte_offset.collect_vars(&mut arg_vars);
                    if !arg_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            "constant byte_offset in load-time Derive/Once program",
                            format!("depends on vars {arg_vars:?}"),
                            "load-time Derive and Once programs cannot depend on runtime step vars",
                        ));
                    }
                }
                let offset_max = self.check_expr(&format!("{a_subj}.byte_offset"), byte_offset);
                let Some(buf) = self.graph.buffers.get(name) else {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        "declared buffer name",
                        name,
                        "call argument references undeclared buffer",
                    ));
                    return;
                };
                if is_load_time && self.buffer_has_vars.contains(name) {
                    self.errors.push(Diagnostic::verify(
                        a_subj.clone(),
                        "constant-sized buffer in load-time Derive/Once program",
                        format!("buffer `{name}` size_bytes depends on runtime step vars"),
                        "load-time Derive and Once programs cannot bind buffers whose size_bytes depends on runtime step vars",
                    ));
                }
                if buf.dtype != *expected_dt {
                    self.errors.push(Diagnostic::verify(
                        format!("{a_subj}.dtype"),
                        format!("{expected_dt:?}"),
                        format!("{:?}", buf.dtype),
                        format!(
                            "buffer `{name}` dtype does not match parameter `{}`",
                            param.name
                        ),
                    ));
                }
                let is_const_offset = byte_offset.is_const();
                if let (Some(off), Some(&cap)) = (offset_max, self.buffer_max_bytes.get(name)) {
                    let launch_off = self
                        .op_param_max_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                        .copied()
                        .unwrap_or(0);
                    let combined_off = off.checked_add(launch_off);
                    if off >= cap {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!("< buffer `{name}` size ({cap} bytes)"),
                            format!("{off} bytes"),
                            "call buffer byte_offset reaches or exceeds buffer size bound",
                        ));
                    } else if combined_off.is_none_or(|sum| sum >= cap) {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!("call + launch byte_offset < buffer `{name}` size ({cap} bytes)"),
                            format!("{off} + {launch_off} bytes"),
                            "combined call and launch byte_offset reaches or exceeds buffer size bound",
                        ));
                    }
                    param_bound_buf_bounds.insert(
                        param.name.as_str(),
                        (name.clone(), is_const_offset, off, cap),
                    );
                }

                // Buffer lifecycle & mutability checks.
                self.check_buffer_access_rules(
                    &a_subj,
                    prog_kind,
                    call.lane,
                    name,
                    buf,
                    param.access,
                    written_buffers,
                );
                self.used_buffers.insert(name.clone());
                let res = ResourceId::Buffer(name.clone());
                let exact_const_offset = if is_const_offset { offset_max } else { None };
                let effective_offsets = if let Some(call_off) = exact_const_offset {
                    match self
                        .op_param_launch_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                    {
                        Some(None) => None,
                        Some(Some(launch_offs)) if !launch_offs.is_empty() => {
                            let mut combined = BTreeSet::new();
                            let mut overflowed = false;
                            for &l_off in launch_offs {
                                if let Some(sum) = call_off.checked_add(l_off) {
                                    combined.insert(sum);
                                } else {
                                    overflowed = true;
                                    break;
                                }
                            }
                            if overflowed { None } else { Some(combined) }
                        }
                        _ => Some(BTreeSet::from([call_off])),
                    }
                } else {
                    None
                };
                seen_bindings.push(CallBinding {
                    resource: res.clone(),
                    base_offset: exact_const_offset,
                    effective_offsets,
                    access: param.access,
                    param_name: param.name.clone(),
                });
                summary.resources.push((res, param.access));
            }
            (ParamKind::State, CallArg::State { name, byte_offset }) => {
                if is_load_time {
                    let mut arg_vars = BTreeSet::new();
                    byte_offset.collect_vars(&mut arg_vars);
                    if !arg_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            "constant byte_offset in load-time Derive/Once program",
                            format!("depends on vars {arg_vars:?}"),
                            "load-time Derive and Once programs cannot depend on runtime step vars",
                        ));
                    }
                }
                let offset_max = self.check_expr(&format!("{a_subj}.byte_offset"), byte_offset);
                let Some(state_decl) = self.graph.states.get(name) else {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        "declared state name",
                        name,
                        "call argument references undeclared state",
                    ));
                    return;
                };
                let is_const_offset = byte_offset.is_const();
                let unit_bytes = match state_decl.kind {
                    StateKind::Paged {
                        bytes_per_token,
                        tokens_per_page,
                    } => bytes_per_token.checked_mul(u64::from(tokens_per_page)),
                    StateKind::PerSeq { bytes_per_seq } => Some(bytes_per_seq),
                    StateKind::Fixed { bytes } => Some(bytes),
                };
                if let (Some(off), Some(cap)) = (offset_max, unit_bytes) {
                    let launch_off = self
                        .op_param_max_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                        .copied()
                        .unwrap_or(0);
                    let combined_off = off.checked_add(launch_off);
                    if off >= cap {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!("< state `{name}` unit size ({cap} bytes)"),
                            format!("{off} bytes"),
                            "call state byte_offset reaches or exceeds state unit byte size",
                        ));
                    } else if combined_off.is_none_or(|sum| sum >= cap) {
                        self.errors.push(Diagnostic::verify(
                            format!("{a_subj}.byte_offset"),
                            format!(
                                "call + launch byte_offset < state `{name}` unit size ({cap} bytes)"
                            ),
                            format!("{off} + {launch_off} bytes"),
                            "combined call and launch byte_offset reaches or exceeds state unit byte size",
                        ));
                    }
                    param_bound_state_bounds.insert(
                        param.name.as_str(),
                        (name.clone(), is_const_offset, off, cap),
                    );
                }
                self.used_states.insert(name.clone());
                let res = ResourceId::State(name.clone());
                let exact_const_offset = if is_const_offset { offset_max } else { None };
                let effective_offsets = if let Some(call_off) = exact_const_offset {
                    match self
                        .op_param_launch_offsets
                        .get(&call.op)
                        .and_then(|m| m.get(&param.name))
                    {
                        Some(None) => None,
                        Some(Some(launch_offs)) if !launch_offs.is_empty() => {
                            let mut combined = BTreeSet::new();
                            let mut overflowed = false;
                            for &l_off in launch_offs {
                                if let Some(sum) = call_off.checked_add(l_off) {
                                    combined.insert(sum);
                                } else {
                                    overflowed = true;
                                    break;
                                }
                            }
                            if overflowed { None } else { Some(combined) }
                        }
                        _ => Some(BTreeSet::from([call_off])),
                    }
                } else {
                    None
                };
                seen_bindings.push(CallBinding {
                    resource: res.clone(),
                    base_offset: exact_const_offset,
                    effective_offsets,
                    access: param.access,
                    param_name: param.name.clone(),
                });
                summary.resources.push((res, param.access));
            }
            (ParamKind::Scalar { dtype }, CallArg::Scalar(expr)) => {
                if is_load_time {
                    let mut arg_vars = BTreeSet::new();
                    expr.collect_vars(&mut arg_vars);
                    if !arg_vars.is_empty() {
                        self.errors.push(Diagnostic::verify(
                            a_subj.clone(),
                            "constant scalar in load-time Derive/Once program",
                            format!("depends on vars {arg_vars:?}"),
                            "load-time Derive and Once programs cannot depend on runtime step vars",
                        ));
                    }
                }
                if let (Some(bound), Some(max_val)) =
                    (self.check_expr(&a_subj, expr), dtype.max_int_value())
                    && bound > max_val
                {
                    self.errors.push(Diagnostic::verify(
                        a_subj,
                        format!("<= {max_val} for {dtype:?}"),
                        bound.to_string(),
                        "scalar expression upper bound exceeds parameter dtype range",
                    ));
                }
            }
            (expected_kind, actual_arg) => {
                self.errors.push(Diagnostic::verify(
                    a_subj,
                    format!("{expected_kind:?}"),
                    call_arg_kind_label(actual_arg),
                    format!("argument kind mismatch for parameter `{}`", param.name),
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_buffer_access_rules(
        &mut self,
        subject: &str,
        prog_kind: &ProgramKind,
        lane: u32,
        buf_name: &str,
        buf: &BufferDecl,
        access: ParamAccess,
        written_buffers: &BTreeSet<String>,
    ) {
        match &buf.kind {
            BufferKind::Input { .. } => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Input buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "step Input buffers are not available in load-time Derive/Once programs",
                    ));
                }
                if access.is_write() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Input buffer",
                        format!("{access:?} on `{buf_name}`"),
                        "cannot write to read-only Input buffer",
                    ));
                }
            }
            BufferKind::Source { .. } => {
                if !matches!(prog_kind, ProgramKind::Derive) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Source buffer accessed only in ProgramKind::Derive",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "load-time Source buffers may only be read in Derive programs",
                    ));
                }
                if access.is_write() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Source buffer",
                        format!("{access:?} on `{buf_name}`"),
                        "cannot write to read-only Source buffer",
                    ));
                }
            }
            BufferKind::Weight { .. } => {
                if access.is_write() && matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Weight buffer in Step program",
                        format!("{access:?} on `{buf_name}`"),
                        "Weight buffers are read-only during Step execution (writable only in Derive/Once)",
                    ));
                }
            }
            BufferKind::Peer { .. } => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Peer buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "Peer base-address table buffers are not available in load-time Derive/Once programs",
                    ));
                }
                if lane != 0 {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "lane 0 for Peer buffer access",
                        format!("lane {lane} accessing `{buf_name}`"),
                        "all Peer buffer accesses must execute on lane 0",
                    ));
                }
                if access.is_write() {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "ParamAccess::In for Peer address table buffer",
                        format!("{access:?} on `{buf_name}`"),
                        "Peer base-address table buffer is read-only",
                    ));
                }
            }
            BufferKind::Output { .. } => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "Output buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "step Output buffers are not available in load-time Derive/Once programs",
                    ));
                }
                if access.is_read() && !written_buffers.contains(buf_name) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("buffer `{buf_name}` written before read"),
                        format!("read ({access:?}) before first write"),
                        "read-before-write on uninitialized Workspace or Output buffer",
                    ));
                }
            }
            BufferKind::Workspace => {
                if access.is_read() && !written_buffers.contains(buf_name) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        format!("buffer `{buf_name}` written before read"),
                        format!("read ({access:?}) before first write"),
                        "read-before-write on uninitialized Workspace or Output buffer",
                    ));
                }
            }
            BufferKind::InOut => {
                if !matches!(prog_kind, ProgramKind::Step { .. }) {
                    self.errors.push(Diagnostic::verify(
                        subject,
                        "InOut buffer accessed only in ProgramKind::Step",
                        format!("`{buf_name}` in {prog_kind:?}"),
                        "step InOut buffers are not available in load-time Derive/Once programs",
                    ));
                }
            }
            BufferKind::Carry => {}
        }
    }

    fn check_call_tensormap_bounds(
        &mut self,
        subject: &str,
        args: &[LaunchArg],
        bound_bufs: &BTreeMap<&str, (String, bool, u64, u64)>,
        bound_states: &BTreeMap<&str, (String, bool, u64, u64)>,
    ) {
        for arg in args {
            match arg {
                LaunchArg::TensorMap(tm) => {
                    if let TensorMapBase::Param(ref pname) = tm.base {
                        if let Some((buf_name, is_const_offset, off_max, buf_cap)) =
                            bound_bufs.get(pname.as_str())
                        {
                            if !is_const_offset {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    "constant 16-byte aligned byte_offset",
                                    format!("dynamic byte_offset on buffer `{buf_name}`"),
                                    "TMA tensor map base buffer byte_offset must be constant for load-time descriptor encoding",
                                ));
                            } else if !off_max.is_multiple_of(TMA_ALIGNMENT_BYTES) {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    format!("multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                                    format!("{off_max} bytes"),
                                    "TMA tensor map base buffer byte_offset must be 16-byte aligned",
                                ));
                            }
                            if let Some(footprint) = tensormap_footprint_bytes(tm) {
                                let end = off_max.checked_add(footprint);
                                if end.is_none_or(|e| e > *buf_cap) {
                                    self.errors.push(Diagnostic::verify(
                                        format!("{subject}.tensormap({pname})"),
                                        format!("offset + footprint <= buffer `{buf_name}` size ({buf_cap} bytes)"),
                                        format!("{off_max} + {footprint} bytes"),
                                        "TMA tensor map footprint exceeds bound buffer capacity",
                                    ));
                                }
                            }
                        } else if let Some((state_name, is_const_offset, off_max, _unit_cap)) =
                            bound_states.get(pname.as_str())
                        {
                            if !is_const_offset {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    "constant 16-byte aligned byte_offset",
                                    format!("dynamic byte_offset on state `{state_name}`"),
                                    "TMA tensor map base state byte_offset must be constant for load-time descriptor encoding",
                                ));
                            } else if !off_max.is_multiple_of(TMA_ALIGNMENT_BYTES) {
                                self.errors.push(Diagnostic::verify(
                                    format!("{subject}.tensormap({pname}).offset"),
                                    format!("multiple of {TMA_ALIGNMENT_BYTES} bytes"),
                                    format!("{off_max} bytes"),
                                    "TMA tensor map base state byte_offset must be 16-byte aligned",
                                ));
                            }
                        }
                    }
                }
                LaunchArg::Pack(pack) => {
                    for field in &pack.fields {
                        self.check_call_tensormap_bounds(
                            subject,
                            std::slice::from_ref(field.value.as_ref()),
                            bound_bufs,
                            bound_states,
                        );
                    }
                }
                LaunchArg::Param { .. } | LaunchArg::Scratch { .. } | LaunchArg::Scalar { .. } => {}
            }
        }
    }

    fn check_call_cublaslt_bounds(
        &mut self,
        subject: &str,
        call: &CallDecl,
        op_decl: &OpDecl,
        launch: &LaunchDecl,
        bound_bufs: &BTreeMap<&str, (String, bool, u64, u64)>,
    ) {
        if launch.args.len() != 6 {
            return;
        }
        let mut var_mins: BTreeMap<String, u64> = BTreeMap::new();
        if let Some(ref when) = launch.when
            && when.min >= 1
            && when.min <= when.max
        {
            var_mins.insert(when.var.clone(), when.min);
        }

        let resolve_dim =
            |arg: &LaunchArg, dim_label: &str, errors: &mut VerifyErrors| -> Option<u64> {
                let expr = match arg {
                    LaunchArg::Scalar { expr, .. } => expr,
                    LaunchArg::Param { name, .. } => match call.args.get(name) {
                        Some(CallArg::Scalar(e)) => e,
                        _ => return None,
                    },
                    _ => return None,
                };
                if matches!(expr.min_bound(&self.graph.vars, &var_mins), Ok(0)) {
                    errors.push(Diagnostic::verify(
                        format!("{subject}.{dim_label}"),
                        "runtime minimum >= 1",
                        "0",
                        "CublasLtGemm call dimension can evaluate to 0 at runtime",
                    ));
                }
                expr.max_bound(&self.graph.vars).ok()
            };

        let m_max = resolve_dim(&launch.args[3], "m", &mut self.errors);
        let n_max = resolve_dim(&launch.args[4], "n", &mut self.errors);
        let k_max = resolve_dim(&launch.args[5], "k", &mut self.errors);
        let (Some(m), Some(n), Some(k)) = (m_max, n_max, k_max) else {
            return;
        };

        let expected_elems = [
            ("A", m.checked_mul(k)),
            ("B", k.checked_mul(n)),
            ("D", m.checked_mul(n)),
        ];
        for (idx, (label, elems_opt)) in expected_elems.into_iter().enumerate() {
            let Some(elems) = elems_opt else {
                self.errors.push(Diagnostic::verify(
                    format!("{subject}.{label}"),
                    "element count fitting in u64",
                    "overflow",
                    "CublasLtGemm matrix element count overflows u64",
                ));
                continue;
            };
            let mat_info: Option<(String, DType, u64, u64)> = (|| match &launch.args[idx] {
                LaunchArg::Param { name, byte_offset } => {
                    let launch_off = byte_offset.max_bound(&self.graph.vars).ok()?;
                    let (buf_name, _, call_off, cap) = bound_bufs.get(name.as_str())?;
                    let dt = self.graph.buffers.get(buf_name)?.dtype;
                    Some((
                        buf_name.clone(),
                        dt,
                        call_off.checked_add(launch_off)?,
                        *cap,
                    ))
                }
                LaunchArg::Scratch { name, byte_offset } => {
                    let launch_off = byte_offset.max_bound(&self.graph.vars).ok()?;
                    let scratch = op_decl.implementation.scratch.get(name)?;
                    let cap = scratch.size_bytes.max_bound(&self.graph.vars).ok()?;
                    Some((format!("scratch.{name}"), scratch.dtype, launch_off, cap))
                }
                _ => None,
            })();
            if let Some((buf_label, dt, total_off, cap)) = mat_info {
                let needed = dt
                    .bytes_for_elements(elems)
                    .and_then(|b| total_off.checked_add(b));
                if needed.is_none_or(|end| end > cap) {
                    self.errors.push(Diagnostic::verify(
                        format!("{subject}.{label}"),
                        format!("offset + matrix bytes <= `{buf_label}` size ({cap} bytes)"),
                        format!(
                            "offset={total_off} + {elems} {:?} elements (end={needed:?})",
                            dt
                        ),
                        "CublasLtGemm matrix footprint exceeds bound buffer capacity",
                    ));
                }
            }
        }
    }

    fn check_unused(&mut self) {
        for name in self.graph.vars.keys() {
            if !self.used_vars.contains(name) {
                self.errors.push(Diagnostic::verify(
                    format!("vars.{name}"),
                    "referenced by at least one buffer, launch, or program",
                    "unused",
                    "declared var is never referenced",
                ));
            }
        }
        for group in self.graph.topology.groups.keys() {
            if !self.used_topology_groups.contains(group) {
                self.errors.push(Diagnostic::verify(
                    format!("topology.groups.{group}"),
                    "referenced by at least one shard, peer buffer, or collective",
                    "unused",
                    "declared topology group is never referenced",
                ));
            }
        }
        for name in self.graph.states.keys() {
            if !self.used_states.contains(name) {
                self.errors.push(Diagnostic::verify(
                    format!("states.{name}"),
                    "referenced by at least one program call",
                    "unused",
                    "declared state is never used",
                ));
            }
        }
        for name in self.graph.modules.keys() {
            if !self.used_modules.contains(name) {
                self.errors.push(Diagnostic::verify(
                    format!("modules.{name}"),
                    "referenced by at least one kernel launch",
                    "unused",
                    "declared module is never referenced",
                ));
            }
        }
        for name in self.graph.ops.keys() {
            if !self.used_ops.contains(name) {
                self.errors.push(Diagnostic::verify(
                    format!("ops.{name}"),
                    "invoked by at least one program call",
                    "unused",
                    "declared op is never called",
                ));
            }
        }
        for (prog_name, &has_write) in &self.per_step_has_observable_write {
            if !has_write {
                self.errors.push(Diagnostic::verify(
                    format!("programs.{prog_name}"),
                    "at least one Output, InOut, Carry, or State write in Step program",
                    "no observable writes",
                    "Step program writes no Output, InOut, Carry, or State",
                ));
            }
        }
        for (name, buf) in &self.graph.buffers {
            if matches!(buf.kind, BufferKind::Weight { bind: None })
                && !self.load_written_weights.contains(name)
            {
                self.errors.push(Diagnostic::verify(
                    format!("buffers.{name}"),
                    "initialized by at least one Derive or Once program call",
                    "uninitialized derived Weight",
                    "derived Weight buffer with bind = None is never written by any Derive or Once program",
                ));
            }
            if matches!(buf.kind, BufferKind::Output { .. })
                && !self.step_written_buffers.contains(name)
            {
                self.errors.push(Diagnostic::verify(
                    format!("buffers.{name}"),
                    "written by at least one Step program call",
                    "unwritten",
                    "declared Output buffer is never written by any Step program",
                ));
                continue;
            }
            if matches!(buf.kind, BufferKind::Carry)
                && self.used_buffers.contains(name)
                && !self.written_carry_buffers.contains(name)
            {
                self.errors.push(Diagnostic::verify(
                    format!("buffers.{name}"),
                    "written or initialized by at least one program call",
                    "read-only without any writer",
                    "declared Carry buffer is read but never written or initialized by any program",
                ));
            }
            if self.used_buffers.contains(name) {
                continue;
            }
            match buf.kind {
                BufferKind::Input { .. } => {
                    self.errors.push(Diagnostic::verify(
                        format!("buffers.{name}"),
                        "referenced by at least one Step program call",
                        "unused",
                        "declared Input buffer is never used",
                    ));
                }
                BufferKind::InOut | BufferKind::Carry => {
                    self.errors.push(Diagnostic::verify(
                        format!("buffers.{name}"),
                        "referenced by at least one program call",
                        "unused",
                        "declared InOut or Carry buffer is never used",
                    ));
                }
                BufferKind::Workspace => {
                    self.errors.push(Diagnostic::verify(
                        format!("buffers.{name}"),
                        "referenced by at least one program call",
                        "unused",
                        "declared Workspace buffer is never used",
                    ));
                }
                BufferKind::Source { .. } => {
                    self.errors.push(Diagnostic::verify(
                        format!("buffers.{name}"),
                        "consumed by at least one Derive program call",
                        "unused",
                        "declared Source buffer is never used",
                    ));
                }
                BufferKind::Peer { .. } => {
                    self.errors.push(Diagnostic::verify(
                        format!("buffers.{name}"),
                        "referenced by at least one lane-0 program call",
                        "unused",
                        "declared Peer buffer is never used",
                    ));
                }
                // Resident Weight buffers may remain declared across hot-reload profile swaps.
                BufferKind::Weight { .. } | BufferKind::Output { .. } => {}
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ResourceId {
    Buffer(String),
    State(String),
}

struct CallBinding {
    resource: ResourceId,
    base_offset: Option<u64>,
    effective_offsets: Option<BTreeSet<u64>>,
    access: ParamAccess,
    param_name: String,
}

struct CallAccessSummary {
    op: String,
    lane: u32,
    resources: Vec<(ResourceId, ParamAccess)>,
}

fn merge_clock(dst: &mut BTreeMap<u32, usize>, src: &BTreeMap<u32, usize>) {
    for (&lane, &tick) in src {
        let entry = dst.entry(lane).or_insert(0);
        if tick > *entry {
            *entry = tick;
        }
    }
}

fn launch_args_have_tensormap(args: &[LaunchArg]) -> bool {
    args.iter().any(|arg| match arg {
        LaunchArg::TensorMap(_) => true,
        LaunchArg::Pack(pack) => pack
            .fields
            .iter()
            .any(|f| launch_args_have_tensormap(std::slice::from_ref(f.value.as_ref()))),
        LaunchArg::Param { .. } | LaunchArg::Scratch { .. } | LaunchArg::Scalar { .. } => false,
    })
}

fn call_arg_kind_label(arg: &CallArg) -> &'static str {
    match arg {
        CallArg::Buffer { .. } => "Buffer",
        CallArg::State { .. } => "State",
        CallArg::Scalar(_) => "Scalar",
    }
}

/// Computes the total global memory byte footprint touched by a TMA descriptor.
pub fn tensormap_footprint_bytes(tm: &TensorMapDecl) -> Option<u64> {
    if tm.dims.is_empty() || tm.strides.len() + 1 != tm.dims.len() {
        return None;
    }
    let row0 = tm.dtype.bytes_for_elements(tm.dims[0])?;
    let mut total = row0;
    for (dim, &stride) in tm.dims[1..].iter().zip(tm.strides.iter()) {
        if *dim == 0 {
            return None;
        }
        let span = dim.checked_sub(1)?.checked_mul(stride)?;
        total = total.checked_add(span)?;
    }
    Some(total)
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Parses an NVIDIA SM architecture tag such as `"sm_86"`, `"sm_90a"`, `"sm_120"`, or `"sm_120f"`.
pub fn parse_target_sm(s: &str) -> Option<(u32, Option<char>)> {
    let rest = s.strip_prefix("sm_")?;
    let (digits, suffix) = if let Some(d) = rest.strip_suffix('a') {
        (d, Some('a'))
    } else if let Some(d) = rest.strip_suffix('f') {
        (d, Some('f'))
    } else {
        (rest, None)
    };
    if !(2..=3).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let arch = digits.parse::<u32>().ok()?;
    if arch < 70 {
        return None;
    }
    Some((arch, suffix))
}

/// Checks whether a compiled module `target_sm` can execute on a GPU with compute capability
/// `(device_major, device_minor)`.
///
/// Architecture-specific `sm_XXa` artifacts execute only on exact `sm_XX` (for example,
/// `sm_100a` is rejected on `sm_120`); non-`a` tags require matching major SM family and
/// `device_arch >= target_arch`.
pub fn target_sm_compatible_with_device(tag: &str, device_major: u32, device_minor: u32) -> bool {
    let Some((arch, suffix)) = parse_target_sm(tag) else {
        return false;
    };
    let dev_arch = device_major.saturating_mul(10).saturating_add(device_minor);
    if suffix == Some('a') {
        dev_arch == arch
    } else {
        let mod_major = arch / 10;
        device_major == mod_major && dev_arch >= arch
    }
}

pub(crate) fn is_valid_target_sm(s: &str) -> bool {
    parse_target_sm(s).is_some()
}

/// Checks whether a set of `target_sm` tags can all execute on at least one common NVIDIA GPU.
///
/// Compiled cubins are binary-compatible only within the same major SM family (`arch / 10`),
/// and architecture-specific `sm_XXa` artifacts execute only on exact `sm_XX`.
pub(crate) fn target_sms_compatible<'a>(tags: impl IntoIterator<Item = &'a str>) -> bool {
    let mut major: Option<u32> = None;
    let mut min_arch = 0u32;
    let mut max_arch = u32::MAX;
    for tag in tags {
        let Some((arch, suffix)) = parse_target_sm(tag) else {
            return false;
        };
        let m = arch / 10;
        if let Some(existing) = major
            && existing != m
        {
            return false;
        }
        major = Some(m);
        min_arch = min_arch.max(arch);
        let hi = if suffix == Some('a') {
            arch
        } else {
            m * 10 + 9
        };
        max_arch = max_arch.min(hi);
        if min_arch > max_arch {
            return false;
        }
    }
    true
}

/// Validates a standalone lowercase 64-hex SHA-256 digest (used by candidate utilities).
pub(crate) fn is_valid_sha256(s: &str) -> bool {
    is_valid_sha256_hex(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::StepBuilder;
    use crate::ir::{
        DType, ErrorCategory, ExternOp, ModuleKind, OpImpl, OutputRole, PackField, ShardAxis,
        SwizzleMode, VarDecl, WeightShard, WhenRange,
    };

    fn sample_sha(fill: char) -> String {
        std::iter::repeat_n(fill, 64).collect()
    }

    fn valid_multi_lane_graph() -> StepGraph {
        StepBuilder::new()
            .var("tokens", 128)
            .var("seqs", 16)
            .topology_group("tp", 2)
            .buffer(
                "in_ids",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::TokenIds),
                    },
                    dtype: DType::U32,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 4),
                    export: false,
                },
            )
            .buffer(
                "raw_weight",
                BufferDecl {
                    kind: BufferKind::Source {
                        bind: WeightBind::Tensor {
                            source_name: "layer0.proj.weight".to_owned(),
                            shard: Some(WeightShard {
                                group: "tp".to_owned(),
                                axis: ShardAxis::Col,
                            }),
                        },
                    },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::constant(4096),
                    export: false,
                },
            )
            .buffer(
                "weight_proj",
                BufferDecl {
                    // Derived at load time from `raw_weight` by `load_derive` (no checkpoint bind).
                    kind: BufferKind::Weight { bind: None },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::constant(4096),
                    export: false,
                },
            )
            .buffer(
                "weight_by_group",
                BufferDecl {
                    kind: BufferKind::Weight {
                        bind: Some(WeightBind::ByGroup {
                            group: "tp".to_owned(),
                            per_rank: vec![
                                WeightBind::Tensor {
                                    source_name: "rank0.w".to_owned(),
                                    shard: None,
                                },
                                WeightBind::Tensor {
                                    source_name: "rank1.w".to_owned(),
                                    shard: None,
                                },
                            ],
                        }),
                    },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::constant(4096),
                    export: false,
                },
            )
            .buffer(
                "ws_a",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                    export: false,
                },
            )
            .buffer(
                "ws_b",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                    export: false,
                },
            )
            .buffer(
                "peer_addrs",
                BufferDecl {
                    kind: BufferKind::Peer {
                        group: "tp".to_owned(),
                    },
                    dtype: DType::U64,
                    size_bytes: ScalarExpr::constant(16),
                    export: false,
                },
            )
            .buffer(
                "out_logits",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                    export: false,
                },
            )
            .state(
                "paged_cache",
                StateDecl {
                    kind: StateKind::Paged {
                        bytes_per_token: 256,
                        tokens_per_page: 16,
                    },
                    export: true,
                    shard: Some(StateShardDecl::ByPosition {
                        group: "tp".to_owned(),
                    }),
                },
            )
            .module(
                "mod_pack",
                ModuleDecl {
                    sha256: sample_sha('a'),
                    source: "blobs/pack.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .module(
                "mod_core",
                ModuleDecl {
                    sha256: sample_sha('b'),
                    source: "blobs/core.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "repack_weight",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "src".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "dst".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "mod_pack".to_owned(),
                                entry: "repack_bf16".to_owned(),
                            },
                            grid: [
                                ScalarExpr::constant(16),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [128, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "src".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "dst".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .op(
                "embed_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "ids".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "w".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![
                            LaunchDecl {
                                target: LaunchTarget::Kernel {
                                    module: "mod_core".to_owned(),
                                    entry: "embed_small".to_owned(),
                                },
                                grid: [
                                    ScalarExpr::var("tokens"),
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                ],
                                block: [128, 1, 1],
                                shared_mem: ScalarExpr::constant(0),
                                cluster: None,
                                pdl: true,
                                when: Some(WhenRange {
                                    var: "tokens".to_owned(),
                                    min: 1,
                                    max: 32,
                                }),
                                args: vec![
                                    LaunchArg::Pack(PackStruct {
                                        total_bytes: 24,
                                        fields: vec![
                                            PackField {
                                                byte_offset: 0,
                                                width_bytes: 8,
                                                value: Box::new(LaunchArg::Param {
                                                    name: "ids".to_owned(),
                                                    byte_offset: ScalarExpr::constant(0),
                                                }),
                                            },
                                            PackField {
                                                byte_offset: 8,
                                                width_bytes: 8,
                                                value: Box::new(LaunchArg::Param {
                                                    name: "w".to_owned(),
                                                    byte_offset: ScalarExpr::constant(0),
                                                }),
                                            },
                                            PackField {
                                                byte_offset: 16,
                                                width_bytes: 8,
                                                value: Box::new(LaunchArg::Param {
                                                    name: "out".to_owned(),
                                                    byte_offset: ScalarExpr::constant(0),
                                                }),
                                            },
                                        ],
                                    }),
                                    LaunchArg::TensorMap(TensorMapDecl {
                                        base: TensorMapBase::Param("w".to_owned()),
                                        dtype: DType::BF16,
                                        dims: vec![32, 64],
                                        box_dims: vec![16, 16],
                                        strides: vec![64],
                                        swizzle: SwizzleMode::B64,
                                    }),
                                ],
                            },
                            LaunchDecl {
                                target: LaunchTarget::Kernel {
                                    module: "mod_core".to_owned(),
                                    entry: "embed_large".to_owned(),
                                },
                                grid: [
                                    ScalarExpr::ceil_div(ScalarExpr::var("tokens"), 4),
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                ],
                                block: [256, 1, 1],
                                shared_mem: ScalarExpr::constant(2048),
                                cluster: Some([2, 1, 1]),
                                pdl: true,
                                when: Some(WhenRange {
                                    var: "tokens".to_owned(),
                                    min: 33,
                                    max: 128,
                                }),
                                args: vec![
                                    LaunchArg::Param {
                                        name: "ids".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                    LaunchArg::Param {
                                        name: "w".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                    LaunchArg::Param {
                                        name: "out".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ],
                            },
                        ],
                    },
                },
            )
            .op(
                "proj_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "x".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "w".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "st".to_owned(),
                            kind: ParamKind::State,
                            access: ParamAccess::InOut,
                        },
                        OpParam {
                            name: "y".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![
                            LaunchDecl {
                                target: LaunchTarget::Extern(ExternOp::CublasLtGemm {
                                    trans_a: false,
                                    trans_b: true,
                                    accumulate: false,
                                }),
                                grid: [
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                ],
                                block: [1, 1, 1],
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
                                        name: "w".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                    LaunchArg::Param {
                                        name: "y".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                    LaunchArg::scalar_u32(ScalarExpr::var("tokens")),
                                    LaunchArg::scalar_u32(ScalarExpr::constant(32)),
                                    LaunchArg::scalar_u32(ScalarExpr::constant(32)),
                                ],
                            },
                            LaunchDecl {
                                target: LaunchTarget::Kernel {
                                    module: "mod_core".to_owned(),
                                    entry: "state_touch".to_owned(),
                                },
                                grid: [
                                    ScalarExpr::var("tokens"),
                                    ScalarExpr::constant(1),
                                    ScalarExpr::constant(1),
                                ],
                                block: [32, 1, 1],
                                shared_mem: ScalarExpr::constant(0),
                                cluster: None,
                                pdl: false,
                                when: None,
                                args: vec![
                                    LaunchArg::Param {
                                        name: "st".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                    LaunchArg::Param {
                                        name: "y".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ],
                            },
                        ],
                    },
                },
            )
            .op(
                "reduce_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "x".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "peers".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::U64 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Extern(ExternOp::NcclAllReduce {
                                group: "tp".to_owned(),
                            }),
                            grid: [
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [1, 1, 1],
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
                                    name: "peers".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "load_derive",
                ProgramDecl {
                    kind: ProgramKind::Derive,
                    calls: vec![CallDecl {
                        op: "repack_weight".to_owned(),
                        args: BTreeMap::from([
                            (
                                "src".to_owned(),
                                CallArg::Buffer {
                                    name: "raw_weight".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "dst".to_owned(),
                                CallArg::Buffer {
                                    name: "weight_proj".to_owned(),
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
                "forward",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "tokens".to_owned(),
                            seqs_var: Some("seqs".to_owned()),
                        }),
                    },
                    calls: vec![
                        CallDecl {
                            op: "embed_op".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "ids".to_owned(),
                                    CallArg::Buffer {
                                        name: "in_ids".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "w".to_owned(),
                                    CallArg::Buffer {
                                        name: "weight_proj".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "out".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_a".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![],
                        },
                        // Runs on lane 1 with explicit `after: [0]` ordering against lane 0.
                        CallDecl {
                            op: "proj_op".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "x".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_a".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "w".to_owned(),
                                    CallArg::Buffer {
                                        name: "weight_proj".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "st".to_owned(),
                                    CallArg::State {
                                        name: "paged_cache".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "y".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_b".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 1,
                            after: vec![0],
                        },
                        // Returns to lane 0 for collective + peer access with `after: [1]`.
                        CallDecl {
                            op: "reduce_op".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "x".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_b".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "peers".to_owned(),
                                    CallArg::Buffer {
                                        name: "peer_addrs".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "out".to_owned(),
                                    CallArg::Buffer {
                                        name: "out_logits".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![1],
                        },
                    ],
                },
            )
            .build()
    }

    #[test]
    fn valid_graph_verifies_roundtrips_json_and_has_stable_digest() {
        let graph = valid_multi_lane_graph();
        let json = serde_json::to_string(&graph).unwrap();
        let reparsed: StepGraph = serde_json::from_str(&json).unwrap();
        let verified_orig = verify(graph).unwrap();
        let verified_reparsed = verify(reparsed).unwrap();
        assert_eq!(verified_orig.digest(), verified_reparsed.digest());
    }

    #[test]
    fn single_pass_verifier_collects_all_concurrent_static_errors() {
        let mut g = valid_multi_lane_graph();

        // 1. Var with max == 0 (also left unused -> triggers var max error + unused var)
        g.vars.insert("bad_zero_var".to_owned(), VarDecl { max: 0 });
        // 2. Invalid module sha256 & target_sm
        g.modules.insert(
            "bad_mod".to_owned(),
            ModuleDecl {
                sha256: "not-a-sha256".to_owned(),
                source: "blobs/bad.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "gfx942".to_owned(),
            },
        );
        // 3. WeightBind referencing undeclared topology group
        g.buffers.insert(
            "bad_weight".to_owned(),
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::ByGroup {
                        group: "missing_group".to_owned(),
                        per_rank: vec![],
                    }),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        );
        // 4. Unused Workspace buffer
        g.buffers.insert(
            "unused_ws".to_owned(),
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        );
        // 5. Op with when coverage gap, overlapping PackStruct, invalid TMA stride/footprint, and private scratch
        g.ops.insert(
            "faulty_op".to_owned(),
            OpDecl {
                params: vec![
                    OpParam {
                        name: "x".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "y".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::from([(
                        "tmp".to_owned(),
                        ScratchDecl {
                            dtype: DType::BF16,
                            size_bytes: ScalarExpr::constant(64),
                        },
                    )]),
                    launches: vec![
                        LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "bad_mod".to_owned(),
                                entry: "k1".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("tokens"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [128, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: Some(WhenRange {
                                var: "tokens".to_owned(),
                                min: 1,
                                max: 16,
                            }),
                            args: vec![
                                LaunchArg::Pack(PackStruct {
                                    total_bytes: 16,
                                    fields: vec![
                                        PackField {
                                            byte_offset: 0,
                                            width_bytes: 8,
                                            value: Box::new(LaunchArg::Param {
                                                name: "x".to_owned(),
                                                byte_offset: ScalarExpr::constant(0),
                                            }),
                                        },
                                        PackField {
                                            byte_offset: 4, // overlaps 0..8!
                                            width_bytes: 8,
                                            value: Box::new(LaunchArg::Param {
                                                name: "y".to_owned(),
                                                byte_offset: ScalarExpr::constant(0),
                                            }),
                                        },
                                    ],
                                }),
                                LaunchArg::TensorMap(TensorMapDecl {
                                    base: TensorMapBase::Scratch("tmp".to_owned()),
                                    dtype: DType::BF16,
                                    dims: vec![16, 16],
                                    box_dims: vec![32, 8], // box_dim 32 > dim 16!
                                    strides: vec![34],     // not 16-byte aligned + footprint > 64!
                                    swizzle: SwizzleMode::None,
                                }),
                            ],
                        },
                        LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "bad_mod".to_owned(),
                                entry: "k2".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("tokens"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [128, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            // Gap 17..=32 uncovered!
                            when: Some(WhenRange {
                                var: "tokens".to_owned(),
                                min: 33,
                                max: 128,
                            }),
                            args: vec![],
                        },
                    ],
                },
            },
        );

        let fwd = g.programs.get_mut("forward").unwrap();
        // 6. Remove `after: [0]` on call 1 -> multi-lane race on ws_a between call 0 (lane 0) & call 1 (lane 1)!
        fwd.calls[1].after.clear();
        // 7. Move collective + peer call 2 onto lane 2 -> violates lane 0 discipline!
        fwd.calls[2].lane = 2;
        // 8. Add call reading Source buffer in Step, writing Weight buffer in Step, dtype mismatch, offset OOB, and RBW!
        fwd.calls.push(CallDecl {
            op: "faulty_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "raw_weight".to_owned(),           // Source in Step!
                        byte_offset: ScalarExpr::constant(9999), // OOB!
                    },
                ),
                (
                    "y".to_owned(),
                    CallArg::Buffer {
                        name: "bad_weight".to_owned(), // Weight write in Step + F32 != BF16!
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
            lane: 3,
            after: vec![],
        });
        // 9. Second concurrent call to `faulty_op` on lane 4 -> op-private scratch race + RBW on ws_uninit!
        g.buffers.insert(
            "ws_uninit".to_owned(),
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(128),
                export: false,
            },
        );
        fwd.calls.push(CallDecl {
            op: "faulty_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "ws_uninit".to_owned(), // Read-before-write!
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "y".to_owned(),
                    CallArg::Buffer {
                        name: "ws_uninit".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
            lane: 4,
            after: vec![],
        });

        let err = verify(g).expect_err("graph with multiple errors must fail verification");
        assert!(
            err.diagnostics
                .iter()
                .all(|d| d.category == ErrorCategory::Verify),
            "all static diagnostics must be ErrorCategory::Verify"
        );
        let full = err.to_string();

        // Confirm every single class of error was gathered in the SAME single pass!
        let expected_fragments = [
            "var upper bound must be at least 1",
            "64-character lowercase hexadecimal digest",
            "module target_sm must begin with `sm_`",
            "ByGroup weight binding references undeclared topology group",
            "declared Workspace buffer is never used",
            "packed parameter struct fields overlap",
            "TMA box dimension is zero, exceeds 256, or exceeds global dimension",
            "TMA global stride must be a positive multiple of 16 bytes",
            "TMA tensor map footprint exceeds scratch buffer capacity",
            "op when-dispatch intervals leave an uncovered shape gap",
            "multi-lane data race detected without happens-before ordering",
            "all cross-GPU collective ops must execute on lane 0",
            "all Peer buffer accesses must execute on lane 0",
            "load-time Source buffers may only be read in Derive programs",
            "call buffer byte_offset reaches or exceeds buffer size bound",
            "Weight buffers are read-only during Step execution",
            "dtype does not match parameter",
            "read-before-write on uninitialized Workspace or Output buffer",
            "multi-lane op-private scratch race detected",
        ];
        for frag in expected_fragments {
            assert!(
                full.contains(frag),
                "missing expected single-pass diagnostic `{frag}` in:\n{full}"
            );
        }
    }

    #[test]
    fn transitive_after_edges_across_three_lanes_eliminate_data_race() {
        let mut g = valid_multi_lane_graph();
        // Add a third lane (lane 2) reading `ws_a` (written on lane 0 at call 0) with `after: [1]`,
        // where call 1 on lane 1 already has `after: [0]`. Transitivity proves 0 -> 1 -> 3!
        g.buffers.insert(
            "ws_c".to_owned(),
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        );
        let fwd = g.programs.get_mut("forward").unwrap();
        fwd.calls.push(CallDecl {
            op: "proj_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "w".to_owned(),
                    CallArg::Buffer {
                        name: "weight_proj".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "st".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "y".to_owned(),
                    CallArg::Buffer {
                        name: "ws_c".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
            lane: 2,
            after: vec![1],
        });
        assert!(verify(g).is_ok());
    }

    #[test]
    fn verifier_catches_launch_offset_tma_overflow_collective_when_peer_and_phase_errors() {
        let mut g = valid_multi_lane_graph();

        // 1. Target SM validation: reject sm_120aaa and sm_0, accept sm_120f.
        assert!(is_valid_target_sm("sm_120f"));
        assert!(!is_valid_target_sm("sm_120aaa"));
        assert!(!is_valid_target_sm("sm_0"));

        // 2. Collective launch with host-side `when` predicate violates EP Free-Running.
        g.ops.get_mut("reduce_op").unwrap().implementation.launches[0].when = Some(WhenRange {
            var: "tokens".to_owned(),
            min: 1,
            max: 128,
        });

        // 3. Peer buffer with wrong dtype and wrong size.
        g.buffers.get_mut("peer_addrs").unwrap().dtype = DType::U32;
        g.buffers.get_mut("peer_addrs").unwrap().size_bytes = ScalarExpr::constant(8);

        // 4. PageTable role pointing to a PerSeq state and SlotIds pointing to a Paged state.
        g.states.insert(
            "rec_state".to_owned(),
            StateDecl {
                kind: StateKind::PerSeq { bytes_per_seq: 128 },
                export: false,
                shard: None,
            },
        );
        g.buffers.insert(
            "bad_pt".to_owned(),
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::PageTable {
                        state: "rec_state".to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        );
        g.buffers.insert(
            "bad_slots".to_owned(),
            BufferDecl {
                kind: BufferKind::Input {
                    fill: Some(InputRole::SlotIds {
                        state: "paged_cache".to_owned(),
                    }),
                },
                dtype: DType::U32,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        );

        // 5. Combined call_offset + launch_offset >= buf_cap and grid dim 0.
        g.ops.get_mut("proj_op").unwrap().implementation.launches[0].args[0] = LaunchArg::Param {
            name: "x".to_owned(),
            byte_offset: ScalarExpr::constant(100_000),
        };
        g.ops.get_mut("proj_op").unwrap().implementation.launches[0].grid[0] =
            ScalarExpr::constant(0);

        // 6. TMA u64 footprint overflow + non-16B aligned innermost row + non-Buffer TMA base.
        g.ops.get_mut("embed_op").unwrap().implementation.launches[0]
            .args
            .push(LaunchArg::TensorMap(TensorMapDecl {
                base: TensorMapBase::Param("w".to_owned()),
                dtype: DType::BF16,
                dims: vec![16, u64::MAX],
                box_dims: vec![8, 8],
                strides: vec![u64::MAX - 15],
                swizzle: SwizzleMode::None,
            }));
        g.ops.get_mut("embed_op").unwrap().implementation.launches[0]
            .args
            .push(LaunchArg::TensorMap(TensorMapDecl {
                base: TensorMapBase::Param("w".to_owned()),
                dtype: DType::BF16,
                dims: vec![5, 4], // 10 bytes: not 16-byte aligned
                box_dims: vec![4, 4],
                strides: vec![16],
                swizzle: SwizzleMode::None,
            }));

        // 7. Mixed `when` (one guarded, one unguarded) on an op.
        g.ops.get_mut("embed_op").unwrap().implementation.launches[1].when = None;

        // 8. Derive program referencing step Input buffer and runtime var + unused state `rec_state`.
        g.programs
            .get_mut("load_derive")
            .unwrap()
            .calls
            .push(CallDecl {
                op: "embed_op".to_owned(),
                args: BTreeMap::from([
                    (
                        "ids".to_owned(),
                        CallArg::Buffer {
                            name: "in_ids".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "w".to_owned(),
                        CallArg::Buffer {
                            name: "weight_proj".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "out".to_owned(),
                        CallArg::Buffer {
                            name: "ws_a".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                ]),
                lane: 0,
                after: vec![],
            });

        // 9. Intra-call write aliasing: same buffer bound to In and Out at offset 0.
        g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
            op: "proj_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "st".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "y".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
            lane: 0,
            after: vec![2],
        });

        let err = verify(g).unwrap_err().to_string();
        for expected in [
            "cross-GPU collective launches must execute unconditionally",
            "peer base-address table buffer must have dtype U64",
            "peer base-address table buffer size must equal 8 * group_size",
            "PageTable input role must reference a Paged state",
            "SlotIds input role must reference a PerSeq state",
            "combined call and launch byte_offset reaches or exceeds buffer size bound",
            "CUDA launch grid dimension upper bound must be positive",
            "TMA tensor map byte footprint overflows u64",
            "TMA innermost row byte width must be 16-byte aligned",
            "op cannot mix unconditional launches with when-guarded launches",
            "step Input buffers are not available in load-time Derive/Once programs",
            "load-time Derive and Once programs cannot depend on runtime step vars",
            "declared state is never used",
            "call aliases the same resource across multiple parameters with write access",
        ] {
            assert!(
                err.contains(expected),
                "missing expected diagnostic `{expected}` in:\n{err}"
            );
        }
    }

    #[test]
    fn verifier_rejects_dynamic_tma_offset_block_z_zero_grid_dynamic_alias_and_load_phase_leaks() {
        let mut g = valid_multi_lane_graph();

        // 1. Dynamic byte_offset on a TMA base parameter (even when var.max is 16-byte aligned).
        g.programs.get_mut("forward").unwrap().calls[0].args.insert(
            "w".to_owned(),
            CallArg::Buffer {
                name: "weight_proj".to_owned(),
                byte_offset: ScalarExpr::var("tokens"),
            },
        );

        // 2. CUDA blockDim.z > 64 hardware limit and grid Clamp that evaluates to 0 at var=1.
        g.ops.get_mut("proj_op").unwrap().implementation.launches[0].block = [1, 1, 128];
        g.ops.get_mut("proj_op").unwrap().implementation.launches[0].grid[0] =
            ScalarExpr::clamp(ScalarExpr::var("tokens"), 10, 5);

        // 3. Dynamic Weight size_bytes + unwritten Output + unused Input.
        g.buffers.insert(
            "dyn_weight".to_owned(),
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "w.dyn".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                export: false,
            },
        );
        g.buffers.insert(
            "unwritten_out".to_owned(),
            BufferDecl {
                kind: BufferKind::Output {
                    role: Some(OutputRole::Logprobs),
                },
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        );
        g.buffers.insert(
            "unused_in".to_owned(),
            BufferDecl {
                kind: BufferKind::Input { fill: None },
                dtype: DType::U32,
                size_bytes: ScalarExpr::constant(64),
                export: false,
            },
        );

        // 4. Intra-call write aliasing with dynamic offset (`Var("tokens")` vs `Const(8)`).
        g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
            op: "proj_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::var("tokens"),
                    },
                ),
                (
                    "st".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "y".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(8),
                    },
                ),
            ]),
            lane: 0,
            after: vec![2],
        });

        // 5. Load-time Once program accessing Step Output buffer and dynamic-sized buffer.
        g.programs.insert(
            "load_once".to_owned(),
            ProgramDecl {
                kind: ProgramKind::Once,
                calls: vec![CallDecl {
                    op: "repack_weight".to_owned(),
                    args: BTreeMap::from([
                        (
                            "src".to_owned(),
                            CallArg::Buffer {
                                name: "weight_proj".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ),
                        (
                            "dst".to_owned(),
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
        );

        let err = verify(g).unwrap_err().to_string();
        for expected in [
            "TMA tensor map base buffer byte_offset must be constant",
            "invalid CUDA thread block dimensions",
            "CUDA launch grid dimension can evaluate to 0 at runtime",
            "Weight and Source buffer size_bytes must be constant",
            "declared Output buffer is never written by any Step program",
            "declared Input buffer is never used",
            "call aliases the same resource across multiple parameters with write access",
            "step Output buffers are not available in load-time Derive/Once programs",
            "cannot bind buffers whose size_bytes depends on runtime step vars",
        ] {
            assert!(
                err.contains(expected),
                "missing expected diagnostic `{expected}` in:\n{err}"
            );
        }

        // Distinct constant offsets on the same buffer remain allowed for non-aliasing sub-slices.
        let mut g_ok = valid_multi_lane_graph();
        g_ok.buffers.get_mut("ws_a").unwrap().size_bytes =
            ScalarExpr::add_const(ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64), 64);
        g_ok.programs
            .get_mut("forward")
            .unwrap()
            .calls
            .push(CallDecl {
                op: "proj_op".to_owned(),
                args: BTreeMap::from([
                    (
                        "x".to_owned(),
                        CallArg::Buffer {
                            name: "ws_a".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "w".to_owned(),
                        CallArg::Buffer {
                            name: "weight_proj".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "st".to_owned(),
                        CallArg::State {
                            name: "paged_cache".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "y".to_owned(),
                        CallArg::Buffer {
                            name: "ws_a".to_owned(),
                            byte_offset: ScalarExpr::constant(64),
                        },
                    ),
                ]),
                lane: 0,
                after: vec![2],
            });
        assert!(verify(g_ok).is_ok());
    }

    #[test]
    fn verifier_catches_sm_incompat_tma_swizzle_pack_align_grid_limit_carry_and_multi_step_gaps() {
        assert!(target_sms_compatible(["sm_120", "sm_120a"]));
        assert!(target_sms_compatible(["sm_120", "sm_120f"]));
        assert!(target_sms_compatible(["sm_80", "sm_86"]));
        assert!(!target_sms_compatible(["sm_100a", "sm_120"]));
        assert!(!target_sms_compatible(["sm_80a", "sm_86"]));
        assert!(verify(StepGraph::default()).is_err());

        let mut g = valid_multi_lane_graph();

        // 1. Cross-architecture module mix (`sm_100a` alongside `sm_120`).
        g.modules.get_mut("mod_pack").unwrap().target_sm = "sm_100a".to_owned();

        // 2. TMA SwizzleMode::B32 with 64-byte inner box width + misaligned 64B packed TensorMap.
        g.ops.get_mut("embed_op").unwrap().implementation.launches[0]
            .args
            .push(LaunchArg::Pack(PackStruct {
                total_bytes: 160,
                fields: vec![
                    PackField {
                        byte_offset: 0,
                        width_bytes: 8,
                        value: Box::new(LaunchArg::Param {
                            name: "ids".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        }),
                    },
                    PackField {
                        byte_offset: 8,   // not 64-byte aligned!
                        width_bytes: 136, // must be exact 128 bytes!
                        value: Box::new(LaunchArg::TensorMap(TensorMapDecl {
                            base: TensorMapBase::Param("w".to_owned()),
                            dtype: DType::BF16,
                            dims: vec![32, 64],
                            box_dims: vec![32, 8], // 64 bytes > B32 max 32 bytes!
                            strides: vec![64],
                            swizzle: SwizzleMode::B32,
                        })),
                    },
                ],
            }));

        // 3. Hardware gridDim.y > 65535 and Buffer smaller than 1 element of U64.
        g.ops.get_mut("proj_op").unwrap().implementation.launches[0].grid[1] =
            ScalarExpr::constant(70_000);
        g.buffers.insert(
            "tiny_u64".to_owned(),
            BufferDecl {
                kind: BufferKind::Carry,
                dtype: DType::U64,
                size_bytes: ScalarExpr::constant(4),
                export: false,
            },
        );
        // Read `tiny_u64` Carry buffer without ever writing it, plus Peer/Nccl in Derive.
        g.ops.insert(
            "read_carry".to_owned(),
            OpDecl {
                params: vec![OpParam {
                    name: "c".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::U64 },
                    access: ParamAccess::In,
                }],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "mod_core".to_owned(),
                            entry: "read_c".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [32, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![LaunchArg::Param {
                            name: "c".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        }],
                    }],
                },
            },
        );
        // Second Step program that writes zero Output buffers.
        g.programs.insert(
            "second_step".to_owned(),
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture: false,
                    batch_role: Some(BatchRole {
                        tokens_var: "tokens".to_owned(),
                        seqs_var: None,
                    }),
                },
                calls: vec![CallDecl {
                    op: "read_carry".to_owned(),
                    args: BTreeMap::from([(
                        "c".to_owned(),
                        CallArg::Buffer {
                            name: "tiny_u64".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    )]),
                    lane: 0,
                    after: vec![],
                }],
            },
        );
        // Collective + Peer in load-time Derive program.
        g.programs
            .get_mut("load_derive")
            .unwrap()
            .calls
            .push(CallDecl {
                op: "reduce_op".to_owned(),
                args: BTreeMap::from([
                    (
                        "x".to_owned(),
                        CallArg::Buffer {
                            name: "weight_proj".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "peers".to_owned(),
                        CallArg::Buffer {
                            name: "peer_addrs".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "out".to_owned(),
                        CallArg::Buffer {
                            name: "weight_proj".to_owned(),
                            byte_offset: ScalarExpr::constant(64),
                        },
                    ),
                ]),
                lane: 0,
                after: vec![],
            });
        // Intra-call write aliasing via launch-level offset shift: call passes x@0 and y@64,
        // launch shifts x by +64 -> collides with y@64!
        g.ops.get_mut("proj_op").unwrap().implementation.launches[0].args[0] = LaunchArg::Param {
            name: "x".to_owned(),
            byte_offset: ScalarExpr::constant(64),
        };
        g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
            op: "proj_op".to_owned(),
            args: BTreeMap::from([
                (
                    "x".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "st".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "y".to_owned(),
                    CallArg::Buffer {
                        name: "ws_a".to_owned(),
                        byte_offset: ScalarExpr::constant(64),
                    },
                ),
            ]),
            lane: 0,
            after: vec![2],
        });

        let err = verify(g).unwrap_err().to_string();
        for expected in [
            "declared modules target incompatible NVIDIA SM architectures",
            "packed TensorMap field width must be exactly 128 bytes",
            "packed TensorMap field byte_offset must be 64-byte aligned",
            "TMA innermost box byte width is incompatible with declared swizzle mode",
            "CUDA launch grid dimension exceeds hardware limit",
            "buffer maximum byte size is smaller than one element of its dtype",
            "declared Carry buffer is read but never written or initialized",
            "Step program writes no Output, InOut, Carry, or State",
            "cross-GPU collective ops are not available in load-time Derive/Once programs",
            "Peer base-address table buffers are not available in load-time Derive/Once programs",
            "call aliases the same resource across multiple parameters with write access",
        ] {
            assert!(
                err.contains(expected),
                "missing expected diagnostic `{expected}` in:\n{err}"
            );
        }
    }

    #[test]
    fn verifier_catches_uninitialized_derived_weight_unused_op_params_scalar_bounds_sm86_tma_and_u64_max_when()
     {
        // 1. Seamless `when` coverage all the way to `u64::MAX` must NOT falsely report a tail gap.
        let mut g_max = StepBuilder::new()
            .var("big_var", u64::MAX)
            .buffer(
                "in_x",
                BufferDecl {
                    kind: BufferKind::Input { fill: None },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::constant(64),
                    export: false,
                },
            )
            .buffer(
                "out_y",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::constant(64),
                    export: false,
                },
            )
            .module(
                "m_big",
                ModuleDecl {
                    sha256: sample_sha('c'),
                    source: "blobs/big.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "big_op",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "x".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "y".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "m_big".to_owned(),
                                entry: "k".to_owned(),
                            },
                            grid: [
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [64, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: Some(WhenRange {
                                var: "big_var".to_owned(),
                                min: 1,
                                max: u64::MAX,
                            }),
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
                "step_big",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: false,
                        batch_role: None,
                    },
                    calls: vec![CallDecl {
                        op: "big_op".to_owned(),
                        args: BTreeMap::from([
                            (
                                "x".to_owned(),
                                CallArg::Buffer {
                                    name: "in_x".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                            (
                                "y".to_owned(),
                                CallArg::Buffer {
                                    name: "out_y".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ),
                        ]),
                        lane: 0,
                        after: vec![],
                    }],
                },
            )
            .build();
        assert!(verify(g_max.clone()).is_ok());

        // 2. Now inject: uninitialized derived weight (`bind: None`), unused op param + missing
        //    writable param in a `when` tile, non-integer scalar dtype + scalar overflow,
        //    `sm_86` using TMA/cluster/PDL, oversized cluster, non-multiple grid/cluster,
        //    and TMA outer stride < row0_bytes / > 40-bit limit / dim > 2^32.
        g_max.buffers.insert(
            "uninit_derived_w".to_owned(),
            BufferDecl {
                kind: BufferKind::Weight { bind: None },
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(128),
                export: false,
            },
        );
        g_max.modules.get_mut("m_big").unwrap().target_sm = "sm_86".to_owned();
        let op = g_max.ops.get_mut("big_op").unwrap();
        op.params.push(OpParam {
            name: "unused_p".to_owned(),
            kind: ParamKind::Buffer { dtype: DType::BF16 },
            access: ParamAccess::In,
        });
        op.params.push(OpParam {
            name: "bad_fp4_scalar".to_owned(),
            kind: ParamKind::Scalar {
                dtype: DType::FP4E2M1,
            },
            access: ParamAccess::In,
        });
        op.params.push(OpParam {
            name: "small_u8".to_owned(),
            kind: ParamKind::Scalar { dtype: DType::U8 },
            access: ParamAccess::In,
        });
        let launch = &mut op.implementation.launches[0];
        launch.when = Some(WhenRange {
            var: "big_var".to_owned(),
            min: 1,
            max: 10,
        });
        launch.pdl = true;
        launch.cluster = Some([3, 1, 1]);
        launch.grid[0] = ScalarExpr::constant(5); // not a multiple of cluster[0] = 3
        launch.args.push(LaunchArg::Param {
            name: "bad_fp4_scalar".to_owned(),
            byte_offset: ScalarExpr::constant(0),
        });
        launch.args.push(LaunchArg::Param {
            name: "small_u8".to_owned(),
            byte_offset: ScalarExpr::constant(0),
        });
        launch.args.push(LaunchArg::TensorMap(TensorMapDecl {
            base: TensorMapBase::Param("x".to_owned()),
            dtype: DType::BF16,
            dims: vec![16, 4, (1u64 << 32) + 1],
            box_dims: vec![8, 4, 1],
            strides: vec![32, 16], // strides[1] = 16 < row0_bytes (32)!
            swizzle: SwizzleMode::None,
        }));
        // Second tile forgets to bind writable param `y`!
        let mut second = launch.clone();
        second.when = Some(WhenRange {
            var: "big_var".to_owned(),
            min: 11,
            max: u64::MAX,
        });
        second.cluster = Some([4, 4, 2]); // product 32 > 16!
        second.args = vec![LaunchArg::Param {
            name: "x".to_owned(),
            byte_offset: ScalarExpr::constant(0),
        }];
        op.implementation.launches.push(second);

        let call = &mut g_max.programs.get_mut("step_big").unwrap().calls[0];
        call.args.insert(
            "unused_p".to_owned(),
            CallArg::Buffer {
                name: "in_x".to_owned(),
                byte_offset: ScalarExpr::constant(0),
            },
        );
        call.args.insert(
            "bad_fp4_scalar".to_owned(),
            CallArg::Scalar(ScalarExpr::constant(1)),
        );
        call.args.insert(
            "small_u8".to_owned(),
            CallArg::Scalar(ScalarExpr::constant(500)),
        );

        let err = verify(g_max).unwrap_err().to_string();
        for expected in [
            "derived Weight buffer with bind = None is never written by any Derive or Once program",
            "declared op parameter is never bound by any launch",
            "when-dispatch tile does not bind declared writable op parameter",
            "scalar op parameters bound by ScalarExpr must have an integer dtype",
            "scalar expression upper bound exceeds parameter dtype range",
            "thread-block clusters require sm_90 or newer",
            "programmatic dependent launch (PDL) requires sm_90 or newer",
            "TMA tensor map descriptors require sm_90 or newer",
            "constant CUDA grid dimension must be a multiple of cluster dimension",
            "invalid CUDA thread-block cluster dimensions",
            "TMA global dimension exceeds hardware limit",
            "TMA outer stride is smaller than innermost row byte width",
        ] {
            assert!(
                err.contains(expected),
                "missing expected diagnostic `{expected}` in:\n{err}"
            );
        }
    }

    #[test]
    fn cublaslt_gemm_and_typed_scalar_and_device_sm_compatibility_checks() {
        // SM compatibility matrix (including sm_100a rejected on sm_120).
        assert!(target_sm_compatible_with_device("sm_120", 12, 0));
        assert!(target_sm_compatible_with_device("sm_120a", 12, 0));
        assert!(target_sm_compatible_with_device("sm_120f", 12, 0));
        assert!(!target_sm_compatible_with_device("sm_100a", 12, 0));
        assert!(!target_sm_compatible_with_device("sm_100", 12, 0));
        assert!(!target_sm_compatible_with_device("sm_90a", 12, 0));
        assert!(target_sm_compatible_with_device("sm_90a", 9, 0));
        assert!(target_sm_compatible_with_device("sm_90", 9, 0));
        assert!(target_sm_compatible_with_device("sm_80", 8, 6));
        assert!(!target_sm_compatible_with_device("sm_89", 8, 6));
        assert!(!target_sm_compatible_with_device("sm_86", 9, 0));

        // Negative CublasLtGemm checks: accumulate requires InOut, dimension overflow exceeds buffer cap,
        // and non-const float scalar launch arg is rejected.
        let mut g = valid_multi_lane_graph();
        let proj = g.ops.get_mut("proj_op").unwrap();
        let gemm = &mut proj.implementation.launches[0];
        gemm.target = LaunchTarget::Extern(ExternOp::CublasLtGemm {
            trans_a: false,
            trans_b: true,
            accumulate: true, // `y` is Out, not InOut!
        });
        gemm.args[4] = LaunchArg::scalar_u32(ScalarExpr::constant(1024)); // 128 * 1024 * 2 > ws_b cap!
        let touch = &mut proj.implementation.launches[1];
        touch.args.push(LaunchArg::Scalar {
            expr: ScalarExpr::var("tokens"),
            dtype: DType::F32, // non-const float scalar must be rejected!
        });
        touch.args.push(LaunchArg::Scalar {
            expr: ScalarExpr::constant(300),
            dtype: DType::U8, // exceeds u8::MAX (255)!
        });

        let err = verify(g).unwrap_err().to_string();
        for expected in [
            "CublasLtGemm with accumulate = true requires D parameter to be InOut",
            "CublasLtGemm matrix footprint exceeds bound buffer capacity",
            "float scalar launch arguments must be constant raw IEEE-754 bit patterns",
            "scalar launch expression upper bound exceeds declared dtype range",
        ] {
            assert!(
                err.contains(expected),
                "missing expected diagnostic `{expected}` in:\n{err}"
            );
        }
    }

    #[test]
    fn state_byte_offset_bounds_alignment_aliasing_and_uniform_tpp() {
        // 1. Valid disjoint static offsets on the same merged paged state pass verification.
        let mut g = valid_multi_lane_graph();
        g.ops.insert(
            "dual_plane_op".to_owned(),
            OpDecl {
                params: vec![
                    OpParam {
                        name: "plane_a".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                    OpParam {
                        name: "plane_b".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::InOut,
                    },
                ],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "mod_core".to_owned(),
                            entry: "dual_plane_kernel".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [32, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![
                            LaunchArg::Param {
                                name: "plane_a".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                            LaunchArg::Param {
                                name: "plane_b".to_owned(),
                                byte_offset: ScalarExpr::constant(0),
                            },
                        ],
                    }],
                },
            },
        );
        g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
            op: "dual_plane_op".to_owned(),
            args: BTreeMap::from([
                (
                    "plane_a".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "plane_b".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(128),
                    },
                ),
            ]),
            lane: 0,
            after: vec![1],
        });
        assert!(
            verify(g.clone()).is_ok(),
            "disjoint static state offsets must pass"
        );

        // 2. Out-of-bounds offset, overlapping write alias, and mismatched tokens_per_page fail in one pass.
        let mut bad = g;
        bad.states.insert(
            "bad_paged".to_owned(),
            StateDecl {
                kind: StateKind::Paged {
                    bytes_per_token: 64,
                    tokens_per_page: 32, // mismatches paged_cache's 16
                },
                export: false,
                shard: None,
            },
        );
        let calls = &mut bad.programs.get_mut("forward").unwrap().calls;
        let last = calls.last_mut().unwrap();
        last.args.insert(
            "plane_b".to_owned(),
            CallArg::State {
                name: "paged_cache".to_owned(),
                byte_offset: ScalarExpr::constant(0), // aliases plane_a!
            },
        );
        calls[1].args.insert(
            "st".to_owned(),
            CallArg::State {
                name: "paged_cache".to_owned(),
                byte_offset: ScalarExpr::constant(8192), // >= 256 * 16 = 4096!
            },
        );

        let err = verify(bad).unwrap_err().to_string();
        for expected in [
            "all Paged states in a StepGraph must share the same tokens_per_page",
            "call aliases the same resource across multiple parameters with write access",
            "call state byte_offset reaches or exceeds state unit byte size",
        ] {
            assert!(
                err.contains(expected),
                "missing expected diagnostic `{expected}` in:\n{err}"
            );
        }

        // 3. Unaligned TMA state byte_offset is rejected.
        let mut tma_bad = valid_multi_lane_graph();
        tma_bad.ops.insert(
            "tma_state_op".to_owned(),
            OpDecl {
                params: vec![OpParam {
                    name: "st".to_owned(),
                    kind: ParamKind::State,
                    access: ParamAccess::In,
                }],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "mod_core".to_owned(),
                            entry: "tma_state_k".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [32, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![LaunchArg::TensorMap(TensorMapDecl {
                            base: TensorMapBase::Param("st".to_owned()),
                            dtype: DType::BF16,
                            dims: vec![16, 16],
                            strides: vec![32],
                            box_dims: vec![16, 16],
                            swizzle: SwizzleMode::None,
                        })],
                    }],
                },
            },
        );
        tma_bad
            .programs
            .get_mut("forward")
            .unwrap()
            .calls
            .push(CallDecl {
                op: "tma_state_op".to_owned(),
                args: BTreeMap::from([(
                    "st".to_owned(),
                    CallArg::State {
                        name: "paged_cache".to_owned(),
                        byte_offset: ScalarExpr::constant(8), // not 16-byte aligned!
                    },
                )]),
                lane: 0,
                after: vec![1],
            });
        let tma_err = verify(tma_bad).unwrap_err().to_string();
        assert!(
            tma_err.contains("TMA tensor map base state byte_offset must be 16-byte aligned"),
            "missing TMA state alignment diagnostic:\n{tma_err}"
        );
    }

    #[test]
    fn fp8_e8m0_weight_buffer_and_tma_verify_cleanly() {
        assert_eq!(DType::FP8E8M0.element_bits(), 8);
        assert_eq!(DType::FP8E8M0.scalar_bytes(), Some(1));
        assert_eq!(DType::FP8E8M0.max_int_value(), None);
        assert_eq!(DType::FP8E8M0.bytes_for_elements(32), Some(32));

        let mut g = valid_multi_lane_graph();
        g.buffers.insert(
            "w_scale_e8m0".to_owned(),
            BufferDecl {
                kind: BufferKind::Weight {
                    bind: Some(WeightBind::Tensor {
                        source_name: "layer.scale.e8m0".to_owned(),
                        shard: None,
                    }),
                },
                dtype: DType::FP8E8M0,
                size_bytes: ScalarExpr::constant(256),
                export: false,
            },
        );
        g.ops.insert(
            "consume_e8m0".to_owned(),
            OpDecl {
                params: vec![OpParam {
                    name: "scale".to_owned(),
                    kind: ParamKind::Buffer {
                        dtype: DType::FP8E8M0,
                    },
                    access: ParamAccess::In,
                }],
                implementation: OpImpl {
                    scratch: BTreeMap::new(),
                    launches: vec![LaunchDecl {
                        target: LaunchTarget::Kernel {
                            module: "mod_core".to_owned(),
                            entry: "consume_scale_e8m0".to_owned(),
                        },
                        grid: [
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                            ScalarExpr::constant(1),
                        ],
                        block: [32, 1, 1],
                        shared_mem: ScalarExpr::constant(0),
                        cluster: None,
                        pdl: false,
                        when: None,
                        args: vec![LaunchArg::TensorMap(TensorMapDecl {
                            base: TensorMapBase::Param("scale".to_owned()),
                            dtype: DType::FP8E8M0,
                            dims: vec![16, 16],
                            strides: vec![16],
                            box_dims: vec![16, 16],
                            swizzle: SwizzleMode::None,
                        })],
                    }],
                },
            },
        );
        g.programs.get_mut("forward").unwrap().calls.push(CallDecl {
            op: "consume_e8m0".to_owned(),
            args: BTreeMap::from([(
                "scale".to_owned(),
                CallArg::Buffer {
                    name: "w_scale_e8m0".to_owned(),
                    byte_offset: ScalarExpr::constant(0),
                },
            )]),
            lane: 0,
            after: vec![1],
        });

        verify(g).expect("FP8E8M0 weight buffer and TMA descriptor must verify");
    }
}
