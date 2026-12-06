//! Single-pass exhaustive static verifier and proof-carrying [`VerifiedStepGraph`].

mod ops;
mod programs;
mod resources;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::ir::{BufferKind, Diagnostic, ScalarExpr, StepGraph, TensorMapDecl, VerifyErrors};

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
