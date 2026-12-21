//! Single-pass exhaustive static verifier and proof-carrying [`VerifiedStepGraph`].

mod ops;
mod programs;
mod resources;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::ir::{
    Access, BufId, BufferDecl, BufferKind, DType, Diagnostic, DimExpr, LaunchAction, ModuleId,
    OpId, ProgramId, ProgramKind, StateId, StepGraph, StepGraphIr, TensorMapDecl, VarId,
    VerifyErrors, WeightOrigin, collect_dim_vars, max_dim_bound_with_groups,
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
const GRAPH_DIGEST_DOMAIN: &[u8] = b"veriengine.step.graph\0";

/// Proof-carrying wrapper around a [`StepGraph`] that has passed full static verification.
///
/// Downstream runtimes accept only `VerifiedStepGraph` and skip redundant static validation
/// on hot execution paths.
#[must_use]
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
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(GRAPH_DIGEST_DOMAIN);
        if let Ok(bytes) = serde_json::to_vec(&self.0) {
            hasher.update(u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_le_bytes());
            hasher.update(&bytes);
        }
        hasher.finalize().into()
    }

    /// Lowercase 64-character hex encoding of [`VerifiedStepGraph::digest`].
    #[must_use]
    pub fn digest_hex(&self) -> String {
        crate::encode_hex_32(&self.digest())
    }
}

/// Runs exhaustive single-pass static verification over `graph`, collecting every error
/// rather than stopping at the first failure.
pub fn verify(graph: StepGraph) -> Result<VerifiedStepGraph, VerifyErrors> {
    let mut ctx = VerifyCtx::new(&graph.0);
    ctx.check_vars();
    ctx.check_groups();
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
    graph: &'a StepGraphIr,
    errors: VerifyErrors,
    buffer_max_bytes: BTreeMap<BufId, u64>,
    used_vars: BTreeSet<VarId>,
    used_states: BTreeSet<StateId>,
    used_modules: BTreeSet<ModuleId>,
    used_ops: BTreeSet<OpId>,
    used_buffers: BTreeSet<BufId>,
    step_written_buffers: BTreeSet<BufId>,
    per_step_has_observable_write: BTreeMap<ProgramId, bool>,
    init_written_weights: BTreeSet<BufId>,
    written_carry_buffers: BTreeSet<BufId>,
    op_is_collective: BTreeMap<OpId, bool>,
    op_has_send: BTreeMap<OpId, bool>,
}

impl<'a> VerifyCtx<'a> {
    fn new(graph: &'a StepGraphIr) -> Self {
        Self {
            graph,
            errors: VerifyErrors::new(),
            buffer_max_bytes: BTreeMap::new(),
            used_vars: BTreeSet::new(),
            used_states: BTreeSet::new(),
            used_modules: BTreeSet::new(),
            used_ops: BTreeSet::new(),
            used_buffers: BTreeSet::new(),
            step_written_buffers: BTreeSet::new(),
            per_step_has_observable_write: BTreeMap::new(),
            init_written_weights: BTreeSet::new(),
            written_carry_buffers: BTreeSet::new(),
            op_is_collective: BTreeMap::new(),
            op_has_send: BTreeMap::new(),
        }
    }

    /// Validates a graph-scoped [`DimExpr`] (`VarId`/`Rank`, never `ParamIdx`) and returns its max bound.
    fn check_graph_expr(&mut self, subject: &str, expr: &DimExpr) -> Option<u64> {
        let mut referenced_vars = BTreeSet::new();
        collect_dim_vars(expr, &mut referenced_vars);
        for id in referenced_vars {
            if id.index() < self.graph.vars.len() {
                self.used_vars.insert(id);
            }
        }
        match max_dim_bound_with_groups(expr, &self.graph.vars, &self.graph.groups) {
            Ok(bound) => Some(bound),
            Err(err) => {
                self.errors.push(Diagnostic::verify(
                    subject,
                    "valid bounded graph-scoped DimExpr",
                    err.to_string(),
                    "invalid graph dimension expression",
                ));
                None
            }
        }
    }

    fn check_vars(&mut self) {
        let mut seen = BTreeSet::new();
        for (idx, var) in self.graph.vars.iter().enumerate() {
            if var.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("vars[{idx}].name"),
                    "non-empty var name",
                    "empty string",
                    "var name must not be empty",
                ));
            } else if !seen.insert(var.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    format!("vars.{}", var.name),
                    "unique var name",
                    &var.name,
                    "duplicate var name in StepGraph",
                ));
            }
            if var.max == 0 {
                self.errors.push(Diagnostic::verify(
                    format!("vars.{}.max", var.name),
                    ">= 1",
                    "0",
                    "var max upper bound must be positive",
                ));
            }
            if var.min > var.max {
                self.errors.push(Diagnostic::verify(
                    format!("vars.{}.min", var.name),
                    format!("<= {}", var.max),
                    var.min.to_string(),
                    "var min lower bound exceeds max upper bound",
                ));
            }
        }
    }

    fn check_groups(&mut self) {
        let mut seen = BTreeSet::new();
        for (idx, group) in self.graph.groups.iter().enumerate() {
            if group.name.is_empty() {
                self.errors.push(Diagnostic::verify(
                    format!("groups[{idx}].name"),
                    "non-empty group name",
                    "empty string",
                    "topology group name must not be empty",
                ));
            } else if !seen.insert(group.name.clone()) {
                self.errors.push(Diagnostic::verify(
                    format!("groups.{}", group.name),
                    "unique topology group name",
                    &group.name,
                    "duplicate topology group name",
                ));
            }
            if group.size == 0 {
                self.errors.push(Diagnostic::verify(
                    format!("groups.{}.size", group.name),
                    ">= 1",
                    "0",
                    "topology group size must be positive",
                ));
            }
        }
    }

    fn check_unused(&mut self) {
        for (idx, var) in (0u32..).zip(&self.graph.vars) {
            let id = VarId(idx);
            if !self.used_vars.contains(&id) {
                self.errors.push(Diagnostic::verify(
                    format!("vars.{}", var.name),
                    "referenced by at least one buffer or program call",
                    "unused",
                    "declared var is never used",
                ));
            }
        }
        // Note: declared topology `groups` are intentionally allowed without in-graph
        // StateShard/Peer/Multicast/Collective references because external `WeightBindings`
        // validate group-sharded weight bindings (`Shard` / `ByGroup`) against `graph.groups`.
        for (idx, module) in (0u32..).zip(&self.graph.modules) {
            let id = ModuleId(idx);
            if !self.used_modules.contains(&id) {
                self.errors.push(Diagnostic::verify(
                    format!("modules.{}", module.name),
                    "referenced by at least one op kernel launch",
                    "unused",
                    "declared module is never used",
                ));
            }
        }
        for (idx, state) in (0u32..).zip(&self.graph.states) {
            let id = StateId(idx);
            if !self.used_states.contains(&id) {
                self.errors.push(Diagnostic::verify(
                    format!("states.{}", state.name),
                    "referenced by at least one program call",
                    "unused",
                    "declared state is never used",
                ));
            }
        }
        for (idx, op) in (0u32..).zip(&self.graph.ops) {
            let id = OpId(idx);
            if !self.used_ops.contains(&id) {
                self.errors.push(Diagnostic::verify(
                    format!("ops.{}", op.name),
                    "called by at least one program",
                    "unused",
                    "declared op is never called",
                ));
            }
        }
        for (idx, buf) in (0u32..).zip(&self.graph.buffers) {
            let id = BufId(idx);
            if !self.used_buffers.contains(&id) {
                self.errors.push(Diagnostic::verify(
                    format!("buffers.{}", buf.name),
                    "referenced by at least one program call",
                    "unused",
                    "declared buffer is never used",
                ));
            }
            if matches!(
                buf.kind,
                BufferKind::Weight {
                    origin: WeightOrigin::Derived
                }
            ) && !self.init_written_weights.contains(&id)
            {
                self.errors.push(Diagnostic::verify(
                    format!("buffers.{}", buf.name),
                    "written by at least one Init program",
                    "never written in Init",
                    "Derived Weight buffer must be initialized by an Init program",
                ));
            }
            if matches!(buf.kind, BufferKind::Io(Access::Out))
                && !self.step_written_buffers.contains(&id)
            {
                self.errors.push(Diagnostic::verify(
                    format!("buffers.{}", buf.name),
                    "written by at least one Step program",
                    "never written in Step",
                    "Output buffer is never written by any Step program",
                ));
            }
            if matches!(buf.kind, BufferKind::Carry) && !self.written_carry_buffers.contains(&id) {
                self.errors.push(Diagnostic::verify(
                    format!("buffers.{}", buf.name),
                    "written by at least one Init or Step program",
                    "never written",
                    "Carry buffer is never written by any program",
                ));
            }
        }
        for (idx, prog) in (0u32..).zip(&self.graph.programs) {
            let pid = ProgramId(idx);
            if matches!(prog.kind, ProgramKind::Step { .. })
                && !self
                    .per_step_has_observable_write
                    .get(&pid)
                    .copied()
                    .unwrap_or(false)
            {
                self.errors.push(Diagnostic::verify(
                    format!("programs.{}", prog.name),
                    "at least one write to Io(Out|InOut), Carry, or State",
                    "no observable writes",
                    "Step program produces no observable output or persistent state mutation",
                ));
            }
        }
    }
}

/// Computes the total global memory byte footprint touched by concrete TMA dimensions and strides.
pub fn tensormap_footprint_bytes_from_values(
    dtype: DType,
    dims: &[u64],
    strides: &[u64],
) -> Option<u64> {
    if dims.is_empty() || strides.len() + 1 != dims.len() {
        return None;
    }
    if dims[0] == 0 {
        return None;
    }
    let row0 = dtype.bytes_for_elements(dims[0])?;
    let mut total = row0;
    for (&dim, &stride) in dims[1..].iter().zip(strides.iter()) {
        if dim == 0 {
            return None;
        }
        let span = dim.checked_sub(1)?.checked_mul(stride)?;
        total = total.checked_add(span)?;
    }
    Some(total)
}

/// Computes the total global memory byte footprint touched by a constant TMA descriptor.
/// Returns `None` when any dimension or stride is dynamic (`!is_const()`) or overflows `u64`.
pub fn tensormap_footprint_bytes(tm: &TensorMapDecl) -> Option<u64> {
    if tm.dims.is_empty() || tm.strides.len() + 1 != tm.dims.len() {
        return None;
    }
    let mut dims = Vec::with_capacity(tm.dims.len());
    for d in &tm.dims {
        if !d.is_const() {
            return None;
        }
        dims.push(crate::ir::eval_dim_vars(d, &[]).ok()?);
    }
    let mut strides = Vec::with_capacity(tm.strides.len());
    for s in &tm.strides {
        if !s.is_const() {
            return None;
        }
        strides.push(crate::ir::eval_dim_vars(s, &[]).ok()?);
    }
    tensormap_footprint_bytes_from_values(tm.dtype, &dims, &strides)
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

/// Returns `true` when `s` is a valid NVIDIA SM architecture tag.
pub fn is_valid_target_sm(s: &str) -> bool {
    parse_target_sm(s).is_some()
}

/// Checks whether a set of `target_sm` tags can all execute on at least one common NVIDIA GPU.
pub fn target_sms_compatible<'a>(tags: impl IntoIterator<Item = &'a str>) -> bool {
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

/// Validates a standalone lowercase 64-hex SHA-256 digest.
pub fn is_valid_sha256(s: &str) -> bool {
    is_valid_sha256_hex(s)
}

/// Statically verifies that `candidate` preserves all hot-swap (`swap_graph`) compatibility
/// invariants relative to `base`: identical topology groups, dynamic states, resident
/// `Weight`/`Staging`/`Carry` buffers, and `Init` programs (with their invoked ops and modules).
pub fn verify_swap_graph_compatible(
    base: &StepGraph,
    candidate: &StepGraph,
) -> Result<(), VerifyErrors> {
    let base = &base.0;
    let candidate = &candidate.0;
    let mut errors = VerifyErrors::new();

    if base.groups != candidate.groups {
        errors.push(Diagnostic::verify(
            "swap_graph.groups",
            format!("{:?}", base.groups),
            format!("{:?}", candidate.groups),
            "candidate altered topology groups (breaks swap_graph compatibility)",
        ));
    }
    if base.states != candidate.states {
        errors.push(Diagnostic::verify(
            "swap_graph.states",
            "identical StateDecl layout",
            "modified states",
            "candidate altered persistent state declarations (breaks swap_graph compatibility)",
        ));
    }

    let is_resident = |b: &&BufferDecl| {
        b.export
            || matches!(
                b.kind,
                BufferKind::Weight { .. }
                    | BufferKind::Staging
                    | BufferKind::Carry
                    | BufferKind::Peer { .. }
                    | BufferKind::Multicast { .. }
            )
    };
    let base_resident: BTreeMap<&str, &BufferDecl> = base
        .buffers
        .iter()
        .filter(is_resident)
        .map(|b| (b.name.as_str(), b))
        .collect();
    let cand_resident: BTreeMap<&str, &BufferDecl> = candidate
        .buffers
        .iter()
        .filter(is_resident)
        .map(|b| (b.name.as_str(), b))
        .collect();

    for (name, base_buf) in &base_resident {
        match cand_resident.get(name) {
            Some(cand_buf) if resident_buffers_equivalent(base, base_buf, candidate, cand_buf) => {}
            Some(_) => errors.push(Diagnostic::verify(
                format!("swap_graph.buffers.{name}"),
                "unchanged resident Weight/Staging/Carry/exported/Peer/Multicast declaration",
                "modified buffer declaration",
                "candidate modified a resident buffer (breaks swap_graph compatibility)",
            )),
            None => errors.push(Diagnostic::verify(
                format!("swap_graph.buffers.{name}"),
                "present resident Weight/Staging/Carry/exported/Peer/Multicast buffer",
                "removed",
                "candidate removed a resident buffer (breaks swap_graph compatibility)",
            )),
        }
    }
    for name in cand_resident.keys() {
        if !base_resident.contains_key(name) {
            errors.push(Diagnostic::verify(
                format!("swap_graph.buffers.{name}"),
                "no newly introduced resident Weight/Staging/Carry/exported/Peer/Multicast buffers",
                *name,
                "candidate introduced a new resident buffer (breaks swap_graph compatibility)",
            ));
        }
    }

    // Init programs (plus all ops and modules they invoke) must remain semantically identical.
    let cand_inits: BTreeMap<&str, &crate::ir::ProgramDecl> = candidate
        .programs
        .iter()
        .filter(|p| matches!(p.kind, ProgramKind::Init))
        .map(|p| (p.name.as_str(), p))
        .collect();

    for base_prog in base
        .programs
        .iter()
        .filter(|p| matches!(p.kind, ProgramKind::Init))
    {
        let Some(cand_prog) = cand_inits.get(base_prog.name.as_str()) else {
            errors.push(Diagnostic::verify(
                format!("swap_graph.programs.{}", base_prog.name),
                "unchanged load-time Init program",
                "removed",
                "candidate removed a load-time Init program (breaks swap_graph compatibility)",
            ));
            continue;
        };
        if !init_programs_equivalent(base, base_prog, candidate, cand_prog) {
            errors.push(Diagnostic::verify(
                format!("swap_graph.programs.{}", base_prog.name),
                "unchanged load-time Init program, ops, and modules",
                "modified",
                "candidate altered a load-time Init program or its invoked ops/modules",
            ));
        }
    }
    for name in cand_inits.keys() {
        if !base
            .programs
            .iter()
            .any(|p| matches!(p.kind, ProgramKind::Init) && p.name == *name)
        {
            errors.push(Diagnostic::verify(
                format!("swap_graph.programs.{name}"),
                "no newly introduced Init program",
                *name,
                "candidate introduced a new load-time Init program",
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn resident_buffers_equivalent(
    base: &StepGraphIr,
    base_buf: &BufferDecl,
    cand: &StepGraphIr,
    cand_buf: &BufferDecl,
) -> bool {
    if base_buf.name != cand_buf.name
        || base_buf.dtype != cand_buf.dtype
        || base_buf.shape != cand_buf.shape
        || base_buf.export != cand_buf.export
    {
        return false;
    }
    match (base_buf.kind, cand_buf.kind) {
        (
            BufferKind::Peer {
                group: bg,
                target: bt,
            },
            BufferKind::Peer {
                group: cg,
                target: ct,
            },
        )
        | (
            BufferKind::Multicast {
                group: bg,
                target: bt,
            },
            BufferKind::Multicast {
                group: cg,
                target: ct,
            },
        ) => {
            bg == cg
                && base.buf(bt).map(|b| b.name.as_str()) == cand.buf(ct).map(|b| b.name.as_str())
        }
        (bk, ck) => bk == ck,
    }
}

fn init_programs_equivalent(
    base: &StepGraphIr,
    base_prog: &crate::ir::ProgramDecl,
    cand: &StepGraphIr,
    cand_prog: &crate::ir::ProgramDecl,
) -> bool {
    if base_prog.calls.len() != cand_prog.calls.len() {
        return false;
    }
    for (bc, cc) in base_prog.calls.iter().zip(cand_prog.calls.iter()) {
        if bc.lane != cc.lane || bc.after != cc.after || bc.args.len() != cc.args.len() {
            return false;
        }
        let (Some(bo), Some(co)) = (base.op(bc.op), cand.op(cc.op)) else {
            return false;
        };
        if bo.name != co.name || bo.params != co.params || bo.locals != co.locals {
            return false;
        }
        if bo.launches.len() != co.launches.len() {
            return false;
        }
        for (bl, cl) in bo.launches.iter().zip(co.launches.iter()) {
            if bl.when != cl.when {
                return false;
            }
            match (&bl.action, &cl.action) {
                (
                    LaunchAction::Kernel {
                        module: bm,
                        entry: be,
                        grid: bg,
                        block: bb,
                        shared_mem: bs,
                        cluster: bcl,
                        pdl: bpdl,
                        args: bargs,
                    },
                    LaunchAction::Kernel {
                        module: cm,
                        entry: ce,
                        grid: cg,
                        block: cb,
                        shared_mem: cs,
                        cluster: ccl,
                        pdl: cpdl,
                        args: cargs,
                    },
                ) => {
                    if be != ce
                        || bg != cg
                        || bb != cb
                        || bs != cs
                        || bcl != ccl
                        || bpdl != cpdl
                        || bargs != cargs
                    {
                        return false;
                    }
                    if base.module(*bm) != cand.module(*cm) {
                        return false;
                    }
                }
                (a, b) if a == b => {}
                _ => return false,
            }
        }
        for (ba, ca) in bc.args.iter().zip(cc.args.iter()) {
            match (ba, ca) {
                (
                    crate::ir::CallArg::Buffer {
                        buf: bb,
                        byte_offset: boff,
                    },
                    crate::ir::CallArg::Buffer {
                        buf: cb,
                        byte_offset: coff,
                    },
                ) => {
                    if boff != coff
                        || base.buf(*bb).map(|b| &b.name) != cand.buf(*cb).map(|b| &b.name)
                    {
                        return false;
                    }
                }
                (
                    crate::ir::CallArg::State {
                        state: bs,
                        byte_offset: boff,
                    },
                    crate::ir::CallArg::State {
                        state: cs,
                        byte_offset: coff,
                    },
                ) => {
                    if boff != coff
                        || base.state(*bs).map(|s| &s.name) != cand.state(*cs).map(|s| &s.name)
                    {
                        return false;
                    }
                }
                (crate::ir::CallArg::Dim(bd), crate::ir::CallArg::Dim(cd)) => {
                    if bd != cd {
                        return false;
                    }
                }
                (crate::ir::CallArg::Const(bc), crate::ir::CallArg::Const(cc)) => {
                    if bc != cc {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}
