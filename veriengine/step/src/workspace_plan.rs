//! Deterministic pure-CPU workspace & op-local temporary lifetime analysis and shared-arena
//! memory packing.
//!
//! Computes conflict-free 256-byte-aligned byte offsets inside a single shared GPU workspace
//! arena for every `BufferKind::Workspace` AND every call-scoped `OpDecl.locals` temporary in a
//! [`VerifiedStepGraph`], honoring multi-lane vector-clock happens-before semantics via
//! [`crate::schedule::ScheduleAnalysis`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ir::{
    BufId, BufferKind, CallArg, CallId, DimExpr, LocalIdx, ProgramDecl, ProgramId, StepGraphIr,
    max_dim_bound_with_groups, substitute_dim_params,
};
use crate::schedule::ScheduleAnalysis;
use crate::verify::VerifiedStepGraph;

/// Byte alignment enforced for every packed workspace slice (satisfies TMA 16B and coalesced 256B loads).
pub const WORKSPACE_ALIGNMENT_BYTES: u64 = 256;

/// Packed byte range assigned to one temporary allocation inside the shared workspace arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceSlot {
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

/// Unique key identifying one call-scoped op-local temporary in the shared workspace arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CallLocalKey {
    pub program: ProgramId,
    pub call: CallId,
    pub local: LocalIdx,
}

/// Complete deterministic shared-arena layout for all `BufferKind::Workspace` buffers and
/// call-scoped `OpDecl.locals` temporaries in a graph.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspacePlan {
    /// Total shared arena allocation size in bytes (`0` when no temporary allocations exist).
    pub total_arena_bytes: u64,
    /// Sum of individual unshared upper-bound sizes in bytes.
    pub unshared_total_bytes: u64,
    /// Fixed byte offset and maximum size for every declared `BufferKind::Workspace` buffer.
    pub slots: BTreeMap<BufId, WorkspaceSlot>,
    /// Fixed byte offset and maximum size for every call-scoped `OpDecl.locals` temporary.
    pub local_slots: BTreeMap<CallLocalKey, WorkspaceSlot>,
}

impl WorkspacePlan {
    /// Bytes saved by lifetime-based workspace sharing compared to separate allocations.
    #[must_use]
    pub fn saved_bytes(&self) -> u64 {
        self.unshared_total_bytes
            .saturating_sub(self.total_arena_bytes)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AllocItem {
    Workspace(BufId),
    CallLocal(CallLocalKey),
}

/// Computes a deterministic, multi-lane-safe shared-arena [`WorkspacePlan`] for `verified`.
///
/// Two temporary items (graph `Workspace` buffers or call-scoped `OpDecl.locals`) may share
/// overlapping byte offsets only when neither is an exported workspace (`export: true`) and, in
/// **every** program where both are active, every call touching item `A` strictly happens-before
/// every call touching item `B` (or vice versa) according to [`ScheduleAnalysis`].
pub fn plan_workspace_reuse(verified: &VerifiedStepGraph) -> WorkspacePlan {
    let graph = &verified.graph().0;
    let mut sizes: BTreeMap<AllocItem, u64> = BTreeMap::new();
    let mut exported_ws: BTreeSet<BufId> = BTreeSet::new();
    let mut unshared_total_bytes = 0u64;

    for (idx, decl) in (0u32..).zip(&graph.buffers) {
        if !matches!(decl.kind, BufferKind::Workspace) {
            continue;
        }
        let buf_id = BufId(idx);
        let max_bytes = decl.max_bytes(&graph.vars).unwrap_or(0);
        if decl.export {
            exported_ws.insert(buf_id);
        }
        unshared_total_bytes = unshared_total_bytes.saturating_add(max_bytes);
        sizes.insert(AllocItem::Workspace(buf_id), max_bytes);
    }

    // Collect every call-scoped op-local temporary across all programs.
    for (p_idx, prog) in (0u32..).zip(&graph.programs) {
        let pid = ProgramId(p_idx);
        for call in &prog.calls {
            let Some(op) = graph.op(call.op) else {
                continue;
            };
            if op.locals.is_empty() {
                continue;
            }
            let dim_bindings: Vec<Option<&DimExpr>> = call
                .args
                .iter()
                .map(|arg| match arg {
                    CallArg::Dim(e) => Some(e),
                    _ => None,
                })
                .collect();
            for (l_idx, local) in (0u16..).zip(&op.locals) {
                let bytes = substitute_dim_params(&DimExpr::product(&local.shape), &dim_bindings)
                    .ok()
                    .and_then(|e| max_dim_bound_with_groups(&e, &graph.vars, &graph.groups).ok())
                    .and_then(|elems| local.dtype.bytes_for_elements(elems))
                    .unwrap_or(0);
                let key = CallLocalKey {
                    program: pid,
                    call: call.id,
                    local: LocalIdx(l_idx),
                };
                unshared_total_bytes = unshared_total_bytes.saturating_add(bytes);
                sizes.insert(AllocItem::CallLocal(key), bytes);
            }
        }
    }

    if sizes.is_empty() {
        return WorkspacePlan::default();
    }

    let mut conflicts: BTreeMap<AllocItem, BTreeSet<AllocItem>> = sizes
        .keys()
        .copied()
        .map(|item| (item, BTreeSet::new()))
        .collect();

    // Exported workspaces never alias with any other allocation.
    let all_items: Vec<AllocItem> = sizes.keys().copied().collect();
    for &exp_id in &exported_ws {
        let exp_item = AllocItem::Workspace(exp_id);
        for &other in &all_items {
            if other != exp_item {
                if let Some(s) = conflicts.get_mut(&exp_item) {
                    s.insert(other);
                }
                if let Some(s) = conflicts.get_mut(&other) {
                    s.insert(exp_item);
                }
            }
        }
    }

    // Record lifetime interference across every program.
    for (p_idx, prog) in (0u32..).zip(&graph.programs) {
        record_program_conflicts(graph, ProgramId(p_idx), prog, &sizes, &mut conflicts);
    }

    // Deterministic Largest-First First-Fit packing (tie-broken by AllocItem ordering).
    let mut order: Vec<(AllocItem, u64)> = sizes.iter().map(|(&k, &v)| (k, v)).collect();
    order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut placed: BTreeMap<AllocItem, WorkspaceSlot> = BTreeMap::new();
    let mut total_arena_bytes = 0u64;

    for (item, size_bytes) in order {
        let aligned_size = align_up(size_bytes, WORKSPACE_ALIGNMENT_BYTES);
        let mut blocked: Vec<(u64, u64)> = Vec::new();
        if let Some(neighbors) = conflicts.get(&item) {
            for neighbor in neighbors {
                if let Some(slot) = placed.get(neighbor) {
                    let end = slot
                        .offset_bytes
                        .saturating_add(align_up(slot.size_bytes, WORKSPACE_ALIGNMENT_BYTES));
                    blocked.push((slot.offset_bytes, end));
                }
            }
        }
        blocked.sort_unstable();

        let mut candidate_offset = 0u64;
        for (start, end) in blocked {
            let candidate_end = candidate_offset.saturating_add(aligned_size);
            if candidate_end <= start {
                break;
            }
            if candidate_offset < end {
                candidate_offset = align_up(end, WORKSPACE_ALIGNMENT_BYTES);
            }
        }

        let end = candidate_offset.saturating_add(aligned_size);
        total_arena_bytes = total_arena_bytes.max(end);
        placed.insert(
            item,
            WorkspaceSlot {
                offset_bytes: candidate_offset,
                size_bytes,
            },
        );
    }

    let mut slots = BTreeMap::new();
    let mut local_slots = BTreeMap::new();
    for (item, slot) in placed {
        match item {
            AllocItem::Workspace(buf_id) => {
                slots.insert(buf_id, slot);
            }
            AllocItem::CallLocal(key) => {
                local_slots.insert(key, slot);
            }
        }
    }

    WorkspacePlan {
        total_arena_bytes,
        unshared_total_bytes,
        slots,
        local_slots,
    }
}

fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    val.saturating_add(align - 1) / align * align
}

fn record_program_conflicts(
    graph: &StepGraphIr,
    pid: ProgramId,
    prog: &ProgramDecl,
    sizes: &BTreeMap<AllocItem, u64>,
    conflicts: &mut BTreeMap<AllocItem, BTreeSet<AllocItem>>,
) {
    if prog.calls.is_empty() {
        return;
    }
    let schedule = ScheduleAnalysis::from_verified(&prog.calls);
    let mut item_uses: BTreeMap<AllocItem, Vec<usize>> = BTreeMap::new();

    for (idx, call) in prog.calls.iter().enumerate() {
        let mut touched = BTreeSet::new();
        for arg in &call.args {
            if let CallArg::Buffer { buf, .. } = arg {
                let target_buf = match graph.buf(*buf).map(|b| b.kind) {
                    Some(
                        BufferKind::Peer { target, .. } | BufferKind::Multicast { target, .. },
                    ) => target,
                    _ => *buf,
                };
                let item = AllocItem::Workspace(target_buf);
                if sizes.contains_key(&item) && touched.insert(item) {
                    item_uses.entry(item).or_default().push(idx);
                }
            }
        }
        if let Some(op) = graph.op(call.op) {
            for (l_idx, _) in (0u16..).zip(&op.locals) {
                let item = AllocItem::CallLocal(CallLocalKey {
                    program: pid,
                    call: call.id,
                    local: LocalIdx(l_idx),
                });
                if sizes.contains_key(&item) {
                    item_uses.entry(item).or_default().push(idx);
                }
            }
        }
    }

    let active: Vec<(AllocItem, &Vec<usize>)> = item_uses.iter().map(|(&k, v)| (k, v)).collect();
    for i in 0..active.len() {
        for j in (i + 1)..active.len() {
            let (item_a, uses_a) = active[i];
            let (item_b, uses_b) = active[j];
            let a_before_b = schedule.all_happens_before(uses_a, uses_b);
            let b_before_a = schedule.all_happens_before(uses_b, uses_a);
            if !a_before_b && !b_before_a {
                if let Some(s) = conflicts.get_mut(&item_a) {
                    s.insert(item_b);
                }
                if let Some(s) = conflicts.get_mut(&item_b) {
                    s.insert(item_a);
                }
            }
        }
    }
}
