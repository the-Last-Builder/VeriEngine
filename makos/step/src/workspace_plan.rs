//! Deterministic pure-CPU workspace lifetime analysis and shared-arena memory packing.
//!
//! Computes conflict-free byte offsets inside a single shared GPU workspace arena for every
//! `BufferKind::Workspace` declared in a [`VerifiedStepGraph`], honoring both serial call order
//! and multi-lane vector-clock happens-before semantics across all programs.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ir::{BufferKind, CallArg, ProgramDecl, StepGraph};
use crate::verify::VerifiedStepGraph;

/// Byte alignment enforced for every packed workspace slice (satisfies TMA 16B and coalesced 256B loads).
pub const WORKSPACE_ALIGNMENT_BYTES: u64 = 256;

/// Packed byte range assigned to one `BufferKind::Workspace` inside the shared workspace arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceSlot {
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

/// Complete deterministic shared-arena layout for all `BufferKind::Workspace` buffers in a graph.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspacePlan {
    /// Total shared arena allocation size in bytes (`0` when the graph declares no workspaces).
    pub total_arena_bytes: u64,
    /// Sum of individual unshared workspace upper-bound sizes in bytes.
    pub unshared_total_bytes: u64,
    /// Fixed byte offset and maximum size for every declared `BufferKind::Workspace` buffer.
    pub slots: BTreeMap<String, WorkspaceSlot>,
}

impl WorkspacePlan {
    /// Bytes saved by lifetime-based workspace sharing compared to separate allocations.
    #[must_use]
    pub fn saved_bytes(&self) -> u64 {
        self.unshared_total_bytes
            .saturating_sub(self.total_arena_bytes)
    }
}

/// Computes a deterministic, multi-lane-safe shared-arena [`WorkspacePlan`] for `verified`.
///
/// Two workspace buffers `A` and `B` may share overlapping byte offsets only when neither is
/// marked `export: true` and, in **every** program where both are referenced, every call touching
/// `A` strictly happens-before every call touching `B` (or vice versa) according to the exact same
/// lane + `after` vector clock enforced by [`crate::verify`]. Exported workspaces are never
/// aliased with any other workspace so their final written bytes remain intact through step
/// completion.
pub fn plan_workspace_reuse(verified: &VerifiedStepGraph) -> WorkspacePlan {
    let graph = verified.graph();
    let mut sizes: BTreeMap<String, u64> = BTreeMap::new();
    let mut exported_ws: BTreeSet<String> = BTreeSet::new();
    let mut unshared_total_bytes = 0u64;

    for (name, decl) in &graph.buffers {
        if !matches!(decl.kind, BufferKind::Workspace) {
            continue;
        }
        let max_bytes = decl.size_bytes.max_bound(&graph.vars).unwrap_or(0);
        sizes.insert(name.clone(), max_bytes);
        if decl.export {
            exported_ws.insert(name.clone());
        }
        unshared_total_bytes = unshared_total_bytes.saturating_add(max_bytes);
    }

    if sizes.is_empty() {
        return WorkspacePlan::default();
    }

    let ws_names: Vec<String> = sizes.keys().cloned().collect();
    let mut conflicts: BTreeMap<String, BTreeSet<String>> = ws_names
        .iter()
        .map(|name| (name.clone(), BTreeSet::new()))
        .collect();

    for exp_name in &exported_ws {
        for other_name in &ws_names {
            if other_name != exp_name {
                if let Some(set) = conflicts.get_mut(exp_name) {
                    set.insert(other_name.clone());
                }
                if let Some(set) = conflicts.get_mut(other_name) {
                    set.insert(exp_name.clone());
                }
            }
        }
    }

    for prog in graph.programs.values() {
        record_program_conflicts(graph, prog, &sizes, &mut conflicts);
    }

    // Deterministic greedy offset packing sorted by descending size, breaking ties by name.
    let mut order: Vec<(String, u64)> = sizes.into_iter().collect();
    order.sort_by(|(na, sa), (nb, sb)| sb.cmp(sa).then_with(|| na.cmp(nb)));

    let mut slots: BTreeMap<String, WorkspaceSlot> = BTreeMap::new();
    let mut total_arena_bytes = 0u64;

    for (name, size) in order {
        let aligned_size = align_up(size.max(1), WORKSPACE_ALIGNMENT_BYTES);
        let mut occupied: Vec<(u64, u64)> = Vec::new();
        if let Some(peers) = conflicts.get(&name) {
            for peer in peers {
                if let Some(slot) = slots.get(peer) {
                    let end = slot.offset_bytes.saturating_add(align_up(
                        slot.size_bytes.max(1),
                        WORKSPACE_ALIGNMENT_BYTES,
                    ));
                    occupied.push((slot.offset_bytes, end));
                }
            }
        }
        occupied.sort_unstable();

        let mut candidate_offset = 0u64;
        for (occ_start, occ_end) in occupied {
            if candidate_offset.saturating_add(aligned_size) <= occ_start {
                break;
            }
            if candidate_offset < occ_end {
                candidate_offset = align_up(occ_end, WORKSPACE_ALIGNMENT_BYTES);
            }
        }

        let end = candidate_offset.saturating_add(size);
        total_arena_bytes = total_arena_bytes.max(end);
        slots.insert(
            name,
            WorkspaceSlot {
                offset_bytes: candidate_offset,
                size_bytes: size,
            },
        );
    }

    WorkspacePlan {
        total_arena_bytes,
        unshared_total_bytes,
        slots,
    }
}

fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    val.saturating_add(align - 1) / align * align
}

fn record_program_conflicts(
    graph: &StepGraph,
    prog: &ProgramDecl,
    workspace_sizes: &BTreeMap<String, u64>,
    conflicts: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let n = prog.calls.len();
    if n == 0 {
        return;
    }

    // Build exact per-call vector clocks matching `verify/programs.rs`.
    let mut clocks: Vec<BTreeMap<u32, usize>> = Vec::with_capacity(n);
    let mut last_on_lane: BTreeMap<u32, usize> = BTreeMap::new();
    let mut ws_uses: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, call) in prog.calls.iter().enumerate() {
        let mut vc = BTreeMap::new();
        if let Some(&prev) = last_on_lane.get(&call.lane) {
            merge_clock(&mut vc, &clocks[prev]);
        }
        for &dep in &call.after {
            if dep < idx {
                merge_clock(&mut vc, &clocks[dep]);
            }
        }
        vc.insert(call.lane, idx + 1);
        clocks.push(vc);
        last_on_lane.insert(call.lane, idx);

        let mut touched_in_call = BTreeSet::new();
        for arg in call.args.values() {
            if let CallArg::Buffer { name, .. } = arg
                && workspace_sizes.contains_key(name)
                && graph.buffers.contains_key(name)
                && touched_in_call.insert(name.clone())
            {
                ws_uses.entry(name.clone()).or_default().push(idx);
            }
        }
    }

    let active_ws: Vec<(&String, &Vec<usize>)> = ws_uses.iter().collect();
    for i in 0..active_ws.len() {
        for j in (i + 1)..active_ws.len() {
            let (name_a, uses_a) = active_ws[i];
            let (name_b, uses_b) = active_ws[j];
            let a_before_b = all_happens_before(uses_a, uses_b, prog, &clocks);
            let b_before_a = all_happens_before(uses_b, uses_a, prog, &clocks);
            if !a_before_b && !b_before_a {
                if let Some(set) = conflicts.get_mut(name_a) {
                    set.insert(name_b.clone());
                }
                if let Some(set) = conflicts.get_mut(name_b) {
                    set.insert(name_a.clone());
                }
            }
        }
    }
}

fn all_happens_before(
    earlier: &[usize],
    later: &[usize],
    prog: &ProgramDecl,
    clocks: &[BTreeMap<u32, usize>],
) -> bool {
    for &a in earlier {
        let lane_a = prog.calls[a].lane;
        for &b in later {
            if a >= b {
                return false;
            }
            let hb = clocks[b].get(&lane_a).copied().unwrap_or(0) > a;
            if !hb {
                return false;
            }
        }
    }
    true
}

fn merge_clock(dst: &mut BTreeMap<u32, usize>, src: &BTreeMap<u32, usize>) {
    for (&lane, &ts) in src {
        dst.entry(lane)
            .and_modify(|cur| {
                if ts > *cur {
                    *cur = ts;
                }
            })
            .or_insert(ts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::StepBuilder;
    use crate::ir::{
        BatchRole, DType, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind,
        OpDecl, OpImpl, OpParam, OutputRole, ParamAccess, ParamKind, ScalarExpr,
    };
    use crate::verify::verify;

    fn copy_op(name: &str) -> OpDecl {
        OpDecl {
            params: vec![
                OpParam {
                    name: "src".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "dst".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::Out,
                },
            ],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m".to_owned(),
                        entry: name.to_owned(),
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
        }
    }

    fn add_op() -> OpDecl {
        OpDecl {
            params: vec![
                OpParam {
                    name: "a".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "b".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "out".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::Out,
                },
            ],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m".to_owned(),
                        entry: "add".to_owned(),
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
                            name: "a".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "b".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "out".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        }
    }

    fn dummy_module() -> ModuleDecl {
        ModuleDecl {
            sha256: std::iter::repeat_n('a', 64).collect(),
            source: "k.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_90a".to_owned(),
        }
    }

    #[test]
    fn serial_chain_reuses_disjoint_workspace_memory() {
        // Chain: in -> w0 (1024B) -> w1 (2048B) -> w2 (1024B) -> w3 (2048B) -> out
        // Live pairs: (w0,w1), (w1,w2), (w2,w3). w0 & w2 can reuse; w1 & w3 can reuse!
        // Unshared = 6144 B; shared arena should pack into 3072 B.
        let tok = || ScalarExpr::var("tokens");
        let graph = StepBuilder::new()
            .var("tokens", 16)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .workspace("w0", DType::F32, tok() * 64)
            .workspace("w1", DType::F32, tok() * 128)
            .workspace("w2", DType::F32, tok() * 64)
            .workspace("w3", DType::F32, tok() * 128)
            .module("m", dummy_module())
            .op("copy", copy_op("copy"))
            .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("copy", |c| c.bufs([("src", "in_x"), ("dst", "w0")]));
                p.call("copy", |c| c.bufs([("src", "w0"), ("dst", "w1")]));
                p.call("copy", |c| c.bufs([("src", "w1"), ("dst", "w2")]));
                p.call("copy", |c| c.bufs([("src", "w2"), ("dst", "w3")]));
                p.call("copy", |c| c.bufs([("src", "w3"), ("dst", "out_y")]));
            })
            .build();

        let verified = verify(graph).expect("chain graph verifies");
        let plan = plan_workspace_reuse(&verified);
        assert_eq!(plan.unshared_total_bytes, 1024 + 2048 + 1024 + 2048);
        assert_eq!(plan.total_arena_bytes, 3072);
        assert_eq!(plan.saved_bytes(), 3072);
        // Adjacent live workspaces never overlap.
        let overlaps = |a: WorkspaceSlot, b: WorkspaceSlot| {
            a.offset_bytes < b.offset_bytes + b.size_bytes
                && b.offset_bytes < a.offset_bytes + a.size_bytes
        };
        assert!(!overlaps(plan.slots["w0"], plan.slots["w1"]));
        assert!(!overlaps(plan.slots["w1"], plan.slots["w2"]));
        assert!(!overlaps(plan.slots["w2"], plan.slots["w3"]));
        for slot in plan.slots.values() {
            assert_eq!(slot.offset_bytes % WORKSPACE_ALIGNMENT_BYTES, 0);
        }
    }

    #[test]
    fn concurrent_multi_lane_workspaces_never_alias() {
        // Call 0 (lane 0): in -> w_left
        // Call 1 (lane 1): in -> w_right  (concurrent with call 0!)
        // Call 2 (lane 0, after=[1]): add(w_left, w_right) -> out
        let tok = || ScalarExpr::var("tokens");
        let graph = StepBuilder::new()
            .var("tokens", 16)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .workspace("w_left", DType::F32, tok() * 64)
            .workspace("w_right", DType::F32, tok() * 64)
            .module("m", dummy_module())
            .op("copy", copy_op("copy"))
            .op("add", add_op())
            .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("copy", |c| c.bufs([("src", "in_x"), ("dst", "w_left")]));
                p.call("copy", |c| {
                    c.bufs([("src", "in_x"), ("dst", "w_right")]).lane(1)
                });
                p.call("add", |c| {
                    c.bufs([("a", "w_left"), ("b", "w_right"), ("out", "out_y")])
                        .after([1])
                });
            })
            .build();

        let verified = verify(graph).expect("multi-lane graph verifies");
        let plan = plan_workspace_reuse(&verified);
        let a = plan.slots["w_left"];
        let b = plan.slots["w_right"];
        assert!(
            a.offset_bytes + a.size_bytes <= b.offset_bytes
                || b.offset_bytes + b.size_bytes <= a.offset_bytes,
            "concurrent multi-lane workspaces must never overlap: {a:?} vs {b:?}"
        );
        assert_eq!(plan.total_arena_bytes, plan.unshared_total_bytes);
    }

    #[test]
    fn exported_workspace_is_never_aliased_with_other_workspaces() {
        use crate::ir::BufferDecl;

        // Serial chain: in -> w0 (1024B, export=true) -> w1 (2048B) -> w2 (1024B) -> w3 (2048B) -> out
        // Even though w0's calls strictly happen-before w2 and w3, w0 is exported and must never
        // share bytes with any other workspace. Non-exported w1 and w3 still reuse memory.
        let tok = || ScalarExpr::var("tokens");
        let graph = StepBuilder::new()
            .var("tokens", 16)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .buffer(
                "w0",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: tok() * 64,
                    export: true,
                },
            )
            .workspace("w1", DType::F32, tok() * 128)
            .workspace("w2", DType::F32, tok() * 64)
            .workspace("w3", DType::F32, tok() * 128)
            .module("m", dummy_module())
            .op("copy", copy_op("copy"))
            .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("copy", |c| c.bufs([("src", "in_x"), ("dst", "w0")]));
                p.call("copy", |c| c.bufs([("src", "w0"), ("dst", "w1")]));
                p.call("copy", |c| c.bufs([("src", "w1"), ("dst", "w2")]));
                p.call("copy", |c| c.bufs([("src", "w2"), ("dst", "w3")]));
                p.call("copy", |c| c.bufs([("src", "w3"), ("dst", "out_y")]));
            })
            .build();

        let verified = verify(graph).expect("exported-workspace chain verifies");
        let plan = plan_workspace_reuse(&verified);
        let overlaps = |a: WorkspaceSlot, b: WorkspaceSlot| {
            a.offset_bytes < b.offset_bytes + b.size_bytes
                && b.offset_bytes < a.offset_bytes + a.size_bytes
        };
        let w0 = plan.slots["w0"];
        for other_name in ["w1", "w2", "w3"] {
            let other = plan.slots[other_name];
            assert!(
                !overlaps(w0, other),
                "exported workspace w0 ({w0:?}) must not overlap {other_name} ({other:?})"
            );
        }
        // w1 (2048B) and w3 (2048B) are both non-exported with disjoint lifetimes, so they still share.
        assert_eq!(plan.unshared_total_bytes, 1024 + 2048 + 1024 + 2048);
        assert_eq!(plan.total_arena_bytes, 4096);
        assert_eq!(plan.saved_bytes(), 2048);

        // Two exported workspaces in a serial chain must also remain pairwise disjoint.
        let both_exported = StepBuilder::new()
            .var("tokens", 16)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .buffer(
                "w_a",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: tok() * 64,
                    export: true,
                },
            )
            .workspace("w_mid", DType::F32, tok() * 64)
            .buffer(
                "w_b",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: tok() * 64,
                    export: true,
                },
            )
            .module("m", dummy_module())
            .op("copy", copy_op("copy"))
            .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("copy", |c| c.bufs([("src", "in_x"), ("dst", "w_a")]));
                p.call("copy", |c| c.bufs([("src", "w_a"), ("dst", "w_mid")]));
                p.call("copy", |c| c.bufs([("src", "w_mid"), ("dst", "w_b")]));
                p.call("copy", |c| c.bufs([("src", "w_b"), ("dst", "out_y")]));
            })
            .build();
        let verified_both = verify(both_exported).expect("two-exported chain verifies");
        let plan_both = plan_workspace_reuse(&verified_both);
        assert_eq!(plan_both.total_arena_bytes, plan_both.unshared_total_bytes);
        assert!(!overlaps(plan_both.slots["w_a"], plan_both.slots["w_b"]));
        assert!(!overlaps(plan_both.slots["w_a"], plan_both.slots["w_mid"]));
        assert!(!overlaps(plan_both.slots["w_b"], plan_both.slots["w_mid"]));

        // Cross-program + non-256B-aligned exported workspace must never overlap a workspace used
        // in another program, and every offset must remain 256B-aligned.
        let cross_prog = StepBuilder::new()
            .var("tokens", 1)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .buffer(
                "w_exp_odd",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(100),
                    export: true,
                },
            )
            .workspace("w_other_prog", DType::F32, ScalarExpr::constant(100))
            .module("m", dummy_module())
            .op("copy", copy_op("copy"))
            .step_program("prog_a", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("copy", |c| c.bufs([("src", "in_x"), ("dst", "w_exp_odd")]));
                p.call("copy", |c| c.bufs([("src", "w_exp_odd"), ("dst", "out_y")]));
            })
            .step_program("prog_b", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("copy", |c| {
                    c.bufs([("src", "in_x"), ("dst", "w_other_prog")])
                });
                p.call("copy", |c| {
                    c.bufs([("src", "w_other_prog"), ("dst", "out_y")])
                });
            })
            .build();
        let verified_cross = verify(cross_prog).expect("cross-program exported workspace verifies");
        let plan_cross = plan_workspace_reuse(&verified_cross);
        let exp_slot = plan_cross.slots["w_exp_odd"];
        let other_slot = plan_cross.slots["w_other_prog"];
        assert!(!overlaps(exp_slot, other_slot));
        assert_eq!(exp_slot.offset_bytes % WORKSPACE_ALIGNMENT_BYTES, 0);
        assert_eq!(other_slot.offset_bytes % WORKSPACE_ALIGNMENT_BYTES, 0);
        assert_eq!(
            plan_cross.total_arena_bytes,
            WORKSPACE_ALIGNMENT_BYTES + 100
        );
        assert_eq!(plan_cross.saved_bytes(), 0);
    }
}
