//! Reducible control-flow graph builder and canonical loop validator for `sm_120`/`sm_120a` PTX.
//!
//! Enforces strict fail-closed canonical CFG invariants:
//! - Reducible loops only (removing dominator back-edges must yield a DAG).
//! - Every natural loop is classified into one of three canonical shapes:
//!   1. `MbarrierSpin`: 1- or 2-block `mbarrier.try_wait.parity` spin loop with optional pure
//!      setup instructions prior to `try_wait`.
//!   2. `PreTested`: canonical pre-tested `while` loop with a pure scalar/predicate header, a
//!      single exit block, and unconditional latch back-edges.
//!   3. `BottomTested`: canonical bottom-tested `do-while` loop with a single exit block, a single
//!      back-edge latch (direct conditional latch or empty-trampoline latch), and at most one
//!      optional pure header exit to the same exit block.

use super::ast::{Operand, PredGuard, PtxEntry, PtxInst, PtxStmt};
use super::lower::LowerError;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub enum Terminator {
    Fallthrough(usize),
    Goto(usize),
    CondBranch {
        guard: PredGuard,
        line: u32,
        target: usize,
        fallthrough: usize,
    },
    Ret,
    Exit,
}

/// Returns the `PtxInst` at statement index `stmt_idx` inside `entry.stmts`.
pub fn inst_at(entry: &PtxEntry, stmt_idx: usize) -> Option<&PtxInst> {
    match entry.stmts.get(stmt_idx) {
        Some(PtxStmt::Inst(inst)) => Some(inst),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct BasicBlock {
    /// Statement indices into `PtxEntry::stmts` pointing to `PtxStmt::Inst`.
    pub inst_indices: Vec<usize>,
    pub term: Terminator,
}

impl BasicBlock {
    pub fn is_empty(&self) -> bool {
        self.inst_indices.is_empty()
    }

    pub fn insts<'a>(&'a self, entry: &'a PtxEntry) -> impl Iterator<Item = &'a PtxInst> + 'a {
        self.inst_indices
            .iter()
            .filter_map(|&idx| inst_at(entry, idx))
    }

    pub fn first_inst<'a>(&self, entry: &'a PtxEntry) -> Option<&'a PtxInst> {
        self.inst_indices
            .first()
            .and_then(|&idx| inst_at(entry, idx))
    }

    pub fn successors(&self) -> Vec<usize> {
        match &self.term {
            Terminator::Fallthrough(n) | Terminator::Goto(n) => vec![*n],
            Terminator::CondBranch {
                target,
                fallthrough,
                ..
            } => {
                if target == fallthrough {
                    vec![*target]
                } else {
                    vec![*target, *fallthrough]
                }
            }
            Terminator::Ret | Terminator::Exit => Vec::new(),
        }
    }
}

/// Canonical shape of a validated natural loop in a reducible PTX CFG.
#[derive(Clone, Debug)]
pub enum CanonicalLoopShape {
    /// Canonical `mbarrier.try_wait.parity` spin loop (1-block self-loop or 2-block trampoline)
    /// with optional pure setup instructions preceding `try_wait`.
    MbarrierSpin {
        try_wait_stmt: usize,
        setup_stmts: Vec<usize>,
        exit_bb: usize,
    },
    /// Canonical cross-rank `.sys`/`.gpu` flag-polling spin loop (`ld.{acquire,relaxed}.global.u32`
    /// followed by wraparound-safe `sub.u32` + `setp.lt.s32 < 0` or direct `setp.{lt,ne}.u32`).
    FlagAcquireSpin {
        load_stmt: usize,
        setup_stmts: Vec<usize>,
        compare_stmts: Vec<usize>,
        exit_bb: usize,
    },
    /// Canonical pre-tested `while` loop with pure header test and unconditional latch back-edges.
    PreTested { exit_bb: usize },
    /// Canonical bottom-tested `do-while` loop with single exit block and single latch back-edge.
    BottomTested {
        latch_cond_bb: usize,
        back_edge_src: usize,
        exit_bb: usize,
        /// True when `header != latch_cond_bb` and `header` also performs a pure early exit check
        /// directly to the exact same `exit_bb` (e.g., short-circuit `while (i < n && cond)`).
        header_has_exit: bool,
    },
}

#[derive(Clone, Debug)]
pub struct Cfg {
    pub blocks: Vec<BasicBlock>,
    pub back_edges: BTreeSet<(usize, usize)>,
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    pub loop_shapes: BTreeMap<usize, CanonicalLoopShape>,
    pub dom: Vec<BTreeSet<usize>>,
    pub dag_postdom: Vec<BTreeSet<usize>>,
}

/// Returns true iff `inst` is a pure scalar/predicate instruction safe to evaluate in a
/// pre-tested loop header or `mbarrier` spin setup before the branch is taken.
pub fn is_pure_header_inst(inst: &PtxInst) -> bool {
    if inst.guard.is_some() {
        return false;
    }
    matches!(
        inst.opcode.as_str(),
        "mov"
            | "cvt"
            | "cvta"
            | "add"
            | "sub"
            | "mul"
            | "mad"
            | "fma"
            | "div"
            | "rem"
            | "abs"
            | "neg"
            | "min"
            | "max"
            | "and"
            | "or"
            | "xor"
            | "not"
            | "shl"
            | "shr"
            | "setp"
            | "selp"
            | "copysign"
            | "lop3"
            | "prmt"
            | "bfe"
            | "bfi"
            | "bfind"
            | "brev"
            | "clz"
            | "popc"
    )
}

/// Recognizes a canonical `mbarrier.try_wait.parity` spin loop (1-block self-loop or 2-block
/// inverted empty-trampoline loop, with optional pure scalar setup instructions before `try_wait`).
pub fn match_mbarrier_spin_shape(
    cfg: &Cfg,
    entry: &PtxEntry,
    header: usize,
    loop_nodes: &BTreeSet<usize>,
) -> Option<CanonicalLoopShape> {
    if loop_nodes.is_empty() || loop_nodes.len() > 2 {
        return None;
    }
    let bb = &cfg.blocks[header];
    let try_wait_stmt = *bb.inst_indices.last()?;
    let try_wait = inst_at(entry, try_wait_stmt)?;
    if try_wait.guard.is_some()
        || try_wait.opcode != "mbarrier"
        || !try_wait.has_modifier("try_wait")
        || !try_wait.has_modifier("parity")
    {
        return None;
    }
    let setup_stmts = bb.inst_indices[..bb.inst_indices.len() - 1].to_vec();
    if !setup_stmts
        .iter()
        .all(|&idx| inst_at(entry, idx).is_some_and(is_pure_header_inst))
    {
        return None;
    }
    let Operand::Reg(done_pred) = try_wait.operands.first()? else {
        return None;
    };
    let Terminator::CondBranch {
        guard,
        target,
        fallthrough,
        ..
    } = &bb.term
    else {
        return None;
    };
    if &guard.pred_reg != done_pred {
        return None;
    }
    if loop_nodes.len() == 1 {
        if *target == header && guard.negated && *fallthrough != header {
            return Some(CanonicalLoopShape::MbarrierSpin {
                try_wait_stmt,
                setup_stmts,
                exit_bb: *fallthrough,
            });
        }
        if *fallthrough == header && !guard.negated && *target != header {
            return Some(CanonicalLoopShape::MbarrierSpin {
                try_wait_stmt,
                setup_stmts,
                exit_bb: *target,
            });
        }
        return None;
    }
    // 2-block inverted trampoline: header branches to `exit_bb` when done and to `tramp` when
    // waiting, and `tramp` is an empty unconditional branch back to `header`.
    let tramp = loop_nodes.iter().copied().find(|&n| n != header)?;
    let tramp_bb = &cfg.blocks[tramp];
    if !tramp_bb.is_empty() {
        return None;
    }
    match tramp_bb.term {
        Terminator::Goto(t) | Terminator::Fallthrough(t) if t == header => {}
        _ => return None,
    }
    if *target == tramp && guard.negated && !loop_nodes.contains(fallthrough) {
        Some(CanonicalLoopShape::MbarrierSpin {
            try_wait_stmt,
            setup_stmts,
            exit_bb: *fallthrough,
        })
    } else if *fallthrough == tramp && !guard.negated && !loop_nodes.contains(target) {
        Some(CanonicalLoopShape::MbarrierSpin {
            try_wait_stmt,
            setup_stmts,
            exit_bb: *target,
        })
    } else {
        None
    }
}

/// Recognizes a canonical cross-rank flag-polling spin loop (1-block self-loop or 2-block
/// trampoline) containing one global `ld.*.global.u32` followed by 1 or 2 pure compare instructions
/// (`sub.u32` + `setp.lt.s32` wraparound-safe diff or direct `setp.{lt,ne}.u32`).
pub fn match_flag_acquire_spin_shape(
    cfg: &Cfg,
    entry: &PtxEntry,
    header: usize,
    loop_nodes: &BTreeSet<usize>,
) -> Option<CanonicalLoopShape> {
    if loop_nodes.is_empty() || loop_nodes.len() > 2 {
        return None;
    }
    let bb = &cfg.blocks[header];
    if bb.inst_indices.len() < 2 {
        return None;
    }
    // Find the unique global load inside `header`.
    let mut load_pos: Option<usize> = None;
    for (pos, &sidx) in bb.inst_indices.iter().enumerate() {
        let inst = inst_at(entry, sidx)?;
        if inst.guard.is_some() {
            return None;
        }
        if inst.opcode == "ld" && inst.has_modifier("global") {
            if load_pos.is_some() {
                return None;
            }
            load_pos = Some(pos);
        } else if !is_pure_header_inst(inst) {
            return None;
        }
    }
    let load_pos = load_pos?;
    let load_stmt = bb.inst_indices[load_pos];
    let load_inst = inst_at(entry, load_stmt)?;
    let Operand::Reg(loaded_reg) = load_inst.operands.first()? else {
        return None;
    };
    let compare_stmts = bb.inst_indices[load_pos + 1..].to_vec();
    if compare_stmts.is_empty() || compare_stmts.len() > 2 {
        return None;
    }
    let setp_inst = inst_at(entry, *compare_stmts.last()?)?;
    if setp_inst.opcode != "setp" {
        return None;
    }
    let Operand::Reg(wait_pred) = setp_inst.operands.first()? else {
        return None;
    };
    // Verify the compare chain consumes `loaded_reg`.
    let consumes_loaded = if compare_stmts.len() == 1 {
        setp_inst.operands.get(1) == Some(&Operand::Reg(loaded_reg.clone()))
    } else {
        let sub_inst = inst_at(entry, compare_stmts[0])?;
        let Some(Operand::Reg(diff_reg)) = sub_inst.operands.first() else {
            return None;
        };
        sub_inst.opcode == "sub"
            && sub_inst.operands.get(1) == Some(&Operand::Reg(loaded_reg.clone()))
            && setp_inst.operands.get(1) == Some(&Operand::Reg(diff_reg.clone()))
    };
    if !consumes_loaded {
        return None;
    }
    let Terminator::CondBranch {
        guard,
        target,
        fallthrough,
        ..
    } = &bb.term
    else {
        return None;
    };
    if &guard.pred_reg != wait_pred {
        return None;
    }
    let setup_stmts = bb.inst_indices[..load_pos].to_vec();
    if loop_nodes.len() == 1 {
        if *target == header && !guard.negated && *fallthrough != header {
            return Some(CanonicalLoopShape::FlagAcquireSpin {
                load_stmt,
                setup_stmts,
                compare_stmts,
                exit_bb: *fallthrough,
            });
        }
        if *fallthrough == header && guard.negated && *target != header {
            return Some(CanonicalLoopShape::FlagAcquireSpin {
                load_stmt,
                setup_stmts,
                compare_stmts,
                exit_bb: *target,
            });
        }
        return None;
    }
    let tramp = loop_nodes.iter().copied().find(|&n| n != header)?;
    let tramp_bb = &cfg.blocks[tramp];
    if !tramp_bb.is_empty() {
        return None;
    }
    match tramp_bb.term {
        Terminator::Goto(t) | Terminator::Fallthrough(t) if t == header => {}
        _ => return None,
    }
    if *target == tramp && !guard.negated && !loop_nodes.contains(fallthrough) {
        Some(CanonicalLoopShape::FlagAcquireSpin {
            load_stmt,
            setup_stmts,
            compare_stmts,
            exit_bb: *fallthrough,
        })
    } else if *fallthrough == tramp && guard.negated && !loop_nodes.contains(target) {
        Some(CanonicalLoopShape::FlagAcquireSpin {
            load_stmt,
            setup_stmts,
            compare_stmts,
            exit_bb: *target,
        })
    } else {
        None
    }
}

pub fn build_and_validate_cfg(entry: &PtxEntry) -> Result<Cfg, LowerError> {
    let mut label_to_stmt: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, st) in entry.stmts.iter().enumerate() {
        match st {
            PtxStmt::Label { line, name } => {
                if label_to_stmt.insert(name.clone(), idx).is_some() {
                    return Err(LowerError::contract(
                        *line,
                        format!("duplicate PTX label `{name}`"),
                    ));
                }
            }
            PtxStmt::Scope(blk) => {
                return Err(LowerError::contract(
                    blk.line,
                    "unflattened lexical `{ ... }` scope reached CFG builder; run `normalize_entry` first",
                ));
            }
            PtxStmt::Pragma { .. } | PtxStmt::Inst(_) => {}
        }
    }

    let mut leaders: BTreeSet<usize> = BTreeSet::new();
    if !entry.stmts.is_empty() {
        leaders.insert(0);
    }
    for (idx, st) in entry.stmts.iter().enumerate() {
        match st {
            PtxStmt::Label { .. } => {
                leaders.insert(idx);
            }
            PtxStmt::Pragma { .. } | PtxStmt::Scope(_) => {}
            PtxStmt::Inst(inst) => {
                if inst.opcode == "bra" || inst.opcode == "ret" || inst.opcode == "exit" {
                    if idx + 1 < entry.stmts.len() {
                        leaders.insert(idx + 1);
                    }
                    if inst.opcode == "bra" {
                        if let Some(Operand::Ident(lbl) | Operand::Reg(lbl)) = inst.operands.first()
                        {
                            if let Some(&target_idx) = label_to_stmt.get(lbl) {
                                leaders.insert(target_idx);
                            } else {
                                return Err(LowerError::contract(
                                    inst.line,
                                    format!("unknown branch target label `{lbl}`"),
                                ));
                            }
                        } else {
                            return Err(LowerError::contract(
                                inst.line,
                                "bra instruction missing target label operand",
                            ));
                        }
                    }
                }
            }
        }
    }

    let leader_list: Vec<usize> = leaders.into_iter().collect();
    if leader_list.is_empty() {
        let blocks = vec![BasicBlock {
            inst_indices: Vec::new(),
            term: Terminator::Exit,
        }];
        return Ok(Cfg {
            blocks,
            back_edges: BTreeSet::new(),
            loops: BTreeMap::new(),
            loop_shapes: BTreeMap::new(),
            dom: vec![BTreeSet::from([0usize])],
            dag_postdom: vec![BTreeSet::from([0usize])],
        });
    }

    let mut label_to_bb: BTreeMap<String, usize> = BTreeMap::new();
    for (bb_id, &stmt_idx) in leader_list.iter().enumerate() {
        if let PtxStmt::Label { name, .. } = &entry.stmts[stmt_idx] {
            label_to_bb.insert(name.clone(), bb_id);
        }
    }

    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(leader_list.len());
    for (bb_id, &start) in leader_list.iter().enumerate() {
        let end = leader_list
            .get(bb_id + 1)
            .copied()
            .unwrap_or(entry.stmts.len());
        let mut inst_indices: Vec<usize> = Vec::new();
        let mut term: Option<Terminator> = None;

        for (rel_idx, st) in entry.stmts[start..end].iter().enumerate() {
            let stmt_idx = start + rel_idx;
            match st {
                PtxStmt::Label { .. } | PtxStmt::Pragma { .. } | PtxStmt::Scope(_) => {}
                PtxStmt::Inst(inst) => {
                    if inst.opcode == "bra" {
                        let lbl = match inst.operands.first() {
                            Some(Operand::Ident(l) | Operand::Reg(l)) => l,
                            _ => {
                                return Err(LowerError::contract(
                                    inst.line,
                                    "bra missing target label",
                                ));
                            }
                        };
                        let Some(&target_bb) = label_to_bb.get(lbl) else {
                            return Err(LowerError::contract(
                                inst.line,
                                format!("unknown branch target `{lbl}`"),
                            ));
                        };
                        if let Some(guard) = &inst.guard {
                            let next_bb = bb_id + 1;
                            if next_bb >= leader_list.len() {
                                return Err(LowerError::contract(
                                    inst.line,
                                    "conditional branch at end of kernel has no fallthrough block",
                                ));
                            }
                            term = Some(Terminator::CondBranch {
                                guard: guard.clone(),
                                line: inst.line,
                                target: target_bb,
                                fallthrough: next_bb,
                            });
                        } else {
                            term = Some(Terminator::Goto(target_bb));
                        }
                    } else if (inst.opcode == "ret" || inst.opcode == "exit")
                        && inst.guard.is_none()
                    {
                        inst_indices.push(stmt_idx);
                        term = Some(Terminator::Ret);
                    } else {
                        inst_indices.push(stmt_idx);
                    }
                }
            }
        }
        let final_term = match term {
            Some(t) => t,
            None => {
                if bb_id + 1 < leader_list.len() {
                    Terminator::Fallthrough(bb_id + 1)
                } else {
                    Terminator::Exit
                }
            }
        };
        blocks.push(BasicBlock {
            inst_indices,
            term: final_term,
        });
    }

    let n = blocks.len();
    let mut reachable = BTreeSet::new();
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        if reachable.insert(u) {
            for v in blocks[u].successors() {
                if !reachable.contains(&v) {
                    stack.push(v);
                }
            }
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, blk) in blocks.iter().enumerate() {
        if !reachable.contains(&u) {
            continue;
        }
        for v in blk.successors() {
            preds[v].push(u);
        }
    }

    // Dominators via iterative fixed point.
    let all_reach = reachable.clone();
    let mut dom: Vec<BTreeSet<usize>> = vec![all_reach; n];
    dom[0] = BTreeSet::from([0usize]);
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if !reachable.contains(&b) || preds[b].is_empty() {
                continue;
            }
            let mut inter = dom[preds[b][0]].clone();
            for &p in &preds[b][1..] {
                inter = inter.intersection(&dom[p]).copied().collect();
            }
            inter.insert(b);
            if inter != dom[b] {
                dom[b] = inter;
                changed = true;
            }
        }
    }

    // Back-edges `(u -> h)` where `h` dominates `u`.
    let mut back_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &u in &reachable {
        for v in blocks[u].successors() {
            if dom[u].contains(&v) {
                back_edges.insert((u, v));
            }
        }
    }

    // Reducibility check: forward edges (excluding back-edges) must form a DAG.
    let mut indeg: BTreeMap<usize, usize> = BTreeMap::new();
    let mut dag_succ: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in &reachable {
        indeg.insert(u, 0);
        dag_succ.insert(u, Vec::new());
    }
    for &u in &reachable {
        for v in blocks[u].successors() {
            if !back_edges.contains(&(u, v)) {
                if let Some(s) = dag_succ.get_mut(&u) {
                    s.push(v);
                }
                if let Some(d) = indeg.get_mut(&v) {
                    *d += 1;
                }
            }
        }
    }
    let mut q: Vec<usize> = indeg
        .iter()
        .filter_map(|(&u, &d)| if d == 0 { Some(u) } else { None })
        .collect();
    let mut visited_count = 0usize;
    while let Some(u) = q.pop() {
        visited_count += 1;
        if let Some(succs) = dag_succ.get(&u) {
            for &v in succs {
                if let Some(d) = indeg.get_mut(&v) {
                    *d -= 1;
                    if *d == 0 {
                        q.push(v);
                    }
                }
            }
        }
    }
    if visited_count != reachable.len() {
        return Err(LowerError::contract(
            1,
            "irreducible control-flow graph detected (multi-entry cycle); canonical PTX requires reducible loops",
        ));
    }

    // Natural loop bodies for each loop header `h`.
    let mut loops: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for &(u, h) in &back_edges {
        let body = loops.entry(h).or_default();
        body.insert(h);
        let mut work = Vec::new();
        if body.insert(u) {
            work.push(u);
        }
        while let Some(x) = work.pop() {
            for &p in &preds[x] {
                if body.insert(p) {
                    work.push(p);
                }
            }
        }
    }

    // Exact CFG post-dominators (with virtual exit `n` for `Return` blocks so loop latches
    // targeting a loop header via a back-edge never act as spurious function exits).
    let exit_node = n;
    let mut pdom: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n + 1];
    let mut all_with_exit = reachable.clone();
    all_with_exit.insert(exit_node);
    for &u in &reachable {
        pdom[u] = all_with_exit.clone();
    }
    pdom[exit_node] = BTreeSet::from([exit_node]);

    let mut pchanged = true;
    while pchanged {
        pchanged = false;
        for &u in reachable.iter().rev() {
            let cfg_succs = blocks[u].successors();
            let succs: Vec<usize> = if cfg_succs.is_empty() {
                vec![exit_node]
            } else {
                cfg_succs
            };
            let mut inter = pdom[succs[0]].clone();
            for &s in &succs[1..] {
                inter = inter.intersection(&pdom[s]).copied().collect();
            }
            inter.insert(u);
            if inter != pdom[u] {
                pdom[u] = inter;
                pchanged = true;
            }
        }
    }

    let mut cfg = Cfg {
        blocks,
        back_edges,
        loops,
        loop_shapes: BTreeMap::new(),
        dom,
        dag_postdom: pdom,
    };
    let loop_shapes = validate_canonical_loops(&cfg, entry, &preds)?;
    cfg.loop_shapes = loop_shapes;
    Ok(cfg)
}

fn validate_canonical_loops(
    cfg: &Cfg,
    entry: &PtxEntry,
    preds: &[Vec<usize>],
) -> Result<BTreeMap<usize, CanonicalLoopShape>, LowerError> {
    let mut shapes = BTreeMap::new();
    for (&header, loop_nodes) in &cfg.loops {
        if let Some(spin) = match_mbarrier_spin_shape(cfg, entry, header, loop_nodes) {
            shapes.insert(header, spin);
            continue;
        }
        if let Some(flag_spin) = match_flag_acquire_spin_shape(cfg, entry, header, loop_nodes) {
            shapes.insert(header, flag_spin);
            continue;
        }
        let hdr_bb = &cfg.blocks[header];
        let hdr_line = hdr_bb.first_inst(entry).map(|i| i.line).unwrap_or(1);

        // 1. Collect all exits leaving `loop_nodes` (must be exactly 1 exit block).
        let mut exits = BTreeSet::new();
        let mut exit_sources = BTreeSet::new();
        for &node in loop_nodes {
            for s in cfg.blocks[node].successors() {
                if !loop_nodes.contains(&s) {
                    exits.insert(s);
                    exit_sources.insert(node);
                }
            }
        }
        if exits.is_empty() {
            return Err(LowerError::contract(
                hdr_line,
                "zero-exit (infinite) loop is forbidden in canonical PTX",
            ));
        }
        if exits.len() > 1 {
            return Err(LowerError::contract(
                hdr_line,
                "multi-exit loop is forbidden in canonical PTX; use a single canonical exit block",
            ));
        }
        let Some(&exit_bb) = exits.iter().next() else {
            return Err(LowerError::contract(hdr_line, "loop missing exit block"));
        };

        let loop_back_edges: Vec<usize> = cfg
            .back_edges
            .iter()
            .filter_map(|&(u, h)| if h == header { Some(u) } else { None })
            .collect();

        // 2. Check canonical pre-tested `while` loop first:
        //    - header branches between `exit_bb` and an in-loop body block `body_bb != header`
        //    - header is the sole exit source
        //    - all header instructions before exit test are pure
        //    - every back-edge latch is unconditional (`Goto`/`Fallthrough`)
        //    - `body_bb` is NOT an empty unconditional trampoline back to `header` (which is an
        //      inverted-branch 1-block `do-while` loop handled in step 3 below)
        let header_in_loop_succ = match &hdr_bb.term {
            Terminator::CondBranch {
                target,
                fallthrough,
                ..
            } => {
                if *target == exit_bb && loop_nodes.contains(fallthrough) && *fallthrough != header
                {
                    Some(*fallthrough)
                } else if *fallthrough == exit_bb
                    && loop_nodes.contains(target)
                    && *target != header
                {
                    Some(*target)
                } else {
                    None
                }
            }
            _ => None,
        };
        let header_branches_to_exit_and_body = header_in_loop_succ.is_some();
        let all_back_edges_uncond = loop_back_edges.iter().all(|&u| {
            matches!(
                cfg.blocks[u].term,
                Terminator::Goto(t) | Terminator::Fallthrough(t) if t == header
            )
        });
        let is_empty_trampoline_do_while = header_in_loop_succ.is_some_and(|body_bb| {
            loop_nodes.len() == 2
                && cfg.blocks[body_bb].is_empty()
                && matches!(
                    cfg.blocks[body_bb].term,
                    Terminator::Goto(t) | Terminator::Fallthrough(t) if t == header
                )
        });
        if header_branches_to_exit_and_body
            && exit_sources.len() == 1
            && exit_sources.contains(&header)
            && !is_empty_trampoline_do_while
        {
            for inst in hdr_bb.insts(entry) {
                if !is_pure_header_inst(inst) {
                    return Err(LowerError::contract(
                        inst.line,
                        format!(
                            "side-effecting instruction `{}` in loop header before exit test is forbidden",
                            inst.full_mnemonic()
                        ),
                    ));
                }
            }
            if !all_back_edges_uncond {
                for &u in &loop_back_edges {
                    if let Terminator::CondBranch { line, .. } = cfg.blocks[u].term {
                        return Err(LowerError::contract(
                            line,
                            "conditional back-edge (mid-body continue) in pre-tested loop is forbidden in canonical PTX",
                        ));
                    }
                }
            }
            shapes.insert(header, CanonicalLoopShape::PreTested { exit_bb });
            continue;
        }

        // 3. Otherwise validate canonical bottom-tested `do-while` loop:
        //    - at least 1 back-edge `u -> header`; exactly 1 back-edge is the conditional exit
        //      latch (either `back_edge_src` directly CondBranches between `header` and `exit_bb`,
        //      or `back_edge_src` is an empty unconditional trampoline whose unique in-loop
        //      predecessor `latch_cond_bb` CondBranches between `back_edge_src` and `exit_bb`),
        //      and any additional back-edges must be unconditional (`Goto`/`Fallthrough`) to `header`.
        //    - every exit edge comes from `latch_cond_bb` (or optionally a pure `header` check
        //      branching to the exact same `exit_bb`).
        let mut cond_latches: Vec<(usize, usize)> = Vec::new();
        for &cand in &loop_back_edges {
            match &cfg.blocks[cand].term {
                Terminator::CondBranch {
                    target,
                    fallthrough,
                    ..
                } if (*target == header && *fallthrough == exit_bb)
                    || (*fallthrough == header && *target == exit_bb) =>
                {
                    cond_latches.push((cand, cand));
                }
                Terminator::Goto(t) | Terminator::Fallthrough(t) if *t == header => {
                    if cfg.blocks[cand].is_empty() {
                        let in_loop_preds: Vec<usize> = preds[cand]
                            .iter()
                            .copied()
                            .filter(|p| loop_nodes.contains(p))
                            .collect();
                        if in_loop_preds.len() == 1 {
                            let cond_bb = in_loop_preds[0];
                            if let Terminator::CondBranch {
                                target,
                                fallthrough,
                                ..
                            } = &cfg.blocks[cond_bb].term
                                && ((*target == cand && *fallthrough == exit_bb)
                                    || (*fallthrough == cand && *target == exit_bb))
                            {
                                cond_latches.push((cond_bb, cand));
                            }
                        }
                    }
                }
                _ => {
                    return Err(LowerError::contract(
                        hdr_line,
                        "non-canonical back-edge terminator in bottom-tested loop",
                    ));
                }
            }
        }
        if cond_latches.len() != 1 {
            return Err(LowerError::contract(
                hdr_line,
                "loop is neither a pre-tested while loop nor a canonical bottom-tested do-while latch",
            ));
        }
        let (latch_cond_bb, back_edge_src) = cond_latches[0];

        let mut header_has_exit = false;
        for &src in &exit_sources {
            if src == latch_cond_bb {
                continue;
            }
            if src == header && header != latch_cond_bb && header_branches_to_exit_and_body {
                for inst in hdr_bb.insts(entry) {
                    if !is_pure_header_inst(inst) {
                        return Err(LowerError::contract(
                            inst.line,
                            format!(
                                "side-effecting instruction `{}` in bottom-tested loop header before early exit is forbidden",
                                inst.full_mnemonic()
                            ),
                        ));
                    }
                }
                header_has_exit = true;
            } else {
                let err_line = cfg.blocks[src]
                    .first_inst(entry)
                    .map(|i| i.line)
                    .unwrap_or(hdr_line);
                return Err(LowerError::contract(
                    err_line,
                    "mid-body early exit in bottom-tested loop is forbidden in canonical PTX",
                ));
            }
        }

        shapes.insert(
            header,
            CanonicalLoopShape::BottomTested {
                latch_cond_bb,
                back_edge_src,
                exit_bb,
                header_has_exit,
            },
        );
    }
    Ok(shapes)
}

impl Cfg {
    pub fn immediate_postdom(&self, b: usize) -> Option<usize> {
        let exit_node = self.blocks.len();
        let mut candidates: Vec<usize> = self.dag_postdom[b]
            .iter()
            .copied()
            .filter(|&x| x != b && x != exit_node)
            .collect();
        candidates.sort_by_key(|&x| std::cmp::Reverse(self.dag_postdom[x].len()));
        candidates.first().copied()
    }
}
