//! Reducible control-flow graph builder and canonical loop validator for `sm_120`/`sm_120a` PTX.
//!
//! Enforces strict fail-closed canonical CFG invariants:
//! - Reducible loops only (removing dominator back-edges must yield a DAG).
//! - Every loop is either:
//!   1. The exact `mbarrier.try_wait.parity` spin-loop idiom (`1` unguarded `mbarrier.try_wait.parity`
//!      followed immediately by `@!%p bra L_SELF` testing that exact negated predicate), OR
//!   2. A canonical pre-tested `while` loop with a pure ALU/`setp` header, a single exit block,
//!      and unconditional latch back-edges (rejecting zero-exit infinite loops, multi-exit loops,
//!      non-spin do-while loops, and mid-body conditional `continue` edges).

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

#[derive(Clone, Debug)]
pub struct BasicBlock<'a> {
    pub insts: Vec<&'a PtxInst>,
    pub term: Terminator,
}

impl<'a> BasicBlock<'a> {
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

pub struct Cfg<'a> {
    pub blocks: Vec<BasicBlock<'a>>,
    pub back_edges: BTreeSet<(usize, usize)>,
    pub loops: BTreeMap<usize, BTreeSet<usize>>,
    pub dom: Vec<BTreeSet<usize>>,
    pub dag_postdom: Vec<BTreeSet<usize>>,
}

/// Returns true iff `inst` is a pure scalar/predicate instruction safe to evaluate in a
/// pre-tested `while` loop header before the exit branch is taken.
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
    )
}

/// Recognizes ONLY the exact canonical `mbarrier.try_wait.parity` spin-loop block:
/// `L_WAIT: mbarrier.try_wait.parity.* %p, [mb], par; @!%p bra L_WAIT;`
/// returning `(try_wait_inst, exit_bb)` when matched.
pub fn match_mbarrier_spin_loop<'a>(
    cfg: &Cfg<'a>,
    header: usize,
    loop_nodes: &BTreeSet<usize>,
) -> Option<(&'a PtxInst, usize)> {
    if loop_nodes.len() != 1 {
        return None;
    }
    let bb = &cfg.blocks[header];
    if bb.insts.len() != 1 {
        return None;
    }
    let inst = bb.insts[0];
    if inst.guard.is_some()
        || inst.opcode != "mbarrier"
        || !inst.has_modifier("try_wait")
        || !inst.has_modifier("parity")
    {
        return None;
    }
    let Operand::Reg(done_pred) = inst.operands.first()? else {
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
    if *target == header && guard.negated && *fallthrough != header {
        Some((inst, *fallthrough))
    } else if *fallthrough == header && !guard.negated && *target != header {
        Some((inst, *target))
    } else {
        None
    }
}

pub fn build_and_validate_cfg<'a>(entry: &'a PtxEntry) -> Result<Cfg<'a>, LowerError> {
    let mut label_to_stmt: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, st) in entry.stmts.iter().enumerate() {
        if let PtxStmt::Label { line, name } = st
            && label_to_stmt.insert(name.clone(), idx).is_some()
        {
            return Err(LowerError::contract(
                *line,
                format!("duplicate PTX label `{name}`"),
            ));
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
            insts: Vec::new(),
            term: Terminator::Exit,
        }];
        return Ok(Cfg {
            blocks,
            back_edges: BTreeSet::new(),
            loops: BTreeMap::new(),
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

    let mut blocks: Vec<BasicBlock<'a>> = Vec::with_capacity(leader_list.len());
    for (bb_id, &start) in leader_list.iter().enumerate() {
        let end = leader_list
            .get(bb_id + 1)
            .copied()
            .unwrap_or(entry.stmts.len());
        let mut insts: Vec<&'a PtxInst> = Vec::new();
        let mut term: Option<Terminator> = None;

        for st in &entry.stmts[start..end] {
            match st {
                PtxStmt::Label { .. } => {}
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
                        insts.push(inst);
                        term = Some(Terminator::Ret);
                    } else {
                        insts.push(inst);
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
            insts,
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

    // Forward DAG post-dominators (with virtual exit `n`).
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
            let succs: Vec<usize> = dag_succ
                .get(&u)
                .map(|s| {
                    if s.is_empty() {
                        vec![exit_node]
                    } else {
                        s.clone()
                    }
                })
                .unwrap_or_else(|| vec![exit_node]);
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

    let cfg = Cfg {
        blocks,
        back_edges,
        loops,
        dom,
        dag_postdom: pdom,
    };
    validate_canonical_loops(&cfg)?;
    Ok(cfg)
}

fn validate_canonical_loops(cfg: &Cfg<'_>) -> Result<(), LowerError> {
    for (&header, loop_nodes) in &cfg.loops {
        if match_mbarrier_spin_loop(cfg, header, loop_nodes).is_some() {
            continue;
        }
        let hdr_bb = &cfg.blocks[header];
        let hdr_line = hdr_bb.insts.first().map(|i| i.line).unwrap_or(1);

        // 1. Collect all exits leaving `loop_nodes` (must be exactly 1 exit block).
        let mut exits = BTreeSet::new();
        for &node in loop_nodes {
            for s in cfg.blocks[node].successors() {
                if !loop_nodes.contains(&s) {
                    exits.insert(s);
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
                "multi-exit loop is forbidden in canonical PTX; use a single pre-tested exit",
            ));
        }
        let Some(&exit_bb) = exits.iter().next() else {
            return Err(LowerError::contract(hdr_line, "loop missing exit block"));
        };

        // 2. Require pre-tested `while` header: header terminator MUST branch between `exit_bb` and body.
        match &hdr_bb.term {
            Terminator::CondBranch {
                target,
                fallthrough,
                ..
            } if (*target == exit_bb
                && loop_nodes.contains(fallthrough)
                && *fallthrough != header)
                || (*fallthrough == exit_bb
                    && loop_nodes.contains(target)
                    && *target != header) => {}
            _ => {
                return Err(LowerError::contract(
                    hdr_line,
                    "non-spin do-while or non-pretested loop is forbidden in canonical PTX; use a pre-tested while header",
                ));
            }
        }

        // 3. Header instructions prior to exit test must be pure scalar/ALU/setp (no side effects).
        for inst in &hdr_bb.insts {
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

        // 4. Every back-edge `(u -> header)` must be an unconditional latch (`Goto`/`Fallthrough`),
        // rejecting conditional mid-body `continue` branches that could drop trailing statements.
        for &(u, h) in &cfg.back_edges {
            if h == header {
                match &cfg.blocks[u].term {
                    Terminator::Goto(t) | Terminator::Fallthrough(t) if *t == header => {}
                    Terminator::CondBranch { line, .. } => {
                        return Err(LowerError::contract(
                            *line,
                            "conditional back-edge (mid-body continue or do-while latch) is forbidden in canonical PTX",
                        ));
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

impl<'a> Cfg<'a> {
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
