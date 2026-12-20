//! Verified validation for `ScopedRepresents`, `ReadsFrom`, and `Track` hint
//! primitives over structured `KernelProgram` trees.
use super::roles::*;
use super::scope::*;
use super::{Reason, TrackPlan, MAX_TRACK_BINDINGS, MAX_TRACK_NODES};
use verikernel_format::hint::{
    HintScope, ReadsFrom, ScopedRepresents, TargetSlice, Track, TrackBinding,
};
use verikernel_model::ir::{KernelProgram, KernelStmt};
use verimath_model::opspec::{Expr, OpSpec, ValueId};
use vstd::prelude::*;

verus! {

/// Maximum absolute affine generation stride or offset accepted on a `ReadsFrom` hint.
pub const MAX_GENERATION_LAG: i32 = 64;

pub open spec fn scoped_extended(
    op: &OpSpec,
    program: &KernelProgram,
    row: ScopedRepresents,
) -> bool {
    &&& row.result.id < program.reg_f_count
    &&& row.value.output == 0
    &&& row.value.node < op.math.nodes@.len()
    &&& match stmt_at_spec(program, row.statement, row.scope) {
        Some(stmt) => {
            &&& scoped_defines(stmt, row.scope, row.result)
            &&& match row.slice {
                TargetSlice::RecurrencePrefix { iv } => {
                    scoped_prefix_valid(program, stmt, row.scope, iv, row.result)
                },
                TargetSlice::Point { .. } | TargetSlice::SymbolicCoord => true,
            }
        },
        None => false,
    }
}

pub open spec fn lag_valid(
    cons: KernelStmt,
    cons_scope: HintScope,
    prod: KernelStmt,
    prod_scope: HintScope,
    stride: i32,
    offset: i32,
) -> bool {
    let loop_free_top = cons_scope is TopLevel && prod_scope is TopLevel && !stmt_contains_loop(
        cons,
    ) && !stmt_contains_loop(prod);
    &&& 1 <= stride <= MAX_GENERATION_LAG
    &&& -MAX_GENERATION_LAG <= offset <= MAX_GENERATION_LAG
    &&& (loop_free_top ==> offset == 0)
}

pub open spec fn reads_from_valid(program: &KernelProgram, rf: ReadsFrom) -> bool {
    match (
        stmt_at_spec(program, rf.consumer_statement, rf.consumer_scope),
        stmt_at_spec(program, rf.producer_statement, rf.producer_scope),
    ) {
        (Some(cons), Some(prod)) => {
            let same_site = rf.consumer_statement == rf.producer_statement && rf.consumer_scope
                == rf.producer_scope;
            let roles_ok = if !same_site {
                stmt_has_producer(prod) && stmt_has_consumer(cons)
            } else {
                match cons {
                    KernelStmt::If { then_body, else_body, .. } => {
                        if_is_prod_cons_split(then_body@, else_body@)
                    },
                    KernelStmt::WhileLtU32 { body, .. } => {
                        stmts_have_producer(body@) && stmts_have_consumer(body@)
                    },
                    KernelStmt::Inst { inst, .. } => {
                        !(rf.consumer_scope is TopLevel) && rf.generation_offset != 0
                            && inst_is_producer(inst) && inst_is_consumer(inst)
                    },
                }
            };
            roles_ok && lag_valid(
                cons,
                rf.consumer_scope,
                prod,
                rf.producer_scope,
                rf.generation_stride,
                rf.generation_offset,
            )
        },
        _ => false,
    }
}

pub open spec fn track_child_ok(id: ValueId, idx: nat) -> bool {
    id.output == 0 && id.node < idx
}

pub open spec fn track_node_valid(e: Expr, idx: nat, bindings_len: nat) -> bool {
    match e {
        Expr::BoolLit { .. } | Expr::IntLit { .. } | Expr::RealLit { .. } => true,
        Expr::Scalar { id } => id < bindings_len,
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
            track_child_ok(arg, idx)
        },
        Expr::Decode { bits, .. } => track_child_ok(bits, idx),
        Expr::Binary { lhs, rhs, .. } => track_child_ok(lhs, idx) && track_child_ok(rhs, idx),
        Expr::If { cond, then_expr, else_expr } => {
            track_child_ok(cond, idx) && track_child_ok(then_expr, idx) && track_child_ok(
                else_expr,
                idx,
            )
        },
        _ => false,
    }
}

pub open spec fn track_binding_valid(
    op: &OpSpec,
    program: &KernelProgram,
    b: TrackBinding,
) -> bool {
    match b {
        TrackBinding::Register { reg, .. } => reg.id < program.reg_f_count,
        TrackBinding::SpecValue { value } => value.output == 0 && value.node < op.math.nodes@.len(),
    }
}

pub open spec fn track_valid(op: &OpSpec, program: &KernelProgram, t: TrackPlan) -> bool {
    &&& t.loop_statement < program.body@.len()
    &&& stmt_contains_loop(program.body@[t.loop_statement as int])
    &&& t.bindings@.len() <= MAX_TRACK_BINDINGS
    &&& 0 < t.nodes@.len() <= MAX_TRACK_NODES
    &&& t.root.output == 0 && t.root.node < t.nodes@.len()
    &&& forall|k: int|
        0 <= k < t.bindings@.len() ==> track_binding_valid(op, program, #[trigger] t.bindings@[k])
    &&& forall|k: int|
        0 <= k < t.nodes@.len() ==> track_node_valid(
            #[trigger] t.nodes@[k],
            k as nat,
            t.bindings@.len(),
        )
}

fn slice_eq(a: TargetSlice, b: TargetSlice) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (TargetSlice::Point { index: x }, TargetSlice::Point { index: y }) => x == y,
        (TargetSlice::SymbolicCoord, TargetSlice::SymbolicCoord) => true,
        (TargetSlice::RecurrencePrefix { iv: x }, TargetSlice::RecurrencePrefix { iv: y }) => {
            x.id == y.id
        },
        _ => false,
    }
}

pub(super) fn check_scoped(op: &OpSpec, program: &KernelProgram, row: ScopedRepresents) -> (reason:
    Option<Reason>)
    ensures
        reason.is_none() == scoped_extended(op, program, row),
{
    if row.result.id >= program.reg_f_count {
        return Some(Reason::WrongPosition);
    }
    let Some(stmt) = resolve_stmt(program, row.statement, row.scope) else {
        return Some(Reason::InvalidScope);
    };
    if !check_scoped_defines(stmt, row.scope, row.result) {
        return Some(Reason::WrongPosition);
    }
    if let TargetSlice::RecurrencePrefix { iv } = row.slice {
        if !check_scoped_prefix(program, stmt, row.scope, iv, row.result) {
            return Some(Reason::InvalidScope);
        }
    }
    if row.value.output != 0 || row.value.node as usize >= op.math.nodes.len() {
        return Some(Reason::MissingValue);
    }
    None
}

pub(super) fn check_scoped_duplicate(
    existing: &Vec<ScopedRepresents>,
    row: ScopedRepresents,
) -> (reason: Option<Reason>) {
    let mut i = 0;
    while i < existing.len()
        invariant
            i <= existing.len(),
        decreases existing.len() - i,
    {
        let prev = existing[i];
        if prev.statement == row.statement && scope_eq(prev.scope, row.scope) && prev.result.id
            == row.result.id {
            return if prev.value.node == row.value.node && prev.value.output == row.value.output
                && slice_eq(prev.slice, row.slice) {
                Some(Reason::Duplicate)
            } else {
                Some(Reason::Conflict)
            };
        }
        i += 1;
    }
    None
}

pub(super) fn check_reads_from(program: &KernelProgram, rf: ReadsFrom) -> (reason: Option<Reason>)
    ensures
        reason.is_none() == reads_from_valid(program, rf),
{
    let Some(cons) = resolve_stmt(program, rf.consumer_statement, rf.consumer_scope) else {
        return Some(Reason::InvalidScope);
    };
    let Some(prod) = resolve_stmt(program, rf.producer_statement, rf.producer_scope) else {
        return Some(Reason::InvalidScope);
    };
    let same_site = rf.consumer_statement == rf.producer_statement && scope_eq(
        rf.consumer_scope,
        rf.producer_scope,
    );
    if !same_site {
        if !check_stmt_has_producer(prod) || !check_stmt_has_consumer(cons) {
            return Some(Reason::WrongPosition);
        }
    } else {
        match cons {
            KernelStmt::If { then_body, else_body, .. } => {
                if !check_if_prod_cons_split(then_body.as_slice(), else_body.as_slice()) {
                    return Some(Reason::WrongPosition);
                }
            },
            KernelStmt::WhileLtU32 { body, .. } => {
                if !(check_stmts_have_producer(body.as_slice()) && check_stmts_have_consumer(
                    body.as_slice(),
                )) {
                    return Some(Reason::WrongPosition);
                }
            },
            KernelStmt::Inst { inst, .. } => {
                if matches!(rf.consumer_scope, HintScope::TopLevel) {
                    return Some(Reason::InvalidScope);
                }
                if !check_inst_is_producer(inst) || !check_inst_is_consumer(inst) {
                    return Some(Reason::WrongPosition);
                }
                if rf.generation_offset == 0 {
                    return Some(Reason::InvalidLag);
                }
            },
        }
    }
    if rf.generation_stride < 1 || rf.generation_stride > MAX_GENERATION_LAG || rf.generation_offset
        < -MAX_GENERATION_LAG || rf.generation_offset > MAX_GENERATION_LAG {
        return Some(Reason::InvalidLag);
    }
    let loop_free_top = matches!(rf.consumer_scope, HintScope::TopLevel)
        && matches!(rf.producer_scope, HintScope::TopLevel) && !check_stmt_contains_loop(cons)
        && !check_stmt_contains_loop(prod);
    if loop_free_top && rf.generation_offset != 0 {
        return Some(Reason::InvalidLag);
    }
    None
}

pub(super) fn check_reads_from_duplicate(existing: &Vec<ReadsFrom>, rf: ReadsFrom) -> (reason:
    Option<Reason>) {
    let mut i = 0;
    while i < existing.len()
        invariant
            i <= existing.len(),
        decreases existing.len() - i,
    {
        let prev = existing[i];
        if prev.consumer_statement == rf.consumer_statement && scope_eq(
            prev.consumer_scope,
            rf.consumer_scope,
        ) {
            return if prev.producer_statement == rf.producer_statement && scope_eq(
                prev.producer_scope,
                rf.producer_scope,
            ) && prev.generation_stride == rf.generation_stride && prev.generation_offset
                == rf.generation_offset {
                Some(Reason::Duplicate)
            } else {
                Some(Reason::Conflict)
            };
        }
        i += 1;
    }
    None
}

fn child_ok(id: ValueId, idx: usize) -> (ok: bool)
    ensures
        ok == track_child_ok(id, idx as nat),
{
    id.output == 0 && (id.node as usize) < idx
}

fn node_ok(e: &Expr, idx: usize, bindings_len: usize) -> (ok: bool)
    ensures
        ok == track_node_valid(*e, idx as nat, bindings_len as nat),
{
    match e {
        Expr::BoolLit { .. } | Expr::IntLit { .. } | Expr::RealLit { .. } => true,
        Expr::Scalar { id } => (*id as usize) < bindings_len,
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
            child_ok(*arg, idx)
        },
        Expr::Decode { bits, .. } => child_ok(*bits, idx),
        Expr::Binary { lhs, rhs, .. } => child_ok(*lhs, idx) && child_ok(*rhs, idx),
        Expr::If { cond, then_expr, else_expr } => {
            child_ok(*cond, idx) && child_ok(*then_expr, idx) && child_ok(*else_expr, idx)
        },
        _ => false,
    }
}

pub(super) fn check_track(op: &OpSpec, program: &KernelProgram, t: Track<'_>) -> (out: Result<
    TrackPlan,
    Reason,
>)
    ensures
        out is Ok ==> track_valid(op, program, out->Ok_0),
{
    let lpc = t.loop_statement as usize;
    if lpc >= program.body.len() || !check_stmt_contains_loop(&program.body[lpc]) {
        return Err(Reason::InvalidScope);
    }
    if t.bindings.len() > MAX_TRACK_BINDINGS || t.nodes.is_empty() || t.nodes.len()
        > MAX_TRACK_NODES {
        return Err(Reason::InvalidTrack);
    }
    if t.root.output != 0 || t.root.node as usize >= t.nodes.len() {
        return Err(Reason::MissingValue);
    }
    let mut bindings = Vec::with_capacity(t.bindings.len());
    let mut i = 0;
    while i < t.bindings.len()
        invariant
            i <= t.bindings@.len() <= MAX_TRACK_BINDINGS,
            bindings@.len() == i,
            forall|k: int| 0 <= k < i ==> track_binding_valid(op, program, #[trigger] bindings@[k]),
        decreases t.bindings.len() - i,
    {
        let b = t.bindings[i];
        match b {
            TrackBinding::Register { reg, .. } => {
                if reg.id >= program.reg_f_count {
                    return Err(Reason::WrongPosition);
                }
            },
            TrackBinding::SpecValue { value } => {
                if value.output != 0 || value.node as usize >= op.math.nodes.len() {
                    return Err(Reason::MissingValue);
                }
            },
        }
        bindings.push(b);
        i += 1;
    }
    let mut nodes = Vec::with_capacity(t.nodes.len());
    let mut j = 0;
    while j < t.nodes.len()
        invariant
            j <= t.nodes@.len() <= MAX_TRACK_NODES,
            nodes@.len() == j,
            bindings@.len() == t.bindings@.len(),
            forall|k: int|
                0 <= k < j ==> track_node_valid(#[trigger] nodes@[k], k as nat, bindings@.len()),
        decreases t.nodes.len() - j,
    {
        let e = t.nodes[j];
        if !node_ok(&e, j, bindings.len()) {
            return Err(Reason::InvalidTrack);
        }
        nodes.push(e);
        j += 1;
    }
    Ok(TrackPlan { loop_statement: t.loop_statement, bindings, nodes, root: t.root })
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::{plan, Issue, Plan, Reason};
    use super::*;
    use std::sync::Arc;
    use verikernel_format::hint::{Hints, Projection};
    use verikernel_format::{freeze_launch, freeze_program, freeze_spec};
    use verikernel_model::ir::KernelInst::*;
    use verikernel_model::ir::{
        F32Operand, MbarTarget, ParityOperand, Pred, Reg32, Reg64, RegF32, U32Operand,
    };
    use verikernel_model::launch::{CoreLaunch, DimExpr, TargetArch};
    use verimath_model::opspec::*;
    use verimath_model::CoreDy;

    const ACC0: RegF32 = RegF32 { id: 0 };
    const ACC1: RegF32 = RegF32 { id: 1 };
    const UNUSED_F: RegF32 = RegF32 { id: 2 };
    const PROD_IV: Reg32 = Reg32 { id: 0 };
    const CONS_IV: Reg32 = Reg32 { id: 1 };
    const LIMIT_R: Reg32 = Reg32 { id: 2 };
    const SLOT_R: Reg32 = Reg32 { id: 3 };
    const PAR_R: Reg32 = Reg32 { id: 4 };
    const BAR_R: Reg32 = Reg32 { id: 5 };
    const SMEM_R: Reg32 = Reg32 { id: 6 };
    const V0: ValueId = ValueId { node: 0, output: 0 };

    fn test_spec() -> OpSpec {
        OpSpec {
            domain: Domain {
                dims: vec![],
                scalars: vec![],
                constraints: vec![],
                buffers: vec![BufferDecl {
                    dtype: Storage::F32,
                    shape: vec![Extent::Const { val: 1 }],
                    value_range: None,
                    elem_invariant: None,
                }],
            },
            math: Math {
                nodes: vec![
                    Expr::RealLit {
                        real_val: CoreDy { m: 1, e: 0 },
                    },
                    Expr::RealLit {
                        real_val: CoreDy { m: 2, e: 0 },
                    },
                ],
                outputs: vec![OutputDef {
                    target: 0,
                    body: V0,
                }],
            },
            numerics: Numerics {
                mode: Mode::ExactBitwise,
                min_acc_dtype: Storage::F32,
                require_finite: true,
                default_tolerance: Some(TolerancePolicy::ExactBits),
                output_tolerance: vec![None],
            },
            effects: Effects {
                access: vec![Access::Out],
                null_slot_protected: vec![false],
            },
        }
    }

    fn test_launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"wg_ring".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [256, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    fn producer_loop_stmt() -> KernelStmt {
        KernelStmt::WhileLtU32 {
            site_id: 20,
            iv: PROD_IV,
            limit: LIMIT_R,
            step: 32,
            cond_pred: Pred { id: 1 },
            loop_state_u32: vec![SLOT_R, PAR_R],
            loop_state_f32: vec![],
            body: vec![
                KernelStmt::Inst {
                    site_id: 21,
                    inst: MbarrierWaitParity {
                        target: MbarTarget::AddrReg { addr: BAR_R },
                        parity: ParityOperand::Reg { reg: PAR_R },
                        pred: Pred { id: 2 },
                    },
                },
                KernelStmt::Inst {
                    site_id: 22,
                    inst: TmaLoadG2S {
                        map_id: 0,
                        desc_rd: Reg64 { id: 0 },
                        dst_smem: SMEM_R,
                        coords: Arc::new(vec![PROD_IV, SLOT_R]),
                        mbar: MbarTarget::AddrReg { addr: BAR_R },
                    },
                },
                KernelStmt::Inst {
                    site_id: 23,
                    inst: MbarrierArriveExpectTx {
                        target: MbarTarget::AddrReg { addr: BAR_R },
                        tx_bytes: 4096,
                    },
                },
            ],
        }
    }

    fn consumer_loop_stmt() -> KernelStmt {
        KernelStmt::WhileLtU32 {
            site_id: 30,
            iv: CONS_IV,
            limit: LIMIT_R,
            step: 32,
            cond_pred: Pred { id: 3 },
            loop_state_u32: vec![SLOT_R, PAR_R],
            loop_state_f32: vec![ACC0, ACC1],
            body: vec![
                KernelStmt::Inst {
                    site_id: 31,
                    inst: MbarrierWaitParity {
                        target: MbarTarget::AddrReg { addr: BAR_R },
                        parity: ParityOperand::Reg { reg: PAR_R },
                        pred: Pred { id: 4 },
                    },
                },
                KernelStmt::Inst {
                    site_id: 32,
                    inst: WgmmaMmaAsyncSsBf16 {
                        d_regs: Arc::new(vec![ACC0, ACC1]),
                        desc_a: Reg64 { id: 0 },
                        desc_b: Reg64 { id: 1 },
                        n_dim: 8,
                        scale_d: true,
                        trans_a: false,
                        trans_b: false,
                    },
                },
                KernelStmt::Inst {
                    site_id: 33,
                    inst: MbarrierArrive {
                        target: MbarTarget::AddrReg { addr: BAR_R },
                    },
                },
            ],
        }
    }

    /// Canonical `warpgroup_specialize` + `MbarrierRing::{producer_loop, consumer_loop}` program:
    /// - stmt 0: `BarSync`
    /// - stmt 1: `If` (`if (tid == 0) { mbarrier_init; }`, loop-free init guard)
    /// - stmt 2: `If` (`warpgroup_specialize`: `then_body` = producer_loop, `else_body` = consumer_loop)
    /// - stmt 3: `If` (register-only `If { then: [MovF32], else: [AddRnF32] }`, no memory split)
    /// - stmt 4: `WhileLtU32` (single-warpgroup loop with nested `if_then(leader, producer)` + `Wgmma`)
    /// - stmt 5: `StGlobalF32` (global sink)
    fn warpgroup_program() -> KernelProgram {
        let init_if = KernelStmt::If {
            site_id: 10,
            cond: Pred { id: 0 },
            then_body: vec![KernelStmt::Inst {
                site_id: 11,
                inst: MbarrierInit {
                    target: MbarTarget::AddrReg { addr: BAR_R },
                    expected_arrivals: 1,
                },
            }],
            else_body: vec![],
        };
        let wg_spec_if = KernelStmt::If {
            site_id: 12,
            cond: Pred { id: 0 },
            then_body: vec![producer_loop_stmt()],
            else_body: vec![consumer_loop_stmt()],
        };
        let reg_only_if = KernelStmt::If {
            site_id: 40,
            cond: Pred { id: 0 },
            then_body: vec![KernelStmt::Inst {
                site_id: 41,
                inst: MovF32 {
                    dst_f: ACC0,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            }],
            else_body: vec![KernelStmt::Inst {
                site_id: 42,
                inst: AddRnF32 {
                    dst_f: ACC1,
                    lhs_f: ACC0,
                    rhs_f32: F32Operand::Bits { bits: 0x3f80_0000 },
                },
            }],
        };
        let single_wg_loop = KernelStmt::WhileLtU32 {
            site_id: 50,
            iv: CONS_IV,
            limit: LIMIT_R,
            step: 32,
            cond_pred: Pred { id: 5 },
            loop_state_u32: vec![SLOT_R, PAR_R],
            loop_state_f32: vec![ACC0, ACC1],
            body: vec![
                KernelStmt::If {
                    site_id: 51,
                    cond: Pred { id: 0 },
                    then_body: vec![KernelStmt::Inst {
                        site_id: 52,
                        inst: TmaLoadG2S {
                            map_id: 0,
                            desc_rd: Reg64 { id: 0 },
                            dst_smem: SMEM_R,
                            coords: Arc::new(vec![CONS_IV, SLOT_R]),
                            mbar: MbarTarget::AddrReg { addr: BAR_R },
                        },
                    }],
                    else_body: vec![],
                },
                KernelStmt::Inst {
                    site_id: 53,
                    inst: WgmmaMmaAsyncSsBf16 {
                        d_regs: Arc::new(vec![ACC0, ACC1]),
                        desc_a: Reg64 { id: 0 },
                        desc_b: Reg64 { id: 1 },
                        n_dim: 8,
                        scale_d: true,
                        trans_a: false,
                        trans_b: false,
                    },
                },
                KernelStmt::Inst {
                    site_id: 54,
                    inst: MovU32 {
                        dst_r: BAR_R,
                        src_u32: U32Operand::Imm { val: 0 },
                    },
                },
                // Nested inner loop with distinct induction variable `PROD_IV`.
                KernelStmt::WhileLtU32 {
                    site_id: 55,
                    iv: PROD_IV,
                    limit: LIMIT_R,
                    step: 1,
                    cond_pred: Pred { id: 6 },
                    loop_state_u32: vec![],
                    loop_state_f32: vec![ACC1],
                    body: vec![KernelStmt::Inst {
                        site_id: 56,
                        inst: AddRnF32 {
                            dst_f: ACC1,
                            lhs_f: ACC1,
                            rhs_f32: F32Operand::Reg { reg: ACC0 },
                        },
                    }],
                },
            ],
        };
        KernelProgram {
            reg_p_count: 7,
            reg_h_count: 0,
            reg_r_count: 7,
            reg_rd_count: 2,
            reg_f_count: 3,
            body: vec![
                KernelStmt::Inst {
                    site_id: 1,
                    inst: BarSync,
                },
                init_if,
                wg_spec_if,
                reg_only_if,
                single_wg_loop,
                KernelStmt::Inst {
                    site_id: 60,
                    inst: StGlobalF32 {
                        addr_rd: Reg64 { id: 0 },
                        val_f: ACC0,
                    },
                },
            ],
        }
    }

    fn run_plan(
        prog: &KernelProgram,
        scoped: &[ScopedRepresents],
        reads_from: &[ReadsFrom],
        tracks: &[Track<'_>],
    ) -> Plan {
        let op = test_spec();
        let s = freeze_spec(&op).unwrap();
        let p = freeze_program(prog).unwrap();
        let l = freeze_launch(&test_launch()).unwrap();
        let h = Hints {
            contract: &s,
            program: &p,
            launch: &l,
            observations: &[],
            scoped,
            reads_from,
            tracks,
        };
        plan(&s, &p, &l, Some(&h), &op, prog)
    }

    #[test]
    fn warpgroup_specialize_and_mbarrier_ring_hints_validate_cleanly() {
        let prog = warpgroup_program();
        let scoped = [
            // Inside `warpgroup_specialize` (stmt 2): consumer loop recurrence prefix & symbolic coord.
            ScopedRepresents {
                statement: 2,
                scope: HintScope::TopLevel,
                result: ACC0,
                value: V0,
                slice: TargetSlice::RecurrencePrefix { iv: CONS_IV },
            },
            ScopedRepresents {
                statement: 2,
                scope: HintScope::TopLevel,
                result: ACC1,
                value: V0,
                slice: TargetSlice::SymbolicCoord,
            },
            // Single-warpgroup loop body `Wgmma` (stmt 4, body 1) with outer loop `iv`.
            ScopedRepresents {
                statement: 1,
                scope: HintScope::LoopBody {
                    loop_statement: 4,
                    body_statement: 1,
                },
                result: ACC0,
                value: V0,
                slice: TargetSlice::RecurrencePrefix { iv: CONS_IV },
            },
            // Nested inner loop inside outer loop (stmt 4, body 3) with inner `PROD_IV`.
            ScopedRepresents {
                statement: 3,
                scope: HintScope::LoopBody {
                    loop_statement: 4,
                    body_statement: 3,
                },
                result: ACC1,
                value: V0,
                slice: TargetSlice::RecurrencePrefix { iv: PROD_IV },
            },
        ];
        let reads_from = [
            // `warpgroup_specialize` producer arm (`TmaLoadG2S`) -> consumer arm (`Wgmma`).
            ReadsFrom {
                consumer_statement: 2,
                consumer_scope: HintScope::TopLevel,
                producer_statement: 2,
                producer_scope: HintScope::TopLevel,
                generation_stride: 1,
                generation_offset: 0,
            },
            // Single-warpgroup loop: `Wgmma` (body 1) reads from `if_then(leader, TmaLoadG2S)` (body 0).
            ReadsFrom {
                consumer_statement: 1,
                consumer_scope: HintScope::LoopBody {
                    loop_statement: 4,
                    body_statement: 1,
                },
                producer_statement: 0,
                producer_scope: HintScope::LoopBody {
                    loop_statement: 4,
                    body_statement: 0,
                },
                generation_stride: 2,
                generation_offset: 1,
            },
        ];
        let tb = [
            TrackBinding::Register {
                reg: ACC0,
                projection: Projection::Ideal,
            },
            TrackBinding::SpecValue { value: V0 },
        ];
        let tn = [
            Expr::Scalar { id: 0 },
            Expr::Scalar { id: 1 },
            Expr::Binary {
                binary_op: BinaryOp::Eq,
                lhs: ValueId { node: 0, output: 0 },
                rhs: ValueId { node: 1, output: 0 },
            },
        ];
        let tracks = [
            Track {
                loop_statement: 2,
                bindings: &tb,
                nodes: &tn,
                root: ValueId { node: 2, output: 0 },
            },
            Track {
                loop_statement: 4,
                bindings: &tb,
                nodes: &tn,
                root: ValueId { node: 2, output: 0 },
            },
        ];

        let out = run_plan(&prog, &scoped, &reads_from, &tracks);
        assert_eq!(out.issue, None);
        assert_eq!(out.scoped, scoped);
        assert_eq!(out.reads_from, reads_from);
        assert_eq!(out.tracks.len(), 2);

        // Symmetric arm swap (`then_body` = consumer, `else_body` = producer) also validates.
        let mut swapped = warpgroup_program();
        if let KernelStmt::If {
            then_body,
            else_body,
            ..
        } = &mut swapped.body[2]
        {
            std::mem::swap(then_body, else_body);
        }
        let out_swapped = run_plan(&swapped, &scoped, &reads_from, &tracks);
        assert_eq!(out_swapped.issue, None);
        assert_eq!(out_swapped.reads_from, reads_from);
    }

    fn sr_top(stmt: u32, result: RegF32, slice: TargetSlice) -> ScopedRepresents {
        ScopedRepresents {
            statement: stmt,
            scope: HintScope::TopLevel,
            result,
            value: V0,
            slice,
        }
    }

    #[test]
    fn warpgroup_scoped_and_track_reject_invalid_scopes_and_cross_branch_iv() {
        let prog = warpgroup_program();

        // Cross-branch mismatch: producer's `PROD_IV` paired with consumer-only `ACC0`.
        let out = run_plan(
            &prog,
            &[sr_top(
                2,
                ACC0,
                TargetSlice::RecurrencePrefix { iv: PROD_IV },
            )],
            &[],
            &[],
        );
        assert_eq!(
            out.issue,
            Some(Issue::Scoped {
                index: 0,
                reason: Reason::InvalidScope
            })
        );
        assert!(out.scoped.is_empty());

        // Undefined register inside `warpgroup_specialize` (`UNUSED_F` never written in either arm).
        let out = run_plan(
            &prog,
            &[sr_top(2, UNUSED_F, TargetSlice::SymbolicCoord)],
            &[],
            &[],
        );
        assert_eq!(
            out.issue,
            Some(Issue::Scoped {
                index: 0,
                reason: Reason::WrongPosition
            })
        );

        // `RecurrencePrefix` on loop-free `If` (stmt 3), `LoopHeader` on `If` (stmt 2), OOB (99).
        for bad in [
            sr_top(3, ACC0, TargetSlice::RecurrencePrefix { iv: CONS_IV }),
            ScopedRepresents {
                statement: 2,
                scope: HintScope::LoopHeader { loop_statement: 2 },
                result: ACC0,
                value: V0,
                slice: TargetSlice::SymbolicCoord,
            },
            sr_top(99, ACC0, TargetSlice::SymbolicCoord),
        ] {
            let out = run_plan(&prog, &[bad], &[], &[]);
            assert_eq!(
                out.issue,
                Some(Issue::Scoped {
                    index: 0,
                    reason: Reason::InvalidScope
                })
            );
            assert!(out.scoped.is_empty());
        }

        // `Track` rejected on loop-free `If` (stmt 1, stmt 3), plain `Inst` (0, 5), and OOB (99).
        let tb = [TrackBinding::Register {
            reg: ACC0,
            projection: Projection::Ideal,
        }];
        let tn = [Expr::Scalar { id: 0 }];
        for bad_stmt in [0u32, 1, 3, 5, 99] {
            let t = Track {
                loop_statement: bad_stmt,
                bindings: &tb,
                nodes: &tn,
                root: V0,
            };
            let out = run_plan(&prog, &[], &[], &[t]);
            assert_eq!(
                out.issue,
                Some(Issue::Track {
                    index: 0,
                    reason: Reason::InvalidScope
                })
            );
            assert!(out.tracks.is_empty());
        }

        // `LoopHeader` rejects body-local register not in `loop_state_f32` (`UNUSED_F`).
        let mut with_local = warpgroup_program();
        if let KernelStmt::WhileLtU32 { body, .. } = &mut with_local.body[4] {
            body.push(KernelStmt::Inst {
                site_id: 90,
                inst: MovF32 {
                    dst_f: UNUSED_F,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            });
        }
        let bad_header = ScopedRepresents {
            statement: 4,
            scope: HintScope::LoopHeader { loop_statement: 4 },
            result: UNUSED_F,
            value: V0,
            slice: TargetSlice::RecurrencePrefix { iv: CONS_IV },
        };
        let out = run_plan(&with_local, &[bad_header], &[], &[]);
        assert_eq!(
            out.issue,
            Some(Issue::Scoped {
                index: 0,
                reason: Reason::WrongPosition
            })
        );
    }
}
