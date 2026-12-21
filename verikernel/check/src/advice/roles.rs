//! Producer/consumer role predicates for `ReadsFrom` advisory links across
//! single-warpgroup loops and `warpgroup_specialize` (`If`) producer/consumer splits.
use verikernel_model::ir::{F32Operand, KernelInst, KernelInst::*, KernelStmt};
use vstd::prelude::*;

verus! {

/// Instructions capable of producing a shared tile, async transaction, or F32/fragment value.
pub open spec fn inst_is_producer(inst: KernelInst) -> bool {
    match inst {
        TmaLoadG2S { .. }
        | StMatrixX4B16 { .. }
        | MbarrierArriveExpectTx { .. }
        | MovF32 { .. }
        | LdGlobalF32 { .. }
        | LdGlobalBf16ToF32 { .. }
        | LdMatrixX4B16 { .. }
        | CvtRnBf16x2F32 { .. }
        | AddRnF32 { .. }
        | SubRnF32 { .. }
        | MulRnF32 { .. }
        | FmaRnF32 { .. }
        | MaxF32 { .. }
        | SelpF32 { .. }
        | Ex2ApproxF32 { .. }
        | RcpApproxFtzF32 { .. }
        | ShflSyncBflyF32 { .. }
        | MmaSyncBf16M16N8K16 { .. }
        | WgmmaMmaAsyncSsBf16 { .. }
        | WgmmaMmaAsyncRsBf16 { .. } => true,
        _ => false,
    }
}

/// Instructions capable of consuming a shared tile, matrix fragment, or F32/memory value.
pub open spec fn inst_is_consumer(inst: KernelInst) -> bool {
    match inst {
        WgmmaMmaAsyncSsBf16 { .. }
        | WgmmaMmaAsyncRsBf16 { .. }
        | LdMatrixX4B16 { .. }
        | MmaSyncBf16M16N8K16 { .. }
        | TmaStoreS2G { .. }
        | LdGlobalF32 { .. }
        | LdGlobalBf16ToF32 { .. }
        | StGlobalF32 { .. }
        | StGlobalF32AsBf16 { .. }
        | StMatrixX4B16 { .. }
        | AddRnF32 { .. }
        | SubRnF32 { .. }
        | MulRnF32 { .. }
        | FmaRnF32 { .. }
        | MaxF32 { .. }
        | SelpF32 { .. }
        | Ex2ApproxF32 { .. }
        | RcpApproxFtzF32 { .. }
        | CvtRnBf16x2F32 { .. }
        | ShflSyncBflyF32 { .. }
        | MovF32 { src_f32: F32Operand::Reg { .. }, .. } => true,
        _ => false,
    }
}

/// Instructions that publish data through shared or global memory across warpgroups.
pub open spec fn inst_is_mem_producer(inst: KernelInst) -> bool {
    match inst {
        TmaLoadG2S { .. }
        | StMatrixX4B16 { .. }
        | MbarrierArriveExpectTx { .. }
        | StGlobalF32 { .. }
        | StGlobalF32AsBf16 { .. }
        | TmaStoreS2G { .. } => true,
        _ => false,
    }
}

/// Instructions that consume data published through shared or global memory across warpgroups.
pub open spec fn inst_is_mem_consumer(inst: KernelInst) -> bool {
    match inst {
        WgmmaMmaAsyncSsBf16 { .. }
        | WgmmaMmaAsyncRsBf16 { .. }
        | LdMatrixX4B16 { .. }
        | TmaStoreS2G { .. }
        | LdGlobalF32 { .. }
        | LdGlobalBf16ToF32 { .. } => true,
        _ => false,
    }
}

pub open spec fn stmt_has_producer(stmt: KernelStmt) -> bool
    decreases stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => inst_is_producer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            stmts_have_producer_prefix(then_body@, then_body@.len()) || stmts_have_producer_prefix(
                else_body@,
                else_body@.len(),
            )
        },
        KernelStmt::WhileLtU32 { body, .. } => stmts_have_producer_prefix(body@, body@.len()),
    }
}

pub open spec fn stmts_have_producer_prefix(stmts: Seq<KernelStmt>, n: nat) -> bool
    decreases stmts, n,
{
    if n == 0 || n > stmts.len() {
        false
    } else {
        stmt_has_producer(stmts[(n - 1) as int]) || stmts_have_producer_prefix(
            stmts,
            (n - 1) as nat,
        )
    }
}

pub open spec fn stmts_have_producer(stmts: Seq<KernelStmt>) -> bool {
    stmts_have_producer_prefix(stmts, stmts.len())
}

pub open spec fn stmt_has_consumer(stmt: KernelStmt) -> bool
    decreases stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => inst_is_consumer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            stmts_have_consumer_prefix(then_body@, then_body@.len()) || stmts_have_consumer_prefix(
                else_body@,
                else_body@.len(),
            )
        },
        KernelStmt::WhileLtU32 { body, .. } => stmts_have_consumer_prefix(body@, body@.len()),
    }
}

pub open spec fn stmts_have_consumer_prefix(stmts: Seq<KernelStmt>, n: nat) -> bool
    decreases stmts, n,
{
    if n == 0 || n > stmts.len() {
        false
    } else {
        stmt_has_consumer(stmts[(n - 1) as int]) || stmts_have_consumer_prefix(
            stmts,
            (n - 1) as nat,
        )
    }
}

pub open spec fn stmts_have_consumer(stmts: Seq<KernelStmt>) -> bool {
    stmts_have_consumer_prefix(stmts, stmts.len())
}

pub open spec fn stmt_has_mem_producer(stmt: KernelStmt) -> bool
    decreases stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => inst_is_mem_producer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            stmts_have_mem_producer_prefix(then_body@, then_body@.len())
                || stmts_have_mem_producer_prefix(else_body@, else_body@.len())
        },
        KernelStmt::WhileLtU32 { body, .. } => stmts_have_mem_producer_prefix(body@, body@.len()),
    }
}

pub open spec fn stmts_have_mem_producer_prefix(stmts: Seq<KernelStmt>, n: nat) -> bool
    decreases stmts, n,
{
    if n == 0 || n > stmts.len() {
        false
    } else {
        stmt_has_mem_producer(stmts[(n - 1) as int]) || stmts_have_mem_producer_prefix(
            stmts,
            (n - 1) as nat,
        )
    }
}

pub open spec fn stmts_have_mem_producer(stmts: Seq<KernelStmt>) -> bool {
    stmts_have_mem_producer_prefix(stmts, stmts.len())
}

pub open spec fn stmt_has_mem_consumer(stmt: KernelStmt) -> bool
    decreases stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => inst_is_mem_consumer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            stmts_have_mem_consumer_prefix(then_body@, then_body@.len())
                || stmts_have_mem_consumer_prefix(else_body@, else_body@.len())
        },
        KernelStmt::WhileLtU32 { body, .. } => stmts_have_mem_consumer_prefix(body@, body@.len()),
    }
}

pub open spec fn stmts_have_mem_consumer_prefix(stmts: Seq<KernelStmt>, n: nat) -> bool
    decreases stmts, n,
{
    if n == 0 || n > stmts.len() {
        false
    } else {
        stmt_has_mem_consumer(stmts[(n - 1) as int]) || stmts_have_mem_consumer_prefix(
            stmts,
            (n - 1) as nat,
        )
    }
}

pub open spec fn stmts_have_mem_consumer(stmts: Seq<KernelStmt>) -> bool {
    stmts_have_mem_consumer_prefix(stmts, stmts.len())
}

/// Whether an `If` splits a memory/shared producer arm from a memory/shared
/// consumer arm (such as `warpgroup_specialize`).
pub open spec fn if_is_prod_cons_split(
    then_body: Seq<KernelStmt>,
    else_body: Seq<KernelStmt>,
) -> bool {
    (stmts_have_mem_producer(then_body) && stmts_have_mem_consumer(else_body)) || (
    stmts_have_mem_producer(else_body) && stmts_have_mem_consumer(then_body))
}

pub(super) fn check_inst_is_producer(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == inst_is_producer(*inst),
{
    matches!(
        inst,
        TmaLoadG2S { .. }
            | StMatrixX4B16 { .. }
            | MbarrierArriveExpectTx { .. }
            | MovF32 { .. }
            | LdGlobalF32 { .. }
            | LdGlobalBf16ToF32 { .. }
            | LdMatrixX4B16 { .. }
            | CvtRnBf16x2F32 { .. }
            | AddRnF32 { .. }
            | SubRnF32 { .. }
            | MulRnF32 { .. }
            | FmaRnF32 { .. }
            | MaxF32 { .. }
            | SelpF32 { .. }
            | Ex2ApproxF32 { .. }
            | RcpApproxFtzF32 { .. }
            | ShflSyncBflyF32 { .. }
            | MmaSyncBf16M16N8K16 { .. }
            | WgmmaMmaAsyncSsBf16 { .. }
            | WgmmaMmaAsyncRsBf16 { .. }
    )
}

pub(super) fn check_inst_is_consumer(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == inst_is_consumer(*inst),
{
    matches!(
        inst,
        WgmmaMmaAsyncSsBf16 { .. }
            | WgmmaMmaAsyncRsBf16 { .. }
            | LdMatrixX4B16 { .. }
            | MmaSyncBf16M16N8K16 { .. }
            | TmaStoreS2G { .. }
            | LdGlobalF32 { .. }
            | LdGlobalBf16ToF32 { .. }
            | StGlobalF32 { .. }
            | StGlobalF32AsBf16 { .. }
            | StMatrixX4B16 { .. }
            | AddRnF32 { .. }
            | SubRnF32 { .. }
            | MulRnF32 { .. }
            | FmaRnF32 { .. }
            | MaxF32 { .. }
            | SelpF32 { .. }
            | Ex2ApproxF32 { .. }
            | RcpApproxFtzF32 { .. }
            | CvtRnBf16x2F32 { .. }
            | ShflSyncBflyF32 { .. }
            | MovF32 { src_f32: F32Operand::Reg { .. }, .. }
    )
}

fn check_inst_is_mem_producer(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == inst_is_mem_producer(*inst),
{
    matches!(
        inst,
        TmaLoadG2S { .. }
            | StMatrixX4B16 { .. }
            | MbarrierArriveExpectTx { .. }
            | StGlobalF32 { .. }
            | StGlobalF32AsBf16 { .. }
            | TmaStoreS2G { .. }
    )
}

fn check_inst_is_mem_consumer(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == inst_is_mem_consumer(*inst),
{
    matches!(
        inst,
        WgmmaMmaAsyncSsBf16 { .. }
            | WgmmaMmaAsyncRsBf16 { .. }
            | LdMatrixX4B16 { .. }
            | TmaStoreS2G { .. }
            | LdGlobalF32 { .. }
            | LdGlobalBf16ToF32 { .. }
    )
}

pub(super) fn check_stmt_has_producer(stmt: &KernelStmt) -> (ok: bool)
    ensures
        ok == stmt_has_producer(*stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => check_inst_is_producer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            check_stmts_have_producer(then_body.as_slice()) || check_stmts_have_producer(
                else_body.as_slice(),
            )
        },
        KernelStmt::WhileLtU32 { body, .. } => check_stmts_have_producer(body.as_slice()),
    }
}

pub(super) fn check_stmts_have_producer(stmts: &[KernelStmt]) -> (ok: bool)
    ensures
        ok == stmts_have_producer(stmts@),
    decreases stmts@,
{
    let mut i = stmts.len();
    while i > 0
        invariant
            i <= stmts.len(),
            stmts_have_producer_prefix(stmts@, stmts@.len()) == stmts_have_producer_prefix(
                stmts@,
                i as nat,
            ),
        decreases i,
    {
        i -= 1;
        if check_stmt_has_producer(&stmts[i]) {
            return true;
        }
    }
    false
}

pub(super) fn check_stmt_has_consumer(stmt: &KernelStmt) -> (ok: bool)
    ensures
        ok == stmt_has_consumer(*stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => check_inst_is_consumer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            check_stmts_have_consumer(then_body.as_slice()) || check_stmts_have_consumer(
                else_body.as_slice(),
            )
        },
        KernelStmt::WhileLtU32 { body, .. } => check_stmts_have_consumer(body.as_slice()),
    }
}

pub(super) fn check_stmts_have_consumer(stmts: &[KernelStmt]) -> (ok: bool)
    ensures
        ok == stmts_have_consumer(stmts@),
    decreases stmts@,
{
    let mut i = stmts.len();
    while i > 0
        invariant
            i <= stmts.len(),
            stmts_have_consumer_prefix(stmts@, stmts@.len()) == stmts_have_consumer_prefix(
                stmts@,
                i as nat,
            ),
        decreases i,
    {
        i -= 1;
        if check_stmt_has_consumer(&stmts[i]) {
            return true;
        }
    }
    false
}

fn check_stmt_has_mem_producer(stmt: &KernelStmt) -> (ok: bool)
    ensures
        ok == stmt_has_mem_producer(*stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => check_inst_is_mem_producer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            check_stmts_have_mem_producer(then_body.as_slice()) || check_stmts_have_mem_producer(
                else_body.as_slice(),
            )
        },
        KernelStmt::WhileLtU32 { body, .. } => check_stmts_have_mem_producer(body.as_slice()),
    }
}

fn check_stmts_have_mem_producer(stmts: &[KernelStmt]) -> (ok: bool)
    ensures
        ok == stmts_have_mem_producer(stmts@),
    decreases stmts@,
{
    let mut i = stmts.len();
    while i > 0
        invariant
            i <= stmts.len(),
            stmts_have_mem_producer_prefix(stmts@, stmts@.len()) == stmts_have_mem_producer_prefix(
                stmts@,
                i as nat,
            ),
        decreases i,
    {
        i -= 1;
        if check_stmt_has_mem_producer(&stmts[i]) {
            return true;
        }
    }
    false
}

fn check_stmt_has_mem_consumer(stmt: &KernelStmt) -> (ok: bool)
    ensures
        ok == stmt_has_mem_consumer(*stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => check_inst_is_mem_consumer(inst),
        KernelStmt::If { then_body, else_body, .. } => {
            check_stmts_have_mem_consumer(then_body.as_slice()) || check_stmts_have_mem_consumer(
                else_body.as_slice(),
            )
        },
        KernelStmt::WhileLtU32 { body, .. } => check_stmts_have_mem_consumer(body.as_slice()),
    }
}

fn check_stmts_have_mem_consumer(stmts: &[KernelStmt]) -> (ok: bool)
    ensures
        ok == stmts_have_mem_consumer(stmts@),
    decreases stmts@,
{
    let mut i = stmts.len();
    while i > 0
        invariant
            i <= stmts.len(),
            stmts_have_mem_consumer_prefix(stmts@, stmts@.len()) == stmts_have_mem_consumer_prefix(
                stmts@,
                i as nat,
            ),
        decreases i,
    {
        i -= 1;
        if check_stmt_has_mem_consumer(&stmts[i]) {
            return true;
        }
    }
    false
}

pub(super) fn check_if_prod_cons_split(then_body: &[KernelStmt], else_body: &[KernelStmt]) -> (ok:
    bool)
    ensures
        ok == if_is_prod_cons_split(then_body@, else_body@),
{
    (check_stmts_have_mem_producer(then_body) && check_stmts_have_mem_consumer(else_body)) || (
    check_stmts_have_mem_producer(else_body) && check_stmts_have_mem_consumer(then_body))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::super::{plan, Issue, Plan, Reason, MAX_GENERATION_LAG, MAX_ROWS};
    use std::sync::Arc;
    use verikernel_format::hint::{HintScope, Hints, ReadsFrom};
    use verikernel_format::{freeze_launch, freeze_program, freeze_spec};
    use verikernel_model::ir::KernelInst::*;
    use verikernel_model::ir::{
        F32Operand, KernelProgram, KernelStmt, MbarTarget, Pred, Reg32, Reg64, RegF32, U32Operand,
    };
    use verikernel_model::launch::{CoreLaunch, DimExpr, TargetArch};
    use verimath_model::opspec::*;
    use verimath_model::CoreDy;

    const ACC: RegF32 = RegF32 { id: 0 };
    const R0: Reg32 = Reg32 { id: 0 };
    const R1: Reg32 = Reg32 { id: 1 };
    const V0: ValueId = ValueId { node: 0, output: 0 };

    fn spec() -> OpSpec {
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
                nodes: vec![Expr::RealLit {
                    real_val: CoreDy { m: 1, e: 0 },
                }],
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

    fn launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"rf_roles".to_vec(),
            target_arch: TargetArch::Sm120a,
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

    fn rf_top(cons: u32, prod: u32, stride: i32, offset: i32) -> ReadsFrom {
        ReadsFrom {
            consumer_statement: cons,
            consumer_scope: HintScope::TopLevel,
            producer_statement: prod,
            producer_scope: HintScope::TopLevel,
            generation_stride: stride,
            generation_offset: offset,
        }
    }

    fn run_rf(prog: &KernelProgram, reads_from: &[ReadsFrom]) -> Plan {
        let op = spec();
        let s = freeze_spec(&op).unwrap();
        let p = freeze_program(prog).unwrap();
        let l = freeze_launch(&launch()).unwrap();
        let h = Hints {
            contract: &s,
            program: &p,
            launch: &l,
            observations: &[],
            scoped: &[],
            reads_from,
            tracks: &[],
        };
        plan(&s, &p, &l, Some(&h), &op, prog)
    }

    /// Program covering MMA warpgroup split (stmt 1), TMA epilogue split (stmt 2),
    /// one-armed init guard (stmt 3), register-only `If` (stmt 4), counted loop
    /// with self-recurrent `FmaRnF32` + `MovU32` (stmt 5), `BarSync` (0), and `StGlobalF32` (6).
    fn roles_program() -> KernelProgram {
        let mma_split = KernelStmt::If {
            site_id: 10,
            cond: Pred { id: 0 },
            then_body: vec![KernelStmt::WhileLtU32 {
                site_id: 11,
                iv: R0,
                limit: R1,
                step: 16,
                cond_pred: Pred { id: 1 },
                loop_state_u32: vec![],
                loop_state_f32: vec![],
                body: vec![KernelStmt::Inst {
                    site_id: 12,
                    inst: TmaLoadG2S {
                        map_id: 0,
                        desc_rd: Reg64 { id: 0 },
                        dst_smem: R0,
                        coords: Arc::new(vec![R0, R1]),
                        mbar: MbarTarget::AddrReg { addr: R1 },
                    },
                }],
            }],
            else_body: vec![KernelStmt::WhileLtU32 {
                site_id: 13,
                iv: R0,
                limit: R1,
                step: 16,
                cond_pred: Pred { id: 1 },
                loop_state_u32: vec![],
                loop_state_f32: vec![ACC],
                body: vec![
                    KernelStmt::Inst {
                        site_id: 14,
                        inst: LdMatrixX4B16 {
                            dst_r4: [R0; 4],
                            addr_r: R1,
                            trans: false,
                        },
                    },
                    KernelStmt::Inst {
                        site_id: 15,
                        inst: MmaSyncBf16M16N8K16 {
                            d_f4: [ACC; 4],
                            a_r4: [R0; 4],
                            b_r2: [R0; 2],
                            c_f4: [ACC; 4],
                        },
                    },
                ],
            }],
        };
        let epilogue_split = KernelStmt::If {
            site_id: 20,
            cond: Pred { id: 0 },
            then_body: vec![KernelStmt::Inst {
                site_id: 21,
                inst: StMatrixX4B16 {
                    addr_r: R0,
                    vals_r4: [R1; 4],
                    trans: false,
                },
            }],
            else_body: vec![KernelStmt::Inst {
                site_id: 22,
                inst: TmaStoreS2G {
                    map_id: 0,
                    desc_rd: Reg64 { id: 0 },
                    coords: Arc::new(vec![R0, R1]),
                    src_smem: R0,
                },
            }],
        };
        let init_if = KernelStmt::If {
            site_id: 30,
            cond: Pred { id: 0 },
            then_body: vec![KernelStmt::Inst {
                site_id: 31,
                inst: MbarrierInit {
                    target: MbarTarget::AddrReg { addr: R0 },
                    expected_arrivals: 1,
                },
            }],
            else_body: vec![],
        };
        let reg_only_if = KernelStmt::If {
            site_id: 40,
            cond: Pred { id: 0 },
            then_body: vec![KernelStmt::Inst {
                site_id: 41,
                inst: MovF32 {
                    dst_f: ACC,
                    src_f32: F32Operand::Bits { bits: 0 },
                },
            }],
            else_body: vec![KernelStmt::Inst {
                site_id: 42,
                inst: AddRnF32 {
                    dst_f: ACC,
                    lhs_f: ACC,
                    rhs_f32: F32Operand::Bits { bits: 0x3f80_0000 },
                },
            }],
        };
        let loop_stmt = KernelStmt::WhileLtU32 {
            site_id: 50,
            iv: R0,
            limit: R1,
            step: 1,
            cond_pred: Pred { id: 2 },
            loop_state_u32: vec![],
            loop_state_f32: vec![ACC],
            body: vec![
                KernelStmt::Inst {
                    site_id: 51,
                    inst: FmaRnF32 {
                        dst_f: ACC,
                        a_f: ACC,
                        b_f: ACC,
                        c_f: ACC,
                    },
                },
                KernelStmt::Inst {
                    site_id: 52,
                    inst: MovU32 {
                        dst_r: R1,
                        src_u32: U32Operand::Imm { val: 0 },
                    },
                },
            ],
        };
        KernelProgram {
            reg_p_count: 3,
            reg_h_count: 0,
            reg_r_count: 2,
            reg_rd_count: 1,
            reg_f_count: 1,
            body: vec![
                KernelStmt::Inst {
                    site_id: 1,
                    inst: BarSync,
                },
                mma_split,
                epilogue_split,
                init_if,
                reg_only_if,
                loop_stmt,
                KernelStmt::Inst {
                    site_id: 60,
                    inst: StGlobalF32 {
                        addr_rd: Reg64 { id: 0 },
                        val_f: ACC,
                    },
                },
            ],
        }
    }

    #[test]
    fn mma_epilogue_and_loop_self_recurrence_reads_from_validate_and_reject_bad_cases() {
        let prog = roles_program();

        // Valid: MMA split (stmt 1), TMA epilogue split (stmt 2, loop-free -> offset 0),
        // and same-site loop-body FMA recurrence with negative offset (-1).
        let fma_recur = ReadsFrom {
            consumer_statement: 0,
            consumer_scope: HintScope::LoopBody {
                loop_statement: 5,
                body_statement: 0,
            },
            producer_statement: 0,
            producer_scope: HintScope::LoopBody {
                loop_statement: 5,
                body_statement: 0,
            },
            generation_stride: 1,
            generation_offset: -1,
        };
        let good = [rf_top(1, 1, 1, 0), rf_top(2, 2, 1, 0), fma_recur];
        let out = run_rf(&prog, &good);
        assert_eq!(out.issue, None);
        assert_eq!(out.reads_from, good);

        // Non-producer, non-consumer, one-armed `If`, or register-only `If` -> `WrongPosition`.
        for bad_rf in [
            rf_top(6, 0, 1, 0), // producer is `BarSync`
            rf_top(0, 1, 1, 0), // consumer is `BarSync`
            rf_top(1, 6, 1, 0), // producer is `StGlobalF32` sink
            ReadsFrom {
                // producer is `MovU32` (stmt 5, body 1)
                consumer_statement: 0,
                consumer_scope: HintScope::LoopBody {
                    loop_statement: 5,
                    body_statement: 0,
                },
                producer_statement: 1,
                producer_scope: HintScope::LoopBody {
                    loop_statement: 5,
                    body_statement: 1,
                },
                generation_stride: 1,
                generation_offset: 0,
            },
            rf_top(3, 3, 1, 0), // one-armed `init_if`
            rf_top(4, 4, 1, 0), // register-only `reg_only_if`
        ] {
            let out = run_rf(&prog, &[bad_rf]);
            assert_eq!(
                out.issue,
                Some(Issue::ReadsFrom {
                    index: 0,
                    reason: Reason::WrongPosition
                }),
                "expected WrongPosition for {bad_rf:?}"
            );
            assert!(out.reads_from.is_empty());
        }

        // Invalid lags: <= 0 stride, > MAX_GENERATION_LAG, i32::MIN/MAX, loop-free nonzero offset,
        // and same-site loop-body `Inst` with offset == 0.
        for bad_lag in [
            rf_top(1, 1, 0, 0),
            rf_top(1, 1, -1, 0),
            rf_top(1, 1, MAX_GENERATION_LAG + 1, 0),
            rf_top(1, 1, 1, -MAX_GENERATION_LAG - 1),
            rf_top(1, 1, 1, MAX_GENERATION_LAG + 1),
            rf_top(1, 1, 1, i32::MIN),
            rf_top(1, 1, 1, i32::MAX),
            rf_top(2, 2, 1, -1), // loop-free epilogue split with nonzero offset
            ReadsFrom {
                generation_offset: 0,
                ..fma_recur
            },
        ] {
            let out = run_rf(&prog, &[bad_lag]);
            assert_eq!(
                out.issue,
                Some(Issue::ReadsFrom {
                    index: 0,
                    reason: Reason::InvalidLag
                }),
                "expected InvalidLag for {bad_lag:?}"
            );
            assert!(out.reads_from.is_empty());
        }

        // Same-site `TopLevel` `Inst` (stmt 6) and OOB statement (99) -> `InvalidScope`.
        for bad_scope in [rf_top(6, 6, 1, 0), rf_top(99, 1, 1, 0)] {
            let out = run_rf(&prog, &[bad_scope]);
            assert_eq!(
                out.issue,
                Some(Issue::ReadsFrom {
                    index: 0,
                    reason: Reason::InvalidScope
                })
            );
        }

        // Duplicate, conflict, and oversized (> MAX_ROWS).
        let valid_rf = rf_top(1, 1, 1, 0);
        let dup = run_rf(&prog, &[valid_rf, valid_rf]);
        assert_eq!(
            dup.issue,
            Some(Issue::ReadsFrom {
                index: 1,
                reason: Reason::Duplicate
            })
        );
        let conflict = run_rf(&prog, &[valid_rf, rf_top(1, 1, 2, 0)]);
        assert_eq!(
            conflict.issue,
            Some(Issue::ReadsFrom {
                index: 1,
                reason: Reason::Conflict
            })
        );
        let many = vec![valid_rf; MAX_ROWS + 1];
        let over = run_rf(&prog, &many);
        assert_eq!(over.issue, Some(Issue::Oversized));
        assert!(over.reads_from.is_empty());
    }
}
