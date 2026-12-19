//! Hardware launch/instruction-legality predicates, structured-to-flat control-flow lowering,
//! and proved label disjointness and branch scoping for `verikernel-model`.
//!
//! Read `spec_program_regs_and_arch_valid` for resource and register checks,
//! then `spec_lower_body` for the control flow used by `operational::spec_step`.
//! These are separate: lowering describes a sequence even when a source register
//! is undeclared. The label proofs need space for the ids, not legal operands.
//!
//! For the full structural claim, compare `spec_ast_refines_program` with
//! `theorems::spec_ptx_refines_program`. Neither compares two executions: the
//! flat lines themselves are the program consumed by the execution model.
use crate::hardware::*;
use crate::ir::*;
use crate::launch::*;
use std::sync::Arc;
use verimath_model::{analysis::Cut, rounding::interval::completed};
use vstd::prelude::*;

verus! {

// ============================================================================
// 1. Hardware Geometry, Arch Legality & Per-Instruction Register Checking
// ============================================================================
/// Per-CTA thread product and shared bytes, plus an optional per-thread limit.
/// The casts to mathematical naturals precede multiplication and addition so a
/// large declaration cannot wrap into range. No grid or occupancy check is made.
pub open spec fn spec_launch_hw_bounds_ok(l: CoreLaunch, hw: HwNumericProfile) -> bool {
    let threads = (l.block[0] as nat) * (l.block[1] as nat) * (l.block[2] as nat);
    &&& 1 <= threads <= hw.caps.max_threads_per_cta
    &&& (l.static_smem_bytes as nat) + (l.dynamic_smem_bytes as nat) <= (
    hw.caps.max_smem_bytes as nat)
    &&& match l.maxnreg {
        Some(n) => 24 <= n <= hw.caps.max_regs_per_thread && n % 8 == 0,
        None => true,
    }
}

/// Conservative virtual 32-bit words, not assembler allocation or occupancy.
pub open spec fn virtual_register_words(p: &KernelProgram) -> nat {
    p.reg_p_count as nat + p.reg_h_count as nat + p.reg_r_count as nat + 2 * p.reg_rd_count as nat
        + p.reg_f_count as nat
}

// These helpers ask only which bank slots the operand names. Immediate bits
// need no register, even if they encode a nonfinite float. Likewise a static
// barrier needs a declared shared symbol, but not an address register.
pub open spec fn spec_u32_op_regs_ok(op: U32Operand, p: &KernelProgram) -> bool {
    match op {
        U32Operand::Reg { reg } => reg.id < p.reg_r_count,
        U32Operand::Imm { .. } => true,
    }
}

impl Constant {
    pub open spec fn exact(self) -> Cut {
        match self {
            Constant::InvSqrt { n } => Cut::point(n as real).sqrt().reciprocal(),
            Constant::InvLog { n } => Cut::point(n as real).log().reciprocal(),
        }
    }

    /// A word is not evidence for its source. Even on an untaken path, check
    /// the domain and the actual nearest-even encoding of that exact value.
    pub open spec fn rounds_to(self, bits: u32) -> bool {
        let x = self.exact();
        &&& match self {
            Constant::InvSqrt { n } => n > 0,
            Constant::InvLog { n } => n > 1,
        }
        &&& x.wf() && x.above(0real)
        &&& completed::nearest_defined(x) && completed::castable(x)
        &&& completed::nearest(x) == bits as int
    }
}

pub open spec fn constant_valid(inst: KernelInst) -> bool {
    match inst {
        KernelInst::MovF32 { src_f32: op, .. }
        | KernelInst::SelpF32 { a_f32: op, .. }
        | KernelInst::MulRnF32 { rhs_f32: op, .. }
        | KernelInst::AddRnF32 { rhs_f32: op, .. } => match op {
            F32Operand::Rounded { value, bits } => value.rounds_to(bits),
            _ => true,
        },
        _ => true,
    }
}

pub open spec fn spec_f32_op_regs_ok(op: F32Operand, p: &KernelProgram) -> bool {
    match op {
        F32Operand::Reg { reg } => reg.id < p.reg_f_count,
        F32Operand::Bits { .. } | F32Operand::Rounded { .. } => true,
    }
}

pub open spec fn spec_mbar_regs_ok(target: MbarTarget, p: &KernelProgram) -> bool {
    match target {
        MbarTarget::StaticRegion { .. } => true,
        MbarTarget::AddrReg { addr } => addr.id < p.reg_r_count,
    }
}

pub open spec fn spec_parity_regs_ok(parity: ParityOperand, p: &KernelProgram) -> bool {
    match parity {
        ParityOperand::Imm { .. } => true,
        ParityOperand::Reg { reg } => reg.id < p.reg_r_count,
    }
}

// The trigger identifies a selection at which Verus can use the universal
// bound. It adds no condition on i. An empty list passes this test; arity
// and ordering requirements cannot be inferred from it.
pub open spec fn spec_r_slice_ok(rs: Seq<Reg32>, p: &KernelProgram) -> bool {
    forall|i: int| 0 <= i < rs.len() ==> (#[trigger] rs[i]).id < p.reg_r_count
}

pub open spec fn spec_f_slice_ok(fs: Seq<RegF32>, p: &KernelProgram) -> bool {
    forall|i: int| 0 <= i < fs.len() ==> (#[trigger] fs[i]).id < p.reg_f_count
}

/// Checks that every register operand in `inst` is within `p`'s declared register counts and that
/// architecture-specific instructions (`wgmma`, `setmaxnreg`) are allowed by `hw.caps`.
/// No launch symbol table or thread state is passed here. For example, a declared
/// destination suffices for `LoadParamU64` even if the parameter does not exist.
pub open spec fn spec_inst_regs_and_arch_ok(
    inst: KernelInst,
    p: &KernelProgram,
    hw: HwNumericProfile,
) -> bool {
    &&& constant_valid(inst)
    &&& match inst {
        KernelInst::LoadParamU32 { dst_r, .. }
        | KernelInst::ReadSpecial { dst_r, .. }
        | KernelInst::SmemBase { dst_r, .. } => dst_r.id < p.reg_r_count,
        KernelInst::LoadParamU64 { dst_rd, .. }
        | KernelInst::LoadParamTensorMap { dst_rd, .. } => dst_rd.id < p.reg_rd_count,
        KernelInst::MovU32 { dst_r, src_u32 } => {
            dst_r.id < p.reg_r_count && spec_u32_op_regs_ok(src_u32, p)
        },
        KernelInst::MovF32 { dst_f, src_f32 } => {
            dst_f.id < p.reg_f_count && spec_f32_op_regs_ok(src_f32, p)
        },
        KernelInst::AddU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::SubU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::MulLoU32 { dst_r, lhs_r, rhs_u32 }
        | KernelInst::XorB32 { dst_r, lhs_r, rhs_u32 } => {
            dst_r.id < p.reg_r_count && lhs_r.id < p.reg_r_count && spec_u32_op_regs_ok(rhs_u32, p)
        },
        KernelInst::MadLoU32 { dst_r, a_r, b_u32, c_r } => {
            dst_r.id < p.reg_r_count && a_r.id < p.reg_r_count && spec_u32_op_regs_ok(b_u32, p)
                && c_r.id < p.reg_r_count
        },
        KernelInst::MinU32 { dst_r, lhs_r, rhs_r } => {
            dst_r.id < p.reg_r_count && lhs_r.id < p.reg_r_count && rhs_r.id < p.reg_r_count
        },
        KernelInst::ShlB32 { dst_r, src_r, .. }
        | KernelInst::ShrU32 { dst_r, src_r, .. }
        | KernelInst::AndB32 { dst_r, src_r, .. } => {
            dst_r.id < p.reg_r_count && src_r.id < p.reg_r_count
        },
        KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {
            dst_r.id < p.reg_r_count && spec_u32_op_regs_ok(a_u32, p) && spec_u32_op_regs_ok(
                b_u32,
                p,
            ) && pred.id < p.reg_p_count
        },
        KernelInst::CvtU64U32 { dst_rd, src_r } => {
            dst_rd.id < p.reg_rd_count && src_r.id < p.reg_r_count
        },
        KernelInst::OrB64Imm { dst_rd, src_rd, .. } => {
            dst_rd.id < p.reg_rd_count && src_rd.id < p.reg_rd_count
        },
        KernelInst::AddU64 { dst_rd, lhs_rd, rhs_rd } => {
            dst_rd.id < p.reg_rd_count && lhs_rd.id < p.reg_rd_count && rhs_rd.id < p.reg_rd_count
        },
        KernelInst::AddU64Imm { dst_rd, lhs_rd, .. } => {
            dst_rd.id < p.reg_rd_count && lhs_rd.id < p.reg_rd_count
        },
        KernelInst::MulWideU32 { dst_rd, lhs_r, rhs_u32 } => {
            dst_rd.id < p.reg_rd_count && lhs_r.id < p.reg_r_count && spec_u32_op_regs_ok(
                rhs_u32,
                p,
            )
        },
        KernelInst::SetpU32 { dst_p, lhs_r, rhs_u32, .. } => {
            dst_p.id < p.reg_p_count && lhs_r.id < p.reg_r_count && spec_u32_op_regs_ok(rhs_u32, p)
        },
        KernelInst::AddRnF32 { dst_f, lhs_f, rhs_f32 }
        | KernelInst::MulRnF32 { dst_f, lhs_f, rhs_f32 } => {
            dst_f.id < p.reg_f_count && lhs_f.id < p.reg_f_count && spec_f32_op_regs_ok(rhs_f32, p)
        },
        KernelInst::SubRnF32 { dst_f, lhs_f, rhs_f }
        | KernelInst::MaxF32 { dst_f, lhs_f, rhs_f } => {
            dst_f.id < p.reg_f_count && lhs_f.id < p.reg_f_count && rhs_f.id < p.reg_f_count
        },
        KernelInst::FmaRnF32 { dst_f, a_f, b_f, c_f } => {
            dst_f.id < p.reg_f_count && a_f.id < p.reg_f_count && b_f.id < p.reg_f_count && c_f.id
                < p.reg_f_count
        },
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => {
            dst_f.id < p.reg_f_count && spec_f32_op_regs_ok(a_f32, p) && b_f.id < p.reg_f_count
                && pred.id < p.reg_p_count
        },
        KernelInst::Ex2ApproxF32 { dst_f, src_f, .. }
        | KernelInst::RcpApproxFtzF32 { dst_f, src_f }
        | KernelInst::ShflSyncBflyF32 { dst_f, src_f, .. } => {
            dst_f.id < p.reg_f_count && src_f.id < p.reg_f_count
        },
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
            dst_r.id < p.reg_r_count && hi_f.id < p.reg_f_count && lo_f.id < p.reg_f_count
        },
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => {
            dst_f.id < p.reg_f_count && addr_rd.id < p.reg_rd_count
        },
        KernelInst::StGlobalF32 { addr_rd, val_f } => {
            addr_rd.id < p.reg_rd_count && val_f.id < p.reg_f_count
        },
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, addr_rd } => {
            dst_f.id < p.reg_f_count && tmp_h.id < p.reg_h_count && addr_rd.id < p.reg_rd_count
        },
        KernelInst::StGlobalF32AsBf16 { addr_rd, tmp_h, val_f } => {
            addr_rd.id < p.reg_rd_count && tmp_h.id < p.reg_h_count && val_f.id < p.reg_f_count
        },
        KernelInst::LdMatrixX4B16 { dst_r4, addr_r, .. } => {
            addr_r.id < p.reg_r_count && dst_r4[0].id < p.reg_r_count && dst_r4[1].id
                < p.reg_r_count && dst_r4[2].id < p.reg_r_count && dst_r4[3].id < p.reg_r_count
        },
        KernelInst::StMatrixX4B16 { addr_r, vals_r4, .. } => {
            addr_r.id < p.reg_r_count && vals_r4[0].id < p.reg_r_count && vals_r4[1].id
                < p.reg_r_count && vals_r4[2].id < p.reg_r_count && vals_r4[3].id < p.reg_r_count
        },
        KernelInst::TmaLoadG2S { desc_rd, dst_smem, coords, mbar, .. } => {
            desc_rd.id < p.reg_rd_count && dst_smem.id < p.reg_r_count && spec_r_slice_ok(
                coords@,
                p,
            ) && spec_mbar_regs_ok(mbar, p)
        },
        KernelInst::TmaStoreS2G { desc_rd, coords, src_smem, .. } => {
            desc_rd.id < p.reg_rd_count && src_smem.id < p.reg_r_count && spec_r_slice_ok(
                coords@,
                p,
            )
        },
        // No bank operands to check. In particular, true for BarSync says
        // nothing about participation, progress or single-thread support.
        KernelInst::BulkCommitGroup
        | KernelInst::BulkWaitGroup { .. }
        | KernelInst::FenceProxyAsyncSharedCta
        | KernelInst::BarSync
        | KernelInst::FenceMbarrierInitReleaseCluster => true,
        KernelInst::MbarrierInit { target, .. }
        | KernelInst::MbarrierArriveExpectTx { target, .. }
        | KernelInst::MbarrierArrive { target } => spec_mbar_regs_ok(target, p),
        KernelInst::MbarrierWaitParity { target, parity, pred } => {
            spec_mbar_regs_ok(target, p) && spec_parity_regs_ok(parity, p) && pred.id
                < p.reg_p_count
        },
        KernelInst::SetMaxNReg { .. } => hw.caps.supports_setmaxnreg,
        // All four D positions could name the same declared id and pass
        // here. The joint write in fragments::mma_writes requires more.
        KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => {
            d_f4[0].id < p.reg_f_count && d_f4[1].id < p.reg_f_count && d_f4[2].id < p.reg_f_count
                && d_f4[3].id < p.reg_f_count && a_r4[0].id < p.reg_r_count && a_r4[1].id
                < p.reg_r_count && a_r4[2].id < p.reg_r_count && a_r4[3].id < p.reg_r_count
                && b_r2[0].id < p.reg_r_count && b_r2[1].id < p.reg_r_count && c_f4[0].id
                < p.reg_f_count && c_f4[1].id < p.reg_f_count && c_f4[2].id < p.reg_f_count
                && c_f4[3].id < p.reg_f_count
        },
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => { hw.caps.supports_wgmma },
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, desc_a, desc_b, .. } => {
            hw.caps.supports_wgmma && spec_f_slice_ok(d_regs@, p) && desc_a.id < p.reg_rd_count
                && desc_b.id < p.reg_rd_count
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, .. } => {
            hw.caps.supports_wgmma && spec_f_slice_ok(d_regs@, p) && a_r4[0].id < p.reg_r_count
                && a_r4[1].id < p.reg_r_count && a_r4[2].id < p.reg_r_count && a_r4[3].id
                < p.reg_r_count && desc_b.id < p.reg_rd_count
        },
    }
}

/// Visit both arms, every loop body and the remaining statements regardless of
/// runtime predicates. Check the instruction registers and capability flags above,
/// plus the registers used to generate branches and loop arithmetic. Loop state
/// annotations are not instruction operands and do not participate here.
pub open spec fn spec_body_regs_and_arch_ok(
    body: Seq<KernelStmt>,
    p: &KernelProgram,
    hw: HwNumericProfile,
) -> bool
    decreases body,
{
    if body.len() == 0 {
        true
    } else {
        let head_ok = match body[0] {
            KernelStmt::Inst { inst, .. } => spec_inst_regs_and_arch_ok(inst, p, hw),
            KernelStmt::If { cond, then_body, else_body, .. } => {
                cond.id < p.reg_p_count && spec_body_regs_and_arch_ok(then_body@, p, hw)
                    && spec_body_regs_and_arch_ok(else_body@, p, hw)
            },
            // Positive step is not a termination argument: with u32 addition,
            // starting at 0 and stepping by 2 never reaches the odd limit
            // u32::MAX, even with an empty body and an unchanged limit.
            KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: loop_body, .. } => {
                iv.id < p.reg_r_count && limit.id < p.reg_r_count && cond_pred.id < p.reg_p_count
                    && step > 0 && spec_body_regs_and_arch_ok(loop_body@, p, hw)
            },
        };
        head_ok && spec_body_regs_and_arch_ok(body.skip(1), p, hw)
    }
}

/// The profile is an argument, not selected by this predicate. In satisfaction,
/// `kernel_program_valid` supplies `spec_hw_profile(l.target_arch)` and also
/// checks every flat instruction against `operational::spec_supported_inst`.
pub open spec fn spec_program_regs_and_arch_valid(
    p: &KernelProgram,
    l: &CoreLaunch,
    hw: HwNumericProfile,
) -> bool {
    &&& spec_reg_counts_valid(p)
    &&& spec_launch_hw_bounds_ok(*l, hw)
    &&& spec_body_regs_and_arch_ok(p.body@, p, hw)
}

// ============================================================================
// 2. Structured-to-Flat Control-Flow Lowering
// ============================================================================
/// Count label definitions, not references, emitted lines or dynamic visits.
/// The enclosing statement reserves its own ids before its children. For an
/// if/else starting at 1 with a parity wait in the then arm and a plain move
/// in the else arm, the else and join ids are 1 and 2, the retry id is 3,
/// and the next statement starts at 4. Label 3 is defined before 1 and 2.
pub open spec fn spec_label_need(body: Seq<KernelStmt>) -> nat
    decreases body,
{
    if body.len() == 0 {
        0nat
    } else {
        let head = match body[0] {
            KernelStmt::Inst { inst, .. } => match inst {
                KernelInst::MbarrierWaitParity { .. } => 1nat,
                _ => 0nat,
            },
            KernelStmt::If { then_body, else_body, .. } => {
                let extra = if else_body@.len() == 0 {
                    1nat
                } else {
                    2nat
                };
                extra + spec_label_need(then_body@) + spec_label_need(else_body@)
            },
            KernelStmt::WhileLtU32 { body: loop_body, .. } => 2nat + spec_label_need(loop_body@),
        };
        head + spec_label_need(body.skip(1))
    }
}

/// Lower a body without a trailing return. Module lowering starts at 1 and
/// appends `Ret` only once, not at the end of each nested body. Arithmetic on
/// the counter uses `nat`; rely on the `u32` ids only with the capacity bound
/// in `lemma_lower_body_labels_unique_and_scoped`.
pub open spec fn spec_lower_body(body: Seq<KernelStmt>, start: nat) -> Seq<FlatPtxLine>
    decreases body,
{
    if body.len() == 0 {
        Seq::empty()
    } else {
        let (first, need) = match body[0] {
            KernelStmt::Inst { inst, .. } => match inst {
                // The encoded instruction is one try_wait. The surrounding
                // label and negated branch express retry on a false predicate.
                KernelInst::MbarrierWaitParity { target, parity, pred } => (
                    seq![
                        FlatPtxLine::Label { id: start as u32 },
                        FlatPtxLine::Inst {
                            inst: KernelInst::MbarrierWaitParity { target, parity, pred },
                        },
                        FlatPtxLine::BranchIf { pred, negated: true, target_label: start as u32 },
                    ],
                    1nat,
                ),
                other => (seq![FlatPtxLine::Inst { inst: other }], 0nat),
            },
            KernelStmt::If { cond, then_body, else_body, .. } => {
                // True falls through into the then arm. With no else, false
                // jumps directly to the join, so no branch over an else is needed.
                if else_body@.len() == 0 {
                    let end_lbl = start as u32;
                    let t_need = spec_label_need(then_body@);
                    (
                        seq![
                            FlatPtxLine::BranchIf {
                                pred: cond,
                                negated: true,
                                target_label: end_lbl,
                            },
                        ] + spec_lower_body(then_body@, start + 1) + seq![
                            FlatPtxLine::Label { id: end_lbl },
                        ],
                        1nat + t_need,
                    )
                } else {
                    let else_lbl = start as u32;
                    let end_lbl = (start + 1) as u32;
                    let t_need = spec_label_need(then_body@);
                    let e_need = spec_label_need(else_body@);
                    (
                        seq![
                            FlatPtxLine::BranchIf {
                                pred: cond,
                                negated: true,
                                target_label: else_lbl,
                            },
                        ] + spec_lower_body(then_body@, start + 2) + seq![
                            FlatPtxLine::Branch { target_label: end_lbl },
                            FlatPtxLine::Label { id: else_lbl },
                        ] + spec_lower_body(else_body@, start + 2 + t_need) + seq![
                            FlatPtxLine::Label { id: end_lbl },
                        ],
                        2nat + t_need + e_need,
                    )
                }
            },
            KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: loop_body, .. } => {
                // Test before the first iteration and again after each increment.
                // Both the limit and the induction variable are register reads,
                // not values frozen at loop entry.
                let hdr_lbl = start as u32;
                let exit_lbl = (start + 1) as u32;
                let b_need = spec_label_need(loop_body@);
                (
                    seq![
                        FlatPtxLine::Label { id: hdr_lbl },
                        FlatPtxLine::Inst {
                            inst: KernelInst::SetpU32 {
                                dst_p: cond_pred,
                                op: CmpOp::Lt,
                                lhs_r: iv,
                                rhs_u32: U32Operand::Reg { reg: limit },
                            },
                        },
                        FlatPtxLine::BranchIf {
                            pred: cond_pred,
                            negated: true,
                            target_label: exit_lbl,
                        },
                    ] + spec_lower_body(loop_body@, start + 2) + seq![
                        FlatPtxLine::Inst {
                            inst: KernelInst::AddU32 {
                                dst_r: iv,
                                lhs_r: iv,
                                rhs_u32: U32Operand::Imm { val: step },
                            },
                        },
                        FlatPtxLine::Branch { target_label: hdr_lbl },
                        FlatPtxLine::Label { id: exit_lbl },
                    ],
                    2nat + b_need,
                )
            },
        };
        first + spec_lower_body(body.skip(1), start + need)
    }
}

// Vec equality in Verus includes allocation identity. A copy can therefore
// have the same view (`v@`, a mathematical sequence) without being the same
// vector. `choose` selects a representative as a function of that view alone.
// At the call sites the original vector witnesses existence. Equal views get
// the same representative, preserving order and repeated register ids.
pub open spec fn spec_vec_value<T>(s: Seq<T>) -> Arc<Vec<T>> {
    choose|v: Arc<Vec<T>>| v@ == s
}

// Normalize only the variable-length operands. Fixed arrays already compare
// by value. Even metadata omitted from the text, such as map_id, stays in
// this comparison of instructions.
pub open spec fn spec_inst_value(inst: KernelInst) -> KernelInst {
    match inst {
        KernelInst::TmaLoadG2S {
            map_id,
            desc_rd,
            dst_smem,
            coords,
            mbar,
        } => KernelInst::TmaLoadG2S {
            map_id,
            desc_rd,
            dst_smem,
            coords: spec_vec_value(coords@),
            mbar,
        },
        KernelInst::TmaStoreS2G { map_id, desc_rd, coords, src_smem } => KernelInst::TmaStoreS2G {
            map_id,
            desc_rd,
            coords: spec_vec_value(coords@),
            src_smem,
        },
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs,
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        } => KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: spec_vec_value(d_regs@),
            desc_a,
            desc_b,
            n_dim,
            scale_d,
            trans_a,
            trans_b,
        },
        KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs,
            a_r4,
            desc_b,
            n_dim,
            scale_d,
            trans_b,
        } => KernelInst::WgmmaMmaAsyncRsBf16 {
            d_regs: spec_vec_value(d_regs@),
            a_r4,
            desc_b,
            n_dim,
            scale_d,
            trans_b,
        },
        _ => inst,
    }
}

pub open spec fn spec_line_value(line: FlatPtxLine) -> FlatPtxLine {
    match line {
        FlatPtxLine::Inst { inst } => FlatPtxLine::Inst { inst: spec_inst_value(inst) },
        _ => line,
    }
}

pub open spec fn spec_line_values(lines: Seq<FlatPtxLine>) -> Seq<FlatPtxLine> {
    lines.map_values(|line| spec_line_value(line))
}

/// Match the launch fields carried into the flat module, all five declaration
/// counts, the next unused id and every line after operand normalization.
/// The next id itself must fit, even though no label is emitted for it. Other
/// launch data, such as the parameter list, goes directly to the byte encoder.
pub open spec fn spec_ast_refines_program(
    launch: CoreLaunch,
    prog: KernelProgram,
    flat: VerifiedPtxModule,
) -> bool {
    &&& flat.target_arch == launch.target_arch
    &&& flat.entry_name@ =~= launch.entry_name@
    &&& flat.maxnreg == launch.maxnreg
    &&& flat.reg_p == prog.reg_p_count
    &&& flat.reg_h == prog.reg_h_count
    &&& flat.reg_r == prog.reg_r_count
    &&& flat.reg_rd == prog.reg_rd_count
    &&& flat.reg_f == prog.reg_f_count
    &&& 1 + spec_label_need(prog.body@) <= u32::MAX as nat
    &&& flat.next_label as nat == 1 + spec_label_need(prog.body@)
    &&& spec_line_values(flat.lines@) =~= spec_line_values(
        spec_lower_body(prog.body@, 1nat) + seq![FlatPtxLine::Ret],
    )
}

// ============================================================================
// 3. Label Disjointness & Branch Scoping
// ============================================================================
/// Bound definitions by a half-open interval: `lo` is allowed, `hi` is not.
/// This alone neither requires a definition for every id nor bounds references.
pub open spec fn spec_labels_in_range(lines: Seq<FlatPtxLine>, lo: nat, hi: nat) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Label { id } => lo <= (id as nat) < hi,
            _ => true,
        }
}

/// Every `FlatPtxLine::Label { id }` in `lines` is pairwise unique.
pub open spec fn spec_labels_unique(lines: Seq<FlatPtxLine>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < lines.len() ==> match (#[trigger] lines[i], #[trigger] lines[j]) {
            (FlatPtxLine::Label { id: a }, FlatPtxLine::Label { id: b }) => a != b,
            _ => true,
        }
}

/// Every `Branch` / `BranchIf` target label in `lines` resolves to a `Label` in `lines`.
/// Uniqueness of the resolved label is imposed separately by `spec_labels_unique`.
pub open spec fn spec_branches_well_scoped(lines: Seq<FlatPtxLine>) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => {
                exists|j: int|
                    0 <= j < lines.len() && #[trigger] lines[j] == (FlatPtxLine::Label {
                        id: target_label,
                    })
            },
            _ => true,
        }
}

/// Join two already self-contained blocks. The ranges separate ids across the
/// boundary; uniqueness inside each half is a premise. For each branch the
/// local scoping premise supplies a target position `j0`. A target in `b`
/// shifts by `a.len()` lines, not by the number of label ids allocated to `a`.
proof fn lemma_concat_labels(a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>, lo: nat, mid: nat, hi: nat)
    requires
        lo <= mid <= hi,
        spec_labels_in_range(a, lo, mid),
        spec_labels_unique(a),
        spec_branches_well_scoped(a),
        spec_labels_in_range(b, mid, hi),
        spec_labels_unique(b),
        spec_branches_well_scoped(b),
    ensures
        spec_labels_in_range(a + b, lo, hi),
        spec_labels_unique(a + b),
        spec_branches_well_scoped(a + b),
{
    let c = a + b;
    assert forall|i: int| 0 <= i < c.len() implies match #[trigger] c[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < c.len() && #[trigger] c[j] == (FlatPtxLine::Label { id: target_label }),
        _ => true,
    } by {
        if i < a.len() {
            match a[i] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < a.len() && #[trigger] a[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(c[j0] == a[j0]);
                },
                _ => {},
            }
        } else {
            let k = i - a.len();
            match b[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < b.len() && #[trigger] b[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(c[a.len() + j0] == b[j0]);
                },
                _ => {},
            }
        }
    }
}

// The generated opening branch is not scoped until the join is attached.
// Its witness is the final line; a branch inside tb keeps its own witness
// shifted by one. Only then can lemma_concat_labels attach the tail.
proof fn lemma_if_no_else_labels(cond: Pred, tb: Seq<FlatPtxLine>, start: nat, t_need: nat)
    requires
        start + 1 + t_need <= u32::MAX as nat,
        spec_labels_in_range(tb, start + 1, start + 1 + t_need),
        spec_labels_unique(tb),
        spec_branches_well_scoped(tb),
    ensures
        ({
            let end_lbl = start as u32;
            let block = seq![
                FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: end_lbl },
            ] + tb + seq![FlatPtxLine::Label { id: end_lbl }];
            &&& spec_labels_in_range(block, start, start + 1 + t_need)
            &&& spec_labels_unique(block)
            &&& spec_branches_well_scoped(block)
        }),
{
    let end_lbl = start as u32;
    let block = seq![FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: end_lbl }]
        + tb + seq![FlatPtxLine::Label { id: end_lbl }];
    let end_idx: int = 1 + tb.len() as int;
    assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
    assert forall|i: int| 0 <= i < block.len() implies match #[trigger] block[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < block.len() && #[trigger] block[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i == 0 {
            assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
        } else if i < end_idx {
            let k = i - 1;
            match tb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < tb.len() && #[trigger] tb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[1 + j0] == tb[j0]);
                },
                _ => {},
            }
        }
    }
}

proof fn lemma_if_with_else_labels(
    cond: Pred,
    tb: Seq<FlatPtxLine>,
    eb: Seq<FlatPtxLine>,
    start: nat,
    t_need: nat,
    e_need: nat,
)
    requires
        start + 2 + t_need + e_need <= u32::MAX as nat,
        spec_labels_in_range(tb, start + 2, start + 2 + t_need),
        spec_labels_unique(tb),
        spec_branches_well_scoped(tb),
        spec_labels_in_range(eb, start + 2 + t_need, start + 2 + t_need + e_need),
        spec_labels_unique(eb),
        spec_branches_well_scoped(eb),
    ensures
        ({
            let else_lbl = start as u32;
            let end_lbl = (start + 1) as u32;
            let block = seq![
                FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: else_lbl },
            ] + tb + seq![
                FlatPtxLine::Branch { target_label: end_lbl },
                FlatPtxLine::Label { id: else_lbl },
            ] + eb + seq![FlatPtxLine::Label { id: end_lbl }];
            &&& spec_labels_in_range(block, start, start + 2 + t_need + e_need)
            &&& spec_labels_unique(block)
            &&& spec_branches_well_scoped(block)
        }),
{
    let else_lbl = start as u32;
    let end_lbl = (start + 1) as u32;
    let block = seq![FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: else_lbl }]
        + tb + seq![
        FlatPtxLine::Branch { target_label: end_lbl },
        FlatPtxLine::Label { id: else_lbl },
    ] + eb + seq![FlatPtxLine::Label { id: end_lbl }];
    // Distinguish the generated branches at 0 and bra_idx from nested ones.
    // The former target the else and join labels respectively. Nested targets
    // move by the starting line of their own arm (1 or eb_start).
    let bra_idx: int = 1 + tb.len() as int;
    let else_idx: int = bra_idx + 1;
    let eb_start: int = else_idx + 1;
    let end_idx: int = eb_start + eb.len() as int;
    assert(block[else_idx] == (FlatPtxLine::Label { id: else_lbl }));
    assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
    assert forall|i: int| 0 <= i < block.len() implies match #[trigger] block[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < block.len() && #[trigger] block[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i == 0 {
            assert(block[else_idx] == (FlatPtxLine::Label { id: else_lbl }));
        } else if i < bra_idx {
            let k = i - 1;
            match tb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < tb.len() && #[trigger] tb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[1 + j0] == tb[j0]);
                },
                _ => {},
            }
        } else if i == bra_idx {
            assert(block[end_idx] == (FlatPtxLine::Label { id: end_lbl }));
        } else if i >= eb_start && i < end_idx {
            let k = i - eb_start;
            match eb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < eb.len() && #[trigger] eb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[eb_start + j0] == eb[j0]);
                },
                _ => {},
            }
        }
    }
}

proof fn lemma_while_labels(
    iv: Reg32,
    limit: Reg32,
    step: u32,
    cond_pred: Pred,
    lb: Seq<FlatPtxLine>,
    start: nat,
    b_need: nat,
)
    requires
        start + 2 + b_need <= u32::MAX as nat,
        spec_labels_in_range(lb, start + 2, start + 2 + b_need),
        spec_labels_unique(lb),
        spec_branches_well_scoped(lb),
    ensures
        ({
            let hdr_lbl = start as u32;
            let exit_lbl = (start + 1) as u32;
            let block = seq![
                FlatPtxLine::Label { id: hdr_lbl },
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: cond_pred,
                        op: CmpOp::Lt,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Reg { reg: limit },
                    },
                },
                FlatPtxLine::BranchIf { pred: cond_pred, negated: true, target_label: exit_lbl },
            ] + lb + seq![
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: iv,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Imm { val: step },
                    },
                },
                FlatPtxLine::Branch { target_label: hdr_lbl },
                FlatPtxLine::Label { id: exit_lbl },
            ];
            &&& spec_labels_in_range(block, start, start + 2 + b_need)
            &&& spec_labels_unique(block)
            &&& spec_branches_well_scoped(block)
        }),
{
    let hdr_lbl = start as u32;
    let exit_lbl = (start + 1) as u32;
    let block = seq![
        FlatPtxLine::Label { id: hdr_lbl },
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: cond_pred,
                op: CmpOp::Lt,
                lhs_r: iv,
                rhs_u32: U32Operand::Reg { reg: limit },
            },
        },
        FlatPtxLine::BranchIf { pred: cond_pred, negated: true, target_label: exit_lbl },
    ] + lb + seq![
        FlatPtxLine::Inst {
            inst: KernelInst::AddU32 {
                dst_r: iv,
                lhs_r: iv,
                rhs_u32: U32Operand::Imm { val: step },
            },
        },
        FlatPtxLine::Branch { target_label: hdr_lbl },
        FlatPtxLine::Label { id: exit_lbl },
    ];
    lemma_loop_targets(block, lb, cond_pred, hdr_lbl, exit_lbl);
}

// Relocating a nested target only needs the body embedding. Keep the
// two-index uniqueness quantifier out of this existential witness proof.
proof fn lemma_loop_targets(
    block: Seq<FlatPtxLine>,
    lb: Seq<FlatPtxLine>,
    cond_pred: Pred,
    hdr_lbl: u32,
    exit_lbl: u32,
)
    requires
        spec_branches_well_scoped(lb),
        block.len() == 6 + lb.len(),
        block[0] == (FlatPtxLine::Label { id: hdr_lbl }),
        block[1] is Inst,
        block[2] == (FlatPtxLine::BranchIf {
            pred: cond_pred,
            negated: true,
            target_label: exit_lbl,
        }),
        forall|k: int| 0 <= k < lb.len() ==> #[trigger] block[3 + k] == lb[k],
        block[3 + lb.len() as int] is Inst,
        block[4 + lb.len() as int] == (FlatPtxLine::Branch { target_label: hdr_lbl }),
        block[5 + lb.len() as int] == (FlatPtxLine::Label { id: exit_lbl }),
    ensures
        spec_branches_well_scoped(block),
{
    // The header, compare and exit test take three lines. lb_end points at
    // the increment even for an empty body. The back edge immediately after
    // it targets line 0, while the exit test at line 2 targets exit_idx.
    let lb_end: int = 3 + lb.len() as int;
    let exit_idx: int = lb_end + 2;
    assert forall|i: int| 0 <= i < block.len() implies match #[trigger] block[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < block.len() && #[trigger] block[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i == 2 {
            assert(block[exit_idx] == (FlatPtxLine::Label { id: exit_lbl }));
        } else if i >= 3 && i < lb_end {
            let k = i - 3;
            assert(block[3 + k] == lb[k]);
            match lb[k] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < lb.len() && #[trigger] lb[j] == (FlatPtxLine::Label {
                            id: target_label,
                        });
                    assert(block[3 + j0] == lb[j0]);
                },
                _ => {},
            }
        } else if i == lb_end + 1 {
            assert(block[0] == (FlatPtxLine::Label { id: hdr_lbl }));
        }
    }
}

/// For any starting counter with room, definitions are unique and in range and
/// each branch has a target in this body. Generalizing the start lets each child
/// use the same induction hypothesis at its own offset. `mid` separates the
/// first statement's allocation from the tail's; `end` bounds both. Recursion
/// decreases the syntax tree, not a runtime loop counter.
pub proof fn lemma_lower_body_labels_unique_and_scoped(body: Seq<KernelStmt>, start: nat)
    requires
        start + spec_label_need(body) <= u32::MAX as nat,
    ensures
        spec_labels_in_range(spec_lower_body(body, start), start, start + spec_label_need(body)),
        spec_labels_unique(spec_lower_body(body, start)),
        spec_branches_well_scoped(spec_lower_body(body, start)),
    decreases body,
{
    if body.len() == 0 {
        return;
    }
    let tail = body.skip(1);
    let end = start + spec_label_need(body);
    match body[0] {
        KernelStmt::Inst { inst, .. } => match inst {
            KernelInst::MbarrierWaitParity { target, parity, pred } => {
                let first = seq![
                    FlatPtxLine::Label { id: start as u32 },
                    FlatPtxLine::Inst {
                        inst: KernelInst::MbarrierWaitParity { target, parity, pred },
                    },
                    FlatPtxLine::BranchIf { pred, negated: true, target_label: start as u32 },
                ];
                assert(first[0] == (FlatPtxLine::Label { id: start as u32 }));
                let rest = spec_lower_body(tail, start + 1);
                lemma_lower_body_labels_unique_and_scoped(tail, start + 1);
                lemma_concat_labels(first, rest, start, start + 1, end);
            },
            other => {
                let first = seq![FlatPtxLine::Inst { inst: other }];
                let rest = spec_lower_body(tail, start);
                lemma_lower_body_labels_unique_and_scoped(tail, start);
                lemma_concat_labels(first, rest, start, start, end);
            },
        },
        KernelStmt::If { cond, then_body, else_body, .. } => {
            if else_body@.len() == 0 {
                let end_lbl = start as u32;
                let t_need = spec_label_need(then_body@);
                let tb = spec_lower_body(then_body@, start + 1);
                let mid = start + 1 + t_need;
                lemma_lower_body_labels_unique_and_scoped(then_body@, start + 1);
                lemma_if_no_else_labels(cond, tb, start, t_need);
                let first = seq![
                    FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: end_lbl },
                ] + tb + seq![FlatPtxLine::Label { id: end_lbl }];
                let rest = spec_lower_body(tail, mid);
                lemma_lower_body_labels_unique_and_scoped(tail, mid);
                lemma_concat_labels(first, rest, start, mid, end);
            } else {
                let else_lbl = start as u32;
                let end_lbl = (start + 1) as u32;
                let t_need = spec_label_need(then_body@);
                let e_need = spec_label_need(else_body@);
                let tb = spec_lower_body(then_body@, start + 2);
                let eb = spec_lower_body(else_body@, start + 2 + t_need);
                let mid = start + 2 + t_need + e_need;
                lemma_lower_body_labels_unique_and_scoped(then_body@, start + 2);
                lemma_lower_body_labels_unique_and_scoped(else_body@, start + 2 + t_need);
                lemma_if_with_else_labels(cond, tb, eb, start, t_need, e_need);
                let first = seq![
                    FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: else_lbl },
                ] + tb + seq![
                    FlatPtxLine::Branch { target_label: end_lbl },
                    FlatPtxLine::Label { id: else_lbl },
                ] + eb + seq![FlatPtxLine::Label { id: end_lbl }];
                let rest = spec_lower_body(tail, mid);
                lemma_lower_body_labels_unique_and_scoped(tail, mid);
                lemma_concat_labels(first, rest, start, mid, end);
            }
        },
        KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: loop_body, .. } => {
            let hdr_lbl = start as u32;
            let exit_lbl = (start + 1) as u32;
            let b_need = spec_label_need(loop_body@);
            let lb = spec_lower_body(loop_body@, start + 2);
            let mid = start + 2 + b_need;
            lemma_lower_body_labels_unique_and_scoped(loop_body@, start + 2);
            lemma_while_labels(iv, limit, step, cond_pred, lb, start, b_need);
            let first = seq![
                FlatPtxLine::Label { id: hdr_lbl },
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: cond_pred,
                        op: CmpOp::Lt,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Reg { reg: limit },
                    },
                },
                FlatPtxLine::BranchIf { pred: cond_pred, negated: true, target_label: exit_lbl },
            ] + lb + seq![
                FlatPtxLine::Inst {
                    inst: KernelInst::AddU32 {
                        dst_r: iv,
                        lhs_r: iv,
                        rhs_u32: U32Operand::Imm { val: step },
                    },
                },
                FlatPtxLine::Branch { target_label: hdr_lbl },
                FlatPtxLine::Label { id: exit_lbl },
            ];
            let rest = spec_lower_body(tail, mid);
            lemma_lower_body_labels_unique_and_scoped(tail, mid);
            lemma_concat_labels(first, rest, start, mid, end);
        },
    }
}

/// Corollary for full `VerifiedPtxModule`: every label is unique and every branch resolves.
pub proof fn lemma_ast_refines_labels_unique_and_scoped(
    launch: CoreLaunch,
    prog: KernelProgram,
    flat: VerifiedPtxModule,
)
    requires
        spec_ast_refines_program(launch, prog, flat),
    ensures
        spec_labels_unique(flat.lines@),
        spec_branches_well_scoped(flat.lines@),
        flat.lines@.len() > 0 && flat.lines@.last() == FlatPtxLine::Ret,
{
    let body_lines = spec_lower_body(prog.body@, 1nat);
    lemma_lower_body_labels_unique_and_scoped(prog.body@, 1nat);
    let ret = seq![FlatPtxLine::Ret];
    let expected = body_lines + ret;
    // Equality after normalization need not give raw equality of Inst lines.
    // It does preserve the variant, so if either side is a control line we
    // can recover that entire line, including label ids and branch targets.
    assert(flat.lines@.len() == expected.len());
    assert forall|i: int|
        0 <= i < flat.lines@.len() && (!(#[trigger] flat.lines@[i] is Inst) || !(
        expected[i] is Inst)) implies flat.lines@[i] == expected[i] by {
        assert(spec_line_values(flat.lines@)[i] == spec_line_values(expected)[i]);
        assert(spec_line_value(flat.lines@[i]) == spec_line_value(expected[i]));
    }
    assert forall|i: int, j: int| 0 <= i < j < flat.lines@.len() implies match (#[trigger]
        flat.lines@[i],
        #[trigger] flat.lines@[j],
    ) {
        (FlatPtxLine::Label { id: a }, FlatPtxLine::Label { id: b }) => a != b,
        _ => true,
    } by {
        if j < body_lines.len() {
            assert(expected[i] == body_lines[i] && expected[j] == body_lines[j]);
        }
    }
    // Appending Ret adds neither a label nor a branch. The witness for any
    // branch in the body remains at exactly the same index in the module.
    assert(expected[body_lines.len() as int] == FlatPtxLine::Ret);
    assert(flat.lines@.last() == FlatPtxLine::Ret);
    assert forall|i: int| 0 <= i < flat.lines@.len() implies match #[trigger] flat.lines@[i] {
        FlatPtxLine::Branch { target_label } | FlatPtxLine::BranchIf { target_label, .. } => exists|
            j: int,
        |
            0 <= j < flat.lines@.len() && #[trigger] flat.lines@[j] == (FlatPtxLine::Label {
                id: target_label,
            }),
        _ => true,
    } by {
        if i < body_lines.len() {
            assert(expected[i] == body_lines[i]);
            match body_lines[i] {
                FlatPtxLine::Branch { target_label }
                | FlatPtxLine::BranchIf { target_label, .. } => {
                    let j0 = choose|j: int|
                        0 <= j < body_lines.len() && #[trigger] body_lines[j] == (
                        FlatPtxLine::Label { id: target_label });
                    assert(expected[j0] == body_lines[j0]);
                    assert(flat.lines@[j0] == body_lines[j0]);
                },
                _ => {},
            }
        }
    }
}

} // verus!
