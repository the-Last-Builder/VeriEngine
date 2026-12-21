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
        | KernelInst::RsqrtApproxFtzF32 { dst_f, src_f }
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
        KernelInst::LdGlobalU32 { dst_r, addr_rd }
        | KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } => {
            dst_r.id < p.reg_r_count && addr_rd.id < p.reg_rd_count
        },
        KernelInst::StGlobalU32 { addr_rd, val_r }
        | KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } => {
            addr_rd.id < p.reg_rd_count && val_r.id < p.reg_r_count
        },
        KernelInst::LdGlobalU64 { dst_rd, addr_rd } => {
            dst_rd.id < p.reg_rd_count && addr_rd.id < p.reg_rd_count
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

} // verus!
