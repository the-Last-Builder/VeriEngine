//! Preserve scalar register bounds when lowering structured control flow.
use super::super::WgCtx;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

spec fn scalar_bounds(lines: Seq<FlatPtxLine>, p: &KernelProgram) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, .. } } => dst_f.id
                < p.reg_f_count,
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. } } => tmp_h.id
                < p.reg_h_count,
            _ => true,
        }
}

proof fn lemma_append(a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>, p: &KernelProgram)
    requires
        scalar_bounds(a, p),
        scalar_bounds(b, p),
    ensures
        scalar_bounds(a + b, p),
{
    assert forall|i: int| 0 <= i < (a + b).len() implies (#[trigger] (a + b)[i]) == (if i
        < a.len() {
        a[i]
    } else {
        b[i - a.len()]
    }) by {}
}

proof fn lemma_lower(body: Seq<KernelStmt>, start: nat, p: &KernelProgram, hw: HwNumericProfile)
    requires
        spec_body_regs_and_arch_ok(body, p, hw),
    ensures
        scalar_bounds(spec_lower_body(body, start), p),
    decreases body,
{
    if body.len() > 0 {
        let (first, n) = match body[0] {
            KernelStmt::Inst { inst, .. } => {
                let first = if inst is MbarrierWaitParity {
                    seq![
                        FlatPtxLine::Label { id: start as u32 },
                        FlatPtxLine::Inst { inst },
                        FlatPtxLine::BranchIf {
                            pred: inst->MbarrierWaitParity_pred,
                            negated: true,
                            target_label: start as u32,
                        },
                    ]
                } else {
                    seq![FlatPtxLine::Inst { inst }]
                };
                assert(scalar_bounds(first, p));
                (
                    first,
                    if inst is MbarrierWaitParity {
                        1nat
                    } else {
                        0nat
                    },
                )
            },
            KernelStmt::If { cond, then_body, else_body, .. } => {
                let a = seq![
                    FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: start as u32 },
                ];
                let nt = spec_label_need(then_body@);
                if else_body@.len() == 0 {
                    let b = spec_lower_body(then_body@, start + 1);
                    let z = seq![FlatPtxLine::Label { id: start as u32 }];
                    lemma_lower(then_body@, start + 1, p, hw);
                    lemma_append(a, b, p);
                    lemma_append(a + b, z, p);
                    (a + b + z, 1nat + nt)
                } else {
                    let b = spec_lower_body(then_body@, start + 2);
                    let mid = seq![
                        FlatPtxLine::Branch { target_label: (start + 1) as u32 },
                        FlatPtxLine::Label { id: start as u32 },
                    ];
                    let e = spec_lower_body(else_body@, start + 2 + nt);
                    let z = seq![FlatPtxLine::Label { id: (start + 1) as u32 }];
                    lemma_lower(then_body@, start + 2, p, hw);
                    lemma_lower(else_body@, start + 2 + nt, p, hw);
                    lemma_append(a, b, p);
                    lemma_append(a + b, mid, p);
                    lemma_append(a + b + mid, e, p);
                    lemma_append(a + b + mid + e, z, p);
                    (a + b + mid + e + z, 2nat + nt + spec_label_need(else_body@))
                }
            },
            KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: inner, .. } => {
                let a = seq![
                    FlatPtxLine::Label { id: start as u32 },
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
                        target_label: (start + 1) as u32,
                    },
                ];
                let b = spec_lower_body(inner@, start + 2);
                let z = seq![
                    FlatPtxLine::Inst {
                        inst: KernelInst::AddU32 {
                            dst_r: iv,
                            lhs_r: iv,
                            rhs_u32: U32Operand::Imm { val: step },
                        },
                    },
                    FlatPtxLine::Branch { target_label: start as u32 },
                    FlatPtxLine::Label { id: (start + 1) as u32 },
                ];
                lemma_lower(inner@, start + 2, p, hw);
                lemma_append(a, b, p);
                lemma_append(a + b, z, p);
                (a + b + z, 2nat + spec_label_need(inner@))
            },
        };
        lemma_lower(body.skip(1), start + n, p, hw);
        lemma_append(first, spec_lower_body(body.skip(1), start + n), p);
    }
}

pub proof fn lemma_scalar_bounds(ctx: WgCtx, pc: int)
    requires
        ctx.wf(),
        0 <= pc < ctx.lines().len(),
    ensures
        match ctx.lines()[pc] {
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { dst_f, .. } } => dst_f.id
                < ctx.p.reg_f_count,
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. } } => tmp_h.id
                < ctx.p.reg_h_count,
            _ => true,
        },
{
    reveal(WgCtx::wf);
    lemma_lower(ctx.p.body@, 1, &ctx.p, spec_hw_profile(ctx.l.target_arch));
    lemma_append(spec_lower_body(ctx.p.body@, 1), seq![FlatPtxLine::Ret], &ctx.p);
}

} // verus!
