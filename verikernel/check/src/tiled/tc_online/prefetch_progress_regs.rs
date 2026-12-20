//! Register bounds for memory instructions survive control-flow lowering.
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_operands::*;
use super::prefetch_step_ring_issue::*;
use verikernel_model::hardware::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_memory_regs(p: &KernelProgram, line: FlatPtxLine) -> bool {
    &&& pf_load_regs_ok(p, line)
    &&& pf_store_regs_ok(p, line)
    &&& match line {
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. } } => tmp_h.id
            < p.reg_h_count,
        _ => true,
    }
}

proof fn lemma_source_inst(p: &KernelProgram, hw: HwNumericProfile, inst: KernelInst)
    requires
        spec_inst_regs_and_arch_ok(inst, p, hw),
    ensures
        pf_memory_regs(p, FlatPtxLine::Inst { inst }),
{
}

proof fn lemma_lower_regs(
    p: &KernelProgram,
    hw: HwNumericProfile,
    body: Seq<KernelStmt>,
    start: nat,
    i: int,
)
    requires
        spec_body_regs_and_arch_ok(body, p, hw),
        0 <= i < spec_lower_body(body, start).len(),
    ensures
        pf_memory_regs(p, spec_lower_body(body, start)[i]),
    decreases body,
{
    let rest = body.skip(1);
    match body[0] {
        KernelStmt::Inst { inst, .. } => {
            lemma_source_inst(p, hw, inst);
            if inst is MbarrierWaitParity {
                if i >= 3 {
                    lemma_lower_regs(p, hw, rest, start + 1, i - 3);
                }
            } else if i > 0 {
                lemma_lower_regs(p, hw, rest, start, i - 1);
            }
        },
        KernelStmt::If { then_body, else_body, .. } => {
            let a = then_body@;
            let b = else_body@;
            let need = spec_label_need(a);
            if b.len() == 0 {
                let n = spec_lower_body(a, start + 1).len();
                if 1 <= i < n + 1 {
                    lemma_lower_regs(p, hw, a, start + 1, i - 1);
                }
                if i >= n + 2 {
                    lemma_lower_regs(p, hw, rest, start + 1 + need, i - n - 2);
                }
            } else {
                let n = spec_lower_body(a, start + 2).len();
                let at = start + 2 + need;
                let m = spec_lower_body(b, at).len();
                if 1 <= i < n + 1 {
                    lemma_lower_regs(p, hw, a, start + 2, i - 1);
                }
                if n + 3 <= i < n + m + 3 {
                    lemma_lower_regs(p, hw, b, at, i - n - 3);
                }
                if i >= n + m + 4 {
                    lemma_lower_regs(p, hw, rest, at + spec_label_need(b), i - n - m - 4);
                }
            }
        },
        KernelStmt::WhileLtU32 { body: inner, .. } => {
            let n = spec_lower_body(inner@, start + 2).len();
            if 3 <= i < n + 3 {
                lemma_lower_regs(p, hw, inner@, start + 2, i - 3);
            }
            if i >= n + 6 {
                lemma_lower_regs(p, hw, rest, start + 2 + spec_label_need(inner@), i - n - 6);
            }
        },
    }
}

pub(super) proof fn lemma_memory_regs(se: PfStepEnv, p: &KernelProgram, pc: nat)
    requires
        se.lines == kernel_lines(p),
        program_valid(p, &se.rc.l),
        pc < se.lines.len(),
    ensures
        pf_memory_regs(p, se.lines[pc as int]),
{
    if pc < spec_lower_body(p.body@, 1).len() {
        lemma_lower_regs(p, spec_hw_profile(se.rc.l.target_arch), p.body@, 1, pc as int);
    }
}

} // verus!
