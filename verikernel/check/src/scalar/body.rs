//! Check *every* source arm and charge its lowered extent before encoding.
//! The encoded lines, not this walk, supply the instructions for execution.
use super::LowerError;
use crate::operands::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

fn supported(inst: &KernelInst) -> (ok: bool)
    ensures
        ok == grid_opcode(*inst),
{
    match inst {
        KernelInst::ShflSyncBflyF32 { offset, clamp, membermask, .. } => *offset < 32 && *clamp
            == 31 && *membermask == u32::MAX,
        KernelInst::LoadParamU32 { .. }
        | KernelInst::LoadParamU64 { .. }
        | KernelInst::ReadSpecial { .. }
        | KernelInst::MovU32 { .. }
        | KernelInst::MovF32 { .. }
        | KernelInst::AddU32 { .. }
        | KernelInst::SubU32 { .. }
        | KernelInst::MulLoU32 { .. }
        | KernelInst::MadLoU32 { .. }
        | KernelInst::MinU32 { .. }
        | KernelInst::ShlB32 { .. }
        | KernelInst::ShrU32 { .. }
        | KernelInst::AndB32 { .. }
        | KernelInst::XorB32 { .. }
        | KernelInst::SelpU32 { .. }
        | KernelInst::SelpF32 { .. }
        | KernelInst::CvtU64U32 { .. }
        | KernelInst::AddU64 { .. }
        | KernelInst::AddU64Imm { .. }
        | KernelInst::OrB64Imm { .. }
        | KernelInst::MulWideU32 { .. }
        | KernelInst::SetpU32 { .. }
        | KernelInst::LdGlobalF32 { .. }
        | KernelInst::StGlobalF32 { .. }
        | KernelInst::LdGlobalBf16ToF32 { .. }
        | KernelInst::StGlobalF32AsBf16 { .. }
        | KernelInst::AddRnF32 { .. }
        | KernelInst::SubRnF32 { .. }
        | KernelInst::MulRnF32 { .. }
        | KernelInst::FmaRnF32 { .. }
        | KernelInst::MaxF32 { .. }
        | KernelInst::Ex2ApproxF32 { ftz: true, .. }
        | KernelInst::RcpApproxFtzF32 { .. }
        | KernelInst::RsqrtApproxFtzF32 { .. }
        | KernelInst::LdGlobalU32 { .. }
        | KernelInst::StGlobalU32 { .. }
        | KernelInst::LdGlobalU64 { .. }
        | KernelInst::LdAcquireSysGlobalU32 { .. }
        | KernelInst::StReleaseSysGlobalU32 { .. } => true,
        _ => super::control::block_instruction(inst),
    }
}

pub(super) open spec fn allowed(inst: KernelInst, l: &CoreLaunch) -> bool {
    grid_opcode(inst) && (!cta_instruction(inst) || l.block[0] % 32 == 0) && match inst {
        KernelInst::LoadParamU64 { param_id, .. } => param_id < l.params@.len(),
        KernelInst::LoadParamU32 { .. } => false,
        _ => true,
    }
}

pub(super) open spec fn supported_stmt(l: &CoreLaunch, stmt: &KernelStmt) -> bool
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { inst, .. } => allowed(*inst, l),
        KernelStmt::If { then_body, else_body, .. } => admissible(then_body, l) && admissible(
            else_body,
            l,
        ),
        KernelStmt::WhileLtU32 { body, .. } => admissible(body, l),
    }
}

pub(super) open spec fn admissible(body: &Vec<KernelStmt>, l: &CoreLaunch) -> bool
    decreases *body,
{
    forall|i: int| #![trigger body@[i]] 0 <= i < body@.len() ==> supported_stmt(l, &body@[i])
}

/// A cumulative adjustment only after a top-level region. No map allocation
/// for a flat body and no per-instruction allocation inside a region.
#[derive(Debug, PartialEq, Eq)]
pub struct Shape {
    pub lines: usize,
    pub cyclic: bool,
    pub(super) joint: bool,
    // Sum both arms, even dead code. Any store within a loop loses the bound.
    pub(super) stores_per_lane: Option<usize>,
    pub shifts: Vec<(usize, usize)>,
}

fn add(lines: &mut usize, width: usize) -> (result: Result<(), LowerError>) {
    let Some(n) = lines.checked_add(width) else {
        return Err(LowerError::BodyCapacity);
    };
    if n > super::WORK_LIMIT {
        return Err(LowerError::BodyCapacity);
    }
    *lines = n;
    Ok(())
}

fn measure(stmt: &KernelStmt, l: &CoreLaunch, shape: &mut Shape, in_loop: bool) -> (res: Result<
    (),
    LowerError,
>)
    ensures
        res is Ok ==> supported_stmt(l, stmt),
    decreases *stmt,
{
    match stmt {
        KernelStmt::Inst { site_id, inst } => {
            if !supported(inst) {
                return Err(LowerError::UnsupportedOpcode { site_id: *site_id });
            }
            let block = super::control::block_instruction(inst);
            if l.block[0] % 32 != 0 && block {
                return Err(LowerError::UnsupportedBlock { axis: 0 });
            }
            if block || matches!(inst, KernelInst::ShflSyncBflyF32 { .. }) {
                shape.joint = true;
            }
            match inst {
                KernelInst::StGlobalF32 { .. } | KernelInst::StGlobalF32AsBf16 { .. } => {
                    if in_loop {
                        shape.stores_per_lane = None;
                    } else if let Some(mut stores) = shape.stores_per_lane {
                        add(&mut stores, 1)?;
                        shape.stores_per_lane = Some(stores);
                    }
                },
                KernelInst::LoadParamU32 { param_id, .. } => return Err(
                    LowerError::InvalidParameterLoad { site_id: *site_id, param_id: *param_id },
                ),
                KernelInst::LoadParamU64 { param_id, .. } if *param_id as usize
                    >= l.params.len() => return Err(
                    LowerError::InvalidParameterLoad { site_id: *site_id, param_id: *param_id },
                ),
                _ => {},
            }
            add(&mut shape.lines, 1)
        },
        KernelStmt::If { then_body, else_body, .. } => {
            add(
                &mut shape.lines,
                if else_body.is_empty() {
                    2
                } else {
                    4
                },
            )?;
            walk(then_body, l, shape, false, in_loop)?;
            walk(else_body, l, shape, false, in_loop)
        },
        KernelStmt::WhileLtU32 { body, .. } => {
            shape.cyclic = true;
            add(&mut shape.lines, 6)?;
            walk(body, l, shape, false, true)
        },
    }
}

fn walk(
    body: &Vec<KernelStmt>,
    l: &CoreLaunch,
    shape: &mut Shape,
    top: bool,
    in_loop: bool,
) -> (res: Result<(), LowerError>)
    ensures
        res is Ok ==> admissible(body, l),
    decreases *body,
{
    let mut i = 0;
    while i < body.len()
        invariant
            i <= body.len(),
            forall|j: int| #![trigger body@[j]] 0 <= j < i ==> supported_stmt(l, &body@[j]),
        decreases body.len() - i,
    {
        measure(&body[i], l, shape, in_loop)?;
        if top && !matches!(body[i], KernelStmt::Inst { .. }) {
            shape.shifts.push((i + 1, shape.lines));
        }
        i += 1;
    }
    Ok(())
}

pub(super) fn check(p: &KernelProgram, l: &CoreLaunch) -> (res: Result<Shape, LowerError>)
    ensures
        res is Ok ==> admissible(&p.body, l),
{
    let mut shape = Shape {
        lines: 0,
        shifts: Vec::new(),
        cyclic: false,
        joint: false,
        stores_per_lane: Some(0),
    };
    walk(&p.body, l, &mut shape, true, false)?;
    add(&mut shape.lines, 1)?;
    Ok(shape)
}

spec fn safe_lines(lines: Seq<FlatPtxLine>, l: &CoreLaunch) -> bool {
    forall|i: int|
        0 <= i < lines.len() ==> match #[trigger] lines[i] {
            FlatPtxLine::Inst { inst } => allowed(inst, l) && spec_inst_contract_valid(l, &inst),
            _ => true,
        }
}

proof fn lemma_concat(l: &CoreLaunch, a: Seq<FlatPtxLine>, b: Seq<FlatPtxLine>)
    requires
        safe_lines(a, l),
        safe_lines(b, l),
    ensures
        safe_lines(a + b, l),
{
    let lines = a + b;
    assert forall|i: int| 0 <= i < lines.len() implies match #[trigger] lines[i] {
        FlatPtxLine::Inst { inst } => allowed(inst, l) && spec_inst_contract_valid(l, &inst),
        _ => true,
    } by {
        if i < a.len() {
            assert(lines[i] == a[i]);
        } else {
            assert(lines[i] == b[i - a.len()]);
        }
    }
}

proof fn lemma_control(
    l: &CoreLaunch,
    a: Seq<FlatPtxLine>,
    b: Seq<FlatPtxLine>,
    c: Seq<FlatPtxLine>,
)
    requires
        safe_lines(a, l),
        safe_lines(b, l),
        safe_lines(c, l),
    ensures
        safe_lines(a + b + c, l),
{
    lemma_concat(l, a, b);
    lemma_concat(l, a + b, c);
}

proof fn lemma_lowered(p: &KernelProgram, l: &CoreLaunch, body: Seq<KernelStmt>, start: nat)
    requires
        start + spec_label_need(body) <= u32::MAX,
        forall|i: int|
            #![trigger body[i]]
            0 <= i < body.len() ==> (supported_stmt(l, &body[i]) && spec_stmt_valid(
                p,
                l,
                &body[i],
            )),
    ensures
        loop_registers_valid(body, p),
        safe_lines(spec_lower_body(body, start), l),
    decreases body,
{
    if body.len() == 0 {
        return;
    }
    assert(supported_stmt(l, &body[0]));
    assert(spec_stmt_valid(p, l, &body[0]));
    let rest = body.skip(1);
    assert forall|i: int| #![trigger rest[i]] 0 <= i < rest.len() implies (supported_stmt(
        l,
        &rest[i],
    ) && spec_stmt_valid(p, l, &rest[i])) by {
        assert(rest[i] == body[i + 1]);
    }
    let next = (start + spec_label_need(body) - spec_label_need(rest)) as nat;
    assert(start + spec_label_need(body) == next + spec_label_need(rest));
    lemma_lowered(p, l, rest, next);
    let tail = spec_lower_body(rest, next);
    let flat = spec_lower_body(body, start);
    match body[0] {
        KernelStmt::Inst { inst, .. } => {
            assert(!(inst is MbarrierWaitParity));
            assert(next == start);
            assert(flat == seq![FlatPtxLine::Inst { inst }] + tail);
            lemma_concat(l, seq![FlatPtxLine::Inst { inst }], tail);
            assert(loop_registers_valid(body, p));
        },
        KernelStmt::If { cond, then_body: t, else_body: e, .. } => {
            let begin = seq![
                FlatPtxLine::BranchIf { pred: cond, negated: true, target_label: start as u32 },
            ];
            if e@.len() == 0 {
                lemma_lowered(p, l, t@, start + 1);
                assert(loop_registers_valid(e@, p));
                assert(spec_label_need(e@) == 0);
                let inner = spec_lower_body(t@, start + 1);
                let end = seq![FlatPtxLine::Label { id: start as u32 }];
                lemma_control(l, begin, inner, end);
                assert(next == start + 1 + spec_label_need(t@));
                assert(flat == begin + inner + end + tail);
                lemma_concat(l, begin + inner + end, tail);
            } else {
                lemma_lowered(p, l, t@, start + 2);
                let middle = start + 2 + spec_label_need(t@);
                lemma_lowered(p, l, e@, middle);
                let yes = spec_lower_body(t@, start + 2);
                let no = spec_lower_body(e@, middle);
                let between = seq![
                    FlatPtxLine::Branch { target_label: (start + 1) as u32 },
                    FlatPtxLine::Label { id: start as u32 },
                ];
                let end = seq![FlatPtxLine::Label { id: (start + 1) as u32 }];
                lemma_control(l, begin, yes, between);
                lemma_control(l, begin + yes + between, no, end);
                assert(next == middle + spec_label_need(e@));
                assert(flat == begin + yes + between + no + end + tail);
                lemma_concat(l, begin + yes + between + no + end, tail);
            }
            assert(loop_registers_valid(body, p));
        },
        KernelStmt::WhileLtU32 { iv, limit, step, cond_pred, body: b, .. } => {
            lemma_lowered(p, l, b@, start + 2);
            let first = seq![
                FlatPtxLine::Label { id: start as u32 },
                FlatPtxLine::Inst {
                    inst: KernelInst::SetpU32 {
                        dst_p: cond_pred,
                        op: verikernel_model::launch::CmpOp::Lt,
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
            let inner = spec_lower_body(b@, start + 2);
            let last = seq![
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
            lemma_control(l, first, inner, last);
            assert(next == start + 2 + spec_label_need(b@));
            assert(flat == first + inner + last + tail);
            lemma_concat(l, first + inner + last, tail);
            assert(loop_registers_valid(body, p));
        },
    }
}

pub(super) proof fn lemma_allowed(p: &KernelProgram, l: &CoreLaunch)
    requires
        admissible(&p.body, l),
        spec_program_well_formed(p, l),
        1 + spec_label_need(p.body@) <= u32::MAX,
    ensures
        loop_registers_valid(p.body@, p),
        forall|i: int|
            0 <= i < kernel_lines(p).len() ==> match #[trigger] kernel_lines(p)[i] {
                FlatPtxLine::Inst { inst } => allowed(inst, l) && spec_inst_contract_valid(
                    l,
                    &inst,
                ),
                _ => true,
            },
{
    lemma_lowered(p, l, p.body@, 1);
    lemma_concat(l, spec_lower_body(p.body@, 1), seq![FlatPtxLine::Ret]);
}

} // verus!
