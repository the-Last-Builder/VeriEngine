//! Verified label-encoding, structural-lowering and byte-refinement lemmas.
//!
//! These proof theorems establish properties of the declarative definitions in
//! `verikernel_model::{encoding, machine, theorems}`:
//! - Decimal label formatting and injectivity (`lemma_label_form`, `lemma_label_injective`).
//! - Label uniqueness and branch well-scoping across structured-to-flat control-flow
//!   lowering (`lemma_lower_body_labels_unique_and_scoped`,
//!   `lemma_ast_refines_labels_unique_and_scoped`).
//! - End-to-end PTX byte refinement witness (`lemma_ptx_refines_program`).
use verikernel_model::encoding::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::theorems::*;
use vstd::prelude::*;

verus! {

proof fn lemma_decimal_digits(v: u64)
    ensures
        spec_encode_u64_dec(v).len() > 0,
        v > 0 ==> spec_encode_u64_dec(v)[0] != b'0',
        forall|i: int|
            0 <= i < spec_encode_u64_dec(v).len() ==> b'0' <= #[trigger] spec_encode_u64_dec(v)[i]
                <= b'9',
    decreases v,
{
    if v >= 10 {
        lemma_decimal_digits((v / 10) as u64);
    }
    let s = spec_encode_u64_dec(v);
    assert forall|i: int| 0 <= i < s.len() implies b'0' <= #[trigger] s[i] <= b'9' by {
        if i < s.len() - 1 {
            assert(s[i] == spec_encode_u64_dec((v / 10) as u64)[i]);
        }
    }
}

// Equal last digits give equal remainders; the remaining prefixes encode the quotients.
proof fn lemma_decimal_injective(a: u64, b: u64)
    requires
        spec_encode_u64_dec(a) == spec_encode_u64_dec(b),
    ensures
        a == b,
    decreases a,
{
    let s = spec_encode_u64_dec(a);
    assert(s[s.len() - 1] == b'0' + a % 10);
    assert(s[s.len() - 1] == b'0' + b % 10);
    let x = (a / 10) as u64;
    let y = (b / 10) as u64;
    if a >= 10 && b >= 10 {
        assert(s.drop_last() =~= spec_encode_u64_dec(x));
        assert(s.drop_last() =~= spec_encode_u64_dec(y));
        lemma_decimal_injective(x, y);
    } else if a >= 10 {
        lemma_decimal_digits(x);
    } else if b >= 10 {
        lemma_decimal_digits(y);
    }
}

pub proof fn lemma_label_form(id: u32)
    ensures
        id == 0 ==> spec_label(id) == b"L_DONE"@,
        id != 0 ==> {
            let s = spec_label(id);
            &&& s.len() >= 3 && s[0] == b'L' && s[1] == b'_' && s[2] != b'0'
            &&& forall|i: int| 2 <= i < s.len() ==> b'0' <= #[trigger] s[i] <= b'9'
        },
{
    if id != 0 {
        lemma_decimal_digits(id as u64);
        let s = spec_label(id);
        reveal_byteslit(b"L_");
        assert(s[2] == spec_encode_u32_dec(id)[0]);
        assert forall|i: int| 2 <= i < s.len() implies b'0' <= #[trigger] s[i] <= b'9' by {
            assert(s[i] == spec_encode_u32_dec(id)[i - 2]);
        }
    }
}

pub proof fn lemma_label_injective(a: u32, b: u32)
    ensures
        spec_label(a) == spec_label(b) <==> a == b,
{
    if spec_label(a) == spec_label(b) {
        if a == 0 || b == 0 {
            reveal_byteslit(b"L_DONE");
            lemma_label_form(a);
            lemma_label_form(b);
            assert(spec_label(a)[2] == spec_label(b)[2]);
        } else {
            b"L_"@.lemma_concat_injective(spec_encode_u32_dec(a), spec_encode_u32_dec(b));
            lemma_decimal_injective(a as u64, b as u64);
        }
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

/// Given a particular lowering and byte equality, use that module as the witness.
/// The machine lemma supplies uniqueness, resolution and the final return;
/// it does not establish the byte equality required of the caller.
pub proof fn lemma_ptx_refines_program(
    launch: CoreLaunch,
    prog: KernelProgram,
    ast: VerifiedPtxModule,
    ptx_bytes: Seq<u8>,
)
    requires
        spec_ast_refines_program(launch, prog, ast),
        ptx_bytes =~= spec_encode_ptx_module(launch, ast),
    ensures
        spec_ptx_refines_program(launch, prog, ptx_bytes),
{
    lemma_ast_refines_labels_unique_and_scoped(launch, prog, ast);
}

} // verus!
