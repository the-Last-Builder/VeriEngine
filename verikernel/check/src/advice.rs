//! Scope scalar suggestions to the submitted frames and static definitions.
//! Neither the suggested coordinate nor the value equality is established here.
use crate::access::same_bytes;
use verikernel_format::hint::{Hints, Represents};
use verikernel_model::ir::{KernelInst::*, KernelProgram, KernelStmt, RegF32};
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Upper bound for one suggestion batch, not part of the program or launch.
pub const MAX_ROWS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    MissingPosition,
    WrongPosition,
    MissingValue,
    Duplicate,
    Conflict,
}

/// A rejected batch or the first rejected row, numbered in the original input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Issue {
    Oversized,
    Foreign,
    Row { index: usize, reason: Reason },
}

pub struct Plan {
    pub observations: Vec<Represents>,
    pub issue: Option<Issue>,
}

/// Top-level F32 results include each MMA destination and each loop exit carry.
pub open spec fn defines(stmt: KernelStmt, result: RegF32) -> bool {
    match stmt {
        KernelStmt::Inst {
            inst: MovF32 { dst_f, .. }
            | AddRnF32 { dst_f, .. }
            | SubRnF32 { dst_f, .. }
            | MulRnF32 { dst_f, .. }
            | FmaRnF32 { dst_f, .. }
            | MaxF32 { dst_f, .. }
            | SelpF32 { dst_f, .. }
            | Ex2ApproxF32 { dst_f, .. }
            | RcpApproxFtzF32 { dst_f, .. }
            | ShflSyncBflyF32 { dst_f, .. }
            | LdGlobalF32 { dst_f, .. }
            | LdGlobalBf16ToF32 { dst_f, .. },
            ..
        } => dst_f == result,
        KernelStmt::Inst { inst: MmaSyncBf16M16N8K16 { d_f4, .. }, .. } => {
            d_f4[0] == result || d_f4[1] == result || d_f4[2] == result || d_f4[3] == result
        },
        KernelStmt::Inst {
            inst: WgmmaMmaAsyncSsBf16 { d_regs, .. }
            | WgmmaMmaAsyncRsBf16 { d_regs, .. },
            ..
        } => d_regs@.contains(result),
        KernelStmt::WhileLtU32 { loop_state_f32, .. } => loop_state_f32@.contains(result),
        _ => false,
    }
}

pub open spec fn scoped(op: &OpSpec, program: &KernelProgram, row: Represents) -> bool {
    &&& row.result.id < program.reg_f_count
    &&& row.statement < program.body@.len()
    &&& defines(program.body@[row.statement as int], row.result)
    &&& row.value.output == 0
    &&& row.value.node < op.math.nodes@.len()
}

fn destination(d: &[RegF32], result: RegF32) -> (found: bool)
    ensures
        found == d@.contains(result),
{
    let mut i = 0;
    while i < d.len()
        invariant
            i <= d.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] d[j] != result,
        decreases d.len() - i,
    {
        if d[i].id == result.id {
            return true;
        }
        i += 1;
    }
    false
}

fn check_row(op: &OpSpec, program: &KernelProgram, row: Represents) -> (reason: Option<Reason>)
    ensures
        reason.is_none() == scoped(op, program, row),
{
    if row.result.id >= program.reg_f_count {
        return Some(Reason::WrongPosition);
    }
    let pc = row.statement as usize;
    if pc >= program.body.len() {
        return Some(Reason::MissingPosition);
    }
    let defines_result = match &program.body[pc] {
        KernelStmt::Inst {
            inst: MovF32 { dst_f, .. }
            | AddRnF32 { dst_f, .. }
            | SubRnF32 { dst_f, .. }
            | MulRnF32 { dst_f, .. }
            | FmaRnF32 { dst_f, .. }
            | MaxF32 { dst_f, .. }
            | SelpF32 { dst_f, .. }
            | Ex2ApproxF32 { dst_f, .. }
            | RcpApproxFtzF32 { dst_f, .. }
            | ShflSyncBflyF32 { dst_f, .. }
            | LdGlobalF32 { dst_f, .. }
            | LdGlobalBf16ToF32 { dst_f, .. },
            ..
        } => dst_f.id == row.result.id,
        KernelStmt::Inst { inst: MmaSyncBf16M16N8K16 { d_f4, .. }, .. } => {
            d_f4[0].id == row.result.id || d_f4[1].id == row.result.id || d_f4[2].id
                == row.result.id || d_f4[3].id == row.result.id
        },
        KernelStmt::Inst {
            inst: WgmmaMmaAsyncSsBf16 { d_regs, .. }
            | WgmmaMmaAsyncRsBf16 { d_regs, .. },
            ..
        } => destination(d_regs.as_slice(), row.result),
        KernelStmt::WhileLtU32 { loop_state_f32, .. } => destination(
            loop_state_f32.as_slice(),
            row.result,
        ),
        _ => false,
    };
    if !defines_result {
        return Some(Reason::WrongPosition);
    }
    if row.value.output != 0 || row.value.node as usize >= op.math.nodes.len() {
        return Some(Reason::MissingValue);
    }
    None
}

pub open spec fn earlier(a: Represents, b: Represents) -> bool {
    a.statement < b.statement || (a.statement == b.statement && a.result.id < b.result.id)
}

pub open spec fn ordered(rows: Seq<Represents>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < rows.len() ==> earlier(#[trigger] rows[i], #[trigger] rows[j])
}

// Search backwards so a batch already in program order needs only one comparison per row.
fn insert(rows: &mut Vec<Represents>, row: Represents) -> (reason: Option<Reason>)
    requires
        ordered(old(rows)@),
        old(rows)@.len() < MAX_ROWS,
    ensures
        ordered(final(rows)@),
        final(rows)@.len() <= old(rows)@.len() + 1,
        forall|j: int|
            0 <= j < final(rows)@.len() ==> #[trigger] final(rows)@[j] == row || old(
                rows,
            )@.contains(final(rows)@[j]),
{
    let mut pos = rows.len();
    while pos > 0 && (rows[pos - 1].statement > row.statement || (rows[pos - 1].statement
        == row.statement && rows[pos - 1].result.id > row.result.id))
        invariant
            rows@ == old(rows)@,
            pos <= rows.len(),
            forall|j: int| pos <= j < rows.len() ==> earlier(row, #[trigger] rows@[j]),
        decreases pos,
    {
        pos -= 1;
    }
    if pos > 0 {
        let prev = rows[pos - 1];
        if prev.statement == row.statement && prev.result.id == row.result.id {
            return if prev.value.node == row.value.node && prev.index == row.index {
                Some(Reason::Duplicate)
            } else {
                Some(Reason::Conflict)
            };
        }
        assert forall|i: int| 0 <= i < pos implies earlier(#[trigger] rows@[i], row) by {
            if i < pos - 1 {
                assert(earlier(rows@[i], prev));
            }
        }
    }
    rows.insert(pos, row);
    proof {
        let before = old(rows)@;
        let after = rows@;
        assert forall|j: int| 0 <= j < after.len() implies #[trigger] after[j] == row
            || before.contains(after[j]) by {
            if j < pos {
                assert(after[j] == before[j]);
            } else if j > pos {
                assert(after[j] == before[j - 1]);
            }
        }
        assert forall|i: int, j: int| 0 <= i < j < after.len() implies earlier(
            #[trigger] after[i],
            #[trigger] after[j],
        ) by {
            if i != pos && j != pos {
                let a = if i < pos {
                    i
                } else {
                    i - 1
                };
                let b = if j < pos {
                    j
                } else {
                    j - 1
                };
                assert(earlier(before[a], before[b]));
            }
        }
    }
    None
}

/// Keep the first scoped suggestion for each defining statement and register. The caller must prove
/// the suggested relation at the relevant coordinate and execution instance.
pub fn plan(
    s: &[u8],
    p: &[u8],
    l: &[u8],
    h: Option<&Hints>,
    op: &OpSpec,
    program: &KernelProgram,
) -> (out: Plan)
    ensures
        out.observations@.len() <= MAX_ROWS,
        ordered(out.observations@),
        out.observations@.len() > 0 ==> {
            &&& h.is_some()
            &&& h->Some_0.observations@.len() <= 64
            &&& h->Some_0.contract@ == s@
            &&& h->Some_0.program@ == p@
            &&& h->Some_0.launch@ == l@
        },
        forall|i: int|
            0 <= i < out.observations@.len() ==> {
                &&& scoped(op, program, #[trigger] out.observations@[i])
                &&& h->Some_0.observations@.contains(out.observations@[i])
            },
{
    let hints = match h {
        None => return Plan { observations: Vec::new(), issue: None },
        Some(hints) => hints,
    };
    let src = hints.observations;
    if src.len() > MAX_ROWS {
        return Plan { observations: Vec::new(), issue: Some(Issue::Oversized) };
    }
    if !same_bytes(hints.contract, s) || !same_bytes(hints.program, p) || !same_bytes(
        hints.launch,
        l,
    ) {
        return Plan { observations: Vec::new(), issue: Some(Issue::Foreign) };
    }
    let mut observations: Vec<Represents> = Vec::with_capacity(src.len());
    let mut issue = None;
    let mut i = 0;
    while i < src.len()
        invariant
            observations@.len() <= i <= src.len() <= MAX_ROWS,
            ordered(observations@),
            forall|j: int|
                0 <= j < observations@.len() ==> {
                    &&& scoped(op, program, #[trigger] observations@[j])
                    &&& src@.contains(observations@[j])
                },
        decreases src.len() - i,
    {
        let row = src[i];
        let reason = match check_row(op, program, row) {
            Some(reason) => Some(reason),
            None => {
                assert(src@.contains(row));
                insert(&mut observations, row)
            },
        };
        if issue.is_none() {
            if let Some(reason) = reason {
                issue = Some(Issue::Row { index: i, reason });
            }
        }
        i += 1;
    }
    Plan { observations, issue }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_format::{encode_ptx, freeze_launch, freeze_program, freeze_spec};
    use verikernel_model::ir::{F32Operand, Pred, Reg32, Reg64};
    use verikernel_model::launch::{CoreLaunch, DimExpr, TargetArch};
    use verimath_model::opspec::*;
    use verimath_model::CoreDy;

    const F: RegF32 = RegF32 { id: 0 };
    const G: RegF32 = RegF32 { id: 1 };
    const FIRST: Represents = Represents {
        statement: 0,
        result: F,
        value: ValueId { node: 0, output: 0 },
        index: 0,
    };

    fn contract() -> OpSpec {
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
                        real_val: CoreDy { m: 3, e: 0 },
                    },
                ],
                outputs: vec![OutputDef {
                    target: 0,
                    body: FIRST.value,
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

    fn mov(site_id: u32) -> KernelStmt {
        KernelStmt::Inst {
            site_id,
            inst: MovF32 {
                dst_f: F,
                src_f32: F32Operand::Bits { bits: 0 },
            },
        }
    }

    fn program() -> KernelProgram {
        KernelProgram {
            reg_p_count: 1,
            reg_h_count: 0,
            reg_r_count: 0,
            reg_rd_count: 1,
            reg_f_count: 2,
            body: vec![
                mov(40),
                KernelStmt::Inst {
                    site_id: 41,
                    inst: FmaRnF32 {
                        dst_f: G,
                        a_f: F,
                        b_f: F,
                        c_f: F,
                    },
                },
                KernelStmt::Inst {
                    site_id: 42,
                    inst: LdGlobalF32 {
                        dst_f: F,
                        addr_rd: Reg64 { id: 0 },
                    },
                },
                KernelStmt::Inst {
                    site_id: 43,
                    inst: StGlobalF32 {
                        val_f: F,
                        addr_rd: Reg64 { id: 0 },
                    },
                },
                KernelStmt::If {
                    site_id: 44,
                    cond: Pred { id: 0 },
                    then_body: vec![mov(45)],
                    else_body: vec![],
                },
            ],
        }
    }

    fn launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"scope".to_vec(),
            target_arch: TargetArch::Sm120a,
            block: [1; 3],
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

    fn run(program: &KernelProgram, rows: &[Represents]) -> Plan {
        let op = contract();
        let s = freeze_spec(&op).unwrap();
        let p = freeze_program(program).unwrap();
        let l = freeze_launch(&launch()).unwrap();
        let h = Hints {
            contract: &s,
            program: &p,
            launch: &l,
            observations: rows,
        };
        plan(&s, &p, &l, Some(&h), &op, program)
    }

    #[test]
    fn absent_and_foreign_frames_cannot_supply_rows() {
        let mut op = contract();
        let mut program = program();
        let mut launch = launch();
        let s = freeze_spec(&op).unwrap();
        let p = freeze_program(&program).unwrap();
        let l = freeze_launch(&launch).unwrap();
        let absent = plan(&s, &p, &l, None, &op, &program);
        assert!(absent.observations.is_empty());
        assert_eq!(absent.issue, None);
        let h = Hints {
            contract: &s,
            program: &p,
            launch: &l,
            observations: &[FIRST],
        };
        let foreign = |op: &OpSpec, program: &KernelProgram, launch: &CoreLaunch| {
            let result = plan(
                &freeze_spec(op).unwrap(),
                &freeze_program(program).unwrap(),
                &freeze_launch(launch).unwrap(),
                Some(&h),
                op,
                program,
            );
            assert_eq!(result.issue, Some(Issue::Foreign));
            assert!(result.observations.is_empty());
        };
        let ptx = encode_ptx(&launch, &program).unwrap();
        program.body[0] = mov(99);
        assert_eq!(ptx, encode_ptx(&launch, &program).unwrap());
        foreign(&op, &program, &launch);
        program.body[0] = mov(40);
        op.numerics.require_finite = false;
        foreign(&op, &program, &launch);
        op.numerics.require_finite = true;
        launch.block[0] = 2;
        foreign(&op, &program, &launch);
        let oversize = Hints {
            observations: &[FIRST; 65],
            ..h
        };
        let result = plan(
            &s,
            &p,
            &freeze_launch(&launch).unwrap(),
            Some(&oversize),
            &op,
            &program,
        );
        assert_eq!(result.issue, Some(Issue::Oversized));
        assert!(result.observations.is_empty());
    }

    #[test]
    fn reverse_order_at_limit_and_oversized_matching_batch() {
        let mut program = program();
        program.body = (0..65).map(mov).collect();
        let rows: Vec<_> = (0..65)
            .map(|statement| Represents { statement, ..FIRST })
            .collect();
        let reversed: Vec<_> = rows[..64].iter().rev().copied().collect();
        let result = run(&program, &reversed);
        assert_eq!(result.observations, rows[..64]);
        assert_eq!(result.issue, None);
        let result = run(&program, &rows);
        assert!(result.observations.is_empty());
        assert_eq!(result.issue, Some(Issue::Oversized));
    }

    #[test]
    fn reorders_definitions_but_does_not_assume_math_or_coordinate_validity() {
        // FIRST suggests that an instruction moving zero represents one.
        let fma = Represents {
            statement: 1,
            result: G,
            ..FIRST
        };
        let load = Represents {
            statement: 2,
            index: u32::MAX,
            ..FIRST
        };
        let result = run(&program(), &[load, FIRST, fma]);
        assert_eq!(result.observations, [FIRST, fma, load]);
        assert_eq!(result.issue, None);
    }

    #[test]
    fn bad_rows_do_not_reserve_a_position_or_discard_neighbors() {
        let mut program = program();
        let bad_reg = RegF32 {
            id: program.reg_f_count,
        };
        program.body.push(KernelStmt::Inst {
            site_id: 46,
            inst: MovF32 {
                dst_f: bad_reg,
                src_f32: F32Operand::Bits { bits: 0 },
            },
        });
        let load = Represents {
            statement: 2,
            ..FIRST
        };
        for (bad, reason) in [
            (
                Represents {
                    statement: 40,
                    ..FIRST
                },
                Reason::MissingPosition,
            ),
            (
                Represents {
                    statement: 1,
                    ..FIRST
                },
                Reason::WrongPosition,
            ),
            (
                Represents {
                    statement: 3,
                    ..FIRST
                },
                Reason::WrongPosition,
            ),
            (
                Represents {
                    statement: 4,
                    ..FIRST
                },
                Reason::WrongPosition,
            ),
            (
                Represents {
                    statement: 5,
                    result: bad_reg,
                    ..FIRST
                },
                Reason::WrongPosition,
            ),
            (
                Represents {
                    result: G,
                    value: ValueId { node: 2, output: 1 },
                    ..FIRST
                },
                Reason::WrongPosition,
            ),
            (
                Represents {
                    value: ValueId { node: 2, output: 0 },
                    ..FIRST
                },
                Reason::MissingValue,
            ),
            (
                Represents {
                    value: ValueId { node: 0, output: 1 },
                    ..FIRST
                },
                Reason::MissingValue,
            ),
        ] {
            let result = run(&program, &[load, bad, FIRST, load]);
            assert_eq!(result.observations, [FIRST, load]);
            assert_eq!(result.issue, Some(Issue::Row { index: 1, reason }));
        }
    }

    #[test]
    fn matrix_definitions_share_a_site_but_not_a_destination() {
        let mut p = program();
        p.reg_f_count = 5;
        p.reg_r_count = 1;
        let input = RegF32 { id: 4 };
        p.body[0] = KernelStmt::Inst {
            site_id: 40,
            inst: MmaSyncBf16M16N8K16 {
                d_f4: [G, RegF32 { id: 3 }, F, RegF32 { id: 2 }],
                a_r4: [Reg32 { id: 0 }; 4],
                b_r2: [Reg32 { id: 0 }; 2],
                c_f4: [input; 4],
            },
        };
        let second = Represents {
            result: G,
            index: 1,
            ..FIRST
        };
        for (bad, reason) in [
            (
                Represents {
                    result: input,
                    ..FIRST
                },
                Reason::WrongPosition,
            ),
            (second, Reason::Duplicate),
            (Represents { index: 2, ..second }, Reason::Conflict),
        ] {
            let out = run(&p, &[second, bad, FIRST]);
            assert_eq!(out.observations, [FIRST, second]);
            assert_eq!(out.issue, Some(Issue::Row { index: 1, reason }));
        }
    }

    #[test]
    fn warpgroup_positions_follow_the_entire_noncontiguous_destination_list() {
        let mut p = program();
        p.reg_f_count = 9;
        p.body[0] = KernelStmt::Inst {
            site_id: 40,
            inst: WgmmaMmaAsyncSsBf16 {
                d_regs: [8, 7, 6, 5, 4, 3, 2, 0]
                    .map(|id| RegF32 { id })
                    .to_vec()
                    .into(),
                desc_a: Reg64 { id: 0 },
                desc_b: Reg64 { id: 0 },
                n_dim: 16,
                scale_d: true,
                trans_a: false,
                trans_b: false,
            },
        };
        let hole = Represents { result: G, ..FIRST };
        let out = run(&p, &[hole, FIRST]);
        assert_eq!(out.observations, [FIRST]);
        assert_eq!(
            out.issue,
            Some(Issue::Row {
                index: 0,
                reason: Reason::WrongPosition
            })
        );
    }

    #[test]
    fn a_loop_only_defines_its_declared_carries_at_exit() {
        let mut p = program();
        p.reg_r_count = 2;
        p.body.push(KernelStmt::WhileLtU32 {
            site_id: 46,
            iv: Reg32 { id: 0 },
            limit: Reg32 { id: 1 },
            step: 1,
            cond_pred: Pred { id: 0 },
            loop_state_u32: vec![],
            loop_state_f32: vec![G],
            body: vec![mov(47)],
        });
        let local = Represents {
            statement: 5,
            ..FIRST
        };
        let carried = Represents { result: G, ..local };
        let out = run(&p, &[local, carried, FIRST]);
        assert_eq!(out.observations, [FIRST, carried]);
        assert_eq!(
            out.issue,
            Some(Issue::Row {
                index: 0,
                reason: Reason::WrongPosition,
            })
        );
    }

    #[test]
    fn first_valid_row_wins_and_diagnostics_use_original_order() {
        let load = Represents {
            statement: 2,
            ..FIRST
        };
        let fma = Represents {
            statement: 1,
            result: G,
            ..FIRST
        };
        for (repeat, reason) in [
            (FIRST, Reason::Duplicate),
            (
                Represents {
                    value: ValueId { node: 1, output: 0 },
                    ..FIRST
                },
                Reason::Conflict,
            ),
            (Represents { index: 1, ..FIRST }, Reason::Conflict),
        ] {
            let result = run(&program(), &[load, FIRST, repeat, fma, load]);
            assert_eq!(result.observations, [FIRST, fma, load]);
            assert_eq!(result.issue, Some(Issue::Row { index: 2, reason }));
        }
    }
}
