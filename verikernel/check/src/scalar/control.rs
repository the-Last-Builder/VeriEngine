//! Index the lowerer's one-based labels once, then fetch one control step at a time.
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{self, grouped::barrier::warpgroup};
use vstd::prelude::*;

mod guards;
use satisfaction::guards::Scope;

verus! {

pub struct Table {
    positions: Vec<usize>,
    guards: Vec<guards::Bits>,
    shuffle: bool,
    cta: bool,
    monitor: bool,
}

impl Table {
    pub closed spec fn bound(&self, lines: Seq<FlatPtxLine>) -> bool {
        &&& guards::indexed(self.guards@, lines)
        &&& self.monitor == satisfaction::needs_monitor(lines)
        &&& self.cta == satisfaction::needs_cta(lines)
        &&& (self.cta || self.shuffle) == satisfaction::has_joint_site(lines)
        &&& guards::resolved(lines, self.positions@)
    }

    pub(in crate::scalar) fn controls(
        &self,
        lines: &Vec<FlatPtxLine>,
        pc: usize,
        scope: Scope,
    ) -> (yes: bool)
        requires
            self.bound(lines@),
            pc < lines.len(),
        ensures
            yes == satisfaction::guards::controls(lines@, pc as int, scope),
    {
        if self.guards.is_empty() {
            return false;
        }
        let bits = self.guards[lines.len() - 1 - pc];
        match scope {
            Scope::Block => bits.block,
            Scope::Warpgroup => bits.group,
        }
    }

    pub(super) fn monitored(&self) -> (yes: bool)
        ensures
            forall|lines: Seq<FlatPtxLine>| #[trigger]
                self.bound(lines) ==> yes == satisfaction::needs_monitor(lines),
    {
        self.monitor
    }

    pub(super) fn cta(&self) -> (yes: bool)
        ensures
            forall|lines: Seq<FlatPtxLine>| #[trigger]
                self.bound(lines) ==> yes == satisfaction::needs_cta(lines),
    {
        self.cta
    }

    /// The same pass that counts labels sees every physical site, including untaken arms.
    pub(super) fn joint(&self) -> (yes: bool)
        ensures
            forall|lines: Seq<FlatPtxLine>| #[trigger]
                self.bound(lines) ==> yes == satisfaction::has_joint_site(lines),
    {
        self.cta || self.shuffle
    }
}

/// Some means a packet; the bit distinguishes joint issue from a local proxy fence.
pub(super) fn classify(inst: &KernelInst) -> (out: Option<bool>)
    ensures
        out is Some <==> satisfaction::packet_instruction(*inst),
        out is Some <==> warpgroup::collective(*inst) || *inst is FenceProxyAsyncSharedCta,
        out == Some(true) <==> warpgroup::collective(*inst),
        out == Some(false) <==> *inst is FenceProxyAsyncSharedCta,
{
    match inst {
        KernelInst::FenceProxyAsyncSharedCta => Some(false),
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. }
        | KernelInst::WgmmaMmaAsyncSsBf16 { .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { .. } => Some(true),
        _ => None,
    }
}

pub(super) fn block_instruction(inst: &KernelInst) -> (yes: bool)
    ensures
        yes == verikernel_model::satisfaction::cta_instruction(*inst),
{
    synchronous(inst) || classify(inst).is_some()
}

fn synchronous(inst: &KernelInst) -> (yes: bool)
    ensures
        yes == (*inst is BarSync || satisfaction::work_instruction(*inst)),
{
    matches!(inst, KernelInst::BarSync | KernelInst::SmemBase { .. }
        | KernelInst::CvtRnBf16x2F32 { .. } | KernelInst::LdMatrixX4B16 { .. }
        | KernelInst::StMatrixX4B16 { .. } | KernelInst::MmaSyncBf16M16N8K16 { .. })
}

/// Count declarations, not the maximum ID. Distinct IDs in 1..=count fill
/// every slot; a straight-line program needs neither allocation nor a second pass.
pub fn build(lines: &Vec<FlatPtxLine>) -> (out: Option<Table>)
    ensures
        out is Some ==> out->Some_0.bound(lines@),
{
    let mut count = 0usize;
    let mut i = 0usize;
    let mut shuffle = false;
    let mut cta = false;
    let mut packet = false;
    let mut collective = false;
    let mut conditional = false;
    let mut largest = 0u32;
    while i < lines.len()
        invariant
            count <= i <= lines.len(),
            conditional ==> largest > 0,
            collective ==> cta,
            packet ==> cta,
            conditional == (exists|j: int| 0 <= j < i && #[trigger] lines@[j] is BranchIf),
            collective == (exists|j: int|
                0 <= j < i && (satisfaction::guards::aligned(#[trigger] lines@[j], Scope::Warpgroup)
                    || satisfaction::guards::aligned(lines@[j], Scope::Block))),
            packet == (exists|j: int|
                0 <= j < i && match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => satisfaction::packet_instruction(inst),
                    _ => false,
                }),
            cta == (exists|j: int|
                0 <= j < i && match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => satisfaction::cta_instruction(inst),
                    _ => false,
                }),
            shuffle == (exists|j: int|
                0 <= j < i && match #[trigger] lines@[j] {
                    FlatPtxLine::Inst { inst } => inst is ShflSyncBflyF32,
                    _ => false,
                }),
        decreases lines.len() - i,
    {
        match &lines[i] {
            FlatPtxLine::Label { .. } => count += 1,
            FlatPtxLine::BranchIf { target_label, .. } | FlatPtxLine::Branch { target_label } => {
                if *target_label == 0 {
                    return None;
                }
                if *target_label > largest {
                    largest = *target_label;
                }
                if matches!(&lines[i], FlatPtxLine::BranchIf { .. }) {
                    conditional = true;
                }
            },
            FlatPtxLine::Inst { inst } => {
                if let KernelInst::ShflSyncBflyF32 { .. } = inst {
                    shuffle = true;
                }
                if !collective || !packet {
                    if let Some(joint) = classify(inst) {
                        collective = collective || joint;
                        packet = true;
                        cta = true;
                    } else if matches!(inst,KernelInst::BarSync) {
                        cta = true;
                        collective = true;
                    } else if !cta && synchronous(inst) {
                        cta = true;
                    }
                }
            },
            _ => {},
        }
        i += 1;
    }
    if largest as usize > count {
        return None;
    }
    let mut positions = Vec::<usize>::with_capacity(count);
    if count == 0 {
        i = 0;
    }
    while positions.len() < count
        invariant
            positions.len() <= count,
            forall|j: int| 0 <= j < positions.len() ==> #[trigger] positions@[j] == lines.len(),
        decreases count - positions.len(),
    {
        positions.push(lines.len());
    }
    // Reverse traversal mirrors spec_find_label_from on the processed suffix.
    while i > 0
        invariant
            i <= lines.len(),
            positions.len() == count,
            forall|id: u32|
                1 <= id <= count && #[trigger] positions@[id - 1] != lines.len()
                    ==> spec_find_label_from(lines@, id, i as nat) == Some(
                    positions@[id - 1] as nat,
                ),
        decreases i,
    {
        i -= 1;
        let ghost before = positions@;
        if let FlatPtxLine::Label { id } = &lines[i] {
            if *id == 0 || *id as usize > count {
                return None;
            }
            let slot = *id as usize - 1;
            if positions[slot] != lines.len() {
                return None;
            }
            positions.set(slot, i);
        }
        assert forall|id: u32|
            1 <= id <= count && #[trigger] positions@[id - 1]
                != lines.len() implies spec_find_label_from(lines@, id, i as nat) == Some(
            positions@[id - 1] as nat,
        ) by {
            assert(before[id - 1] == positions@[id - 1] || positions@[id - 1] == i);
        }
    }
    let mut j = 0usize;
    while j < count
        invariant
            j <= count == positions.len(),
            forall|k: int| 0 <= k < j ==> #[trigger] positions@[k] != lines.len(),
            forall|id: u32|
                1 <= id <= count && #[trigger] positions@[id - 1] != lines.len()
                    ==> spec_find_label_from(lines@, id, 0) == Some(positions@[id - 1] as nat),
        decreases count - j,
    {
        if positions[j] == lines.len() {
            return None;
        }
        j += 1;
    }
    let (guards, guarded) = if conditional && collective {
        guards::index(lines, &positions)?
    } else {
        guards::empty(lines)
    };
    Some(Table { positions, guards, shuffle, cta, monitor: packet || guarded })
}

pub open spec fn transfer(
    lines: Seq<FlatPtxLine>,
    pc: usize,
    predicate: Option<bool>,
    dest: usize,
) -> bool {
    pc < lines.len() && match lines[pc as int] {
        FlatPtxLine::Label { .. } => dest == pc + 1,
        FlatPtxLine::Branch { target_label } => spec_find_label(lines, target_label) == Some(
            dest as nat,
        ),
        FlatPtxLine::BranchIf { target_label, negated, .. } => {
            let target = spec_find_label(lines, target_label);
            predicate is Some && target is Some && dest == (if predicate->Some_0 != negated {
                target->Some_0
            } else {
                (pc + 1) as nat
            })
        },
        _ => false,
    }
}

pub(super) fn next(
    table: &Table,
    lines: &Vec<FlatPtxLine>,
    pc: usize,
    predicate: Option<bool>,
) -> (out: Option<usize>)
    requires
        table.bound(lines@),
    ensures
        out is Some ==> transfer(lines@, pc, predicate, out->Some_0),
{
    if pc >= lines.len() {
        return None;
    }
    let line = &lines[pc];
    let id = match line {
        FlatPtxLine::Label { .. } => return Some(pc + 1),
        FlatPtxLine::Branch { target_label } => *target_label,
        FlatPtxLine::BranchIf { target_label, .. } => *target_label,
        _ => return None,
    };
    if id == 0 || id as usize > table.positions.len() {
        return None;
    }
    let target = table.positions[id as usize - 1];
    assert(spec_find_label(lines@, id) == Some(target as nat));
    if let FlatPtxLine::BranchIf { negated, .. } = line {
        if predicate? == *negated {
            return Some(pc + 1);
        }
    }
    Some(target)
}

pub proof fn lemma_next(
    lines: Seq<FlatPtxLine>,
    pc: usize,
    predicate: Option<bool>,
    dest: usize,
    pre: ThreadState,
    ctx: ThreadContext,
    v: IdealValues,
    ordinal: nat,
)
    requires
        transfer(lines, pc, predicate, dest),
        pre.pc == pc,
        match lines[pc as int] {
            FlatPtxLine::BranchIf { pred, .. } => spec_current_p(pre, pred) == Ok(
                predicate->Some_0,
            ),
            _ => true,
        },
    ensures
        spec_step(lines, ctx, pre) == StepOutcome::Next(spec_with_pc(pre, dest as nat)),
        spec_step_mem_event(lines, ctx, pre, ordinal) == None,
        ideal_step(lines, ctx, pre, v) == Some(v),
{
    assert(spec_is_next(lines, ctx, pre));
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::operands::validate_program_regs_and_arch;
    use crate::scalar::tests::{inputs, program};
    use verikernel_format::emit::lower_ptx;
    use verikernel_model::launch::{CmpOp, TargetArch};
    use FlatPtxLine::*;

    #[test]
    fn packet_scan_includes_untaken_sites_and_continues_past_barriers() {
        use KernelInst::*;
        let (_, mut launch) = inputs(TargetArch::Sm90a);
        launch.block[0] = 128;
        let r = Reg32 { id: 0 };
        let pred = Pred { id: 0 };
        for (arm, tail, monitored, guarded) in [
            (WgmmaFence, None, true, true),
            (BarSync, Some(FenceProxyAsyncSharedCta), true, false),
            (BarSync, None, true, false),
            (
                MovU32 {
                    dst_r: r,
                    src_u32: U32Operand::Imm { val: 2 },
                },
                Some(BarSync),
                false,
                false,
            ),
        ] {
            let mut p = program(vec![
                MovU32 {
                    dst_r: r,
                    src_u32: U32Operand::Imm { val: 0 },
                },
                SetpU32 {
                    dst_p: pred,
                    op: CmpOp::Lt,
                    lhs_r: r,
                    rhs_u32: U32Operand::Imm { val: 0 },
                },
            ]);
            p.reg_p_count = 1;
            p.body.push(KernelStmt::If {
                site_id: 102,
                cond: pred,
                then_body: vec![KernelStmt::Inst {
                    site_id: 103,
                    inst: arm,
                }],
                else_body: vec![],
            });
            if let Some(inst) = tail {
                p.body.push(KernelStmt::Inst { site_id: 104, inst });
            }
            validate_program_regs_and_arch(&p, &launch).unwrap();
            let lines = lower_ptx(&launch, &p).unwrap().lines;
            let table = build(&lines).unwrap();
            assert_eq!(table.monitored(), monitored);
            assert_eq!(table.controls(&lines, 2, Scope::Warpgroup), guarded);
            assert_eq!(
                table.controls(&lines, 2, Scope::Block),
                monitored && !guarded
            );
            let skip = next(&table, &lines, 2, Some(false)).unwrap();
            assert!(skip > 3 && matches!(lines[skip], Label { .. }));
            assert_eq!(next(&table, &lines, 2, Some(true)), Some(3));
            assert_eq!(next(&table, &lines, skip, None), Some(skip + 1));
            assert!(table.cta() && table.joint());
        }
    }

    #[test]
    fn either_arm_controls_each_aligned_opcode() {
        use KernelInst::*;
        let r = Reg32 { id: 0 };
        let d = Reg64 { id: 0 };
        let regs = || std::sync::Arc::new((0..4).map(|id| RegF32 { id }).collect());
        for inst in [
            WgmmaFence,
            WgmmaCommitGroup,
            WgmmaWaitGroup { max_pending: 0 },
            WgmmaMmaAsyncSsBf16 {
                d_regs: regs(),
                desc_a: d,
                desc_b: d,
                n_dim: 8,
                scale_d: false,
                trans_a: false,
                trans_b: false,
            },
            WgmmaMmaAsyncRsBf16 {
                d_regs: regs(),
                a_r4: [r; 4],
                desc_b: d,
                n_dim: 8,
                scale_d: false,
                trans_b: false,
            },
        ] {
            let mut lines = vec![
                conditional(2, true),
                Branch { target_label: 1 },
                Label { id: 2 },
                Inst { inst },
                Label { id: 1 },
                Ret,
            ];
            assert!(build(&lines).unwrap().controls(&lines, 0, Scope::Warpgroup));
            lines[1..4].rotate_right(1);
            assert!(build(&lines).unwrap().controls(&lines, 0, Scope::Warpgroup));
        }
    }

    #[test]
    fn nested_lowered_loops_stop_at_their_own_exits() {
        use KernelInst::*;
        let (_, launch) = inputs(TargetArch::Sm90a);
        let r = Reg32 { id: 0 };
        let pred = Pred { id: 0 };
        let stmt = |site_id, inst| KernelStmt::Inst { site_id, inst };
        let branch = |site_id, then_body, else_body| KernelStmt::If {
            site_id,
            cond: pred,
            then_body,
            else_body,
        };
        let repeat = |site_id, body| KernelStmt::WhileLtU32 {
            site_id,
            iv: r,
            limit: Reg32 { id: 1 },
            step: 1,
            cond_pred: pred,
            loop_state_u32: vec![],
            loop_state_f32: vec![],
            body,
        };
        let mut p = program(vec![]);
        p.reg_p_count = 1;
        p.reg_r_count = 2;
        p.body = vec![
            repeat(
                1,
                vec![
                    repeat(2, vec![stmt(3, FenceProxyAsyncSharedCta)]),
                    branch(
                        4,
                        vec![stmt(
                            5,
                            StMatrixX4B16 {
                                addr_r: r,
                                vals_r4: [r; 4],
                                trans: false,
                            },
                        )],
                        vec![],
                    ),
                    stmt(6, BarSync),
                    branch(
                        7,
                        vec![],
                        vec![branch(8, vec![stmt(9, WgmmaFence)], vec![])],
                    ),
                ],
            ),
            repeat(10, vec![]),
            stmt(11, WgmmaCommitGroup),
        ];
        let lines = lower_ptx(&launch, &p).unwrap().lines;
        let table = build(&lines).unwrap();
        let mut expected = [
            (true, true),
            (false, false),
            (false, false),
            (true, false),
            (true, false),
            (false, false),
        ]
        .into_iter();
        for (pc, line) in lines.iter().enumerate() {
            let (group, block) = if matches!(line, BranchIf { .. }) {
                expected.next().unwrap()
            } else {
                (false, false)
            };
            assert_eq!(
                table.controls(&lines, pc, Scope::Warpgroup),
                group,
                "pc {pc}"
            );
            assert_eq!(table.controls(&lines, pc, Scope::Block), block, "pc {pc}");
        }
        assert_eq!(expected.next(), None);
    }

    fn conditional(target_label: u32, negated: bool) -> FlatPtxLine {
        BranchIf {
            pred: Pred { id: 0 },
            negated,
            target_label,
        }
    }

    #[test]
    fn jumps_consume_the_label_separately() {
        let lines = vec![
            Label { id: 2 },
            conditional(1, false),
            Branch { target_label: 2 },
            Label { id: 1 },
            conditional(2, true),
            Ret,
        ];
        let table = build(&lines).unwrap();
        let step = |pc, bit| next(&table, &lines, pc, bit);
        assert_eq!(step(1, Some(true)), Some(3));
        assert_eq!(step(3, None), Some(4));
        assert_eq!(step(1, Some(false)), Some(2));
        assert_eq!(step(2, None), Some(0));
        assert_eq!(step(4, Some(false)), Some(0));
        assert_eq!(step(4, Some(true)), Some(5));
        assert_eq!(step(4, None), None);
        assert_eq!(step(5, None), None);
        assert_eq!(step(6, None), None);
    }

    #[test]
    fn even_fallthrough_needs_a_target() {
        for id in [0, 2, u32::MAX] {
            let lines = vec![conditional(id, false), Label { id: 1 }];
            assert!(build(&lines).is_none());
            let lines = vec![
                conditional(1, true),
                Branch { target_label: id },
                Label { id: 1 },
                Inst {
                    inst: KernelInst::WgmmaFence,
                },
            ];
            assert!(build(&lines).is_none());
        }
        assert!(build(&vec![Branch { target_label: 1 }]).is_none());
    }

    #[test]
    fn malformed_collective_regions_do_not_silently_drop_guards() {
        let fence = || Inst {
            inst: KernelInst::WgmmaFence,
        };
        assert!(build(&vec![Label { id: 1 }, fence(), conditional(1, true)]).is_none());
        assert!(build(&vec![
            conditional(1, true),
            Label { id: 2 },
            fence(),
            Branch { target_label: 2 },
            Label { id: 1 },
        ])
        .is_none());
    }

    #[test]
    fn rejects_noncanonical_declarations() {
        for id in [0, 1, 3, u32::MAX] {
            assert!(build(&vec![Label { id: 1 }, Label { id }]).is_none());
        }
    }
}
