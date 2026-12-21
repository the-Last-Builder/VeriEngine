//! Each twin changes one member of a group whose original bytes pass.
use super::{FAMILIES, kernel, layout};
use verikernel::{CmpOp, Submission, TargetArch};
use verikernel_check::collective::{Error, Family, MailboxRing, check_collective_exchange};
use verikernel_format::{
    freeze_launch, freeze_program, freeze_spec, read_launch, read_program, read_spec,
};
use verikernel_model::ir::{KernelInst, KernelProgram, KernelStmt};
use verikernel_model::launch::{CoreLaunch, CoreParamKind};
use verimath::TolerancePolicy;
use verimath_model::opspec::{Expr, OpSpec};

const RANK: u32 = 3;
const N: u32 = 4;

fn reject(expected: Error, change: impl FnOnce(&mut OpSpec, &mut KernelProgram, &mut CoreLaunch)) {
    let fresh = || MailboxRing::new(layout(N, TargetArch::Sm120a));
    let mut ring = fresh();
    let family = Family::TwoShotAllReduce;
    let original = kernel::author(&ring, family);
    let mut frames = original.iter().map(Submission::frames).collect::<Vec<_>>();
    check_collective_exchange(&mut fresh(), family, &frames).expect("positive twin");
    let (s, p, l) = frames[RANK as usize];
    let (mut s, mut p, mut l) = (
        read_spec(s).unwrap(),
        read_program(p).unwrap(),
        read_launch(l).unwrap(),
    );
    change(&mut s, &mut p, &mut l);
    let (s, p, l) = (
        freeze_spec(&s).unwrap(),
        freeze_program(&p).unwrap(),
        freeze_launch(&l).unwrap(),
    );
    frames[RANK as usize] = (&s, &p, &l);
    let before = ring.next_epoch();
    assert_eq!(
        check_collective_exchange(&mut ring, family, &frames).err(),
        Some(expected)
    );
    assert_eq!(before, ring.next_epoch());
}

fn replace_instruction(mut edit: impl FnMut(&mut KernelInst) -> bool) {
    reject(Error::Protocol { rank: RANK }, |_, p, _| {
        assert!(p.body.iter_mut().any(|stmt| match stmt {
            KernelStmt::Inst { inst, .. } => edit(inst),
            _ => false,
        }));
    });
}

#[test]
fn relaxed_store_or_load_cannot_synchronize() {
    replace_instruction(|i| {
        let KernelInst::StReleaseSysGlobalU32 { addr_rd, val_r } = *i else {
            return false;
        };
        *i = KernelInst::StGlobalU32 { addr_rd, val_r };
        true
    });
    replace_instruction(|i| {
        let KernelInst::LdAcquireSysGlobalU32 { dst_r, addr_rd } = *i else {
            return false;
        };
        *i = KernelInst::LdGlobalU32 { dst_r, addr_rd };
        true
    });
}

#[test]
fn corrupt_rank_displacement_or_tree_is_rejected() {
    // First input table index points just past its final entry.
    replace_instruction(|i| {
        let KernelInst::AddU64Imm { lhs_rd, imm64, .. } = i else {
            return false;
        };
        if lhs_rd.id != 0 {
            return false;
        }
        *imm64 = 8 * u64::from(N);
        true
    });
    // The peer is valid, but the selected payload is misaligned or outside its extent.
    for offset in [2, 16 * u64::from(N), u64::MAX] {
        replace_instruction(|i| {
            let KernelInst::AddU64Imm { lhs_rd, imm64, .. } = i else {
                return false;
            };
            if lhs_rd.id != 3 {
                return false;
            }
            *imm64 = offset;
            true
        });
    }
    replace_instruction(|i| {
        let KernelInst::AddRnF32 { lhs_f, rhs_f32, .. } = i else {
            return false;
        };
        *rhs_f32 = verikernel_model::ir::F32Operand::Reg { reg: *lhs_f };
        true
    });
}

#[test]
fn wrong_epoch_guard_or_premature_gather_is_rejected() {
    replace_instruction(|i| {
        let KernelInst::SetpU32 { op, .. } = i else {
            return false;
        };
        *op = CmpOp::Ne;
        true
    });
    reject(Error::Protocol { rank: RANK }, |_, p, _| {
        let Some(KernelStmt::If {
            then_body,
            else_body,
            ..
        }) = p.body.last_mut()
        else {
            panic!("missing gather guard")
        };
        std::mem::swap(then_body, else_body);
    });
}

#[test]
fn missing_or_wrong_table_and_non_scalar_launch_are_rejected() {
    let mismatch = Error::Launch { rank: RANK };
    reject(mismatch, |_, _, l| {
        l.params.pop();
    });
    reject(mismatch, |_, _, l| {
        l.params[4].kind = CoreParamKind::Ptr { buf_id: 1 }
    });
    reject(mismatch, |_, _, l| {
        l.params[4].kind = CoreParamKind::PeerPtrTable {
            buf_id: 1,
            rank_count: 8,
        }
    });
    reject(mismatch, |_, _, l| {
        l.params[5].kind = CoreParamKind::PeerPtrTable {
            buf_id: 0,
            rank_count: N,
        }
    });
    reject(mismatch, |_, _, l| l.target_arch = TargetArch::Sm90a);
    reject(mismatch, |_, _, l| l.block[0] = 2);
}

#[test]
fn wrong_tolerance_input_domain_or_projection_is_rejected() {
    let mismatch = Error::Specification { rank: RANK };
    for adjustment in [-1, 1] {
        reject(mismatch, |s, _, _| {
            let Some(TolerancePolicy::Bounded { abs_tol, .. }) = &mut s.numerics.default_tolerance
            else {
                panic!("missing reduction budget")
            };
            abs_tol.m += adjustment;
        });
    }
    reject(mismatch, |s, _, _| {
        s.numerics.default_tolerance = Some(TolerancePolicy::ExactBits)
    });
    reject(mismatch, |s, _, _| {
        s.domain.buffers[0].value_range.as_mut().unwrap().hi.m = 2
    });
    reject(mismatch, |s, _, _| {
        s.math.nodes[1] = Expr::RealLit {
            real_val: verimath::CoreDy { m: 0, e: 0 },
        }
    });
}

#[test]
fn geometry_lane_and_group_membership_are_checked() {
    let target = TargetArch::Sm90a;
    let family = Family::AllReduce;
    let mut ring = MailboxRing::new(layout(N, target));
    let group = kernel::author(&ring, family);
    let mut frames = group.iter().map(Submission::frames).collect::<Vec<_>>();
    for i in 0..8 {
        let mut l = layout(N, target);
        match i {
            0 => l.lane = 1,
            1 => l.world_size = 3,
            2 => l.addresses[4] += 8,
            3 => l.addresses[2] += 8,
            4 => l.addresses[5] = u64::MAX - 15,
            5 => l.addresses[5] = l.addresses[4] + 16,
            6 => l.addresses[0] = l.addresses[6],
            _ => {
                l.addresses.pop();
            }
        }
        assert_eq!(
            check_collective_exchange(&mut MailboxRing::new(l), family, &frames).err(),
            Some(Error::Layout)
        );
    }
    assert_eq!(
        check_collective_exchange(&mut ring, family, &frames[..3]).err(),
        Some(Error::RankCount {
            expected: N,
            actual: 3
        })
    );
    frames.swap(1, 2);
    assert_eq!(
        check_collective_exchange(&mut ring, family, &frames).err(),
        Some(Error::Protocol { rank: 1 })
    );
    frames.swap(1, 2);
    check_collective_exchange(&mut ring, family, &frames).expect("rejections preserve the ring");
}

#[test]
fn every_slot_reuse_requires_the_intervening_exchange_and_new_generation() {
    for family in FAMILIES {
        let mut ring = MailboxRing::new(layout(4, TargetArch::Sm120a));
        let mut slots: [Option<Vec<Submission>>; 2] = [None, None];
        for n in 0..24 {
            let ep = ring.next_epoch();
            assert_eq!((ep.slot, ep.word), (n % 2, 1 + (n / 2) % 2));
            let slot = &mut slots[ep.slot as usize];
            if let Some(previous) = slot {
                let stale = previous.iter().map(Submission::frames).collect::<Vec<_>>();
                assert_eq!(
                    check_collective_exchange(&mut ring, family, &stale).err(),
                    Some(Error::Protocol { rank: 0 })
                );
                assert_eq!(ring.next_epoch(), ep);
            }
            let group = kernel::author(&ring, family);
            let frames = group.iter().map(Submission::frames).collect::<Vec<_>>();
            check_collective_exchange(&mut ring, family, &frames).unwrap();
            assert_eq!(
                check_collective_exchange(&mut ring, family, &frames).err(),
                Some(Error::Protocol { rank: 0 })
            );
            *slot = Some(group);
        }
    }
}

#[test]
fn adjacent_regions_can_end_exactly_at_the_address_limit() {
    let mut l = layout(2, TargetArch::Sm120a);
    // Pack all tables and buffers contiguously at the top of the address space.
    let mut base = u64::MAX;
    for (addr, size) in l
        .addresses
        .iter_mut()
        .zip([16, 16, 16, 32, 64, 32, 32, 64, 32])
        .rev()
    {
        *addr = base - (size - 1);
        base = *addr - 1;
    }
    let mut ring = MailboxRing::new(l);
    let family = Family::AllReduce;
    let original = kernel::author(&ring, family);
    let frames = original.iter().map(Submission::frames).collect::<Vec<_>>();
    check_collective_exchange(&mut ring, family, &frames).unwrap();
}

#[test]
fn rank_frames_cannot_be_truncated_appended_or_mixed_across_families() {
    let mut ring = MailboxRing::new(layout(8, TargetArch::Sm90a));
    let family = Family::ReduceScatter;
    let original = kernel::author(&ring, family);
    let mut frames = original.iter().map(Submission::frames).collect::<Vec<_>>();
    let (s, p, l) = frames[7];
    let trailing = [p, &[0]].concat();
    let other = kernel::author(&ring, Family::AllReduce);
    for (program, error) in [
        (&p[..p.len() - 1], Error::Program { rank: 7 }),
        (trailing.as_slice(), Error::Program { rank: 7 }),
        (other[7].frames().1, Error::Protocol { rank: 7 }),
    ] {
        frames[7] = (s, program, l);
        assert_eq!(
            check_collective_exchange(&mut ring, family, &frames).err(),
            Some(error)
        );
    }
    frames[7] = (s, p, l);
    check_collective_exchange(&mut ring, family, &frames).unwrap();
}
