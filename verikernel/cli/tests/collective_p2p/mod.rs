//! Direct peer group certification, assembly and packaging.
mod kernel;
mod package;
mod rejection;
mod scan;
mod values;

use verikernel::{Submission, TargetArch};
use verikernel_check::collective::{Family, Layout, MailboxRing, check_collective_exchange};
use verikernel_format::{freeze_launch, freeze_program, freeze_spec};

const FAMILIES: [Family; 4] = [
    Family::AllReduce,
    Family::TwoShotAllReduce,
    Family::ReduceScatter,
    Family::AllGather,
];

fn layout(n: u32, target: TargetArch) -> Layout {
    Layout {
        world_size: n,
        lane: 0,
        target,
        addresses: (1..=3 + 3 * n).map(|i| u64::from(i) * 4096).collect(),
    }
}

fn certify_assemble_and_scan(family: Family) {
    for (target, sm) in [
        (TargetArch::Sm90a, "sm_90a"),
        (TargetArch::Sm120a, "sm_120a"),
    ] {
        let mut instructions = 0;
        let mut packages = 0;
        for n in [2, 4, 8] {
            let mut ring = MailboxRing::new(layout(n, target));
            // Exercise all distinct slot and generation immediates in SASS.
            for epoch_index in 0..4 {
                let epoch = ring.next_epoch();
                assert_eq!(
                    (epoch.slot, epoch.word),
                    (epoch_index % 2, 1 + epoch_index / 2)
                );
                let group = kernel::author(&ring, family);
                let frames = group.iter().map(Submission::frames).collect::<Vec<_>>();
                let exchange = check_collective_exchange(&mut ring, family, &frames)
                    .unwrap_or_else(|e| panic!("{sm} {family:?} world {n} rejected {e:?}"));
                assert_eq!(exchange.plan().epoch, epoch);
                assert_eq!(exchange.plan().family, family);
                assert_eq!(exchange.ranks().len(), n as usize);
                for (rank, (s, p, l)) in exchange.ranks().iter().zip(frames) {
                    assert_eq!(freeze_spec(rank.spec()).unwrap(), s);
                    assert_eq!(freeze_program(rank.program()).unwrap(), p);
                    assert_eq!(freeze_launch(rank.launch()).unwrap(), l);
                }
                instructions += package::package(&exchange, sm);
                packages += exchange.ranks().len();
            }
        }
        assert_eq!(packages, 56);
        eprintln!("{sm} {family:?} packages={packages} decoded_sass={instructions}");
    }
}

#[test]
fn one_shot_all_reduce() {
    certify_assemble_and_scan(Family::AllReduce);
}

#[test]
fn two_shot_all_reduce() {
    certify_assemble_and_scan(Family::TwoShotAllReduce);
}

#[test]
fn reduce_scatter() {
    certify_assemble_and_scan(Family::ReduceScatter);
}

#[test]
fn all_gather() {
    certify_assemble_and_scan(Family::AllGather);
}
