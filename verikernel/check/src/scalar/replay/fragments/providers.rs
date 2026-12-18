//! Snapshot all matrix row addresses before a destination can replace a source.
use super::rows;
use crate::scalar::address::{self, shared};
use crate::scalar::replay::State;
use verikernel_model::ir::Reg32;
use verikernel_model::launch::{placement::*, CoreLaunch};
use verikernel_model::operational::{ThreadContext, ThreadState};
use verikernel_model::warp::{matrix as warp, rounds::*};
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub(in crate::scalar::replay) open spec fn provided(
    l: &CoreLaunch,
    lane: &State,
    addr: Reg32,
    row: (u32, u32),
) -> bool {
    &&& shared::resolves(&lane.addr, addr, row.0, row.1)
    &&& row.1 % 16 == 0 && row.1 + 16 <= u32::MAX
    &&& forall|s: &OpSpec, p: Placement, ctx: ThreadContext, pre: ThreadState| #[trigger]
        address::placed(s, l, p, &lane.addr, ctx, pre) && admissible(l, p) ==> rows::projected(
            l,
            p,
            pre,
            addr,
            row,
        )
}

pub(in crate::scalar::replay) open spec fn collected(
    l: &CoreLaunch,
    lanes: Seq<State>,
    addr: Reg32,
    store: bool,
    rows: Seq<(u32, u32)>,
) -> bool {
    &&& lanes.len() == 32
    &&& rows::layout(rows, store)
    &&& forall|i: int| 0 <= i < 32 ==> provided(l, &lanes[i], addr, #[trigger] rows[i])
}

pub(in crate::scalar::replay) fn collect(
    l: &CoreLaunch,
    lanes: &[State],
    addr: Reg32,
    store: bool,
) -> (out: Option<Vec<(u32, u32)>>)
    ensures
        out is Some ==> collected(l, lanes@, addr, store, out->Some_0@),
{
    if lanes.len() != 32 {
        return None;
    }
    let mut rows = Vec::with_capacity(32);
    while rows.len() < 32
        invariant
            lanes.len() == 32,
            rows.len() <= 32,
            forall|i: int|
                0 <= i < rows.len() ==> provided(l, &lanes[i], addr, #[trigger] rows@[i]),
        decreases 32 - rows.len(),
    {
        let row = rows::provider(l, &lanes[rows.len()].addr, addr)?;
        rows.push(row);
    }
    if !rows::valid_layout(&rows, store) {
        return None;
    }
    Some(rows)
}

/// Instantiate every lane's projection in the same reached warp and placement.
pub(in crate::scalar::replay) proof fn lemma_layout(
    s: &OpSpec,
    l: &CoreLaunch,
    p: Placement,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    lanes: Seq<State>,
    addr: Reg32,
    store: bool,
    rows: Seq<(u32, u32)>,
) -> (r: warp::SharedRange)
    requires
        collected(l, lanes, addr, store, rows),
        admissible(l, p),
        full(pre),
        contexts.len() == 32,
        forall|i: int|
            0 <= i < 32 ==> #[trigger] address::placed(
                s,
                l,
                p,
                &lanes[i].addr,
                contexts[i],
                pre.threads[i],
            ),
    ensures
        binding(l, p, rows[0].0) == Some(r),
        matrix::resolve(l, p, pre, addr) == Some(r),
        warp::valid_rows(r, pre, addr),
        forall|i: int| 0 <= i < 32 ==> #[trigger] warp::rows(pre, addr)[i] == r.base + rows[i].1,
        store ==> warp::disjoint_rows(warp::rows(pre, addr)),
{
    assert forall|i: int| 0 <= i < 32 implies rows::projected(
        l,
        p,
        pre.threads[i],
        addr,
        #[trigger] rows[i],
    ) by {
        assert(provided(l, &lanes[i], addr, rows[i]));
        assert(address::placed(s, l, p, &lanes[i].addr, contexts[i], pre.threads[i]));
    }
    rows::lemma_layout(l, p, pre, addr, rows, store)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{replay::unit_coords, tests::inputs};
    use verikernel_model::ir::{KernelInst, U32Operand};
    use verikernel_model::launch::{CoreSharedDecl, SharedElemKind, TargetArch};

    const BASE: Reg32 = Reg32 { id: 0 };
    const ADDR: Reg32 = Reg32 { id: 1 };

    fn set_row(l: &CoreLaunch, lane: &mut State, region: u32, offset: u32) {
        assert!(shared::install_base(l, &mut lane.addr, BASE, region));
        assert!(shared::step(
            l,
            &mut lane.addr,
            &KernelInst::AddU32 {
                dst_r: ADDR,
                lhs_r: BASE,
                rhs_u32: U32Operand::Imm { val: offset },
            }
        ));
    }

    fn lane(l: &CoreLaunch, offset: u32) -> State {
        let mut lane = State {
            addr: address::empty(2, 0, 0),
            bank: Vec::new(),
            writes: Vec::new(),
            values: Vec::new(),
        };
        set_row(l, &mut lane, 7, offset);
        lane
    }

    fn warp() -> (OpSpec, CoreLaunch, Vec<State>) {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 32;
        l.static_smem_bytes = 1024;
        l.shared_regions = [91, 7]
            .into_iter()
            .map(|region_id| CoreSharedDecl {
                region_id,
                name: format!("x{region_id}").into_bytes(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 512,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            })
            .collect();
        let lanes = (0..32).rev().map(|i| lane(&l, 16 * i)).collect();
        (s, l, lanes)
    }

    #[test]
    fn provider_order_preserves_repeated_loads_but_not_store_aliases() {
        let (_, l, mut lanes) = warp();
        let mut expected: Vec<_> = (0..32).rev().map(|i| (7, 16 * i)).collect();
        assert_eq!(collect(&l, &lanes, ADDR, true).unwrap(), expected);
        set_row(&l, &mut lanes[31], 7, expected[0].1);
        expected[31] = expected[0];
        let snapshot = collect(&l, &lanes, ADDR, false).unwrap();
        assert_eq!(collect(&l, &lanes, ADDR, true), None);
        assert!(shared::install_packed(&mut lanes[31].addr, ADDR));
        assert_eq!(snapshot, expected);
        assert_eq!(collect(&l, &lanes, ADDR, false), None);
    }

    #[test]
    fn every_lane_must_still_hold_a_shared_address_in_the_requested_register() {
        let (s, l, mut lanes) = warp();
        assert_eq!(collect(&l, &lanes[..31], ADDR, false), None);
        assert_eq!(collect(&l, &lanes, Reg32 { id: u32::MAX }, false), None);
        let last = &mut lanes[31];
        address::step(
            &s,
            &mut last.addr,
            unit_coords(),
            &KernelInst::MovU32 {
                dst_r: ADDR,
                src_u32: U32Operand::Imm { val: 0 },
            },
        )
        .unwrap();
        assert_eq!(collect(&l, &lanes, ADDR, false), None);
        lanes[31].addr = address::empty(2, 0, 0);
        assert_eq!(collect(&l, &lanes, ADDR, false), None);
        set_row(&l, &mut lanes[31], 7, 0);
        assert!(collect(&l, &lanes, ADDR, false).is_some());
        lanes.push(lane(&l, 0));
        assert_eq!(collect(&l, &lanes, ADDR, false), None);
    }

    #[test]
    fn one_foreign_misaligned_or_truncated_row_rejects_the_warp() {
        let (_, mut l, mut lanes) = warp();
        for (region, offset) in [(91, 0), (7, 1)] {
            set_row(&l, &mut lanes[31], region, offset);
            assert_eq!(collect(&l, &lanes, ADDR, false), None);
            assert_eq!(collect(&l, &lanes, ADDR, true), None);
        }
        set_row(&l, &mut lanes[31], 7, 0);
        l.shared_regions[1].count = 511;
        assert_eq!(collect(&l, &lanes, ADDR, false), None);
        assert_eq!(collect(&l, &lanes, ADDR, true), None);
    }
}
