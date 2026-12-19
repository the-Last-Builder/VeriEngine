//! Local transfer witnesses, not claims about scheduling or publication.
use super::*;
use crate::launch::TargetArch;
use verimath_model::analysis::Cut;

verus! {

spec fn contexts() -> Seq<ThreadContext> {
    Seq::new(
        32,
        |l: int|
            ThreadContext {
                target_arch: TargetArch::Sm90a,
                scalar_choices: |_: nat| 0int,
                coords: ThreadCoords {
                    tid_x: l as u32,
                    tid_y: 0,
                    tid_z: 0,
                    lane_id: l as u32,
                    cta_x: 0,
                    cta_y: 0,
                    cta_z: 0,
                    ncta_x: 1,
                    ncta_y: 1,
                    ncta_z: 1,
                },
                params_u32: Map::empty(),
                params_u64: Map::empty(),
            },
    )
}

spec fn reg(id: u32) -> Reg32 {
    Reg32 { id }
}

spec fn src() -> [Reg32; 4] {
    [reg(2), reg(2), reg(0), reg(2)]
}

spec fn dst() -> [Reg32; 4] {
    [reg(1), reg(2), reg(3), reg(0)]
}

spec fn lines(st: bool, ld: bool) -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: reg(0), vals_r4: src(), trans: st },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: reg(0), dst_r4: dst(), trans: ld },
        },
    ]
}

spec fn range() -> SharedRange {
    SharedRange { base: 512, bytes: 512 }
}

spec fn pre(broadcast: bool) -> WarpState {
    let s = spec_initial_state_for_counts(0, 0, 5, 0, 0, Map::empty());
    WarpState {
        threads: Seq::new(
            32,
            |l: int|
                ThreadState {
                    pc: if broadcast {
                        1
                    } else {
                        0
                    },
                    r: seq![
                        Some(
                            if broadcast {
                                512int
                            } else {
                                512 + 16 * l
                            },
                        ),
                        None,
                        Some((32 + l) * 65538),
                        None,
                        Some(3int),
                    ],
                    ..s
                },
        ),
        ..start(s)
    }
}

spec fn packed_pre() -> Seq<Map<(u32, int), Cut>> {
    Seq::new(
        32,
        |l: int|
            Map::new(
                set![(0u32, 0int), (0u32, 1int), (2u32, 0int), (2u32, 1int), (4u32, 0int), (4u32, 1int)],
                |k: (u32, int)| Cut::point((100 * l + 10 * k.0 + k.1) as real),
            ),
    )
}

proof fn ready(st: bool, ld: bool, broadcast: bool)
    ensures
        participants(contexts()),
        full(pre(broadcast)),
        warp_ready(lines(st, ld), pre(broadcast).threads),
        valid_rows(range(), pre(broadcast), reg(0)),
        destinations(pre(broadcast), dst()),
        !broadcast ==> disjoint_rows(rows(pre(false), reg(0))) && sources(pre(false), src()),
{
    let w = pre(broadcast);
    assert forall|l: int| 0 <= l < 32 implies spec_state_well_formed(#[trigger] w.threads[l]) by {
        assert(spec_opt_seq_bounded(w.threads[l].r, 4294967296));
    }
    assert forall|l: int, i: int| 0 <= l < 32 && 0 <= i < 4 implies #[trigger] spec_current_r(
        w.threads[l],
        src()[i],
    ) is Ok by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
}

// Two real halves overwrite the address register. Compare a transposed
// re-read against independent concrete addresses, including old stale values.
proof fn round_trip(st: bool, ld: bool) {
    hide(warp_ready);
    hide(matrix_value_step);
    let code = lines(st, ld);
    let w = pre(false);
    let c = contexts();
    let shared = Map::empty().insert(962int, 48u16).insert(16int, 9u16);
    let v = MatrixValues {
        packed: packed_pre(),
        shared: Map::empty().insert(962int, Cut::point(7real)).insert(16int, Cut::point(9real)),
    };
    ready(st, ld, false);
    assert forall|l: int, i: int, h: int|
        0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 implies #[trigger] v.packed[l].dom().contains(
        (src()[i].id, h),
    ) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    let (mid, out) = lemma_value_round_trip(
        code,
        c,
        range(),
        w,
        shared,
        v,
        reg(0),
        src(),
        dst(),
        st,
        ld,
        6,
        3,
        0,
    );
    let (_, second) = lemma_value_round_trip(
        code,
        c,
        range(),
        w,
        shared,
        v,
        reg(0),
        src(),
        dst(),
        st,
        ld,
        6,
        3,
        1,
    );
    assert(second == out);
    let bank = out.values.packed[6];
    if st == ld {
        assert(bank.get((0u32, 0int)) == Some(Cut::point(620real)));
        assert(bank.get((0u32, 1int)) == Some(Cut::point(621real)));
    } else {
        assert(bank.get((0u32, 0int)) == Some(Cut::point(1621real)));
        assert(bank.get((0u32, 1int)) == Some(Cut::point(2021real)));
    }
    if !st && ld {
        lemma_store_values(code, c, range(), w, shared, v, mid, reg(0), src(), st, 16, 3, 1);
        assert(mid.physical.shared.get(962) == Some(48u16));
        assert(mid.values.shared.get(962) == Some(Cut::point(1621real)));
        lemma_footprint_outside(w, mid, code, c, shared, v);
        let t = mid.physical;
        lemma_load_values(
            code,
            c,
            range(),
            t.warp,
            t.shared,
            mid.values,
            out,
            reg(0),
            dst(),
            ld,
            6,
            3,
            0,
        );
        assert(bank.get((4u32, 0int)) == Some(Cut::point(640real)));
    }
}

proof fn lemma_footprint_outside(
    w: WarpState,
    mid: ValueTransfer,
    code: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    shared: Map<int, u16>,
    v: MatrixValues,
)
    requires
        matrix_value_step(code, c, range(), w, shared, v) == Some(mid),
        code[w.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: reg(0), vals_r4: src(), trans: false },
        }),
        v.shared.get(16) == Some(Cut::point(9real)),
    ensures
        mid.values.shared.get(16) == Some(Cut::point(9real)),
{
    lemma_store_values(code, c, range(), w, shared, v, mid, reg(0), src(), false, 16, 3, 1);
    lemma_store_frame(code, c, range(), w, shared, mid.physical, reg(0), src(), false);
    if mid.physical.writes.contains(16) {
        lemma_footprint(range(), w, reg(0), false, 16);
    }
}

proof fn missing_store_source() {
    let code = lines(true, false);
    let w = pre(false);
    let c = contexts();
    let bank = packed_pre();
    let v = MatrixValues {
        packed: bank.update(31, bank[31].remove((2u32, 1int))),
        shared: Map::empty(),
    };
    ready(true, false, false);
    assert(matrix_step(code, c, range(), w, Map::empty()) is Some);
    assert(!v.packed[31].dom().contains((src()[3].id, 1int)));
    assert(!packed_sources(v, src()));
    assert(matrix_value_step(code, c, range(), w, Map::empty(), v) is None);
}

proof fn repeated_rows(ld: bool) {
    let code = lines(false, ld);
    let w = pre(true);
    let c = contexts();
    let addrs = set_int_range(512, 528).filter(|a: int| a % 2 == 0);
    let shared = Map::new(addrs, |_: int| 0u16);
    let v = MatrixValues {
        packed: packed_pre(),
        shared: Map::new(addrs, |a: int| Cut::point(a as real)),
    };
    ready(false, ld, true);
    let r = rows(w, reg(0));
    lemma_int_range(512, 528);
    assert forall|a: int| #[trigger] footprint(r).contains(a) implies addrs.contains(a) by {
        let p = choose|p: int| in_row(r, p, a);
        assert(r[p] == 512);
    }
    assert(footprint(r).subset_of(addrs));
    lemma_load_defined(code, c, range(), w, shared, v, reg(0), dst(), ld);
    let next = matrix_value_step(code, c, range(), w, shared, v);
    assert(next is Some);
    let out = next->Some_0;
    lemma_load_values(code, c, range(), w, shared, v, out, reg(0), dst(), ld, 31, 3, 1);
    lemma_load_values(code, c, range(), w, shared, v, out, reg(0), dst(), ld, 31, 0, 1);
    assert(out.values.packed[31].get((0u32, 1int)) == Some(Cut::point(526real)));
    assert(out.values.packed[31].get((1u32, 1int)) == Some(Cut::point(526real)));
    assert(footprint(r).contains(526));
    let hole = MatrixValues { shared: v.shared.remove(526), ..v };
    assert(matrix_value_step(code, c, range(), w, shared, hole) is None);
    assert(matrix_value_step(code, c, range(), w, shared.remove(526), v) is None);
    assert(matrix_value_step(
        code,
        c,
        range(),
        w,
        shared,
        MatrixValues { packed: v.packed.drop_last(), ..v },
    ) is None);
    assert(matrix_value_step(code, c.drop_last(), range(), w, shared, v) is None);
}

} // verus!
