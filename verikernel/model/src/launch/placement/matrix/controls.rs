//! Local witnesses on a two-declaration launch. The second array starts at
//! address 336, after the partial last row of the first array and padding.
use super::*;
use verimath_model::analysis::Cut;

verus! {

spec fn example(l: &CoreLaunch, c: Seq<ThreadContext>) -> bool {
    &&& static_shared(l) && sizes(l) == seq![257nat, 512nat]
    &&& participants(c) && c[0].target_arch == l.target_arch
}

spec fn placed() -> Placement {
    Placement { origin: 64, offsets: seq![0nat, 272nat] }
}

spec fn addr() -> Reg32 {
    Reg32 { id: 0 }
}

spec fn src() -> [Reg32; 4] {
    [addr(), addr(), addr(), addr()]
}

spec fn dst() -> [Reg32; 4] {
    [Reg32 { id: 1 }, Reg32 { id: 2 }, Reg32 { id: 3 }, addr()]
}

spec fn code() -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr(), vals_r4: src(), trans: false },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr(), dst_r4: dst(), trans: true },
        },
    ]
}

spec fn before(last: Option<int>) -> WarpState {
    let s = spec_initial_state_for_counts(0, 0, 4, 0, 0, Map::empty());
    WarpState {
        threads: Seq::new(
            32,
            |k: int|
                ThreadState {
                    r: seq![
                        if k == 31 {
                            last
                        } else {
                            Some(336 + 16 * k)
                        },
                        None,
                        None,
                        None,
                    ],
                    ..s
                },
        ),
        ..start(s)
    }
}

spec fn values() -> MatrixValues {
    MatrixValues {
        packed: Seq::new(
            32,
            |k: int| map![(0u32, 0int) => Cut::point(k as real), (0u32, 1int) => Cut::point(1real)],
        ),
        shared: Map::empty(),
    }
}

proof fn placement(l: &CoreLaunch, c: Seq<ThreadContext>)
    requires
        example(l, c),
    ensures
        admissible(l, placed()),
        l.shared_regions@.len() == 2,
        binding(l, placed(), l.shared_regions@[0].region_id) == Some(
            SharedRange { base: 64, bytes: 257 },
        ),
        binding(l, placed(), l.shared_regions@[1].region_id) == Some(
            SharedRange { base: 336, bytes: 512 },
        ),
{
    reveal_with_fuel(declared_bytes, 3);
    assert(l.static_smem_bytes == 784);
    lemma_binding(l, placed(), 0);
    lemma_binding(l, placed(), 1);
}

proof fn ready(last: int)
    requires
        last == 832 || last == 304,
    ensures
        full(before(Some(last))),
        warp_ready(code(), before(Some(last)).threads),
        disjoint_rows(rows(before(Some(last)), addr())),
        sources(before(Some(last)), src()),
        destinations(before(Some(last)), dst()),
        packed_sources(values(), src()),
{
    let w = before(Some(last));
    assert forall|k: int| 0 <= k < 32 implies spec_state_well_formed(#[trigger] w.threads[k]) by {
        assert(spec_opt_seq_bounded(w.threads[k].r, 4294967296));
    }
    assert forall|i: int| 0 <= i < 4 implies #[trigger] src()[i] == addr() by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
}

proof fn round_trip(l: &CoreLaunch, c: Seq<ThreadContext>)
    requires
        example(l, c),
{
    hide(matrix_value_step);
    hide(step);
    placement(l, c);
    ready(832);
    let pre = before(Some(832));
    let shared = Map::empty();
    let r = SharedRange { base: 336, bytes: 512 };
    let id = l.shared_regions@[1].region_id;
    assert(valid_rows(r, pre, addr()));
    let (mid, out) = lemma_value_round_trip(
        code(),
        c,
        r,
        pre,
        shared,
        values(),
        addr(),
        src(),
        dst(),
        false,
        true,
        31,
        3,
        1,
    );
    lemma_dispatch(l, placed(), code(), c, pre, shared, values(), id, r, mid);
    let t = mid.physical;
    lemma_dispatch(l, placed(), code(), c, t.warp, t.shared, mid.values, id, r, out);
    assert(step(l, placed(), code(), c, pre, shared, values()) == Some(mid));
    assert(step(l, placed(), code(), c, t.warp, t.shared, mid.values) == Some(out));
    assert(out.values.packed[31].get((0u32, 1int)) == Some(Cut::point(1real)));
}

// All 32 rows fit a single enclosing range and the original store succeeds.
// Lane 31 is nevertheless in the other declaration, not in the second array.
proof fn split(l: &CoreLaunch, c: Seq<ThreadContext>)
    requires
        example(l, c),
{
    hide(matrix_value_step);
    placement(l, c);
    ready(304);
    let pre = before(Some(304));
    let span = SharedRange { base: 64, bytes: 784 };
    let shared = Map::empty();
    assert(valid_rows(span, pre, addr()));
    lemma_store_defined(code(), c, span, pre, shared, values(), addr(), src(), false);
    assert(matrix_value_step(code(), c, span, pre, shared, values()) is Some);
    assert(rows(pre, addr())[31] == 304 && rows(pre, addr())[0] == 336);
    if let Some(r) = resolve(l, placed(), pre, addr()) {
        let i = lemma_resolve(l, placed(), pre, addr(), r);
        assert(i == 0 || i == 1);
        assert(false);
    }
    assert(step(l, placed(), code(), c, pre, shared, values()) is None);
}

proof fn rejected(l: &CoreLaunch, c: Seq<ThreadContext>)
    requires
        example(l, c),
{
    hide(matrix_value_step);
    placement(l, c);
    let p = placed();
    let pre = before(Some(832));
    let shared = Map::empty();
    // Moving only the first declaration by 16 bytes overlaps the second by
    // exactly one byte. The otherwise successful transfer's addresses did not move.
    let overlap = Placement { offsets: seq![16nat, 272nat], ..p };
    assert(!admissible(l, overlap));
    assert(resolve(l, overlap, pre, addr()) is None);
    assert(step(l, overlap, code(), c, pre, shared, values()) is None);
    let other = if l.target_arch == TargetArch::Sm90 {
        TargetArch::Sm90a
    } else {
        TargetArch::Sm90
    };
    let wrong = Seq::new(32, |k: int| ThreadContext { target_arch: other, ..c[k] });
    assert(participants(wrong));
    assert(step(l, p, code(), wrong, pre, shared, values()) is None);
    let collision = before(Some(336));
    let r = SharedRange { base: 336, bytes: 512 };
    lemma_resolves(l, p, collision, addr(), l.shared_regions@[1].region_id, r);
    assert(rows(collision, addr())[31] == rows(collision, addr())[0]);
    lemma_store_defined(code(), c, r, collision, shared, values(), addr(), src(), false);
    assert(step(l, p, code(), c, collision, shared, values()) is None);
}

proof fn bad_provider(l: &CoreLaunch, p: Placement) {
    assert(rows(before(Some(817)), addr())[31] == 817);
    assert(resolve(l, p, before(Some(817)), addr()) is None);
    let w = before(None);
    assert(spec_current_r(w.threads[31], addr()) is Err);
    if let Some(r) = resolve(l, p, w, addr()) {
        lemma_resolve(l, p, w, addr(), r);
        assert(spec_current_r(w.threads[31], addr()) == Ok(rows(w, addr())[31]));
        assert(false);
    }
    assert(resolve(l, p, w, addr()) is None);
}

} // verus!
