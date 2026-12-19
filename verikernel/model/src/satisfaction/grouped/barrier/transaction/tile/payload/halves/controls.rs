//! An 8-by-3 box starting above and left of a 16-column input. Only
//! [1,6] holds 1.5; every other source cell is 1. The shared neighbor
//! carries an independent ideal, and the byte beyond it has no partner.
use super::*;
use verimath_model::analysis::Cut;

verus! {

spec fn input() -> InputState {
    InputState {
        dims: |_id: u32| 0int,
        scalar_bits: |_id: u32| 0int,
        tensors: |_id: u32|
            BitTensor {
                defined: true,
                dims: seq![2int, 16int],
                at: |p: Shape|
                    if p == seq![1int, 6int] {
                        0x3fc0int
                    } else {
                        0x3f80int
                    },
            },
    }
}

spec fn source() -> Map<int, int> {
    Map::new(
        set_int_range(4096, 4160),
        |b: int|
            if b % 2 == 1 {
                0x3fint
            } else if b == 4140 {
                0xc0int
            } else {
                0x80int
            },
    )
}

proof fn data(q: Request)
    requires
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        q.shape == seq![2int, 16int] && q.allocation.base == 4096,
        q.x == -1 && q.y == -1 && q.cols() == 8 && q.rows() == 3,
    ensures
        initialized(q, &input(), source()) && finite(q, &input()),
{
    hide(Storage::decode);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0x3fc0) && Storage::Bf16.finite(0x3f80)) by (compute_only);
    lemma_int_range(4096, 4160);
    assert forall|i: int| 0 <= i < q.count() && inside(q.shape, #[trigger] position(q, i)) implies {
        let p = position(q, i);
        let b = q.allocation.base + 2 * offset(q.shape, p);
        let w = old_bits(&input(), q.desc.map.buf_id as int, p);
        let bytes = element::bytes(Storage::Bf16, w);
        &&& source().get(b) == Some(bytes[0])
        &&& source().get(b + 1) == Some(bytes[1])
        &&& Storage::Bf16.finite(w)
    } by {
        let p = position(q, i);
        footprint::lemma_element(q, i);
        let b = global(q, i)->Some_0;
        assert(p[0] == i / 8 - 1 && p[1] == i % 8 - 1);
        assert(0 <= p[0] < 2 && 0 <= p[1] < 16);
        assert(b == 4096 + 2 * (16 * p[0] + p[1]));
        if b == 4140 {
            assert(p =~= seq![1int, 6int]);
        } else {
            assert(p != seq![1int, 6int]);
        }
    }
}

// Even an identical write before issue invalidates the no-overwrite proof.
// Conversely, matching issue and service snapshots do not establish that
// they realize the input when a single high byte differs.
proof fn substitution(q: Request, issue: Images)
    requires
        issue.global == source(),
        q.count() == 24 && q.shape == seq![2int, 16int] && q.allocation.base == 4096,
        position(q, 23) == seq![1int, 6int] && offset(q.shape, position(q, 23)) == 22,
        touched(q, false).contains(4141),
{
    hide(touched);
    lemma_int_range(4096, 4160);
    let store = lifetime::Access::Global(
        MemoryEvent {
            step_index: 0,
            pc: 0,
            addr: 4140,
            is_write: true,
            width: 2,
            bytes: seq![192int, 63int],
        },
    );
    let events = seq![store];
    let images = seq![issue, issue];
    assert(lifetime::ordinary_frame(source(), source(), 4140, true, seq![192int, 63int])) by {
        assert forall|a: int| 4140 <= a < 4142 implies #[trigger] source().get(a) == Some(
            seq![192int, 63int][a - 4140],
        ) by {
            assert(a == 4140 || a == 4141);
        }
    }
    assert(lifetime::continuous(events, images));
    assert(lifetime::claims(events[0], false, true, 4141));
    assert(!release::preserved(q, events, images));
    let wrong = source().insert(4141, 64);
    assert(inside(q.shape, position(q, 23)));
    assert(!initialized(q, &input(), wrong));
}

proof fn signed_edges(m: CoreTensorMapDecl)
    requires
        m.box_dims@ == seq![8u32, 3u32] && m.elem_strides@ == seq![1u32, 1u32],
        m.swizzle == SwizzleKind::Linear && m.oob_zero,
{
    hide(after);
    hide(writes);
    hide(touched);
    hide(initialized);
    hide(finite);
    let q = Request {
        desc: Descriptor { param_id: 6, address: 1024, map: m },
        allocation: Allocation { base: 4096, bytes: 64 },
        shape: seq![2int, 16int],
        dtype: Storage::Bf16,
        shared: 128,
        x: signed(4294967295),
        y: signed(4294967295),
        barrier: Some(192int),
    };
    assert(q.supported() && q.count() == 24 && q.bytes() == 48);
    data(q);
    lemma_int_range(4096, 4160);
    lemma_int_range(128, 179);
    lemma_int_range(128, 176);
    let issue = Images {
        global: source(),
        shared: Map::new(set_int_range(128, 176), |_a: int| 85int),
    };
    let now = Images { shared: Map::new(set_int_range(128, 179), |_a: int| 85int), ..issue };
    let old = map![174int => Cut::point(42real), 176int => Cut::point(17real)];
    assert(issue.bounded() && now.bounded());
    let events = seq![
        lifetime::Access::Shared { addr: 176, write: true, bytes: seq![85int, 85int, 85int] },
    ];
    let images = seq![issue, now];
    assert(lifetime::continuous(events, images)) by {
        assert forall|a: int| #[trigger]
            now.shared.get(a) == if 176 <= a < 179 {
                Some(seq![85int, 85int, 85int][a - 176])
            } else {
                issue.shared.get(a)
            } by {
            if 176 <= a < 179 {
                assert(a == 176 || a == 177 || a == 178);
            }
        }
    }
    assert forall|j: int, dst: bool, a: int|
        0 <= j < events.len() implies !#[trigger] lifetime::conflict(q, events[j], dst, a) by {
        lemma_shared(q, a);
    }
    assert forall|a: int| #[trigger] touched(q, false).contains(a) implies source().dom().contains(
        a,
    ) by {
        lemma_access(q, false, a);
    }
    lifetime::lemma_stable(q, events, images, 1);
    lemma_copy(q, &input(), issue, now, old, 7);
    let post = after(q, now);
    let e = record(q, post, 7);
    let bits = physical(post.shared);
    let exact = ideals(old, e);
    assert(e.generation == 7 && matrix::valid_shared(bits));
    // Top row and left column independently miss; neither may read a
    // wrapped coordinate or retain the old nonzero half.
    let top = footprint::lemma_box(q, 1, 0);
    let left = footprint::lemma_box(q, 0, 1);
    assert(position(q, top)[0] == -1 && position(q, left)[1] == -1);
    assert(cell(q, &input(), issue, now, post, e, top));
    assert(cell(q, &input(), issue, now, post, e, left));
    assert(e.writes.get(130) == Some((0u16, Cut::point(0real))) && e.writes.get(144) == Some(
        (0u16, Cut::point(0real)),
    ));
    // A loader asks for the last pair, not a prefix of the input allocation.
    lemma_key(q, 174);
    let i = lemma_index(q, 174);
    assert(i == 23);
    footprint::lemma_box(q, 7, 2);
    assert(position(q, i) == seq![1int, 6int]);
    assert(inside(q.shape, position(q, i)));
    assert(cell(q, &input(), issue, now, post, e, i));
    assert(global(q, i) == Some(4140int));
    assert(post.shared.get(174) == Some(192int) && post.shared.get(175) == Some(63int));
    assert(physical(now.shared).get(174) == Some(0x5555u16));
    assert(bits.get(174) == Some(0x3fc0u16));
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.decode(0x3fc0) == 3real / 2real) by (compute);
    assert(exact.get(174) == Some(Cut::point(3real / 2real)));
    lemma_key(q, 176);
    lemma_key(q, 178);
    assert(!e.writes.dom().contains(175) && !e.writes.dom().contains(176));
    assert(bits.get(176) == Some(0x5555u16) && exact.get(176) == Some(Cut::point(17real)));
    assert(bits.get(178) is None && exact.get(178) is None);
    let missing = Images { global: source().remove(4141), ..now };
    let changed = Images { global: source().insert(4141, 64), ..now };
    assert(touched(q, false).contains(4141));
    substitution(q, issue);
    assert(!stable(q, issue, missing) && !stable(q, issue, changed));
}

} // verus!
