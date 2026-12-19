//! Local data and history controls, not an execution from kernel entry.
use super::*;
use verimath_model::analysis::Cut as RealCut;

verus! {

proof fn handoff(m: CoreTensorMapDecl)
    requires
        m.box_dims@ == seq![8u32] && m.elem_strides@ == seq![1u32],
        m.swizzle == SwizzleKind::Linear && m.oob_zero,
{
    hide(after);
    hide(touched);
    hide(frame);
    let q = Request {
        desc: Descriptor { param_id: 6, address: 1024, map: m },
        allocation: Allocation { base: 4096, bytes: 2 },
        shape: seq![1int],
        dtype: Storage::Bf16,
        shared: 128,
        x: 0,
        y: 0,
        barrier: Some(144int),
    };
    let inp = InputState {
        dims: |_id: u32| 0int,
        scalar_bits: |_id: u32| 0int,
        tensors: |_id: u32|
            BitTensor { defined: true, dims: seq![1int], at: |_p: Shape| 0x3fc0int },
    };
    let now = Images { global: map![4096int => 192int, 4097int => 63int], shared: Map::empty() };
    assert(q.supported() && q.count() == 8 && q.bytes() == 16);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0x3fc0) && Storage::Bf16.decode(0x3fc0) == 3real / 2real)
        by (compute);
    assert forall|i: int| 0 <= i < q.count() && inside(q.shape, #[trigger] position(q, i)) implies i
        == 0 by {
        assert(position(q, i)[0] == i);
    }
    footprint::lemma_element(q, 0);
    assert(offset(q.shape, position(q, 0)) == 0);
    assert(initialized(q, &inp, now.global) && finite(q, &inp));
    assert forall|b: int| #[trigger]
        touched(q, false).contains(b) implies now.global.dom().contains(b) by {
        let i = lemma_access(q, false, b);
        assert(i == 0);
    }
    lemma_copy(q, &inp, now, now, Map::empty(), 4);
    let post = after(q, now);
    let e = record(q, post, 4);
    assert(cell(q, &inp, now, now, post, e, 0) && cell(q, &inp, now, now, post, e, 1));
    assert(inside(q.shape, position(q, 0)) && !inside(q.shape, position(q, 1)));
    assert(e.writes.get(128) == Some((0x3fc0u16, RealCut::point(3real / 2real))));
    assert(e.writes.get(130) == Some((0u16, RealCut::point(0real))));
    history(e);
}

proof fn history(e: Access)
    requires
        e.generation == 4 && e.reads == Set::<int>::empty(),
        e.writes.get(128) == Some((0x3fc0u16, RealCut::point(3real / 2real))),
        e.writes.get(130) == Some((0u16, RealCut::point(0real))),
{
    let i = (2int, 17nat);
    let stale = (2int, 3nat);
    let old = Access { generation: 0, ..e };
    let prior = map![stale => old];
    let s = prior.insert(i, e);
    let r = Set::empty().insert(130int);
    assert(shared_log::separated(prior));
    shared_log::lemma_add(prior, i, e);
    reader::lemma_latest(s, i, 4, 128);
    reader::lemma_latest(s, i, 4, 130);
    assert(shared_log::bits(s, 5).get(128) == Some(0x3fc0u16));
    assert(shared_log::ideals(s, 5).get(128) == Some(RealCut::point(3real / 2real)));
    assert(shared_log::bits(s, 5).get(130) == Some(0u16));
    assert(shared_log::ideals(s, 5).get(130) == Some(RealCut::point(0real)));
    // Stale producer, identical bits and ideal, even the same slot parity.
    shared_log::lemma_source(s, 4, 128);
    assert(s[stale].writes.dom().contains(128));
    assert(shared_log::source(s, 4, 128) == Some(stale));
    assert(shared_log::bits(s, 4).get(128) == shared_log::bits(s, 5).get(128));
    assert(shared_log::source(s, 5, 128) != Some(stale));
    // Even a zero-fill read must wait. Repeating the exact producer under
    // another issue key would defeat separation despite no value change.
    assert(r.contains(130) && s[i].writes.dom().contains(130));
    assert(!shared_log::compatible(r, Set::empty(), s[i]));
    assert(!shared_log::clear(s, 4, r, Set::empty()));
    assert(shared_log::clear(s, 5, r, Set::empty()));
    assert(!shared_log::compatible(e.reads, e.writes.dom(), s[i]));
    assert(!shared_log::clear(s, 4, e.reads, e.writes.dom()));
    let j = (3int, 11nat);
    let collision = s.insert(j, e);
    assert(!shared_log::compatible(collision[j].reads, collision[j].writes.dom(), collision[i]));
    assert(!shared_log::separated(collision));
}

} // verus!
