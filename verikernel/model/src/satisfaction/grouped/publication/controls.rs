use super::*;
use verimath_model::analysis::Cut;

verus! {

spec fn read(k: nat, a: int) -> Access {
    Access { generation: k, reads: Set::empty().insert(a), writes: Map::empty() }
}

spec fn write(k: nat, a: int, x: real) -> Access {
    Access {
        generation: k,
        reads: Set::empty(),
        writes: Map::empty().insert(a, (0x3f80u16, Cut::point(x))),
    }
}

/// Identical physical writes can have different exact sources. Reusing the
/// address before the reader's barrier or reading a fresh store is unordered.
proof fn hazard(k: nat, a: int) {
    let i = (0int, 11nat);
    let j = (1int, 10nat);
    let r = read(k, a);
    let w = write(k, a, 1real);
    let pending = Map::empty().insert(j, r);
    assert(!clear(pending, k, w.reads, w.writes.dom())) by {
        assert(pending[j].reads.contains(a));
        assert(w.writes.dom().contains(a));
        assert(!compatible(w.reads, w.writes.dom(), pending[j]));
    }
    assert(clear(pending, k + 1, w.reads, w.writes.dom()));
    assert(clear(pending, k, r.reads, r.writes.dom()));
    let written = Map::empty().insert(i, w);
    assert(!clear(written, k, r.reads, r.writes.dom())) by {
        assert(written[i].writes.dom().contains(a));
        assert(r.reads.contains(a));
        assert(!compatible(r.reads, r.writes.dom(), written[i]));
    }
    assert(!clear(written, k, w.reads, w.writes.dom())) by {
        assert(written[i].writes.dom().contains(a));
        assert(w.writes.dom().contains(a));
        assert(!compatible(w.reads, w.writes.dom(), written[i]));
    }
    assert(clear(written, k, Set::empty(), Set::empty().insert(a + 2)));
    assert(clear(written, k + 1, r.reads, r.writes.dom()));
}

/// A repeated address and parity are not evidence of the current owner.
/// Keep a stale publication and add an equal-bit overwrite four releases later.
proof fn reused() {
    let i = (0int, 2nat);
    let j = (0int, 14nat);
    let old = write(0, 16, 1real);
    let new = write(4, 16, 1real + 1real / 2048real);
    let xs = Map::empty().insert(i, old);
    let ys = xs.insert(j, new);
    assert(separated(xs));
    assert(clear(xs, 4, new.reads, new.writes.dom()));
    lemma_add(xs, j, new);
    lemma_independent(xs, ys, 4, 16);
    lemma_source(xs, 4, 16);
    assert(xs[i].writes.dom().contains(16));
    assert(source(xs, 4, 16) == Some(i));
    assert(source(ys, 4, 16) == Some(i));
    lemma_source(ys, 5, 16);
    assert(ys[j].writes.dom().contains(16));
    assert(source(ys, 5, 16) == Some(j));
    assert(bits(ys, 5)[16] == bits(ys, 4)[16]);
    verimath_model::analysis::limits::lemma_point_order(1real, 1real + 1real / 2048real);
    assert(ideals(ys, 5)[16] != ideals(ys, 4)[16]);
    lemma_source(ys, 5, 18);
    assert(!bits(ys, 5).dom().contains(18));
    assert(!ideals(ys, 5).dom().contains(18));
    assert(!bits(ys, 0).dom().contains(16));
}

/// A warp may keep issuing independent work after its peer starts reading.
/// Neither extra event may change the released image.
proof fn different_prefixes() {
    let i = (0int, 0nat);
    let j = (1int, 4nat);
    let a = Map::empty().insert(i, write(0, 0, 2real));
    let xs = a.insert(j, write(1, 16, 3real));
    let ys = a.insert((0, 2), read(1, 0));
    assert(separated(a));
    lemma_add(a, j, write(1, 16, 3real));
    lemma_add(a, (0, 2), read(1, 0));
    lemma_images(xs, ys, 1);
    assert(bits(xs, 1) == bits(ys, 1));
    assert(ideals(xs, 1) == ideals(ys, 1));
    assert(!bits(xs, 1).dom().contains(16)) by {
        lemma_source(xs, 1, 16);
    }
}

} // verus!
