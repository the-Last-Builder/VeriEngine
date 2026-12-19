//! Exercise both placement orders and the sharp 112-byte padding bound.
use super::*;

verus! {

// Declaration order fixes the byte count even when placement reverses the regions.
proof fn two_declarations(l: &CoreLaunch)
    requires
        static_shared(l),
        sizes(l).len() == 2,
    ensures
        l.static_smem_bytes == align16(sizes(l)[0]) + sizes(l)[1],
{
    let b = sizes(l);
    assert(l.shared_regions@.len() == 2);
    assert(declared_bytes(b, 0) == 0);
    assert(declared_bytes(b, 1) == b[0]);
    assert(declared_bytes(b, 2) == align16(b[0]) + b[1]);
}

proof fn residues(l: &CoreLaunch, origin: u32)
    requires
        static_shared(l),
        sizes(l) == seq![624nat, 8nat],
        origin == 16 || origin == 112 || origin == 128,
{
    let p = Placement { origin, offsets: seq![0nat, 624nat] };
    two_declarations(l);
    assert(l.static_smem_bytes == 632);
    assert(admissible(l, p));
    let r = lemma_binding(l, p, 0);
    alignment(r.base as int);
    let a = aligned_base(r.base as int);
    assert(a == 128 && tile::contains(l, p, l.shared_regions@[0].region_id, a, 512));
    assert(origin == 16 ==> a - r.base == 112 && a + 512 == r.base + r.bytes);
    assert(origin == 112 ==> a - r.base == 16);
    assert(origin == 128 ==> a == r.base);
}

// A barrier before the tile leaves the tile exactly at the u32 upper edge.
// Neither address register has an initial value.
proof fn upper_edge(l: &CoreLaunch, c: Seq<ThreadContext>)
    requires
        static_shared(l),
        sizes(l) == seq![624nat, 8nat],
        l.max_smem_limit >= 640,
        participants(c) && c[0].target_arch == l.target_arch,
{
    hide(ordinary);
    hide(smem_base_step);
    let p = Placement { origin: 4294966656, offsets: seq![16nat, 0nat] };
    two_declarations(l);
    assert(l.static_smem_bytes == 632);
    assert(admissible(l, p));
    let dst = Reg32 { id: 0 };
    let bar = Reg32 { id: 1 };
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::SmemBase { dst_r: dst, region_id: l.shared_regions@[0].region_id },
        },
        bias(dst),
        mask(dst),
        FlatPtxLine::Inst {
            inst: KernelInst::SmemBase { dst_r: bar, region_id: l.shared_regions@[1].region_id },
        },
        FlatPtxLine::Ret,
    ];
    let pre = start(spec_initial_state_for_counts(0, 0, 2, 0, 0, Map::empty()));
    assert(warp_ready(lines, pre.threads));
    let steps = lemma_aligned_operands(l, p, lines, c, 0, pre, 0, 1, dst, bar);
    let t = steps.post.threads[31];
    assert(t.pc == 4 && spec_current_r(t, bar) == Ok(4294966656int));
    assert(spec_current_r(t, dst) == Ok(4294966784int));
    assert(spec_current_r(t, dst)->Ok_0 + 512 == 4294967296);
}

// Even one missing byte cannot be borrowed from the gap before the barrier.
proof fn short(l: &CoreLaunch)
    requires
        static_shared(l),
        sizes(l) == seq![623nat, 8nat],
{
    let p = Placement { origin: 16, offsets: seq![0nat, 624nat] };
    two_declarations(l);
    assert(l.static_smem_bytes == 632);
    assert(admissible(l, p));
    let r = lemma_binding(l, p, 0);
    let id = l.shared_regions@[0].region_id;
    alignment(r.base as int);
    let a = aligned_base(r.base as int);
    assert(a == 128 && tile::contains(l, p, id, a, 511));
    assert(!tile::contains(l, p, id, a, 512));
}

} // verus!
