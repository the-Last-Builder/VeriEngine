//! Physical limits and two positive regions with sparse, unordered symbol IDs.
use super::*;
use crate::ideal::IdealValues;
use verimath_model::analysis::Cut;

verus! {

proof fn padding_and_address_space() {
    let b = seq![17nat, 16nat];
    reveal_with_fuel(declared_bytes, 3);
    assert(declared_bytes(b, 2) == 48);
    assert(declared_bytes(seq![16nat, 17nat], 2) == 33);
    assert(declared_bytes(seq![4294967295nat, 1nat], 2) == 4294967297);
    let high = Placement { origin: 4294967248, offsets: seq![0nat, 32nat] };
    assert(fits(b, 48, high));
    assert(!fits(b, 47, high));
    assert(!fits(b, 48, Placement { origin: 4294967264, ..high }));
    assert(!fits(b, 48, Placement { origin: 1, ..high }));
    assert(!fits(b, 48, Placement { offsets: seq![0nat, 16nat], ..high }));
    assert(!fits(b, 48, Placement { offsets: seq![0nat, 17nat], ..high }));
    assert(!fits(b, 48, Placement { offsets: seq![0nat], ..high }));
    assert(fits(b, 48, Placement { offsets: seq![16nat, 0nat], ..high }));
    let gap = Placement { origin: 64, offsets: seq![48nat, 16nat] };
    assert(fits(b, 65, gap));
    assert(!fits(b, 64, gap));
}

// Vec storage belongs to the caller. Specify just the concrete launch fields
// under test; in particular neither admissibility nor a step is a premise.
spec fn example(l: &CoreLaunch) -> bool {
    let ds = l.shared_regions@;
    &&& l.entry_name@ == seq![b'k'] && l.params@.len() == 0
    &&& l.target_arch == TargetArch::Sm90a
    &&& l.static_smem_bytes == 48 && l.max_smem_limit == 48 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 2
    &&& ds[0].region_id == 91 && ds[0].name@ == seq![b'x'] && ds[0].count == 17
    &&& ds[1].region_id == 7 && ds[1].name@ == seq![b'y'] && ds[1].count == 16
    &&& forall|i: int|
        0 <= i < 2 ==> {
            let d = #[trigger] ds[i];
            &&& !d.is_extern && d.align_bytes == 16 && d.elem_bytes == 1 && d.elem_kind
                == SharedElemKind::B8
        }
}

proof fn valid(l: &CoreLaunch)
    requires
        example(l),
    ensures
        static_shared(l),
        sizes(l) == seq![17nat, 16nat],
{
    reveal_with_fuel(declared_bytes, 3);
    assert(sizes(l) =~= seq![17nat, 16nat]);
    assert forall|i: int| 0 <= i < 2 implies kernel_symbol(
        (#[trigger] l.shared_regions@[i]).name@,
    ) by {
        assert(i == 0 || i == 1);
    }
}

proof fn limits(l: &CoreLaunch)
    requires
        example(l),
{
    valid(l);
    lemma_exists(l);
    let p = Placement { origin: 4294967248, offsets: seq![0nat, 32nat] };
    assert(admissible(l, p));
    let x = lemma_binding(l, p, 0);
    let y = lemma_binding(l, p, 1);
    lemma_disjoint(l, p, 91, 7, x, y);
    assert(x.bytes == 17 && y.bytes == 16);
    assert(x.base == 4294967248 && y.base == 4294967280);
    assert(!static_shared(&CoreLaunch { static_smem_bytes: 33, ..*l }));
    assert(!static_shared(&CoreLaunch { max_smem_limit: 47, ..*l }));
    assert(!static_shared(&CoreLaunch { max_smem_limit: 232449, ..*l }));
    assert(!static_shared(&CoreLaunch { dynamic_smem_bytes: 1, ..*l }));
    let large = CoreLaunch { max_smem_limit: 101377, ..*l };
    assert(static_shared(&large));
    assert(!static_shared(&CoreLaunch { target_arch: TargetArch::Sm120a, ..large }));
    let gap = Placement { origin: 64, offsets: seq![48nat, 16nat] };
    assert(admissible(&large, gap));
    assert(!admissible(l, gap));
}

proof fn invalid_declarations(l: &CoreLaunch)
    requires
        l.shared_regions@.len() == 2,
{
    let a = l.shared_regions@[0];
    let b = l.shared_regions@[1];
    if a.region_id == b.region_id || a.name@ == b.name@ || a.count == 0 || b.elem_bytes != 1
        || a.align_bytes != 16 || b.is_extern || b.elem_kind != SharedElemKind::B8 {
        assert(!static_shared(l));
    }
}

spec fn contexts() -> Seq<ThreadContext> {
    Seq::new(
        32,
        |k: int|
            ThreadContext {
                target_arch: TargetArch::Sm90a,
                scalar_choices: |_: nat| 0int,
                coords: ThreadCoords {
                    tid_x: k as u32,
                    tid_y: 0,
                    tid_z: 0,
                    lane_id: k as u32,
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

spec fn code(dst: u32, id: u32) -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::Inst {
            inst: KernelInst::ReadSpecial { dst_r: Reg32 { id: 1 }, reg: SpecialReg::TidX },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::SmemBase { dst_r: Reg32 { id: dst }, region_id: id },
        },
        FlatPtxLine::Ret,
    ]
}

// Reach a nonzero PC by a real ordinary round from uninitialized registers.
proof fn reached(l: &CoreLaunch)
    requires
        example(l),
{
    hide(prefix);
    valid(l);
    let p = Placement { origin: 64, offsets: seq![0nat, 32nat] };
    assert(admissible(l, p));
    let init = spec_initial_state_for_counts(0, 0, 2, 0, 0, Map::empty());
    let pre = WarpState {
        threads: Seq::new(32, |k: int| spec_with_pc(spec_set_r(init, 1, k), 1)),
        ..start(init)
    };
    let c = contexts();
    let lines = code(0, 7);
    assert(participants(c));
    lemma_zero(lines, c, init);
    assert(ordinary(lines, c, 0, start(init), pre));
    lemma_next(lines, c, init, 0, start(init), pre);
    assert(prefix(lines, c, init, 1, pre));
    assert(warp_ready(lines, pre.threads));
    let post = lemma_smem_base(l, p, lines, c, pre, 1, Reg32 { id: 0 });
    assert(post.threads[31].r[0] == Some(96int) && post.threads[31].r[1] == Some(31int));
    assert(post.threads[0].r[0] == Some(96int) && post.threads[0].r[1] == Some(0int));
}

// Independently exercise a nonempty frame, not a reachability witness.
spec fn before() -> WarpState {
    let s = ThreadState {
        pc: 1,
        scalar_ordinal: 3,
        r: seq![Some(9int), Some(42int)],
        f: seq![Some(0int)],
        ..spec_initial_state_for_counts(0, 0, 2, 0, 1, map![4int => 11int])
    };
    let v = IdealValues { regs: map![0u32 => Cut::point(2real)], words: Map::empty() };
    let e = MemoryEvent {
        step_index: 0,
        pc: 0,
        is_write: false,
        addr: 4,
        width: 1,
        bytes: seq![11int],
    };
    WarpState {
        ideals: Seq::new(32, |_: int| v),
        traces: Seq::new(32, |_: int| seq![e]),
        ..start(s)
    }
}

proof fn address_frame(l: &CoreLaunch, origin: u32)
    requires
        example(l),
        origin % 16 == 0,
        origin + 33 <= 4294967296,
{
    valid(l);
    let p = Placement { origin, offsets: seq![16nat, 0nat] };
    assert(admissible(l, p));
    let x = lemma_binding(l, p, 0);
    let y = lemma_binding(l, p, 1);
    assert(x.base == origin + 16 && y.base == origin);
    let pre = before();
    let lines = code(0, 91);
    let c = contexts();
    assert(participants(c));
    assert(warp_ready(lines, pre.threads));
    let post = lemma_smem_base(l, p, lines, c, pre, 0, Reg32 { id: 0 });
    let t = post.threads[31];
    assert(t.pc == 2 && spec_current_r(t, Reg32 { id: 0 }) == Ok(origin + 16));
    assert(t.r[1] == Some(42int) && t.mem[4] == 11 && t.scalar_ordinal == 3);
    assert(post.ideals[31].regs.get(0) == Some(Cut::point(2real)) && post.traces[31][0].addr == 4);
    assert(smem_base_step(l, p, lines, c, post) is None);
}

proof fn rejected_fetch(l: &CoreLaunch)
    requires
        example(l),
{
    valid(l);
    let p = lemma_placement(l, 32);
    let pre = before();
    let c = contexts();
    let lines = code(0, 91);
    assert(participants(c));
    assert(warp_ready(lines, pre.threads));
    assert forall|i: int| !names(l.shared_regions@, 0, i) by {
        if 0 <= i < 2 {
            assert(i == 0 || i == 1);
        }
    }
    assert(binding(l, p, 0) is None);
    assert(smem_base_step(l, p, code(0, 0), c, pre) is None);
    assert(smem_base_step(l, p, code(2, 91), c, pre) is None);
    let duplicate = c.update(31, c[0]);
    assert(duplicate[31].coords.lane_id == 0);
    assert(!participants(duplicate));
    assert(smem_base_step(l, p, lines, duplicate, pre) is None);
    let s = pre.threads[31];
    let skew = WarpState { threads: pre.threads.update(31, spec_with_pc(s, 2)), ..pre };
    assert(skew.threads[31].pc == 2 && skew.threads[0].pc == 1);
    assert(!warp_ready(lines, skew.threads));
    assert(smem_base_step(l, p, lines, c, skew) is None);
    let short = WarpState {
        threads: pre.threads.update(31, ThreadState { r: Seq::empty(), ..s }),
        ..pre
    };
    assert(short.threads[31].r.len() == 0);
    assert(smem_base_step(l, p, lines, c, short) is None);
}

} // verus!
