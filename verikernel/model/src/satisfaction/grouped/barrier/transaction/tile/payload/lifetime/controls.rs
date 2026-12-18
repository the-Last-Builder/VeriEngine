//! Two BF16 rows at [4098,4114) and [4130,4146), shared at [128,160).
//! A four-byte access at 4096 only overlaps the last two of its bytes.
use super::*;
use crate::encoding::*;
use std::sync::Arc;
use verimath_model::opspec::{Access as Permission, Extent};

verus! {

spec fn linear(m: CoreTensorMapDecl) -> bool {
    &&& m.box_dims@ == seq![8u32, 2u32] && m.elem_strides@ == seq![1u32, 1u32]
    &&& m.swizzle == SwizzleKind::Linear && m.oob_zero
}

spec fn tile(m: CoreTensorMapDecl, load: bool) -> Request {
    Request {
        desc: Descriptor { param_id: 6, address: 1024, map: m },
        allocation: Allocation { base: 4096, bytes: 64 },
        shape: seq![2int, 16int],
        dtype: Storage::Bf16,
        shared: 128,
        x: 1,
        y: 0,
        barrier: if load {
            Some(160int)
        } else {
            None
        },
    }
}

spec fn initial() -> Images {
    Images {
        global: Map::new(set_int_range(4096, 4160), |_a: int| 11int),
        shared: Map::new(set_int_range(128, 160), |_a: int| 23int),
    }
}

proof fn footprint(m: CoreTensorMapDecl, load: bool)
    requires
        linear(m),
    ensures
        ({
            let q = tile(m, load);
            &&& q.supported() && q.bytes() == 32 && global(q, 0) == Some(4098int)
            &&& touched(q, !load).contains(4098) && touched(q, load).contains(128)
            &&& forall|dst: bool, a: int| #[trigger]
                touched(q, dst).contains(a) ==> if dst == load {
                    128 <= a < 160
                } else {
                    4098 <= a < 4114 || 4130 <= a < 4146
                }
            &&& touched(q, false).subset_of(initial().source(q).dom())
        }),
        initial().bounded(),
{
    let q = tile(m, load);
    lemma_int_range(4096, 4160);
    lemma_int_range(128, 160);
    assert(q.supported() && q.bytes() == 32);
    footprint::lemma_element(q, 0);
    lemma_hit(q, !load, 0, 4098);
    lemma_shared(q, 128);
    assert forall|dst: bool, a: int| #[trigger] touched(q, dst).contains(a) implies if dst == load {
        128 <= a < 160
    } else {
        4098 <= a < 4114 || 4130 <= a < 4146
    } by {
        if dst == load {
            lemma_shared(q, a);
        } else {
            let i = lemma_access(q, dst, a);
            footprint::lemma_element(q, i);
            assert(i / 8 == 0 || i / 8 == 1);
        }
    }
}

spec fn store(addr: int, word: int) -> MemoryEvent {
    MemoryEvent {
        step_index: 0,
        pc: 0,
        is_write: true,
        addr,
        width: 4,
        bytes: spec_u32_le_bytes(word),
    }
}

proof fn actual_store(ctx: ThreadContext, x: Images, addr: int, word: int)
    requires
        addr == 4096 || addr == 4116,
        0 <= word < 4294967296,
    ensures
        frame(
            x,
            Access::Global(store(addr, word)),
            Images { global: spec_store_u32_le(x.global, addr, word), ..x },
        ),
{
    let rd = Reg64 { id: 0 };
    let f = RegF32 { id: 0 };
    let ls = seq![FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: f } }];
    let s = ThreadState {
        rd: seq![Some(addr)],
        f: seq![Some(word)],
        ..spec_initial_state_for_counts(0, 0, 0, 1, 1, x.global)
    };
    lemma_write_event_from_store_operands(ls, ctx, s, 0, rd, f, addr, word);
    lemma_step(ls, ctx, s, 0, store(addr, word), x.shared);
}

proof fn equal_endpoints(m: CoreTensorMapDecl, ctx: ThreadContext)
    requires
        linear(m),
{
    hide(frame);
    footprint(m, true);
    let q = tile(m, true);
    let x = initial();
    let y = Images { global: spec_store_u32_le(x.global, 4096, 0), ..x };
    let old = 0x0b0b0b0bint;
    let same = Access::Global(store(4096, old));
    let change = Access::Global(store(4096, 0));
    actual_store(ctx, x, 4096, old);
    actual_store(ctx, x, 4096, 0);
    actual_store(ctx, y, 4096, old);
    lemma_int_range(4096, 4160);
    assert(spec_store_u32_le(x.global, 4096, old) =~= x.global);
    assert(spec_store_u32_le(y.global, 4096, old) =~= x.global);
    assert(stable(q, x, x) && x.global[4098] == 11 && y.global[4098] == 0);
    assert(continuous(seq![same], seq![x, x]));
    let both = seq![change, same];
    assert(continuous(both, seq![x, y, x]));
    lemma_global_overlap(q, 0, 4098, store(4096, old));
    lemma_global_overlap(q, 0, 4098, store(4096, 0));
    assert(conflict(q, seq![same][0], false, 4098));
    assert(conflict(q, both[0], false, 4098) && conflict(q, both[1], false, 4098));
    assert(!clear(q, seq![same]) && !clear(q, both));
    let (i, dst, a, cell) = lemma_conflict(q, both);
    assert(!dst && 4098 <= a < 4100 && cell == 0) by {
        footprint::lemma_element(q, cell);
    }
}

proof fn readers_and_writers(m: CoreTensorMapDecl)
    requires
        linear(m),
{
    footprint(m, true);
    footprint(m, false);
    let load = tile(m, true);
    let save = tile(m, false);
    let read = Access::Global(MemoryEvent { is_write: false, ..store(4096, 0x0b0b0b0b) });
    let half = Access::Shared { addr: 128, write: false, bytes: seq![23int, 23int] };
    let put = Access::Shared { addr: 128, write: true, bytes: seq![23int, 23int] };
    assert(clear(load, seq![read]) && clear(save, seq![half]));
    assert(conflict(load, half, true, 128) && conflict(save, read, true, 4098));
    assert(conflict(load, put, true, 128) && conflict(save, put, false, 128));
    assert(conflict(save, Access::Global(store(4096, 0x0b0b0b0b)), true, 4098));
    assert(conflict(load, Access::Pending(save), false, 4098));
    assert(conflict(load, Access::Service(save), true, 128));
    assert(conflict(save, Access::Pending(load), true, 4098));
    assert(conflict(save, Access::Service(load), false, 128));
}

proof fn concurrent_loads(m: CoreTensorMapDecl)
    requires
        linear(m),
{
    footprint(m, true);
    let q = tile(m, true);
    let r = Request { shared: 256, ..q };
    let x = initial();
    let y = after(r, x);
    let events = seq![Access::Pending(r), Access::Service(r)];
    assert(r.supported());
    assert forall|a: int| #[trigger] touched(r, true).contains(a) implies 256 <= a < 288 by {
        lemma_shared(r, a);
    }
    assert(clear(q, events));
    assert(continuous(events, seq![x, x, y]));
    lemma_stable(q, events, seq![x, x, y], 2);
    lemma_hit(r, true, 0, 256);
    lemma_int_range(4096, 4160);
    assert(y.shared.get(256) == Some(11int));
    assert(!x.shared.dom().contains(256) && !y.shared.dom().contains(288));
    assert(conflict(q, Access::Pending(q), true, 128));
    assert(conflict(q, Access::Service(q), true, 128));
}

/// Two S2Gs read the same shared rows and populate adjacent halves of
/// otherwise absent global rows. Moving just one column introduces a race.
proof fn disjoint_stores(m: CoreTensorMapDecl)
    requires
        linear(m),
{
    footprint(m, false);
    let q = Request { x: 0, ..tile(m, false) };
    let r = Request { x: 8, ..q };
    let x = Images { global: Map::empty(), ..initial() };
    let y = after(r, x);
    let events = seq![Access::Pending(r), Access::Service(r)];
    assert(q.supported() && r.supported());
    assert forall|a: int| #[trigger] touched(q, true).contains(a) implies !touched(
        r,
        true,
    ).contains(a) by {
        if touched(r, true).contains(a) {
            let i = lemma_access(q, true, a);
            let j = lemma_access(r, true, a);
            footprint::lemma_element(q, i);
            footprint::lemma_element(r, j);
            assert(i / 8 == 0 || i / 8 == 1);
            assert(j / 8 == 0 || j / 8 == 1);
        }
    }
    lemma_int_range(128, 160);
    assert forall|a: int| #[trigger] touched(q, false).contains(a) implies x.shared.dom().contains(
        a,
    ) by {
        lemma_shared(q, a);
    }
    assert forall|a: int| #[trigger] touched(r, false).contains(a) implies x.shared.dom().contains(
        a,
    ) by {
        lemma_shared(r, a);
    }
    assert(clear(q, events) && continuous(events, seq![x, x, y]));
    lemma_stable(q, events, seq![x, x, y], 2);
    lemma_byte(r, x, x, 0, 0);
    lemma_byte(q, x, y, 0, 0);
    footprint::lemma_element(r, 0);
    footprint::lemma_element(q, 0);
    assert(!y.global.dom().contains(4096) && y.global.get(4112) == Some(23int));
    assert(after(q, y).global.get(4096) == Some(23int));
    assert(after(q, y).global.get(4112) == Some(23int));
    let pending = seq![Access::Pending(r)];
    assert(x.global.get(4112) is None);
    assert(!frame(x, pending[0], y));
    assert(!continuous(pending, seq![x, y]));
    let extra = Images { global: y.global.insert(4096, 0), ..y };
    assert(extra.global.dom().contains(4096));
    assert(!frame(x, events[1], extra));
    assert(!continuous(events, seq![x, x, extra]));
    let overlap = Request { x: 7, ..r };
    assert(overlap.supported());
    footprint::lemma_element(q, 7);
    footprint::lemma_element(overlap, 0);
    lemma_hit(q, true, 7, 4111);
    lemma_hit(overlap, true, 0, 4111);
    assert(conflict(q, Access::Service(overlap), true, 4111));
}

proof fn zero_fill(m: CoreTensorMapDecl, ctx: ThreadContext)
    requires
        linear(m),
{
    footprint(m, true);
    let z = Request { x: -8, ..tile(m, true) };
    assert(z.supported());
    assert forall|a: int| !#[trigger] touched(z, false).contains(a) by {
        if touched(z, false).contains(a) {
            let i = lemma_access(z, false, a);
            footprint::lemma_element(z, i);
            assert(position(z, i)[1] < 0);
        }
    }
    let x = Images { global: Map::empty(), shared: Map::empty() };
    let y = Images { global: spec_store_u32_le(x.global, 4096, 1), ..x };
    let events = seq![Access::Global(store(4096, 1))];
    assert(clear(z, events));
    actual_store(ctx, x, 4096, 1);
    assert(continuous(events, seq![x, y]));
    lemma_stable(z, events, seq![x, y], 1);
    lemma_byte(z, x, y, 0, 0);
    assert(after(z, y).shared.get(128) == Some(0int));
    assert(after(z, y).global == y.global);
}

spec fn example(op: &OpSpec, l: &CoreLaunch) -> bool {
    let bs = op.domain.buffers@;
    let ds = l.shared_regions@;
    let ps = l.params@;
    let ms = l.tensor_maps@;
    &&& bs.len() == 1 && bs[0].shape@ == seq![Extent::Const { val: 2 }, Extent::Const { val: 16 }]
    &&& bs[0].dtype == Storage::Bf16 && op.effects.access@ == seq![Permission::InOut]
    &&& op.effects.null_slot_protected@ == seq![false]
    &&& l.entry_name@ == seq![b'k'] && l.target_arch == TargetArch::Sm90a
    &&& ps.len() == 1 && ps[0].name@ == seq![b'p'] && ps[0].param_id == 6
    &&& ps[0].kind == (CoreParamKind::TensorMap { map_id: 17 })
    &&& ms.len() == 1 && ms[0].map_id == 17 && ms[0].buf_id == 0 && linear(ms[0])
    &&& l.static_smem_bytes == 4096 && l.max_smem_limit == 4096 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1 && ds[0].region_id == 9 && ds[0].name@ == seq![b'x'] && ds[0].count == 4096
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

spec fn lines(coords: Arc<Vec<Reg32>>, load: bool) -> Seq<FlatPtxLine> {
    let desc_rd = Reg64 { id: 0 };
    let ptr = Reg32 { id: 2 };
    let inst = if load {
        KernelInst::TmaLoadG2S {
            map_id: 17,
            desc_rd,
            dst_smem: ptr,
            coords,
            mbar: MbarTarget::AddrReg { addr: Reg32 { id: 3 } },
        }
    } else {
        KernelInst::TmaStoreS2G { map_id: 17, desc_rd, src_smem: ptr, coords }
    };
    seq![FlatPtxLine::Inst { inst }]
}

/// Both directions see a real store in the gap between rows and a shared
/// store numerically straddling the first global element. Neither is lost.
proof fn fetched(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    ctx: ThreadContext,
    coords: Arc<Vec<Reg32>>,
    load: bool,
)
    requires
        example(op, l),
        ctx.target_arch == l.target_arch,
        coords@ == seq![Reg32 { id: 0 }, Reg32 { id: 1 }],
{
    let x = initial();
    let q = tile(l.tensor_maps@[0], load);
    footprint(l.tensor_maps@[0], load);
    let b = Binding { origin: 1024, offsets: seq![0nat], buffers: map![0u32 => q.allocation] };
    let p = Placement { origin: 128, offsets: seq![0nat] };
    let ls = lines(coords, load);
    let s = ThreadState {
        r: seq![Some(1int), Some(0int), Some(128int), Some(160int)],
        rd: seq![Some(1024int)],
        ..spec_initial_state_for_counts(0, 0, 4, 1, 0, x.global)
    };
    assert(request(op, inp, l, b, p, ls, ctx, s) == Some(q)) by {
        reveal_with_fuel(spec_find_param_rec, 2);
        reveal_with_fuel(placement::declared_bytes, 2);
        assert(binding::layout(l, b));
        binding::lemma_lookup(l, b, 17, 0, 0);
        assert(placement::sizes(l) =~= seq![4096nat]);
        assert(placement::admissible(l, p));
        placement::lemma_binding(l, p, 0);
        assert(contains(l, p, 9, 128, 32));
        assert(covers(l, p, 9, 160));
        assert(in_region(l, p, 128, 32));
        assert(buffer_shape(op, inp, 0) =~= q.shape);
        assert(spec_state_well_formed(s));
        assert(resolve_target(l, p, s, MbarTarget::AddrReg { addr: Reg32 { id: 3 } }) == Some(
            160int,
        ));
        assert(owns(b, 0, q.allocation));
        assert(spec_current_r(s, coords@[0]) == Ok(1int));
        assert(spec_current_r(s, coords@[1]) == Ok(0int));
    }
    assert(permitted(op, q));
    let gap = Access::Global(store(4116, 51));
    let other = Access::Shared { addr: 4096, write: true, bytes: spec_u32_le_bytes(77) };
    let events = seq![gap, other];
    let y = Images { global: spec_store_u32_le(x.global, 4116, 51), ..x };
    let now = Images { shared: spec_store_u32_le(y.shared, 4096, 77), ..y };
    let images = seq![x, y, now];
    actual_store(ctx, x, 4116, 51);
    assert(frame(y, other, now)) by {
        assert forall|a: int| 4096 <= a < 4100 implies #[trigger] now.shared.get(a) == Some(
            spec_u32_le_bytes(77)[a - 4096],
        ) by {
            assert(a == 4096 || a == 4097 || a == 4098 || a == 4099);
        }
    }
    assert(now.bounded());
    assert(continuous(events, images));
    assert(clear(q, events));
    lemma_fetched_service(op, inp, l, b, p, ls, ctx, s, x.shared, q, events, images, now);
    let post = after(q, now);
    assert(service(op, inp, l, b, p, ls, ctx, s, x.shared, now) == Some((q, post)));
    lemma_byte(q, x, now, 0, 0);
    lemma_int_range(4096, 4160);
    lemma_int_range(128, 160);
    assert(if load {
        post.shared.get(128) == Some(11int)
    } else {
        post.global.get(4098) == Some(23int)
    });
    assert(byte_unchanged(now.global, post.global, 4116));
    assert(byte_unchanged(now.shared, post.shared, 4096));
    assert(byte_unchanged(now.shared, post.shared, 160));
    assert(post.global[4116] == 51 && post.shared[4096] == 77 && !post.shared.dom().contains(160));
}

} // verus!
