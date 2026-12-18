//! Two fetched 32-byte boxes. Only the buffer and launch fields are fixed;
//! lookup, placement, permissions, initialization and results are derived.
use super::*;
use crate::encoding::*;
use std::sync::Arc;
use verimath_model::opspec::{Access, Extent};

verus! {

spec fn example(op: &OpSpec, l: &CoreLaunch, load: bool) -> bool {
    let bs = op.domain.buffers@;
    let ds = l.shared_regions@;
    let ps = l.params@;
    let ms = l.tensor_maps@;
    &&& bs.len() == 1 && bs[0].shape@ == seq![Extent::Const { val: 2 }, Extent::Const { val: 8 }]
    &&& bs[0].dtype == if load {
        Storage::Bf16
    } else {
        Storage::F32
    }
    &&& l.entry_name@ == seq![b'k'] && l.target_arch == TargetArch::Sm90a
    &&& ps.len() == 1 && ps[0].name@ == seq![b'p'] && ps[0].param_id == 6
    &&& ps[0].kind == (CoreParamKind::TensorMap { map_id: 17 })
    &&& ms.len() == 1 && ms[0].map_id == 17 && ms[0].buf_id == 0 && ms[0].oob_zero
    &&& ms[0].box_dims@ == seq![
        if load {
            8u32
        } else {
            4u32
        },
        2u32,
    ]
    &&& ms[0].elem_strides@ == seq![1u32, 1u32] && ms[0].swizzle == SwizzleKind::Linear
    &&& l.static_smem_bytes == 40 && l.max_smem_limit == 64 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1 && ds[0].region_id == 9 && ds[0].name@ == seq![b'x'] && ds[0].count == 40
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

spec fn buffers() -> Binding {
    Binding {
        origin: 1024,
        offsets: seq![0nat],
        buffers: map![0u32 => Allocation { base: 4096, bytes: 64 }],
    }
}

spec fn place() -> Placement {
    Placement { origin: 128, offsets: seq![0nat] }
}

spec fn lines(coords: Arc<Vec<Reg32>>, load: bool) -> Seq<FlatPtxLine> {
    let rd = Reg64 { id: 0 };
    let addr = Reg32 { id: 2 };
    let inst = if load {
        KernelInst::TmaLoadG2S {
            map_id: 17,
            desc_rd: rd,
            dst_smem: addr,
            coords,
            mbar: MbarTarget::AddrReg { addr: Reg32 { id: 3 } },
        }
    } else {
        KernelInst::TmaStoreS2G { map_id: 17, desc_rd: rd, src_smem: addr, coords }
    };
    seq![FlatPtxLine::Inst { inst }]
}

spec fn state(load: bool, mem: Map<int, int>) -> ThreadState {
    ThreadState {
        r: seq![
            Some(
                if load {
                    4294967295int
                } else {
                    1int
                },
            ),
            Some(0int),
            Some(128int),
            Some(160int),
        ],
        rd: seq![Some(1024int)],
        ..spec_initial_state_for_counts(0, 0, 4, 1, 0, mem)
    }
}

spec fn tile(l: &CoreLaunch, load: bool) -> Request {
    Request {
        desc: Descriptor { param_id: 6, address: 1024, map: l.tensor_maps@[0] },
        allocation: Allocation { base: 4096, bytes: 64 },
        shape: seq![2int, 8int],
        dtype: if load {
            Storage::Bf16
        } else {
            Storage::F32
        },
        shared: 128,
        x: if load {
            -1
        } else {
            1
        },
        y: 0,
        barrier: if load {
            Some(160int)
        } else {
            None
        },
    }
}

proof fn fetched(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    ctx: ThreadContext,
    coords: Arc<Vec<Reg32>>,
    load: bool,
    mem: Map<int, int>,
)
    requires
        example(op, l, load),
        ctx.target_arch == l.target_arch,
        coords@ == seq![Reg32 { id: 0 }, Reg32 { id: 1 }],
        spec_mem_well_formed(mem),
    ensures
        request(op, inp, l, buffers(), place(), lines(coords, load), ctx, state(load, mem)) == Some(
            tile(l, load),
        ),
        tile(l, load).supported() && tile(l, load).bytes() == 32,
{
    reveal_with_fuel(spec_find_param_rec, 2);
    reveal_with_fuel(placement::declared_bytes, 2);
    assert(binding::layout(l, buffers()));
    binding::lemma_lookup(l, buffers(), 17, 0, 0);
    assert(placement::sizes(l) =~= seq![40nat]);
    assert(placement::admissible(l, place()));
    placement::lemma_binding(l, place(), 0);
    assert(contains(l, place(), 9, 128, 32));
    assert(covers(l, place(), 9, 160));
    assert(in_region(l, place(), 128, 32));
    assert(buffer_shape(op, inp, 0) =~= seq![2int, 8int]);
    let q = tile(l, load);
    let s = state(load, mem);
    assert(spec_state_well_formed(s));
    assert(resolve_target(l, place(), s, MbarTarget::AddrReg { addr: Reg32 { id: 3 } }) == Some(
        160int,
    ));
    let r = q.rows();
    let c = q.cols();
    let w = q.width();
    assert(r * c * w == 32) by (nonlinear_arith)
        requires
            r == 2,
            (c == 8 && w == 2) || (c == 4 && w == 4),
    ;
    assert(q.bytes() == 32);
    assert(q.supported());
    assert(owns(buffers(), 0, q.allocation));
    assert(spec_current_r(s, coords@[0]) == Ok(s.r[0]->Some_0));
    assert(spec_current_r(s, coords@[1]) == Ok(0int));
    assert(spec_current_r(s, Reg32 { id: 2 }) == Ok(128int));
    assert(spec_current_rd(s, Reg64 { id: 0 }) == Ok(1024int));
}

proof fn load_bytes(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    ctx: ThreadContext,
    coords: Arc<Vec<Reg32>>,
)
    requires
        example(op, l, true),
        ctx.target_arch == l.target_arch,
        coords@ == seq![Reg32 { id: 0 }, Reg32 { id: 1 }],
        op.effects.access@ == seq![Access::In] || op.effects.access@ == seq![Access::Out],
        op.effects.null_slot_protected@ == seq![false],
{
    hide(request);
    lemma_int_range(4096, 4128);
    let g = Map::new(set_int_range(4096, 4128), |a: int| a - 4095);
    let s = state(true, g);
    let ls = lines(coords, true);
    let q = tile(l, true);
    let issue = Images { global: g, shared: Map::empty() };
    let now = Images { global: g, shared: map![128int => 99int, 160int => 77int] };
    assert(issue.bounded() && now.bounded());
    fetched(op, inp, l, ctx, coords, true, g);
    assert(q.width() == 2 && q.pitch() == 8 && q.cols() == 8);
    assert forall|a: int| #[trigger] touched(q, false).contains(a) implies {
        &&& g.dom().contains(a)
        &&& byte_unchanged(g, g, a)
    } by {
        let i = lemma_access(q, false, a);
        footprint::lemma_element(q, i);
        assert(global(q, i) == Some(4096 + ((i / 8) * 8 + (-1 + i % 8)) * 2));
        assert(4096 <= a < 4128);
    }
    assert(stable(q, issue, now));
    let out = service(op, inp, l, buffers(), place(), ls, ctx, s, issue.shared, now);
    if op.effects.access@[0] == Access::Out {
        assert(!permitted(op, q) && out is None);
        return;
    }
    assert(permitted(op, q));
    let post = after(q, now);
    assert(out == Some((q, post)));
    lemma_frame(q, issue, now);
    assert(post.global == g);
    assert forall|a: int| #[trigger] post.shared.dom().contains(a) <==> 128 <= a <= 160 by {
        lemma_shared(q, a);
    }
    assert(byte_unchanged(now.shared, post.shared, 160));
    assert(post.shared[160] == 77);
    let first = footprint::lemma_box(q, 0, 0);
    let second = footprint::lemma_box(q, 0, 1);
    assert(first == 0 && second == 8);
    assert(position(q, first)[1] == -1 && position(q, second)[1] == -1);
    assert(global(q, 0) is None && global(q, 8) is None);
    lemma_byte(q, issue, now, 0, 0);
    lemma_byte(q, issue, now, 0, 1);
    lemma_byte(q, issue, now, 8, 0);
    lemma_byte(q, issue, now, 8, 1);
    assert(post.shared[128] == 0 && post.shared[129] == 0);
    assert(post.shared[144] == 0 && post.shared[145] == 0);
    let last = footprint::lemma_box(q, 7, 1);
    assert(last == 15 && position(q, last) == seq![1int, 6int]);
    footprint::lemma_element(q, 15);
    assert(inside(q.shape, position(q, 15)));
    assert(global(q, 15) == Some(4124int));
    lemma_byte(q, issue, now, 15, 0);
    lemma_byte(q, issue, now, 15, 1);
    assert(post.shared[158] == 29 && post.shared[159] == 30);
    assert(touched(q, false).contains(4125));
    let missing = Images { global: g.remove(4125), ..now };
    let changed = Images { global: g.insert(4125, 31), ..now };
    assert(!stable(q, issue, missing) && !stable(q, issue, changed));
    assert(service(op, inp, l, buffers(), place(), ls, ctx, s, issue.shared, missing) is None);
    assert(service(op, inp, l, buffers(), place(), ls, ctx, s, issue.shared, changed) is None);
}

proof fn store_bytes(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    ctx: ThreadContext,
    coords: Arc<Vec<Reg32>>,
    access: Access,
    protected: bool,
)
    requires
        example(op, l, false),
        ctx.target_arch == l.target_arch,
        coords@ == seq![Reg32 { id: 0 }, Reg32 { id: 1 }],
        op.effects.access@ == seq![access],
        op.effects.null_slot_protected@ == seq![protected],
        protected ==> access == Access::InOut,
{
    hide(request);
    lemma_int_range(128, 160);
    let smem = Map::new(set_int_range(128, 160), |a: int| a - 111);
    let g = map![4100int => 17int, 4116int => 5int];
    let s = state(false, g);
    let ls = lines(coords, false);
    let q = tile(l, false);
    let now = Images { global: g, shared: smem };
    assert(now.bounded());
    fetched(op, inp, l, ctx, coords, false, g);
    assert forall|a: int| #[trigger] touched(q, false).contains(a) implies {
        &&& smem.dom().contains(a)
        &&& byte_unchanged(smem, smem, a)
    } by {
        lemma_shared(q, a);
    }
    assert(stable(q, now, now));
    let out = service(op, inp, l, buffers(), place(), ls, ctx, s, smem, now);
    footprint::lemma_element(q, 0);
    lemma_byte(q, now, now, 0, 0);
    assert(q.width() == 4 && q.cols() == 4 && q.pitch() == 8);
    assert(inside(q.shape, position(q, 0)));
    assert(global(q, 0) is Some);
    assert(0int / q.cols() == 0 && 0int % q.cols() == 0);
    assert(global(q, 0) == Some(4100int));
    assert(writes(q, now).get(4100) == Some(17int) && g[4100] == 17);
    assert(effects_well_formed(op));
    lemma_frame(q, now, now);
    let post = after(q, now);
    assert(post.shared == smem);
    // Repeating the same payload would leave the entire image identical.
    // Permissions must still reject the protected store and count allowed writes.
    assert(stable(q, now, post));
    assert(writes(q, post) =~= writes(q, now));
    assert(after(q, post).global =~= post.global);
    let equal = service(op, inp, l, buffers(), place(), ls, ctx, s, smem, post);
    if protected || access == Access::In {
        assert(protected_location(op, 0, position(q, 0)));
        assert(!permitted(op, q) && out is None && equal is None);
        return;
    }
    assert(permitted(op, q));
    assert(out == Some((q, post)) && equal == Some((q, post)));
    assert(writes(q, post).get(4100) == Some(17int));
    assert forall|a: int| #[trigger]
        touched(q, true).contains(a) <==> (4100 <= a < 4116 || 4132 <= a < 4148) by {
        if 4100 <= a < 4116 || 4132 <= a < 4148 {
            let i = if a < 4116 {
                (a - 4100) / 4
            } else {
                4 + (a - 4132) / 4
            };
            footprint::lemma_element(q, i);
            lemma_hit(q, true, i, a);
        } else if touched(q, true).contains(a) {
            let i = lemma_access(q, true, a);
            footprint::lemma_element(q, i);
            assert(i / 4 == 0 || i / 4 == 1);
        }
    }
    assert(byte_unchanged(g, post.global, 4116) && byte_unchanged(g, post.global, 4117));
    assert(post.global[4116] == 5 && !post.global.dom().contains(4117));
    assert(post.global[4100] == 17 && writes(q, now).dom().contains(4100));
    footprint::lemma_element(q, 7);
    lemma_byte(q, now, now, 7, 0);
    lemma_byte(q, now, now, 7, 1);
    lemma_byte(q, now, now, 7, 2);
    lemma_byte(q, now, now, 7, 3);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(spec_bytes_initialized(post.global, 4144, 4));
    assert(spec_load_u32_le(post.global, 4144) == 0x302f2e2d);
    lemma_shared(q, 159);
    let missing = smem.remove(159);
    assert(!stable(q, Images { shared: missing, ..now }, now));
    assert(service(op, inp, l, buffers(), place(), ls, ctx, s, missing, now) is None);
}

} // verus!
