//! Concrete operand values and launch fields; no assumed layout, successful
//! lookup, register read, placement, or transfer.
use super::*;
use crate::encoding::*;
use std::sync::Arc;
use verimath_model::opspec::Extent;

verus! {

spec fn example(l: &CoreLaunch) -> bool {
    let ds = l.shared_regions@;
    let ps = l.params@;
    let ms = l.tensor_maps@;
    &&& l.entry_name@ == seq![b'k'] && l.target_arch == TargetArch::Sm90a
    &&& ps.len() == 2 && ps[0].name@ == seq![b'a'] && ps[1].name@ == seq![b'b']
    &&& ps[0].param_id == 12 && ps[0].kind == (CoreParamKind::Ptr { buf_id: 2 })
    &&& ps[1].param_id == 6 && ps[1].kind == (CoreParamKind::TensorMap { map_id: 17 })
    &&& ms.len() == 1 && ms[0].map_id == 17 && ms[0].buf_id == 2 && ms[0].oob_zero
    &&& ms[0].box_dims@ == seq![8u32, 2u32] && ms[0].elem_strides@ == seq![1u32, 1u32]
    &&& ms[0].swizzle == SwizzleKind::Linear
    &&& l.static_smem_bytes == 40 && l.max_smem_limit == 64 && l.dynamic_smem_bytes == 0
    &&& ds.len() == 1 && ds[0].region_id == 9 && ds[0].name@ == seq![b'x'] && ds[0].count == 40
    &&& !ds[0].is_extern && ds[0].align_bytes == 16 && ds[0].elem_bytes == 1
    &&& ds[0].elem_kind == SharedElemKind::B8
}

spec fn memory(base: u64, bytes: nat) -> Binding {
    Binding {
        origin: 1024,
        offsets: seq![0nat, 64nat],
        buffers: map![2u32 => Allocation { base, bytes }],
    }
}

spec fn placement() -> Placement {
    Placement { origin: 128, offsets: seq![0nat] }
}

spec fn cvta() -> FlatPtxLine {
    FlatPtxLine::Inst {
        inst: KernelInst::LoadParamTensorMap { dst_rd: Reg64 { id: 0 }, param_id: 6 },
    }
}

spec fn load(coords: Arc<Vec<Reg32>>, map_id: u32) -> FlatPtxLine {
    FlatPtxLine::Inst {
        inst: KernelInst::TmaLoadG2S {
            map_id,
            desc_rd: Reg64 { id: 0 },
            dst_smem: Reg32 { id: 2 },
            coords,
            mbar: MbarTarget::AddrReg { addr: Reg32 { id: 3 } },
        },
    }
}

spec fn store(coords: Arc<Vec<Reg32>>) -> FlatPtxLine {
    FlatPtxLine::Inst {
        inst: KernelInst::TmaStoreS2G {
            map_id: 17,
            desc_rd: Reg64 { id: 0 },
            src_smem: Reg32 { id: 2 },
            coords,
        },
    }
}

proof fn placed(l: &CoreLaunch, base: u64, bytes: nat)
    requires
        example(l),
    ensures
        ({
            let b = memory(base, bytes);
            &&& binding::layout(l, b)
            &&& descriptor(l, b, 17) == Some(
                Descriptor { param_id: 6, address: 1088, map: l.tensor_maps@[0] },
            )
            &&& descriptor(l, b, 6) is None
            &&& owns(b, 2, Allocation { base, bytes })
            &&& contains(l, placement(), 9, 128, 32)
            &&& !contains(l, placement(), 9, 128, 41)
            &&& covers(l, placement(), 9, 160) && covers(l, placement(), 9, 152)
        }),
{
    reveal_with_fuel(spec_find_param_rec, 3);
    reveal_with_fuel(placement::declared_bytes, 2);
    let b = memory(base, bytes);
    assert forall|i: int| 0 <= i < 2 implies crate::satisfaction::kernel_symbol(
        (#[trigger] l.params@[i]).name@,
    ) by {
        assert(i == 0 || i == 1);
    }
    assert(binding::layout(l, b));
    binding::lemma_lookup(l, b, 17, 1, 0);
    assert(placement::sizes(l) =~= seq![40nat]);
    assert(placement::admissible(l, placement()));
    placement::lemma_binding(l, placement(), 0);
}

proof fn parameter_controls(l: &CoreLaunch, ctx: ThreadContext)
    requires
        example(l),
        ctx.target_arch == l.target_arch,
{
    let b = memory(4096, 32);
    placed(l, 4096, 32);
    let init = spec_initial_state_for_counts(0, 0, 4, 1, 0, Map::empty());
    let t = binding::lemma_load_param(
        l,
        b,
        seq![cvta()],
        ctx,
        init,
        Reg64 { id: 0 },
        descriptor(l, b, 17)->Some_0,
    );
    assert(t.pc == 1 && spec_current_rd(t, Reg64 { id: 0 }) == Ok(1088int));
    assert(!binding::layout(l, Binding { offsets: seq![0nat, 0nat], ..b }));
    assert(!binding::layout(l, Binding { offsets: seq![0nat, 8nat], ..b }));
    assert(!binding::layout(l, Binding { offsets: seq![0nat, 32640nat], ..b }));
    assert(!binding::layout(l, Binding { origin: 18446744073709551488, ..b }));
    let ptr = FlatPtxLine::Inst {
        inst: KernelInst::LoadParamTensorMap { dst_rd: Reg64 { id: 0 }, param_id: 12 },
    };
    assert(binding::load_param(l, b, seq![ptr], ctx, init) is None);
}

spec fn buffer(op: &OpSpec) -> bool {
    let bs = op.domain.buffers@;
    &&& bs.len() == 3 && bs[2].dtype == Storage::Bf16
    &&& bs[2].shape@ == seq![Extent::Const { val: 2 }, Extent::Const { val: 8 }]
}

spec fn state(x: int) -> ThreadState {
    let init = spec_initial_state_for_counts(0, 0, 4, 1, 0, Map::empty());
    ThreadState {
        pc: 1,
        r: seq![Some(x), Some(0int), Some(128int), Some(160int)],
        rd: seq![Some(1088int)],
        ..init
    }
}

// Keep the signed tile coordinates and exact row arithmetic independent of
// the register-map construction and the lookup of a placed descriptor.
proof fn load_cells(q: Request)
    requires
        q.desc.map.box_dims@ == seq![8u32, 2u32],
        q.desc.map.elem_strides@ == seq![1u32, 1u32],
        q.desc.map.swizzle == SwizzleKind::Linear && q.desc.map.oob_zero,
        q.barrier == Some(160int),
        q.allocation.bytes == 32,
        q.shape == seq![2int, 8int],
        q.dtype == Storage::Bf16,
        q.x == -1,
        q.y == 0,
        q.shared == 128,
        q.allocation.base == 4096,
    ensures
        q.supported(),
        q.bytes() == 32,
{
    assert(q.rows() == 2 && q.cols() == 8 && q.height() == 2 && q.pitch() == 8);
    assert(q.supported());
    assert(q.count() == 16);
    assert(q.pitch() == 8 && q.width() == 2);
    assert(footprint::position(q, 0)[1] == -1 && footprint::position(q, 8)[1] == -1);
    assert(!inside(q.shape, footprint::position(q, 0)) && !inside(
        q.shape,
        footprint::position(q, 8),
    ));
    assert(footprint::global(q, 0) is None && footprint::global(q, 8) is None);
    footprint::lemma_element(q, 1);
    footprint::lemma_element(q, 15);
    assert(inside(q.shape, footprint::position(q, 1)));
    let last = footprint::lemma_box(q, 7, 1);
    assert(q.cols() == 8 && last == 15);
    assert(footprint::position(q, last) =~= seq![1int, 6int]);
    assert(inside(q.shape, footprint::position(q, 15)));
    assert(q.width() == 2 && q.pitch() == 8 && q.cols() == 8);
    assert(footprint::global(q, 1) is Some && footprint::global(q, 15) is Some);
    assert(1int / q.cols() == 0 && 1int % q.cols() == 1);
    assert(15int / q.cols() == 1 && 15int % q.cols() == 7);
    assert(footprint::global(q, 1) == Some(4096int));
    assert(footprint::shared(q, 15) == 158 && footprint::global(q, 15) == Some(4124int));
}

proof fn store_cells(q: Request)
    requires
        q.supported(),
        q.cols() == 8 && q.rows() == 2,
        q.shape == seq![2int, 8int],
        q.dtype == Storage::Bf16,
        q.x == 0,
        q.y == 0,
        q.allocation.base == 4096,
{
    hide(Request::supported);
    assert(q.count() == 16);
    footprint::lemma_element(q, 15);
    assert(q.pitch() == 8 && q.width() == 2);
    assert(inside(q.shape, footprint::position(q, 15)));
    assert(footprint::global(q, 15) == Some(4126int));
}

proof fn cells(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    ctx: ThreadContext,
    coords: Arc<Vec<Reg32>>,
)
    requires
        example(l),
        buffer(op),
        ctx.target_arch == l.target_arch,
        coords@ == seq![Reg32 { id: 0 }, Reg32 { id: 1 }],
{
    hide(descriptor);
    hide(placement::binding);
    hide(owns);
    let b = memory(4096, 32);
    let p = placement();
    placed(l, 4096, 32);
    let lines = seq![cvta(), load(coords, 17)];
    let init = ThreadState { pc: 0, rd: spec_uninit_ints(1), ..state(4294967295) };
    assert(buffer_shape(op, inp, 2) =~= seq![2int, 8int]);
    assert(spec_state_well_formed(init));
    let s = binding::lemma_load_param(
        l,
        b,
        lines,
        ctx,
        init,
        Reg64 { id: 0 },
        descriptor(l, b, 17)->Some_0,
    );
    assert(s.rd =~= state(4294967295).rd);
    assert(s == state(4294967295));
    let a = request(op, inp, l, b, p, lines, ctx, s);
    assert(resolve_target(l, p, s, MbarTarget::AddrReg { addr: Reg32 { id: 3 } }) == Some(160int));
    assert(in_region(l, p, 128, 32));
    let q = Request {
        desc: descriptor(l, b, 17)->Some_0,
        shape: seq![2int, 8int],
        dtype: Storage::Bf16,
        x: -1,
        y: 0,
        allocation: Allocation { base: 4096, bytes: 32 },
        shared: 128,
        barrier: Some(160int),
    };
    assert(q.desc.map == l.tensor_maps@[0]);
    load_cells(q);
    assert(q.supported());
    assert(q.bytes() == 32);
    assert(owns(b, 2, q.allocation));
    assert(b.buffers.dom().contains(2) && b.buffers[2] == q.allocation);
    assert(spec_current_r(s, coords@[0]) == Ok(4294967295int));
    assert(spec_current_r(s, coords@[1]) == Ok(0int));
    assert(spec_current_r(s, Reg32 { id: 2 }) == Ok(128int));
    assert(spec_current_rd(s, Reg64 { id: 0 }) == Ok(q.desc.address));
    assert(a == Some(q));
    assert(!(Request { shape: seq![0int, 8int], ..q }).supported());
    assert(!(Request { shape: seq![2int, 7int], ..q }).supported());
    assert(!(Request { shape: seq![2int, 4294967297int], ..q }).supported());
    let strict = Descriptor { map: CoreTensorMapDecl { oob_zero: false, ..q.desc.map }, ..q.desc };
    assert(!(Request { desc: strict, ..q }).supported());
    let out = seq![cvta(), store(coords)];
    assert(request(op, inp, l, b, p, out, ctx, s) is None);
    let store = request(op, inp, l, b, p, out, ctx, state(0));
    assert(store is Some && store->Some_0.barrier is None);
    store_cells(store->Some_0);
}

proof fn rank_one(m: CoreTensorMapDecl)
    requires
        m.box_dims@ == seq![4u32],
        m.elem_strides@ == seq![1u32],
        m.swizzle == SwizzleKind::Linear,
{
    let q = Request {
        desc: Descriptor { param_id: 6, address: 1088, map: m },
        shape: seq![8int],
        dtype: Storage::F32,
        x: 4,
        y: 0,
        allocation: Allocation { base: 4096, bytes: 32 },
        shared: 128,
        barrier: None,
    };
    assert(q.supported());
    footprint::lemma_element(q, 3);
    assert(q.bytes() == 16 && footprint::global(q, 3) == Some(4124int));
    assert(!(Request { x: 5, ..q }).supported());
    assert(!(Request { dtype: Storage::U32, ..q }).supported());
    let swizzled = Descriptor {
        map: CoreTensorMapDecl { swizzle: SwizzleKind::Xor128B, ..m },
        ..q.desc
    };
    assert(!(Request { desc: swizzled, ..q }).supported());
}

proof fn rejected(
    op: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    ctx: ThreadContext,
    coords: Arc<Vec<Reg32>>,
)
    requires
        example(l),
        buffer(op),
        ctx.target_arch == l.target_arch,
        coords@ == seq![Reg32 { id: 0 }, Reg32 { id: 1 }],
{
    hide(descriptor);
    hide(placement::binding);
    hide(owns);
    let b = memory(4096, 32);
    let p = placement();
    let s = state(0);
    placed(l, 4096, 32);
    assert(buffer_shape(op, inp, 2) =~= seq![2int, 8int]);
    let lines = seq![cvta(), load(coords, 17)];
    assert(spec_state_well_formed(s));
    assert(resolve_target(l, p, s, MbarTarget::AddrReg { addr: Reg32 { id: 3 } }) == Some(160int));
    assert(in_region(l, p, 128, 32));
    assert(request(op, inp, l, b, p, lines, ctx, s) is Some);
    assert(request(op, inp, l, b, p, seq![cvta(), load(coords, 6)], ctx, s) is None);
    assert(request(op, inp, l, b, p, lines, ctx, spec_set_rd(s, 0, 4096)) is None);
    assert(request(op, inp, l, b, p, lines, ctx, spec_set_r(s, 3, 152)) is None);
    assert(request(op, inp, l, b, p, lines, ctx, spec_set_r(s, 2, 144)) is None);
    placed(l, 4097, 32);
    placed(l, 4096, 31);
    placed(l, 18446744073709551600, 32);
    assert(request(op, inp, l, memory(4097, 32), p, lines, ctx, s) is None);
    assert(request(op, inp, l, memory(4096, 31), p, lines, ctx, s) is None);
    assert(request(op, inp, l, memory(18446744073709551600, 32), p, lines, ctx, s) is None);
}

} // verus!
