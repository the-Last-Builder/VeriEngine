//! Placement controls for the typed descriptor ABI, not declaration checks
//! on a synthetic instruction stream.
use super::*;

verus! {

proof fn budget() {
    assert(area(4095, 0) == 32760 && area(4096, 0) > 32764);
    assert(area(4072, 1) == 32704);
    // Eight more pointer bytes force 64 more bytes of argument space.
    assert(area(4073, 1) == 32768);
    assert(area(1, 255) == 32704 && area(1, 256) > 32764);
}

/// Two distinct map parameters view the second of two differently sized
/// buffers. The addresses must be distinct even when the boxes coincide.
proof fn repeated(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    coords: ThreadCoords,
    choices: spec_fn(nat) -> int,
)
    requires
        declarations(s, l),
        input_valid(s, inp),
        s.domain.buffers@.len() == 2,
        buffer_shape(s, inp, 0) == seq![7int],
        buffer_dtype_at(s, 0) == Storage::F32,
        buffer_shape(s, inp, 1) == seq![9int],
        buffer_dtype_at(s, 1) == Storage::Bf16,
        l.tensor_maps@.len() == 2,
        l.tensor_maps@[0].buf_id == 1 && l.tensor_maps@[1].buf_id == 1,
{
    hide(input_valid);
    hide(buffer_shape);
    hide(cells::binding);
    hide(descriptor);
    assert forall|i: int| 0 <= i < 2 implies {
        let sh = #[trigger] buffer_shape(s, inp, i);
        &&& element::supported(buffer_dtype_at(s, i))
        &&& sh.len() == 1 && 1 <= sh[0] <= 4294967296
    } by {
        assert(i == 0 || i == 1);
    }
    assert forall|i: int| 0 <= i < 2 implies element::supported(
        #[trigger] buffer_dtype_at(s, i),
    ) by {
        assert(i == 0 || i == 1);
    }
    let (b, ctx, mem) = lemma_exists(s, inp, l, coords, choices);
    lemma_lookup(s, inp, l, b, ctx, mem, 0);
    lemma_lookup(s, inp, l, b, ctx, mem, 1);
    span(s, inp, l, b, ctx, mem, 0);
    let d = descriptor(l, b, 0)->Some_0;
    let e = descriptor(l, b, 1)->Some_0;
    assert(d.param_id == 2 && e.param_id == 3 && d.map.buf_id == e.map.buf_id == 1);
    assert(l.params@[2].kind == (CoreParamKind::TensorMap { map_id: 0 }));
    assert(l.params@[3].kind == (CoreParamKind::TensorMap { map_id: 1 }));
    assert(d.address + 128 <= e.address);
    assert(b.buffers[0].bytes == 28 && b.buffers[1].bytes == 18);
    assert(b.buffers[1].base != ctx.params_u64[0]);
    assert(!owns(b, 1, b.buffers[0]));
    assert(!declares(l, 1, (2, 1)));
    let wrong = Binding { offsets: b.offsets.update(3, b.offsets[2]), ..b };
    assert(!layout(l, wrong)) by {
        if layout(l, wrong) {
            assert(wrong.offsets[2] + 128 <= wrong.offsets[3]);
        }
    }
}

} // verus!
