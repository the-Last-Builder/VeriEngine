//! Recover the raw source pairs from the original input image. A sparse
//! output need not own any initialized byte. OOB zero fill reads no input.
use super::*;
use crate::effects;
use crate::satisfaction::grouped::barrier::transaction::tile::{footprint, payload::halves};

verus! {

proof fn pair(mem: Map<int, int>, a: int, w: int)
    requires
        spec_mem_well_formed(mem),
        spec_bytes_initialized(mem, a, 2),
        spec_load_u16_le(mem, a) == w,
    ensures
        mem.get(a) == Some(element::bytes(Storage::Bf16, w)[0]),
        mem.get(a + 1) == Some(element::bytes(Storage::Bf16, w)[1]),
{
    reveal_with_fuel(spec_bytes_initialized, 3);
    assert(mem.dom().contains(a) && mem.dom().contains(a + 1));
    assert(w == mem[a] + 256 * mem[a + 1]);
    assert(w % 256 == mem[a] && w / 256 == mem[a + 1]);
}

pub proof fn lemma_source(
    s: &OpSpec,
    inp: &InputState,
    l: &CoreLaunch,
    b: Binding,
    p: Placement,
    ctx: ThreadContext,
    mem: Map<int, int>,
    lines: Seq<FlatPtxLine>,
    t: ThreadState,
    q: Request,
)
    requires
        bound(s, inp, l, b, ctx, mem),
        request(s, inp, l, b, p, lines, ctx, t) == Some(q),
        q.dtype == Storage::Bf16 && q.barrier is Some && readable_buffer(
            s,
            q.desc.map.buf_id as int,
        ),
    ensures
        q.allocation.base == ctx.params_u64[q.desc.map.buf_id],
        q.shape.len() == 1 && halves::initialized(q, inp, mem),
{
    hide(input_valid);
    hide(readable_buffer);
    hide(request);
    hide(layout);
    hide(descriptor);
    hide(Request::supported);
    hide(buffer_shape);
    hide(old_bits);
    hide(spec_bytes_initialized);
    hide(element::bytes);
    lemma_request(s, inp, l, b, p, lines, ctx, t, q);
    let i = q.desc.map.buf_id;
    span(s, inp, l, b, ctx, mem, i);
    assert(q.allocation == b.buffers[i]);
    assert(buffer_dtype_at(s, i as int) == Storage::Bf16);
    assert forall|j: int|
        0 <= j < q.count() && inside(q.shape, #[trigger] footprint::position(q, j)) implies {
        let pos = footprint::position(q, j);
        let a = q.allocation.base + 2 * offset(q.shape, pos);
        let bytes = element::bytes(Storage::Bf16, old_bits(inp, i as int, pos));
        &&& mem.get(a) == Some(bytes[0]) && mem.get(a + 1) == Some(bytes[1])
    } by {
        let pos = footprint::position(q, j);
        assert(effects::f32_cell(s, inp, i, pos));
        let a = element::at(s, ctx, i, pos);
        assert(offset(q.shape, pos) == pos[0]) by {
            reveal_with_fuel(offset, 2);
            assert(q.shape.skip(1).len() == 0);
        }
        pair(mem, a, old_bits(inp, i as int, pos));
    }
}

} // verus!
