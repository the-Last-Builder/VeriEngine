//! Physical realization of two disjoint F32 vectors, independent of execution.
use super::*;
use verikernel_spec_model::{CoreParamDecl, TargetArch};
use vstd::set_lib::*;

verus! {

// Only the input is present. Quotient and remainder select the logical word
// and its little-endian byte, respectively, relative to the first address.
spec fn input_bytes(inp: &InputState, input: u32, n: int) -> Map<int, int> {
    Map::new(
        set_int_range(4, 4 + 4 * n),
        |a: int|
            {
                let word = old_bits(inp, input as int, seq![(a - 4) / 4]);
                spec_u32_le_bytes(word)[(a - 4) % 4]
            },
    )
}

// Re-storing the logical word changes no byte in the common image. This
// lets the machine's store/readback lemma recover the bits, not just the
// decoded value (which would lose the distinction between signed zeros).
proof fn lemma_input_word(inp: &InputState, input: u32, n: int, i: int)
    requires
        0 <= i < n,
        0 <= old_bits(inp, input as int, seq![i]) < 4294967296,
    ensures
        spec_bytes_initialized(input_bytes(inp, input, n), 4 + 4 * i, 4),
        spec_load_u32_le(input_bytes(inp, input, n), 4 + 4 * i) == old_bits(
            inp,
            input as int,
            seq![i],
        ),
{
    let mem = input_bytes(inp, input, n);
    let addr = 4 + 4 * i;
    let word = old_bits(inp, input as int, seq![i]);
    lemma_int_range(4, 4 + 4 * n);
    assert forall|a: int| addr <= a < addr + 4 implies mem.dom().contains(a) && #[trigger] mem[a]
        == spec_u32_le_bytes(word)[a - addr] by {
        assert((a - 4) / 4 == i && (a - 4) % 4 == a - addr);
    }
    assert(spec_store_u32_le(mem, addr, word) =~= mem);
    lemma_u32_store_readback(mem, addr, word);
}

/// Either declaration order is allowed. Target, coordinates and scalar
/// requests pass through unchanged. The adjacent layout and absent output
/// bytes are properties of this witness, not requirements on other bindings.
pub proof fn lemma_f32_vector_binding(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    input: u32,
    output: u32,
    n: int,
    target: TargetArch,
    coords: ThreadCoords,
    choices: spec_fn(nat) -> int,
) -> (binding: (ThreadContext, Map<int, int>))
    requires
        input_valid(s, inp),
        s.domain.scalars@.len() == 0 && s.domain.dims@.len() == 0,
        s.domain.buffers@.len() == 2 && params.len() == 2,
        forall|i: int|
            0 <= i < 2 ==> {
                let param = #[trigger] params[i];
                &&& param.param_id == i && param.kind == (CoreParamKind::Ptr { buf_id: i as u32 })
                &&& s.domain.buffers@[i].dtype == Storage::F32
            },
        input < 2 && output < 2,
        access_at(s, input as int) == Some(Access::In),
        access_at(s, output as int) == Some(Access::Out),
        1 <= n <= 4294967296,
        buffer_shape(s, inp, input as int) == seq![n],
        buffer_shape(s, inp, output as int) == seq![n],
    ensures
        ({
            let (ctx, mem) = binding;
            &&& ctx.target_arch == target && ctx.coords == coords && ctx.scalar_choices == choices
            &&& f32_binding(s, inp, params, ctx, mem)
            &&& forall|a: int|
                ctx.params_u64[output] as int <= a < f32_end(s, inp, ctx, output)
                    ==> !#[trigger] mem.dom().contains(a)
        }),
{
    hide(well_formed);
    hide(constraints_hold);
    hide(buffer_shape);
    hide(spec_load_u32_le);
    assert((input == 0 && output == 1) || (input == 1 && output == 0));
    // Adjacent half-open intervals meet at split without sharing a byte.
    // At n = 2^32 the last index still fits u32, but n and both byte
    // lengths do not. Compute in int and narrow only the proven base.
    let split = 4 + 4 * n;
    assert(0 <= n - 1 <= u32::MAX);
    assert(4 < split < split + 4 * n <= u64::MAX);
    let ctx = ThreadContext {
        target_arch: target,
        coords,
        scalar_choices: choices,
        params_u32: Map::empty(),
        params_u64: Map::empty().insert(input, 4u64).insert(output, split as u64),
    };
    assert(f32_end(s, inp, ctx, input) == ctx.params_u64[output] as int);
    assert(f32_end(s, inp, ctx, output) == split + 4 * n);
    let mem = input_bytes(inp, input, n);
    lemma_int_range(4, split);
    assert forall|a: int| #[trigger] mem.dom().contains(a) implies 0 <= a < 18446744073709551616
        && 0 <= mem[a] < 256 by {
        let byte = (a - 4) % 4;
        assert(byte == 0 || byte == 1 || byte == 2 || byte == 3);
    }
    assert(params[input as int].param_id == input);
    assert(params[output as int].param_id == output);
    assert(buffer_input_ok(s, inp, input as int));
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && readable_buffer(s, b as int) implies {
        let addr = f32_address(ctx, b, p);
        &&& spec_bytes_initialized(mem, addr, 4)
        &&& spec_load_u32_le(mem, addr) == old_bits(inp, b as int, p)
    } by {
        assert(b == input);
        assert(0 <= p[0] < n);
        assert(p =~= seq![p[0]]);
        let word = old_bits(inp, b as int, p);
        assert(word == ((inp.tensors)(b).at)(p));
        assert(Storage::F32.finite(word));
        lemma2_to64();
        lemma_input_word(inp, input, n, p[0]);
    }
    assert(f32_binding(s, inp, params, ctx, mem));
    (ctx, mem)
}

} // verus!
