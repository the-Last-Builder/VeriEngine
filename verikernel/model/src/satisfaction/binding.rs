//! Physical realization of disjoint F32 buffers, independent of execution.
use super::*;
use crate::launch::{CoreParamDecl, TargetArch};
use vstd::set_lib::*;

verus! {

// Initialize exactly the readable intervals. Disjointness makes the owner
// unique, independent of declaration order, spacing and buffer lengths.
spec fn supplies_byte(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32, a: int) -> bool {
    &&& b < s.domain.buffers@.len()
    &&& readable_buffer(s, b as int)
    &&& ctx.params_u64[b] as int <= a < f32_end(s, inp, ctx, b)
}

spec fn f32_interval(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32) -> bool {
    &&& ctx.params_u64.dom().contains(b)
    &&& s.domain.buffers@[b as int].dtype == Storage::F32
    &&& buffer_shape(s, inp, b as int).len() == 1
    &&& f32_end(s, inp, ctx, b) <= 18446744073709551616
}

proof fn lemma_input_image(s: &OpSpec, inp: &InputState, ctx: ThreadContext) -> (mem: Map<int, int>)
    requires
        input_valid(s, inp),
        forall|b: u32| b < s.domain.buffers@.len() ==> f32_interval(s, inp, ctx, b),
        forall|a: u32, b: u32|
            #![trigger ctx.params_u64[a], ctx.params_u64[b]]
            a < s.domain.buffers@.len() && b < s.domain.buffers@.len() && a != b ==> f32_end(
                s,
                inp,
                ctx,
                a,
            ) <= ctx.params_u64[b] as int || f32_end(s, inp, ctx, b) <= ctx.params_u64[a] as int,
    ensures
        spec_mem_well_formed(mem),
        forall|a: int| #[trigger]
            mem.dom().contains(a) ==> exists|b: u32| supplies_byte(s, inp, ctx, b, a),
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) && readable_buffer(s, b as int) ==> {
                let addr = f32_address(ctx, b, p);
                &&& spec_bytes_initialized(mem, addr, 4)
                &&& spec_load_u32_le(mem, addr) == old_bits(inp, b as int, p)
            },
{
    hide(well_formed);
    hide(constraints_hold);
    hide(buffer_shape);
    hide(spec_load_u32_le);
    lemma_int_range(0, 18446744073709551616);
    let mem = Map::new(
        set_int_range(0, 18446744073709551616).filter(
            |a: int| exists|b: u32| supplies_byte(s, inp, ctx, b, a),
        ),
        |a: int|
            {
                let b = choose|b: u32| supplies_byte(s, inp, ctx, b, a);
                let offset = a - ctx.params_u64[b] as int;
                let word = old_bits(inp, b as int, seq![offset / 4]);
                spec_u32_le_bytes(word)[offset % 4]
            },
    );
    assert forall|a: int| #[trigger] mem.dom().contains(a) implies 0 <= a < 18446744073709551616
        && 0 <= mem[a] < 256 by {
        let b = choose|b: u32| supplies_byte(s, inp, ctx, b, a);
        let byte = (a - ctx.params_u64[b] as int) % 4;
        assert(byte == 0 || byte == 1 || byte == 2 || byte == 3);
    }
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && readable_buffer(s, b as int) implies {
        let addr = f32_address(ctx, b, p);
        &&& spec_bytes_initialized(mem, addr, 4)
        &&& spec_load_u32_le(mem, addr) == old_bits(inp, b as int, p)
    } by {
        let addr = f32_address(ctx, b, p);
        let word = old_bits(inp, b as int, p);
        assert(f32_interval(s, inp, ctx, b));
        assert(0 <= p[0] < buffer_shape(s, inp, b as int)[0]);
        assert(p =~= seq![p[0]]);
        assert(s.domain.buffers@[b as int].dtype == Storage::F32);
        assert(buffer_input_ok(s, inp, b as int));
        assert(word == ((inp.tensors)(b).at)(p));
        assert(Storage::F32.finite(word));
        lemma2_to64();
        assert forall|a: int|
            #![trigger mem.dom().contains(a)]
            #![trigger mem[a]]
            addr <= a < addr + 4 implies mem.dom().contains(a) && mem[a] == spec_u32_le_bytes(
            word,
        )[a - addr] by {
            assert(supplies_byte(s, inp, ctx, b, a));
            let c = choose|c: u32| supplies_byte(s, inp, ctx, c, a);
            assert(c == b);
            let offset = a - ctx.params_u64[b] as int;
            assert(offset / 4 == p[0] && offset % 4 == a - addr);
        }
        // An identical store leaves the image unchanged. Read back raw
        // bits, not decoded values, to preserve even the sign of zero.
        assert(spec_store_u32_le(mem, addr, word) =~= mem);
        lemma_u32_store_readback(mem, addr, word);
    }
    mem
}

/// Realize every buffer in its own 2^34-byte slot. This is a witness only:
/// the execution obligation still ranges over every admissible layout.
pub proof fn lemma_f32_buffers_binding(s: &OpSpec, l: &CoreLaunch, inp: &InputState)
    requires
        f32_launch_valid(s, l),
        input_valid(s, inp),
        forall|i: int|
            0 <= i < s.domain.buffers@.len() ==> {
                let sh = #[trigger] buffer_shape(s, inp, i);
                &&& sh.len() == 1
                &&& 1 <= sh[0] <= 4294967296
            },
    ensures
        exists|ctx: ThreadContext, mem: Map<int, int>| kernel_binding(s, l, inp, ctx, mem),
{
    hide(input_valid);
    hide(buffer_shape);
    hide(spec_load_u32_le);
    let count = l.params@.len();
    assert(count <= 4095);
    u32::range_properties(0, count as u32);
    let ctx = ThreadContext {
        target_arch: l.target_arch,
        coords: single_thread_coords(),
        scalar_choices: |_: nat| 0int,
        params_u32: Map::empty(),
        params_u64: Map::new(Set::range(0u32, count as u32), |b: u32| (4 + 17179869184 * b) as u64),
    };
    // Even a full-length buffer ends at the next slot's base. The ABI
    // parameter bound leaves room for the nonzero offset on the last slot.
    assert forall|b: u32| b < count implies {
        &&& #[trigger] ctx.params_u64[b] as int == 4 + 17179869184 * b
        &&& f32_end(s, inp, ctx, b) <= 4 + 17179869184 * (b + 1)
    } by {
        assert(1 <= buffer_shape(s, inp, b as int)[0] <= 4294967296);
        assert(4 + 17179869184 * b <= u64::MAX);
    }
    assert forall|b: u32| b < count implies f32_interval(s, inp, ctx, b) by {
        assert(l.params@[b as int].param_id == b);
        assert(ctx.params_u64[b] as int == 4 + 17179869184 * b);
    }
    let mem = lemma_input_image(s, inp, ctx);
    assert(kernel_binding(s, l, inp, ctx, mem));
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
    hide(input_valid);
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
    assert(params[input as int].param_id == input);
    assert(params[output as int].param_id == output);
    let mem = lemma_input_image(s, inp, ctx);
    assert forall|a: int|
        split <= a < f32_end(s, inp, ctx, output) implies !#[trigger] mem.dom().contains(a) by {
        if mem.dom().contains(a) {
            let b = choose|b: u32| supplies_byte(s, inp, ctx, b, a);
            assert(b == input);
        }
    }
    assert(f32_binding(s, inp, params, ctx, mem));
    (ctx, mem)
}

} // verus!
