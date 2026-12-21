//! Construct a disjoint byte image for every legal mixed-type input.
//! This layout only witnesses realizability. Execution is quantified over
//! every binding, regardless of the chosen base addresses.
use super::parameters::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_eval::*;
use crate::tiled::tail_gemm::grid::*;
use vstd::arithmetic::power2::*;
use vstd::set_lib::*;

verus! {

pub open spec fn fits(s: &OpSpec, inp: &InputState) -> bool {
    &&& 1 <= (inp.dims)(0) <= 128
    &&& forall|b: int|
        0 <= b < s.domain.buffers@.len() ==> {
            let sh = #[trigger] buffer_shape(s, inp, b);
            &&& 1 <= sh.len() && size(sh) <= 2097152
        }
}

spec fn base(b: int) -> int {
    (b + 1) * 8388608
}

spec fn image(s: &OpSpec, inp: &InputState) -> Map<int, int> {
    Map::new(
        set_int_range(8388608, 75497472),
        |a: int|
            {
                let b = a / 8388608 - 1;
                let d = buffer_dtype_at(s, b);
                let i = a % 8388608;
                let off = if d is Bf16 {
                    i / 2
                } else {
                    i / 4
                };
                let k = if d is Bf16 {
                    i % 2
                } else {
                    i % 4
                };
                let word = old_bits(inp, b, coord(buffer_shape(s, inp, b), off));
                spec_u32_le_bytes(word)[k] % 256
            },
    )
}

proof fn decode(d: Storage, mem: Map<int, int>, a: int, w: int)
    requires
        element::transferable(d),
        d.finite(w),
        forall|k: int|
            0 <= k < element::width(d) ==> #[trigger] mem.dom().contains(a + k) && mem[a + k]
                == spec_u32_le_bytes(w)[k] % 256,
    ensures
        spec_bytes_initialized(mem, a, element::width(d)),
        element::load(d, mem, a) == w,
{
    reveal(vstd::arithmetic::power::pow);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(pow2(16) == 65536 && pow2(32) == 4294967296) by (compute_only);
    if d is Bf16 {
        assert(0 <= w < 65536);
        assert(mem.dom().contains(a + 0) && mem.dom().contains(a + 1));
        assert(w == w % 256 + 256 * ((w / 256) % 256));
    } else {
        assert(d.bits() == 32);
        assert(0 <= w < 4294967296);
        assert(mem.dom().contains(a + 0) && mem.dom().contains(a + 1) && mem.dom().contains(a + 2)
            && mem.dom().contains(a + 3));
        assert(w == w % 256 + 256 * ((w / 256) % 256) + 65536 * ((w / 65536) % 256) + 16777216 * ((w
            / 16777216) % 256));
    }
}

proof fn initialized(s: &OpSpec, inp: &InputState, ctx: ThreadContext, b: u32, p: Shape)
    requires
        input_valid(s, inp),
        fits(s, inp),
        gen_grid::cell(s, inp, b, p),
        readable_buffer(s, b as int),
        b < 8,
        ctx.params_u64[b] as int == base(b as int),
        element::transferable(buffer_dtype_at(s, b as int)),
    ensures
        ({
            let d = buffer_dtype_at(s, b as int);
            let a = gen_grid::cell_address(s, inp, ctx, b, p);
            &&& spec_bytes_initialized(image(s, inp), a, element::width(d))
            &&& element::load(d, image(s, inp), a) == old_bits(inp, b as int, p)
        }),
{
    let d = buffer_dtype_at(s, b as int);
    let sh = buffer_shape(s, inp, b as int);
    let w = old_bits(inp, b as int, p);
    assert(buffer_input_ok(s, inp, b as int));
    assert(d.finite(w));
    lemma_horner_coord(sh, p);
    lemma_horner_eq_offset(sh, p);
    let i = offset(sh, p);
    let a = gen_grid::cell_address(s, inp, ctx, b, p);
    lemma_int_range(8388608, 75497472);
    let mem = image(s, inp);
    assert forall|k: int| 0 <= k < element::width(d) implies #[trigger] mem.dom().contains(a + k)
        && mem[a + k] == spec_u32_le_bytes(w)[k] % 256 by {
        assert((a + k) / 8388608 - 1 == b);
        let j = (a + k) % 8388608;
        if d is Bf16 {
            assert(j / 2 == i && j % 2 == k);
        } else {
            assert(j / 4 == i && j % 4 == k);
        }
    }
    decode(d, mem, a, w);
}

pub proof fn realize(s: &OpSpec, l: &CoreLaunch, inp: &InputState)
    requires
        input_valid(s, inp),
        fits(s, inp),
        signature(s, l),
        gen_grid::parameters_valid(s, l),
    ensures
        exists|c: ThreadContext, m: Map<int, int>| gen_grid::binding(s, l, inp, c, m),
{
    hide(well_formed);
    reveal(gen_grid::parameters_valid);
    reveal(gen_grid::binding);
    let n = s.domain.buffers@.len();
    let ctx = ThreadContext {
        target_arch: l.target_arch,
        coords: ThreadCoords {
            tid_x: 0,
            tid_y: 0,
            tid_z: 0,
            lane_id: 0,
            cta_x: 0,
            cta_y: 0,
            cta_z: 0,
            ncta_x: 1,
            ncta_y: 1,
            ncta_z: 1,
        },
        scalar_choices: |_: nat| 0int,
        params_u32: map![n as u32=>(inp.dims)(0) as u32],
        params_u64: Map::new(
            gen_grid::all_u32_set().filter(|b: u32| b < n),
            |b: u32| base(b as int) as u64,
        ),
    };
    assert forall|b: u32| b < n implies #[trigger] gen_grid::buffer_interval(s, l, inp, ctx, b)
        && gen_grid::buffer_end(s, inp, ctx, b) <= base(b + 1) by {
        let d = buffer_dtype_at(s, b as int);
        assert(l.params@[b as int].kind is Ptr);
        assert(element::transferable(d));
        assert(buffer_input_ok(s, inp, b as int));
        assert(ctx.params_u64[b] as int == base(b as int));
        assert(size(buffer_shape(s, inp, b as int)) <= 2097152);
        if d is Bf16 {
            assert(element::width(d) == 2);
        } else {
            assert(element::width(d) == 4);
        }
    }
    assert forall|b: u32, p: Shape| #[trigger]
        gen_grid::cell(s, inp, b, p) && readable_buffer(s, b as int) implies {
        let d = buffer_dtype_at(s, b as int);
        let a = gen_grid::cell_address(s, inp, ctx, b, p);
        &&& spec_bytes_initialized(image(s, inp), a, element::width(d))
        &&& element::load(d, image(s, inp), a) == old_bits(inp, b as int, p)
    } by {
        assert(gen_grid::buffer_interval(s, l, inp, ctx, b));
        initialized(s, inp, ctx, b, p);
    }
    lemma_int_range(8388608, 75497472);
    let mem = image(s, inp);
    assert(spec_mem_well_formed(mem));
    assert(gen_grid::binding(s, l, inp, ctx, mem));
}

} // verus!
