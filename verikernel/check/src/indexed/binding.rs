//! Physical realizability for mixed U32, BF16 and F32 tensors. The witness
//! placement is used only for existence. Execution accepts arbitrary bindings.
use super::*;
use crate::model_proofs::effects_ownership::element::*;
use crate::model_proofs::operational_events::*;
use verimath_check::verigraph::lemmas::*;
use vstd::arithmetic::power2::*;
use vstd::set_lib::*;

verus! {

pub proof fn coordinates(sh: Shape, p: Shape)
    requires
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh),
        coord(sh, offset(sh, p)) == p,
    decreases sh.len(),
{
    if sh.len() == 0 {
        assert(coord(sh, 0) =~= p);
    } else {
        let tail = sh.skip(1);
        assert(inside(tail, p.skip(1)));
        assert(positive(tail)) by {
            assert forall|i: int| 0 <= i < tail.len() implies #[trigger] tail[i] > 0 by {
                assert(0 <= p[i + 1] < sh[i + 1]);
            }
        }
        coordinates(tail, p.skip(1));
        lemma_coord_cons(sh[0], tail, p[0], offset(tail, p.skip(1)));
        assert(seq![sh[0]] + tail =~= sh);
        assert(seq![p[0]] + p.skip(1) =~= p);
    }
}

pub proof fn readback(d: Storage, mem: Map<int, int>, a: int, word: int)
    requires
        element::transferable(d),
        d.finite(word),
        forall|k: int|
            a <= k < a + element::width(d) ==> #[trigger] mem.dom().contains(k) && mem[k]
                == element::bytes(d, word)[k - a],
    ensures
        spec_bytes_initialized(mem, a, element::width(d)),
        element::load(d, mem, a) == word,
{
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(16) == 65536 && pow2(32) == 4294967296) by (compute_only);
    if d is Bf16 {
        lemma_readback(d, mem, a, word);
    } else {
        assert(d.bits() == 32);
        assert(element::bytes(d, word) == element::bytes(Storage::F32, word));
        lemma_readback(Storage::F32, mem, a, word);
    }
}

pub open spec fn layout(s: &OpSpec, l: &CoreLaunch, inp: &InputState, c: ThreadContext) -> bool {
    &&& forall|b: u32|
        b < s.domain.buffers@.len() ==> #[trigger] g::buffer_interval(s, l, inp, c, b)
    &&& forall|a: u32, b: u32|
        #![trigger c.params_u64[a],c.params_u64[b]]
        a < s.domain.buffers@.len() && b < s.domain.buffers@.len() && a != b ==> g::buffer_end(
            s,
            inp,
            c,
            a,
        ) <= c.params_u64[b] as int || g::buffer_end(s, inp, c, b) <= c.params_u64[a] as int
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Location {
    pub b: u32,
    pub p: Shape,
}

impl Location {
    pub open spec fn at(self, s: &OpSpec, inp: &InputState, c: ThreadContext) -> int {
        g::cell_address(s, inp, c, self.b, self.p)
    }

    pub open spec fn width(self, s: &OpSpec) -> nat {
        element::width(buffer_dtype_at(s, self.b as int))
    }

    pub open spec fn owns(self, s: &OpSpec, inp: &InputState, c: ThreadContext, a: int) -> bool {
        &&& g::cell(s, inp, self.b, self.p)
        &&& self.at(s, inp, c) <= a < self.at(s, inp, c) + self.width(s)
    }
}

pub proof fn bounds(s: &OpSpec, l: &CoreLaunch, inp: &InputState, c: ThreadContext, x: Location)
    requires
        layout(s, l, inp, c),
        g::cell(s, inp, x.b, x.p),
    ensures
        0 < x.width(s),
        c.params_u64[x.b] as int <= x.at(s, inp, c),
        x.at(s, inp, c) + x.width(s) <= g::buffer_end(s, inp, c, x.b) <= 18446744073709551616,
        x.at(s, inp, c) % x.width(s) as int == 0,
{
    assert(g::buffer_interval(s, l, inp, c, x.b));
    coordinates(buffer_shape(s, inp, x.b as int), x.p);
    if buffer_dtype_at(s, x.b as int) is Bf16 {
        assert(x.width(s) == 2);
        assert(c.params_u64[x.b] as int % 2 == 0);
        assert(x.at(s, inp, c) % 2 == 0);
    } else {
        assert(x.width(s) == 4);
        assert(c.params_u64[x.b] as int % 4 == 0);
        assert(x.at(s, inp, c) % 4 == 0);
    }
}

/// Two overlapping whole cells must have the same buffer and coordinates.
pub proof fn disjoint(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    c: ThreadContext,
    x: Location,
    y: Location,
)
    requires
        layout(s, l, inp, c),
        g::cell(s, inp, x.b, x.p),
        g::cell(s, inp, y.b, y.p),
        x.at(s, inp, c) < y.at(s, inp, c) + y.width(s),
        y.at(s, inp, c) < x.at(s, inp, c) + x.width(s),
    ensures
        x == y,
{
    bounds(s, l, inp, c, x);
    bounds(s, l, inp, c, y);
    assert(x.b == y.b);
    let sh = buffer_shape(s, inp, x.b as int);
    coordinates(sh, x.p);
    coordinates(sh, y.p);
    assert(g::buffer_interval(s, l, inp, c, x.b));
    if buffer_dtype_at(s, x.b as int) is Bf16 {
        assert(x.width(s) == 2);
        assert(offset(sh, x.p) == offset(sh, y.p));
    } else {
        assert(x.width(s) == 4);
        assert(offset(sh, x.p) == offset(sh, y.p));
    }
}

spec fn initial_byte(s: &OpSpec, inp: &InputState, c: ThreadContext, a: int) -> int {
    let x = choose|x: Location| x.owns(s, inp, c, a);
    let w = old_bits(inp, x.b as int, x.p);
    spec_u32_le_bytes(w)[a - x.at(s, inp, c)] % 256
}

proof fn input_memory(s: &OpSpec, l: &CoreLaunch, inp: &InputState, c: ThreadContext) -> (mem: Map<
    int,
    int,
>)
    requires
        input_valid(s, inp),
        layout(s, l, inp, c),
    ensures
        spec_mem_well_formed(mem),
        forall|b: u32, p: Shape| #[trigger]
            g::cell(s, inp, b, p) && readable_buffer(s, b as int) ==> {
                let d = buffer_dtype_at(s, b as int);
                let a = g::cell_address(s, inp, c, b, p);
                &&& spec_bytes_initialized(mem, a, element::width(d))
                &&& element::load(d, mem, a) == old_bits(inp, b as int, p)
            },
{
    hide(well_formed);
    hide(buffer_shape);
    lemma_int_range(0, 18446744073709551616);
    let mem = Map::new(set_int_range(0, 18446744073709551616), |a: int| initial_byte(s, inp, c, a));
    assert(spec_mem_well_formed(mem));
    assert forall|b: u32, p: Shape| #[trigger]
        g::cell(s, inp, b, p) && readable_buffer(s, b as int) implies {
        let d = buffer_dtype_at(s, b as int);
        let a = g::cell_address(s, inp, c, b, p);
        &&& spec_bytes_initialized(mem, a, element::width(d))
        &&& element::load(d, mem, a) == old_bits(inp, b as int, p)
    } by {
        let x = Location { b, p };
        bounds(s, l, inp, c, x);
        assert(g::buffer_interval(s, l, inp, c, b));
        assert(buffer_input_ok(s, inp, b as int));
        let d = buffer_dtype_at(s, b as int);
        let a = x.at(s, inp, c);
        let w = old_bits(inp, b as int, p);
        assert(w == ((inp.tensors)(b).at)(p));
        assert(d.finite(w));
        lemma_u32_le_bytes_shape(w);
        assert forall|k: int| a <= k < a + element::width(d) implies #[trigger] mem.dom().contains(
            k,
        ) && mem[k] == element::bytes(d, w)[k - a] by {
            assert(x.owns(s, inp, c, k));
            let y = choose|y: Location| y.owns(s, inp, c, k);
            disjoint(s, l, inp, c, x, y);
            assert(0 <= spec_u32_le_bytes(w)[k - a] < 256);
        }
        readback(d, mem, a, w);
    }
    mem
}

pub open spec fn fits(s: &OpSpec, inp: &InputState) -> bool {
    &&& 1 <= (inp.dims)(0) <= u32::MAX
    &&& forall|i: int|
        0 <= i < s.domain.buffers@.len() ==> size(#[trigger] buffer_shape(s, inp, i)) <= 4294967296
}

pub proof fn realize(s: &OpSpec, l: &CoreLaunch, inp: &InputState)
    requires
        input_valid(s, inp),
        launch::parameters(s, l),
        fits(s, inp),
    ensures
        exists|c: ThreadContext, mem: Map<int, int>| g::binding(s, l, inp, c, mem),
{
    hide(well_formed);
    hide(buffer_shape);
    reveal(g::binding);
    let n = s.domain.buffers@.len();
    let c = ThreadContext {
        target_arch: l.target_arch,
        coords: g::thread_coords(l, inp, 0),
        scalar_choices: |_: nat| 0int,
        params_u32: Map::empty().insert(n as u32, (inp.dims)(0) as u32),
        params_u64: Map::new(
            g::all_u32_set().filter(|b: u32| b < n),
            |b: u32| (4096 + 17179869184 * b) as u64,
        ),
    };
    assert forall|b: u32| b < n implies #[trigger] g::buffer_interval(s, l, inp, c, b) by {
        assert(l.params@[b as int].kind is Ptr);
        assert(buffer_input_ok(s, inp, b as int));
        assert(size(buffer_shape(s, inp, b as int)) <= 4294967296);
        assert(c.params_u64[b] == 4096 + 17179869184 * b);
        let d = buffer_dtype_at(s, b as int);
        assert(element::transferable(d));
        assert(positive(buffer_shape(s, inp, b as int)));
        if d is Bf16 {
            assert(c.params_u64[b] as int % 2 == 0);
        } else {
            assert(c.params_u64[b] as int % 4 == 0);
        }
        assert(!g::buffer_uses_tma(l, b));
        assert(g::buffer_end(s, inp, c, b) <= 18446744073709551616);
    }
    assert forall|a: u32, b: u32|
        #![trigger c.params_u64[a],c.params_u64[b]]
        a < n && b < n && a != b implies g::buffer_end(s, inp, c, a) <= c.params_u64[b] as int
        || g::buffer_end(s, inp, c, b) <= c.params_u64[a] as int by {
        assert(size(buffer_shape(s, inp, a as int)) <= 4294967296);
        assert(size(buffer_shape(s, inp, b as int)) <= 4294967296);
    }
    let mem = input_memory(s, l, inp, c);
    assert(g::binding(s, l, inp, c, mem));
}

} // verus!
