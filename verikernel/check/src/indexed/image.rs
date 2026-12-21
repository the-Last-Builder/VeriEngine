//! Recover complete cells from a grid completion, including byte-for-byte
//! preservation on every unselected coordinate of an in-place update.
use super::coverage::*;
use super::*;

verus! {

proof fn overrides(h: Grid, r: Traces, words: Map<int, Cut>, x: Location)
    requires
        r.valid(h),
        r.supplied(words),
        h.valid(x),
    ensures
        words.get(h.addr(x)) == if h.writable(x) {
            r.values[(h.owner)(x.p)].words.get(h.addr(x))
        } else {
            None
        },
{
    let a = h.addr(x);
    binding::bounds(&h.s, &h.l, &h.inp, h.c(), x);
    if words.dom().contains(a) {
        let z = words[a];
        assert(words.contains_pair(a, z));
        let t = choose|t: int| 0 <= t < r.values.len() && r.values[t].words.contains_pair(a, z);
        assert(h.lane(t, r.ev[t], r.values[t]));
        assert(r.values[t].words.dom().contains(a));
        let i = choose|i: int|
            0 <= i < r.ev[t].len() && #[trigger] r.ev[t][i].is_write && r.ev[t][i].addr == a;
        let y = permit(h, t, r.ev[t][i]);
        binding::bounds(&h.s, &h.l, &h.inp, h.c(), y);
        writer(h, r, x, t, i);
    } else if h.writable(x) {
        if x.b != h.out() {
            assert(access_at(&h.s, x.b as int) == Some(Access::In));
        }
        let t = (h.owner)(x.p);
        assert(h.output(x.p));
        if r.values[t].words.dom().contains(a) {
            let z = r.values[t].words[a];
            assert(r.values[t].words.contains_pair(a, z));
            assert(words.contains_pair(a, z));
        }
    }
}

proof fn protected(h: Grid, r: Traces, after: Map<int, int>, x: Location)
    requires
        r.valid(h),
        grid_completion(h.mem, after, r.ev),
        h.valid(x),
        !h.writable(x),
    ensures
        spec_bytes_initialized(after, h.addr(x), x.width(&h.s)),
        element::load(buffer_dtype_at(&h.s, x.b as int), after, h.addr(x)) == h.old(x),
        forall|k: int|
            h.addr(x) <= k < h.addr(x) + x.width(&h.s) ==> #[trigger] byte_unchanged(
                h.mem,
                after,
                k,
            ),
{
    let a = h.addr(x);
    if x.b != h.out() {
        assert(access_at(&h.s, x.b as int) == Some(Access::In));
    }
    input(h, x);
    assert forall|k: int| a <= k < a + x.width(&h.s) implies #[trigger] byte_unchanged(
        h.mem,
        after,
        k,
    ) by {
        assert(grid_byte_effect(h.mem, after, r.ev, k));
        assert forall|t: int| !#[trigger] thread_writes_byte(r.ev, t, k) by {
            if thread_writes_byte(r.ev, t, k) {
                let i = choose|i: int| occurrence(r.ev, t, i) && writes_byte(r.ev[t][i], k);
                writer(h, r, x, t, i);
            }
        }
    }
    binding::bounds(&h.s, &h.l, &h.inp, h.c(), x);
    assert(g::buffer_interval(&h.s, &h.l, &h.inp, h.c(), x.b));
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(h.mem, after, a));
    assert(byte_unchanged(h.mem, after, a + 1));
    if !(buffer_dtype_at(&h.s, x.b as int) is Bf16) {
        assert(byte_unchanged(h.mem, after, a + 2));
        assert(byte_unchanged(h.mem, after, a + 3));
    }
}

proof fn written(h: Grid, r: Traces, after: Map<int, int>, words: Map<int, Cut>, p: Shape)
    requires
        r.valid(h),
        grid_completion(h.mem, after, r.ev),
        r.supplied(words),
        h.output(p),
    ensures
        ({
            let x = h.pos(p);
            let a = h.addr(x);
            &&& spec_bytes_initialized(after, a, x.width(&h.s))
            &&& correct(&h.s, &h.inp, p, element::load(h.dtype(), after, a), words.get(a))
            &&& (h.keep)(p) ==> forall|k: int|
                a <= k < a + x.width(&h.s) ==> #[trigger] byte_unchanged(h.mem, after, k)
        }),
{
    let t = (h.owner)(p);
    let (i, w) = contribution(h, r, p);
    let e = r.ev[t][i];
    let x = h.pos(p);
    let a = h.addr(x);
    overrides(h, r, words, x);
    assert forall|k: int| a <= k < a + x.width(&h.s) implies #[trigger] after.dom().contains(k)
        && after[k] == element::bytes(h.dtype(), w)[k - a] by {
        assert(grid_byte_effect(h.mem, after, r.ev, k));
        assert(writes_byte(r.ev[t][i], k));
        assert(thread_writes_byte(r.ev, t, k));
        assert forall|j: int| i < j < r.ev[t].len() implies !writes_byte(
            #[trigger] r.ev[t][j],
            k,
        ) by {
            if writes_byte(r.ev[t][j], k) {
                writer(h, r, x, t, j);
                assert(h.lane(t, r.ev[t], r.values[t]));
            }
        }
        assert(latest_store(r.ev, t, i, k));
    }
    binding::readback(h.dtype(), after, a, w);
    if (h.keep)(p) {
        assert forall|k: int| a <= k < a + x.width(&h.s) implies #[trigger] byte_unchanged(
            h.mem,
            after,
            k,
        ) by {
            assert(e.bytes[k - a] == h.mem[k]);
            assert(h.mem.dom().contains(a + (k - a)));
            assert(after.dom().contains(k));
            assert(after[k] == e.bytes[k - a]);
        }
    }
}

pub open spec fn preserved(h: Grid, after: Map<int, int>, p: Shape) -> bool {
    let x = h.pos(p);
    forall|k: int|
        h.addr(x) <= k < h.addr(x) + x.width(&h.s) ==> #[trigger] byte_unchanged(h.mem, after, k)
}

pub proof fn output(h: Grid, r: Traces, after: Map<int, int>, words: Map<int, Cut>, p: Shape)
    requires
        r.valid(h),
        grid_completion(h.mem, after, r.ev),
        r.supplied(words),
        h.valid(h.pos(p)),
    ensures
        ({
            let a = h.addr(h.pos(p));
            let w = element::load(h.dtype(), after, a);
            &&& (!h.output(p) || (h.keep)(p)) ==> preserved(h, after, p)
            &&& correct(&h.s, &h.inp, p, w, words.get(a))
            &&& ideal_cell(
                ThreadState { mem: after, ..h.init() },
                IdealValues { words, ..empty_ideal() },
                h.dtype(),
                a,
            ) == ideal_scalar(h.dtype(), w, words.get(a))
        }),
{
    let x = h.pos(p);
    if h.output(p) {
        written(h, r, after, words, p);
    } else {
        protected(h, r, after, x);
        overrides(h, r, words, x);
    }
    binding::bounds(&h.s, &h.l, &h.inp, h.c(), x);
}

proof fn satisfied(s: &OpSpec, inp: &InputState, ex: Execution)
    requires
        forall|b: int| 0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) is Some,
        forall|b: u32, p: Shape|
            #![trigger g::cell(s, inp, b, p)]
            #![trigger (ex.writes)(b, p)]
            g::cell(s, inp, b, p) ==> if protected_location(s, b as int, p) {
                (ex.writes)(b, p) == 0 && (ex.bits)(b, p) == old_bits(inp, b as int, p)
            } else {
                (ex.writes)(b, p) == 1
            },
        forall|b: u32, p: Shape|
            #![trigger (ex.writes)(b, p)]
            !g::cell(s, inp, b, p) ==> (ex.writes)(b, p) == 0,
    ensures
        effects_satisfied(s, inp, &ex),
{
    hide(buffer_shape);
    hide(inside);
    hide(null_slot_protected_at);
    hide(old_bits);
    reveal(effects_satisfied);
    assert forall|bi: u32, coords: Shape|
        #![trigger (ex.writes)(bi, coords)]
        {
            let w = (ex.writes)(bi, coords);
            if (bi as int) < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, bi as int);
                if inside(sh, coords) {
                    match access_at(s, bi as int) {
                        Some(Access::In) => w == 0nat && (ex.bits)(bi, coords) == old_bits(
                            inp,
                            bi as int,
                            coords,
                        ),
                        Some(Access::Out) => {
                            if null_slot_protected_at(s, bi as int) && coords.len() > 0 && coords[0]
                                == 0 {
                                w == 0nat
                            } else {
                                w == 1nat
                            }
                        },
                        Some(Access::InOut) => {
                            if null_slot_protected_at(s, bi as int) && coords.len() > 0 && coords[0]
                                == 0 {
                                w == 0nat && (ex.bits)(bi, coords) == old_bits(
                                    inp,
                                    bi as int,
                                    coords,
                                )
                            } else {
                                w == 1nat
                            }
                        },
                        None => false,
                    }
                } else {
                    w == 0nat
                }
            } else {
                w == 0nat
            }
        } by {
        if (bi as int) < s.domain.buffers@.len() && inside(
            buffer_shape(s, inp, bi as int),
            coords,
        ) {
            assert(g::cell(s, inp, bi, coords));
            assert(access_at(s, bi as int) is Some);
        } else {
            assert(!g::cell(s, inp, bi, coords));
        }
    }
}

pub proof fn effects(h: Grid, r: Traces, after: Map<int, int>)
    requires
        r.valid(h),
        grid_completion(h.mem, after, r.ev),
    ensures
        effects_satisfied(
            &h.s,
            &h.inp,
            &g::observation(&h.s, &h.inp, h.c(), after, r.ev, Storage::F32),
        ),
{
    let ex = g::observation(&h.s, &h.inp, h.c(), after, r.ev, Storage::F32);
    let s = &h.s;
    let inp = &h.inp;
    assert forall|b: u32, p: Shape|
        #![trigger g::cell(s,inp,b,p)]
        #![trigger (ex.writes)(b,p)]
        g::cell(s, inp, b, p) implies if protected_location(s, b as int, p) {
        (ex.writes)(b, p) == 0 && (ex.bits)(b, p) == old_bits(inp, b as int, p)
    } else {
        (ex.writes)(b, p) == 1
    } by {
        let x = Location { b, p };
        count(h, r, x);
        if !h.writable(x) {
            assert(g::buffer_interval(s, &h.l, inp, h.c(), b));
            protected(h, r, after, x);
        }
    }
    assert forall|b: u32, p: Shape| #![trigger (ex.writes)(b,p)] !g::cell(s, inp, b, p) implies (
    ex.writes)(b, p) == 0 by {
        count(h, r, Location { b, p });
    }
    satisfied(s, inp, ex);
}

} // verus!
