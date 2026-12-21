//! Verified proof lemmas for `effects::element::ownership::image` declarative specifications.
use crate::model_proofs::effects_ownership::ownership::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::interference::*;
use verikernel_model::effects::element::ownership::image::*;
use verikernel_model::effects::element::ownership::*;
use verikernel_model::effects::element::*;
use verikernel_model::effects::*;
use verikernel_model::global_effects::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::launch::CoreParamKind;
use verikernel_model::launch::TargetArch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::binding::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Compare dynamic identities, even for equal data and repeated static sites.
pub proof fn lemma_store_unique(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    traces: Seq<Seq<MemoryEvent>>,
    t: int,
    i: int,
    u: int,
    j: int,
)
    requires
        store_coverage(s, inp, ctx, grid_events(traces)),
        occurrence(traces, t, i),
        occurrence(traces, u, j),
        traces[t][i].is_write,
        traces[u][j].is_write,
        traces[t][i].addr == traces[u][j].addr,
    ensures
        t == u && i == j,
{
    lemma_grid_index(traces, t, i);
    lemma_grid_index(traces, u, j);
    assert(grid_index(traces, t, i) == grid_index(traces, u, j));
}

// Keep quotient reasoning independent of the history and its byte quantifiers.
// Zero-extension gives the same low two digits for a halfword.
pub(crate) proof fn lemma_digits(a: int, b: int, c: int, d: int)
    requires
        0 <= a < 256,
        0 <= b < 256,
        0 <= c < 256,
        0 <= d < 256,
    ensures
        ({
            let word = a + 256 * b + 65536 * c + 16777216 * d;
            &&& 0 <= word < 4294967296
            &&& spec_u32_le_bytes(word) == seq![a, b, c, d]
        }),
{
    let high = c + 256 * d;
    let tail = b + 256 * high;
    let word = a + 256 * tail;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(word, 256, tail, a);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(tail, 256, high, b);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(high, 256, d, c);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(word, 65536, high, a + 256 * b);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        word,
        16777216,
        d,
        a + 256 * b + 65536 * c,
    );
}

/// The payload comes from a valid event, not a supplied source word. Recover
/// its exact encoding, including the sign bit, without assuming finiteness.
pub(crate) proof fn lemma_payload(d: Storage, after: Map<int, int>, e: MemoryEvent)
    requires
        supported(d),
        valid_event_data(e),
        e.width == width(d),
        forall|a: int|
            e.addr <= a < e.addr + e.width ==> #[trigger] after.dom().contains(a) && after[a]
                == e.bytes[a - e.addr],
    ensures
        spec_bytes_initialized(after, e.addr, width(d)),
        0 <= load(d, after, e.addr) < (if d is Bf16 {
            65536int
        } else {
            4294967296int
        }),
        bytes(d, load(d, after, e.addr)) == e.bytes,
{
    let a = e.addr;
    let word = load(d, after, a);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(after.dom().contains(a) && after.dom().contains(a + 1));
    assert(0 <= e.bytes[0] < 256 && 0 <= e.bytes[1] < 256);
    if d is Bf16 {
        lemma_digits(e.bytes[0], e.bytes[1], 0, 0);
        assert(word == e.bytes[0] + 256 * e.bytes[1]);
    } else {
        assert(d is F32);
        assert(after.dom().contains(a + 2) && after.dom().contains(a + 3));
        assert(0 <= e.bytes[2] < 256 && 0 <= e.bytes[3] < 256);
        lemma_digits(e.bytes[0], e.bytes[1], e.bytes[2], e.bytes[3]);
        assert(word == e.bytes[0] + 256 * e.bytes[1] + 65536 * e.bytes[2] + 16777216 * e.bytes[3]);
    }
    assert(bytes(d, word) =~= e.bytes) by {
        assert forall|j: int| 0 <= j < e.width implies #[trigger] bytes(d, word)[j]
            == e.bytes[j] by {
            assert(j == 0 || j == 1 || j == 2 || j == 3);
        }
    }
}

/// Return the one physical occurrence supplying the whole cell. Any local
/// latest store used to select an ideal override must agree on both indices.
pub proof fn lemma_writer(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    b: u32,
    p: Shape,
) -> (writer: (int, int))
    requires
        binding(s, inp, params, ctx, before),
        accesses_allowed(s, inp, ctx, grid_events(traces)),
        store_coverage(s, inp, ctx, grid_events(traces)),
        grid_completion(before, after, traces),
        f32_cell(s, inp, b, p),
        !protected_location(s, b as int, p),
    ensures
        ({
            let (t, i) = writer;
            let e = traces[t][i];
            let d = buffer_dtype_at(s, b as int);
            let addr = at(s, ctx, b, p);
            &&& occurrence(traces, t, i) && e.is_write && event_at(s, inp, ctx, e, b, p)
            &&& write_indices(s, inp, ctx, grid_events(traces), b, p)
                == set![grid_index(traces, t, i)]
            &&& forall|a: int|
                #![trigger latest_store(traces, t, i, a)]
                #![trigger after.dom().contains(a)]
                #![trigger after[a]]
                addr <= a < addr + width(d) ==> {
                    &&& latest_store(traces, t, i, a)
                    &&& after.dom().contains(a) && after[a] == e.bytes[a - addr]
                    &&& forall|u: int, j: int|
                        occurrence(traces, u, j) && writes_byte(#[trigger] traces[u][j], a) ==> u
                            == t && j == i
                }
            &&& supported(d) && spec_bytes_initialized(after, addr, width(d))
            &&& 0 <= load(d, after, addr) < (if d is Bf16 {
                65536int
            } else {
                4294967296int
            })
            &&& bytes(d, load(d, after, addr)) == e.bytes
        }),
{
    hide(binding);
    hide(accesses_allowed);
    hide(store_coverage);
    hide(write_indices);
    hide(load);
    hide(bytes);
    let events = grid_events(traces);
    let indices = write_indices(s, inp, ctx, events, b, p);
    lemma_cell_bounds(s, inp, params, ctx, before, b, p);
    lemma_write_count(s, inp, params, ctx, before, events, b, p);
    lemma_write_index(s, inp, ctx, events, b, p);
    let k = choose|k: int| #[trigger] indices.contains(k) && indices == set![k];
    lemma_grid_origin(traces, k);
    let (t, i) = grid_origin(traces, k);
    let e = traces[t][i];
    assert(e.is_write && event_at(s, inp, ctx, e, b, p));
    assert forall|a: int|
        #![trigger latest_store(traces, t, i, a)]
        #![trigger after.dom().contains(a)]
        #![trigger after[a]]
        e.addr <= a < e.addr + e.width implies {
        &&& latest_store(traces, t, i, a)
        &&& after.dom().contains(a) && after[a] == e.bytes[a - e.addr]
        &&& forall|u: int, j: int|
            occurrence(traces, u, j) && writes_byte(#[trigger] traces[u][j], a) ==> u == t && j == i
    } by {
        lemma_byte_writes(s, inp, params, ctx, before, events, b, p, a);
        assert forall|u: int, j: int|
            occurrence(traces, u, j) && writes_byte(#[trigger] traces[u][j], a) implies u == t && j
            == i by {
            lemma_grid_index(traces, u, j);
            assert(indices.contains(grid_index(traces, u, j)));
            assert(grid_index(traces, u, j) == k);
        }
        assert(latest_store(traces, t, i, a));
        assert(thread_writes_byte(traces, t, a));
        assert(grid_byte_effect(before, after, traces, a));
    }
    lemma_payload(buffer_dtype_at(s, b as int), after, e);
    (t, i)
}

/// Permission alone frames every byte outside writable cells, including
/// holes in a sparse image. Coverage is not needed for this direction.
pub proof fn lemma_frame(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    a: int,
)
    requires
        accesses_allowed(s, inp, ctx, grid_events(traces)),
        grid_completion(before, after, traces),
        forall|b: u32, p: Shape| #[trigger]
            owns_byte(s, inp, ctx, b, p, a) ==> protected_location(s, b as int, p),
    ensures
        !(exists|t: int| thread_writes_byte(traces, t, a)),
        byte_unchanged(before, after, a),
{
    let events = grid_events(traces);
    lemma_grid_byte(traces, a);
    assert forall|k: int| 0 <= k < events.len() implies !writes_byte(#[trigger] events[k], a) by {
        let (b, p) = choose|b: u32, p: Shape| permitted_at(s, inp, ctx, events[k], b, p);
        if writes_byte(events[k], a) {
            assert(owns_byte(s, inp, ctx, b, p, a));
        }
    }
    assert(grid_byte_effect(before, after, traces, a));
}

pub(crate) proof fn lemma_cell_frame(
    d: Storage,
    before: Map<int, int>,
    after: Map<int, int>,
    addr: int,
)
    requires
        supported(d),
        spec_bytes_initialized(before, addr, width(d)),
        forall|a: int| addr <= a < addr + width(d) ==> #[trigger] byte_unchanged(before, after, a),
    ensures
        spec_bytes_initialized(after, addr, width(d)),
        load(d, after, addr) == load(d, before, addr),
{
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(before, after, addr));
    assert(byte_unchanged(before, after, addr + 1));
    if d is F32 {
        assert(byte_unchanged(before, after, addr + 2));
        assert(byte_unchanged(before, after, addr + 3));
    }
}

pub proof fn lemma_protected(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    b: u32,
    p: Shape,
)
    requires
        binding(s, inp, params, ctx, before),
        accesses_allowed(s, inp, ctx, grid_events(traces)),
        grid_completion(before, after, traces),
        f32_cell(s, inp, b, p),
        protected_location(s, b as int, p),
    ensures
        ({
            let d = buffer_dtype_at(s, b as int);
            let addr = at(s, ctx, b, p);
            &&& forall|a: int|
                addr <= a < addr + width(d) ==> #[trigger] byte_unchanged(before, after, a)
            &&& forall|a: int, t: int|
                addr <= a < addr + width(d) ==> !#[trigger] thread_writes_byte(traces, t, a)
            &&& supported(d) && spec_bytes_initialized(after, addr, width(d))
            &&& load(d, after, addr) == old_bits(inp, b as int, p)
            &&& write_indices(s, inp, ctx, grid_events(traces), b, p) == Set::<int>::empty()
        }),
{
    hide(domain_assumptions);
    hide(domain_well_formed);
    hide(math_well_formed);
    hide(numerics_well_formed);
    hide(load);
    hide(spec_bytes_initialized);
    hide(grid_completion);
    hide(accesses_allowed);
    hide(write_indices);
    lemma_cell_bounds(s, inp, params, ctx, before, b, p);
    let d = buffer_dtype_at(s, b as int);
    let addr = at(s, ctx, b, p);
    assert(readable_buffer(s, b as int));
    lemma_byte_writes(s, inp, params, ctx, before, grid_events(traces), b, p, addr);
    assert forall|a: int| addr <= a < addr + width(d) implies #[trigger] byte_unchanged(
        before,
        after,
        a,
    ) && !(exists|t: int| thread_writes_byte(traces, t, a)) by {
        assert forall|c: u32, q: Shape| #[trigger]
            owns_byte(s, inp, ctx, c, q, a) implies protected_location(s, c as int, q) by {
            lemma_unique_owner(s, inp, params, ctx, before, b, p, c, q, a);
        }
        lemma_frame(s, inp, ctx, before, after, traces, a);
    }
    assert forall|a: int, t: int|
        addr <= a < addr + width(d) implies !#[trigger] thread_writes_byte(traces, t, a) by {
        assert(byte_unchanged(before, after, a));
    }
    lemma_cell_frame(d, before, after, addr);
}

proof fn lemma_effects_satisfied_from_cells(s: &OpSpec, inp: &InputState, ex: Execution)
    requires
        s.effects.access@.len() == s.domain.buffers@.len(),
        forall|b: u32, p: Shape|
            #![trigger f32_cell(s, inp, b, p)]
            #![trigger (ex.writes)(b, p)]
            f32_cell(s, inp, b, p) ==> if protected_location(s, b as int, p) {
                (ex.writes)(b, p) == 0 && (ex.bits)(b, p) == old_bits(inp, b as int, p)
            } else {
                (ex.writes)(b, p) == 1
            },
        forall|b: u32, p: Shape|
            #![trigger (ex.writes)(b, p)]
            !f32_cell(s, inp, b, p) ==> (ex.writes)(b, p) == 0,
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
                        Some(verimath_model::opspec::Access::In) => w == 0nat && (ex.bits)(
                            bi,
                            coords,
                        ) == old_bits(inp, bi as int, coords),
                        Some(verimath_model::opspec::Access::Out) => {
                            if null_slot_protected_at(s, bi as int) && coords.len() > 0 && coords[0]
                                == 0 {
                                w == 0nat
                            } else {
                                w == 1nat
                            }
                        },
                        Some(verimath_model::opspec::Access::InOut) => {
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
            assert(f32_cell(s, inp, bi, coords));
            assert(access_at(s, bi as int) is Some);
        } else {
            assert(!f32_cell(s, inp, bi, coords));
        }
    }
}

pub proof fn lemma_effects(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    acc_dtype: Storage,
)
    requires
        binding(s, inp, params, ctx, before),
        accesses_allowed(s, inp, ctx, grid_events(traces)),
        store_coverage(s, inp, ctx, grid_events(traces)),
        grid_completion(before, after, traces),
    ensures
        spec_mem_well_formed(after),
        effects_satisfied(s, inp, &observation(s, inp, ctx, after, traces, acc_dtype)),
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) ==> spec_bytes_initialized(
                after,
                at(s, ctx, b, p),
                width(buffer_dtype_at(s, b as int)),
            ),
{
    hide(domain_assumptions);
    hide(domain_well_formed);
    hide(math_well_formed);
    hide(numerics_well_formed);
    hide(load);
    hide(bytes);
    hide(spec_bytes_initialized);
    hide(grid_completion);
    hide(accesses_allowed);
    hide(store_coverage);
    hide(write_indices);
    lemma_grid_memory(before, after, traces);
    let ex = observation(s, inp, ctx, after, traces, acc_dtype);
    assert forall|b: u32, p: Shape|
        #![trigger f32_cell(s, inp, b, p)]
        #![trigger (ex.writes)(b, p)]
        f32_cell(s, inp, b, p) implies {
        &&& spec_bytes_initialized(after, at(s, ctx, b, p), width(buffer_dtype_at(s, b as int)))
        &&& if protected_location(s, b as int, p) {
            (ex.writes)(b, p) == 0 && (ex.bits)(b, p) == old_bits(inp, b as int, p)
        } else {
            (ex.writes)(b, p) == 1
        }
    } by {
        if protected_location(s, b as int, p) {
            lemma_protected(s, inp, params, ctx, before, after, traces, b, p);
        } else {
            lemma_writer(s, inp, params, ctx, before, after, traces, b, p);
        }
    }
    assert forall|b: u32, p: Shape| #![trigger (ex.writes)(b, p)] !f32_cell(s, inp, b, p) implies (
    ex.writes)(b, p) == 0 by {
        lemma_write_count(s, inp, params, ctx, before, grid_events(traces), b, p);
    }
    lemma_effects_satisfied_from_cells(s, inp, ex);
}

} // verus!
