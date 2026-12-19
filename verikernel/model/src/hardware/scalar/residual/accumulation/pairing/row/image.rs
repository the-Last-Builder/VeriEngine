//! Transport the post-store policy to one completed grid cell. The occurrence
//! is supplied by the trace consumer; coverage decides which writer survived.
use super::*;
use crate::{effects, global_effects, interference, satisfaction};
use verimath_model::opspec::semantics;
use vstd::arithmetic::power2;

verus! {

// Readback is a left inverse of the payload encoding only on words of the
// declared width. Prefix finiteness supplies that bound, including for -0.
proof fn lemma_payload(d: Storage, bits: int, after: Map<int, int>, addr: int)
    requires
        element::supported(d),
        d.finite(bits),
        forall|a: int|
            addr <= a < addr + element::width(d) ==> #[trigger] after.dom().contains(a) && after[a]
                == element::bytes(d, bits)[a - addr],
    ensures
        element::load(d, after, addr) == bits,
{
    reveal(vstd::arithmetic::power::pow);
    assert(power2::pow2(16) == 65536 && power2::pow2(32) == 4294967296) by (compute);
    element::lemma_readback(d, after, addr, bits);
}

/// The store in `cell::lemma_cell` supplies every byte, not just a value
/// equal to a later writer's. No policy is asserted for holes or protected cells.
pub proof fn lemma_cell(
    r: Run,
    e: weighted::Environment,
    out: Output,
    k: nat,
    tail: Tail,
    p: Pair,
    traces: Seq<Seq<MemoryEvent>>,
    t: int,
    i: int,
    after: Map<int, int>,
    acc_dtype: Storage,
)
    requires
        r.bound(e),
        out.declared(e),
        tail.committed(r, k, p, out.address(r, e)),
        semantics::output_value_ok(
            &e.op,
            &e.input,
            &satisfaction::unit_observation(&e.op, &e.input, r.lines, r.ctx, r.init, k + 3),
            out.cell.buf as int,
            e.coords,
            &out.root,
        ),
        interference::occurrence(traces, t, i),
        r.event(k + 2) == Some(traces[t][i]),
        ownership::accesses_allowed(&e.op, &e.input, r.ctx, interference::grid_events(traces)),
        ownership::store_coverage(&e.op, &e.input, r.ctx, interference::grid_events(traces)),
        global_effects::grid_completion(r.init.mem, after, traces),
    ensures
        ({
            let b = out.cell.buf;
            let addr = out.address(r, e);
            let d = out.dtype(e);
            let ev = traces[t][i];
            let x = ownership::image::observation(&e.op, &e.input, r.ctx, after, traces, acc_dtype);
            &&& ev.is_write && ev.addr == addr && ev.width == element::width(d)
            &&& tail.dtype() == d && (ev.width == 2 || ev.width == 4)
            &&& ownership::permitted_at(&e.op, &e.input, r.ctx, ev, b, e.coords)
            &&& forall|a: int|
                #![trigger global_effects::latest_store(traces, t, i, a)]
                #![trigger after[a]]
                addr <= a < addr + ev.width ==> {
                    &&& global_effects::latest_store(traces, t, i, a)
                    &&& after.dom().contains(a) && after[a] == ev.bytes[a - addr]
                    &&& forall|u: int, j: int|
                        interference::occurrence(traces, u, j) && effects::writes_byte(
                            #[trigger] traces[u][j],
                            a,
                        ) ==> u == t && j == i
                }
            &&& (x.bits)(b, e.coords) == element::load(d, r.before(k + 3).mem, addr)
            &&& semantics::output_value_ok(&e.op, &e.input, &x, b as int, e.coords, &out.root)
        }),
{
    hide(ownership::binding);
    hide(ownership::accesses_allowed);
    hide(ownership::store_coverage);
    hide(global_effects::grid_completion);
    hide(global_effects::latest_store);
    hide(effects::f32_cell);
    hide(Run::event);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_step);
    hide(element::bytes);
    hide(element::load);
    hide(expr::eval_node);
    hide(semantics::resolved_policy);
    hide(Storage::finite);
    let b = out.cell.buf;
    let addr = out.address(r, e);
    let d = out.dtype(e);
    let (u, j) = ownership::image::lemma_writer(
        &e.op,
        &e.input,
        r.params,
        r.ctx,
        r.init.mem,
        after,
        traces,
        b,
        e.coords,
    );
    ownership::image::lemma_store_unique(&e.op, &e.input, r.ctx, traces, t, i, u, j);
    assert(tail.dtype() == d);
    let bits = element::load(d, r.before(k + 3).mem, addr);
    assert(traces[t][i].bytes == element::bytes(d, bits));
    assert(d.finite(bits));
    lemma_payload(d, bits, after, addr);
}

} // verus!
