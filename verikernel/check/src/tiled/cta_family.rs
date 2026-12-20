//! Operator-agnostic, arbitrary-rank terminal CTA family assembly lemma
//! reducing `general::cta_terminal_family` to per-CTA terminal read/write/ideal
//! summaries (`conflict_free`, `grid_event_data`, `cta_global_ideal_unique`,
//! `accesses_allowed`, `store_coverage`, `ideal_image_matches`, `run_obligations`).
use crate::spec_laws::interference::*;
use verikernel_model::effects::*;
use verikernel_model::effects::{self, element};
use verikernel_model::global_effects::*;
use verikernel_model::ideal;
use verikernel_model::ideal::IdealValues;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Mode, OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Decode little-endian byte sequence of width `w` (2 for BF16, 4 for F32) into an element bit code.
pub open spec fn le_bytes_to_bits(bytes: Seq<int>) -> int
    decreases bytes.len(),
{
    if bytes.len() == 0 {
        0
    } else {
        bytes[0] + 256 * le_bytes_to_bits(bytes.skip(1))
    }
}

proof fn lemma_load_matches_le_bytes(d: Storage, mem: Map<int, int>, addr: int, bytes: Seq<int>)
    requires
        d is Bf16 || d is F32,
        bytes.len() == element::width(d),
        mem.dom().contains(addr) && mem[addr] == bytes[0] && 0 <= bytes[0] < 256,
        mem.dom().contains(addr + 1) && mem[addr + 1] == bytes[1] && 0 <= bytes[1] < 256,
        d is F32 ==> (mem.dom().contains(addr + 2) && mem[addr + 2] == bytes[2] && 0 <= bytes[2]
            < 256 && mem.dom().contains(addr + 3) && mem[addr + 3] == bytes[3] && 0 <= bytes[3]
            < 256),
    ensures
        element::load(d, mem, addr) == le_bytes_to_bits(bytes),
{
    reveal_with_fuel(le_bytes_to_bits, 5);
    match d {
        Storage::Bf16 => {
            assert(element::width(d) == 2);
            assert(bytes.skip(1).len() == 1 && bytes.skip(1)[0] == bytes[1]);
            assert(bytes.skip(1).skip(1).len() == 0);
            assert(element::load(d, mem, addr) == mem[addr] + 256 * mem[addr + 1]);
            assert(le_bytes_to_bits(bytes) == bytes[0] + 256 * bytes[1]);
        },
        Storage::F32 => {
            assert(element::width(d) == 4);
            let b1 = bytes.skip(1);
            let b2 = b1.skip(1);
            let b3 = b2.skip(1);
            assert(b1[0] == bytes[1] && b2[0] == bytes[2] && b3[0] == bytes[3]);
            assert(b3.skip(1).len() == 0);
            assert(element::load(d, mem, addr) == mem[addr] + 256 * mem[addr + 1] + 65536 * mem[addr
                + 2] + 16777216 * mem[addr + 3]);
            assert(le_bytes_to_bits(bytes) == bytes[0] + 256 * (bytes[1] + 256 * (bytes[2] + 256
                * bytes[3])));
        },
        _ => {},
    }
}

proof fn lemma_merged_ideal_lookup(cta_runs: Seq<Seq<CtaState>>, c: int, a: int, val: Cut)
    requires
        cta_global_ideal_unique(cta_runs),
        0 <= c < cta_runs.len(),
        cta_runs[c].last().global_ideal.get(a) == Some(val),
    ensures
        merged_cta_global_ideal(cta_runs).dom().contains(a),
        merged_cta_global_ideal(cta_runs)[a] == val,
    decreases cta_runs.len(),
{
    let n = cta_runs.len();
    if c == n - 1 {
        assert(merged_cta_global_ideal(cta_runs) == merged_cta_global_ideal(
            cta_runs.drop_last(),
        ).union_prefer_right(cta_runs.last().last().global_ideal));
    } else {
        let pref = cta_runs.drop_last();
        assert(cta_global_ideal_unique(pref)) by {
            assert forall|c1: int, c2: int, x: int|
                0 <= c1 < pref.len() && 0 <= c2 < pref.len() && c1 != c2 implies !(
            pref[c1].last().global_ideal.dom().contains(x)
                && pref[c2].last().global_ideal.dom().contains(x)) by {
                assert(pref[c1] == cta_runs[c1] && pref[c2] == cta_runs[c2]);
            }
        }
        lemma_merged_ideal_lookup(pref, c, a, val);
        assert(!cta_runs.last().last().global_ideal.dom().contains(a)) by {
            assert(cta_runs[c].last().global_ideal.dom().contains(a));
        }
    }
}

/// Cell-span disjointness for any two distinct cells (same or different buffers) under `binding`.
pub proof fn lemma_binding_cells_disjoint(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    b1: u32,
    p1: Shape,
    b2: u32,
    p2: Shape,
)
    requires
        binding(s, l, inp, base, mem),
        cell(s, inp, b1, p1),
        cell(s, inp, b2, p2),
        b1 != b2 || p1 != p2,
    ensures
        ({
            let a1 = cell_address(s, inp, base, b1, p1);
            let w1 = element::width(buffer_dtype_at(s, b1 as int)) as int;
            let a2 = cell_address(s, inp, base, b2, p2);
            let w2 = element::width(buffer_dtype_at(s, b2 as int)) as int;
            a1 + w1 <= a2 || a2 + w2 <= a1
        }),
{
    reveal(binding);
    reveal(parameters_valid);
    assert(buffer_interval(s, l, inp, base, b1));
    assert(buffer_interval(s, l, inp, base, b2));
    assert(element::supported(s.domain.buffers@[b1 as int].dtype));
    assert(element::supported(s.domain.buffers@[b2 as int].dtype));
    let _p1 = l.params@[b1 as int];
    let _p2 = l.params@[b2 as int];
    let sh1 = buffer_shape(s, inp, b1 as int);
    let sh2 = buffer_shape(s, inp, b2 as int);
    let w1 = element::width(buffer_dtype_at(s, b1 as int)) as int;
    let w2 = element::width(buffer_dtype_at(s, b2 as int)) as int;
    let base1 = base.params_u64[b1] as int;
    let base2 = base.params_u64[b2] as int;
    let o1 = offset(sh1, p1);
    let o2 = offset(sh2, p2);
    lemma_offset_in_range(sh1, p1);
    lemma_offset_in_range(sh2, p2);
    assert(w1 == 2 || w1 == 4);
    assert(w2 == 2 || w2 == 4);
    assert(buffer_end(s, inp, base, b1) == base1 + w1 * (size(sh1) as int));
    assert(buffer_end(s, inp, base, b2) == base2 + w2 * (size(sh2) as int));
    if b1 != b2 {
        assert(buffer_end(s, inp, base, b1) <= base2 || buffer_end(s, inp, base, b2) <= base1);
        assert(base1 + (o1 + 1) * w1 <= buffer_end(s, inp, base, b1)) by (nonlinear_arith)
            requires
                0 <= o1 < size(sh1),
                w1 > 0,
                buffer_end(s, inp, base, b1) == base1 + w1 * (size(sh1) as int),
        ;
        assert(base2 + (o2 + 1) * w2 <= buffer_end(s, inp, base, b2)) by (nonlinear_arith)
            requires
                0 <= o2 < size(sh2),
                w2 > 0,
                buffer_end(s, inp, base, b2) == base2 + w2 * (size(sh2) as int),
        ;
    } else {
        if o1 == o2 {
            lemma_offset_injective(sh1, p1, p2);
            assert(false);
        }
        assert(o1 != o2);
        assert(o1 < o2 ==> base1 + o1 * w1 + w1 <= base1 + o2 * w1) by (nonlinear_arith)
            requires
                w1 > 0,
                o1 < o2 ==> o1 + 1 <= o2,
        ;
        assert(o2 < o1 ==> base1 + o2 * w1 + w1 <= base1 + o1 * w1) by (nonlinear_arith)
            requires
                w1 > 0,
                o2 < o1 ==> o2 + 1 <= o1,
        ;
    }
}

proof fn lemma_offset_in_range(sh: Shape, p: Shape)
    requires
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh) as int,
    decreases sh.len(),
{
    if sh.len() > 0 {
        let sh1 = sh.skip(1);
        let p1 = p.skip(1);
        assert(inside(sh1, p1));
        lemma_offset_in_range(sh1, p1);
        assert(0 <= p[0] * (size(sh1) as int) + offset(sh1, p1) < (sh[0] as int) * (size(
            sh1,
        ) as int)) by (nonlinear_arith)
            requires
                0 <= p[0] < sh[0],
                0 <= offset(sh1, p1) < size(sh1) as int,
        ;
    }
}

proof fn lemma_offset_injective(sh: Shape, p1: Shape, p2: Shape)
    requires
        inside(sh, p1),
        inside(sh, p2),
        offset(sh, p1) == offset(sh, p2),
    ensures
        p1 =~= p2,
    decreases sh.len(),
{
    if sh.len() > 0 {
        let sh1 = sh.skip(1);
        let q1 = p1.skip(1);
        let q2 = p2.skip(1);
        assert(inside(sh1, q1) && inside(sh1, q2));
        lemma_offset_in_range(sh1, q1);
        lemma_offset_in_range(sh1, q2);
        let s1 = size(sh1) as int;
        lemma_fundamental_div_mod_converse(offset(sh, p1), s1, p1[0], offset(sh1, q1));
        lemma_fundamental_div_mod_converse(offset(sh, p2), s1, p2[0], offset(sh1, q2));
        assert(p1[0] == p2[0] && offset(sh1, q1) == offset(sh1, q2));
        lemma_offset_injective(sh1, q1, q2);
        assert forall|j: int| 0 <= j < sh.len() implies p1[j] == p2[j] by {
            if j > 0 {
                assert(q1[j - 1] == q2[j - 1]);
            }
        }
    }
}

/// Generic single-output terminal CTA family assembly theorem: proves all six
/// terminal obligations of `general::cta_service_execution` from per-CTA summaries.
pub proof fn lemma_cta_family_to_obligations(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    cta_runs: Seq<Seq<CtaState>>,
    out_buf: u32,
    owner_of: spec_fn(Shape) -> (int, int, int),
    ideal_of: spec_fn(Shape) -> Cut,
)
    requires
        spec_valid(s),
        s.numerics.mode == Mode::ExactAlgebraic,
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == out_buf,
        (out_buf as int) < s.domain.buffers@.len(),
        s.effects.access@[out_buf as int] == Access::Out,
        !s.effects.null_slot_protected@[out_buf as int],
        forall|bid: int|
            0 <= bid < s.domain.buffers@.len() && bid != out_buf as int ==> (
            #[trigger] s.effects.access@[bid]) == Access::In,
        buffer_dtype_at(s, out_buf as int) is Bf16 || buffer_dtype_at(s, out_buf as int) is F32,
        binding(s, l, inp, base, mem),
        contexts.len() == grid_threads(l, inp) > 0,
        block_threads(l) > 0,
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64 == base.params_u64,
        cta_runs.len() == grid_ctas(l, inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> (#[trigger] cta_runs[c]).len() >= 1
                && cta_runs[c].last().events.len() == block_threads(l),
        // Every output cell has a unique owning write event `(c, lt, i)` and matching ideal Cut.
        forall|pos: Shape| #[trigger]
            inside(buffer_shape(s, inp, out_buf as int), pos) ==> {
                let (c, lt, i) = owner_of(pos);
                let d = buffer_dtype_at(s, out_buf as int);
                &&& 0 <= c < cta_runs.len()
                &&& 0 <= lt < block_threads(l) as int
                &&& 0 <= i < cta_runs[c].last().events[lt].len()
                &&& {
                    let e = cta_runs[c].last().events[lt][i];
                    let bits = le_bytes_to_bits(e.bytes);
                    let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
                    &&& e.is_write
                    &&& event_at(s, inp, base, e, out_buf, pos)
                    &&& valid_event_data(e)
                    &&& d.finite(bits)
                    &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
                    &&& match resolved_policy(s, out_buf as int) {
                        Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                        None => false,
                    }
                    &&& cta_runs[c].last().global_ideal.get(
                        cell_address(s, inp, base, out_buf, pos),
                    ) == Some(ideal_of(pos))
                    &&& quantity::agrees(ref_v, Some(ideal_of(pos)))
                }
            },
        // Every event in every CTA is either a permitted read of `bid != out_buf` or the owned write.
        forall|c: int, lt: int, i: int|
            0 <= c < cta_runs.len() && 0 <= lt < block_threads(l) as int && 0 <= i
                < cta_runs[c].last().events[lt].len() ==> {
                let e = #[trigger] cta_runs[c].last().events[lt][i];
                &&& valid_event_data(e)
                &&& if !e.is_write {
                    exists|rb: u32, rp: Shape|
                        rb != out_buf && readable_buffer(s, rb as int) && event_at(
                            s,
                            inp,
                            base,
                            e,
                            rb,
                            rp,
                        )
                } else {
                    exists|pos: Shape|
                        inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos) == (
                            c,
                            lt,
                            i,
                        ) && event_at(s, inp, base, e, out_buf, pos)
                }
            },
        // Every address in `global_ideal` of CTA `c` belongs to an output cell owned by CTA `c`.
        forall|c: int, a: int|
            0 <= c < cta_runs.len() && #[trigger] cta_runs[c].last().global_ideal.dom().contains(a)
                ==> exists|pos: Shape|
                inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos).0 == c && a
                    == cell_address(s, inp, base, out_buf, pos),
    ensures
        ({
            let traces = cta_family_traces(l, inp, cta_runs);
            let words = merged_cta_global_ideal(cta_runs);
            let init = spec_initial_state_for_program(p, mem);
            &&& conflict_free(traces)
            &&& grid_event_data(traces)
            &&& cta_global_ideal_unique(cta_runs)
            &&& (forall|t: int|
                0 <= t < traces.len() ==> accesses_allowed(
                    s,
                    inp,
                    contexts[t],
                    #[trigger] traces[t],
                ))
            &&& store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& (forall|after: Map<int, int>| #[trigger]
                grid_completion(mem, after, traces) ==> {
                    &&& ideal_image_matches(
                        s,
                        inp,
                        contexts[0],
                        ThreadState { mem: after, ..init },
                        IdealValues { words, ..ideal::empty_ideal() },
                    )
                    &&& run_obligations(
                        s,
                        inp,
                        &observation(s, inp, contexts[0], after, traces, Storage::F32),
                    )
                })
        }),
{
    let b = block_threads(l) as int;
    let traces = cta_family_traces(l, inp, cta_runs);
    let words = merged_cta_global_ideal(cta_runs);
    let flat = grid_events(traces);
    let out_sh = buffer_shape(s, inp, out_buf as int);
    let out_d = buffer_dtype_at(s, out_buf as int);

    // 1. `grid_event_data` and `accesses_allowed`.
    assert(grid_event_data(traces)) by {
        assert forall|t: int, i: int| occurrence(traces, t, i) implies valid_event_data(
            #[trigger] traces[t][i],
        ) by {
            let c = t / b;
            let lt = t % b;
            assert(0 <= c < cta_runs.len() && 0 <= lt < b) by (nonlinear_arith)
                requires
                    0 <= t < cta_runs.len() * b,
                    b > 0,
                    c == t / b,
                    lt == t % b,
            ;
            assert(traces[t][i] == cta_runs[c].last().events[lt][i]);
        }
    }
    assert forall|t: int| 0 <= t < traces.len() implies accesses_allowed(
        s,
        inp,
        contexts[t],
        #[trigger] traces[t],
    ) by {
        let c = t / b;
        let lt = t % b;
        assert(0 <= c < cta_runs.len() && 0 <= lt < b) by (nonlinear_arith)
            requires
                0 <= t < cta_runs.len() * b,
                b > 0,
                c == t / b,
                lt == t % b,
        ;
        assert forall|i: int| 0 <= i < traces[t].len() implies exists|bid: u32, pos: Shape|
            permitted_at(s, inp, contexts[t], #[trigger] traces[t][i], bid, pos) by {
            let e = traces[t][i];
            assert(e == cta_runs[c].last().events[lt][i]);
            if !e.is_write {
                let (rb, rp) = choose|rb: u32, rp: Shape|
                    rb != out_buf && readable_buffer(s, rb as int) && event_at(
                        s,
                        inp,
                        base,
                        e,
                        rb,
                        rp,
                    );
                assert(permitted_at(s, inp, contexts[t], e, rb, rp));
            } else {
                let pos = choose|pos: Shape|
                    inside(out_sh, pos) && owner_of(pos) == (c, lt, i) && event_at(
                        s,
                        inp,
                        base,
                        e,
                        out_buf,
                        pos,
                    );
                assert(permitted_at(s, inp, contexts[t], e, out_buf, pos));
            }
        }
    }

    // 2. `conflict_free`.
    assert(conflict_free(traces)) by {
        assert forall|t: int, i: int, u: int, j: int|
            occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
            #[trigger] traces[t][i],
            #[trigger] traces[u][j],
        ) by {
            let e1 = traces[t][i];
            let e2 = traces[u][j];
            if e1.is_write || e2.is_write {
                let c1 = t / b;
                let l1 = t % b;
                let c2 = u / b;
                let l2 = u % b;
                assert(0 <= c1 < cta_runs.len() && 0 <= l1 < b && 0 <= c2 < cta_runs.len() && 0
                    <= l2 < b) by (nonlinear_arith)
                    requires
                        0 <= t < cta_runs.len() * b && 0 <= u < cta_runs.len() * b && b > 0,
                        c1 == t / b && l1 == t % b && c2 == u / b && l2 == u % b,
                ;
                lemma_fundamental_div_mod(t, b);
                lemma_fundamental_div_mod(u, b);
                assert((c1, l1) != (c2, l2));
                let (b1, p1) = if e1.is_write {
                    let pos = choose|pos: Shape|
                        inside(out_sh, pos) && owner_of(pos) == (c1, l1, i) && event_at(
                            s,
                            inp,
                            base,
                            e1,
                            out_buf,
                            pos,
                        );
                    (out_buf, pos)
                } else {
                    choose|rb: u32, rp: Shape|
                        rb != out_buf && readable_buffer(s, rb as int) && event_at(
                            s,
                            inp,
                            base,
                            e1,
                            rb,
                            rp,
                        )
                };
                let (b2, p2) = if e2.is_write {
                    let pos = choose|pos: Shape|
                        inside(out_sh, pos) && owner_of(pos) == (c2, l2, j) && event_at(
                            s,
                            inp,
                            base,
                            e2,
                            out_buf,
                            pos,
                        );
                    (out_buf, pos)
                } else {
                    choose|rb: u32, rp: Shape|
                        rb != out_buf && readable_buffer(s, rb as int) && event_at(
                            s,
                            inp,
                            base,
                            e2,
                            rb,
                            rp,
                        )
                };
                assert(b1 != b2 || p1 != p2);
                lemma_binding_cells_disjoint(s, l, inp, base, mem, b1, p1, b2, p2);
            }
        }
    }

    // 3. `cta_global_ideal_unique`.
    assert(cta_global_ideal_unique(cta_runs)) by {
        assert forall|c1: int, c2: int, a: int|
            0 <= c1 < cta_runs.len() && 0 <= c2 < cta_runs.len() && c1 != c2 implies !(
        cta_runs[c1].last().global_ideal.dom().contains(a)
            && cta_runs[c2].last().global_ideal.dom().contains(a)) by {
            if cta_runs[c1].last().global_ideal.dom().contains(a)
                && cta_runs[c2].last().global_ideal.dom().contains(a) {
                let p1 = choose|pos: Shape|
                    inside(out_sh, pos) && owner_of(pos).0 == c1 && a == cell_address(
                        s,
                        inp,
                        base,
                        out_buf,
                        pos,
                    );
                let p2 = choose|pos: Shape|
                    inside(out_sh, pos) && owner_of(pos).0 == c2 && a == cell_address(
                        s,
                        inp,
                        base,
                        out_buf,
                        pos,
                    );
                assert(p1 != p2);
                lemma_binding_cells_disjoint(s, l, inp, base, mem, out_buf, p1, out_buf, p2);
                assert(false);
            }
        }
    }

    // 4. `store_coverage`.
    assert(store_coverage(s, inp, contexts[0], flat)) by {
        assert forall|bid: u32, pos: Shape| #[trigger]
            cell(s, inp, bid, pos) && !protected_location(s, bid as int, pos) implies exists|k: int|

            0 <= k < flat.len() && #[trigger] flat[k].is_write && event_at(
                s,
                inp,
                contexts[0],
                flat[k],
                bid,
                pos,
            ) by {
            assert(bid == out_buf);
            let (c, lt, i) = owner_of(pos);
            let t = c * b + lt;
            assert(0 <= t < traces.len()) by (nonlinear_arith)
                requires
                    0 <= c < cta_runs.len() && 0 <= lt < b && traces.len() == cta_runs.len() * b,
                    t == c * b + lt,
            ;
            lemma_fundamental_div_mod_converse(t, b, c, lt);
            assert(traces[t][i] == cta_runs[c].last().events[lt][i]);
            let k = grid_index(traces, t, i);
            lemma_grid_index(traces, t, i);
            assert(flat[k] == traces[t][i]);
        }
        assert forall|k1: int, k2: int|
            0 <= k1 < k2 < flat.len() && #[trigger] flat[k1].is_write
                && #[trigger] flat[k2].is_write implies flat[k1].addr != flat[k2].addr by {
            lemma_grid_origin(traces, k1);
            lemma_grid_origin(traces, k2);
            let (t1, i1) = grid_origin(traces, k1);
            let (t2, i2) = grid_origin(traces, k2);
            assert((t1, i1) != (t2, i2)) by {
                if t1 == t2 && i1 == i2 {
                    lemma_grid_index(traces, t1, i1);
                    assert(k1 == k2);
                }
            }
            let c1 = t1 / b;
            let l1 = t1 % b;
            let c2 = t2 / b;
            let l2 = t2 % b;
            assert(0 <= c1 < cta_runs.len() && 0 <= l1 < b && 0 <= c2 < cta_runs.len() && 0 <= l2
                < b) by (nonlinear_arith)
                requires
                    0 <= t1 < cta_runs.len() * b && 0 <= t2 < cta_runs.len() * b && b > 0,
                    c1 == t1 / b && l1 == t1 % b && c2 == t2 / b && l2 == t2 % b,
            ;
            lemma_fundamental_div_mod(t1, b);
            lemma_fundamental_div_mod(t2, b);
            assert((c1, l1, i1) != (c2, l2, i2));
            let p1 = choose|pos: Shape|
                inside(out_sh, pos) && owner_of(pos) == (c1, l1, i1) && event_at(
                    s,
                    inp,
                    base,
                    flat[k1],
                    out_buf,
                    pos,
                );
            let p2 = choose|pos: Shape|
                inside(out_sh, pos) && owner_of(pos) == (c2, l2, i2) && event_at(
                    s,
                    inp,
                    base,
                    flat[k2],
                    out_buf,
                    pos,
                );
            assert(p1 != p2);
            lemma_binding_cells_disjoint(s, l, inp, base, mem, out_buf, p1, out_buf, p2);
        }
    }

    // 5. `ideal_image_matches` & `run_obligations` for every `grid_completion(mem, after, traces)`.
    let init = spec_initial_state_for_program(p, mem);
    assert forall|after: Map<int, int>| #[trigger] grid_completion(mem, after, traces) implies {
        &&& ideal_image_matches(
            s,
            inp,
            contexts[0],
            ThreadState { mem: after, ..init },
            IdealValues { words, ..ideal::empty_ideal() },
        )
        &&& run_obligations(s, inp, &observation(s, inp, contexts[0], after, traces, Storage::F32))
    } by {
        lemma_cta_family_completion_obligations(
            s,
            p,
            l,
            inp,
            base,
            contexts,
            mem,
            cta_runs,
            out_buf,
            owner_of,
            ideal_of,
            after,
        );
    }
}

proof fn lemma_cta_family_completion_obligations(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    cta_runs: Seq<Seq<CtaState>>,
    out_buf: u32,
    owner_of: spec_fn(Shape) -> (int, int, int),
    ideal_of: spec_fn(Shape) -> Cut,
    after: Map<int, int>,
)
    requires
        spec_valid(s),
        s.numerics.mode == Mode::ExactAlgebraic,
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == out_buf,
        (out_buf as int) < s.domain.buffers@.len(),
        s.effects.access@[out_buf as int] == Access::Out,
        !s.effects.null_slot_protected@[out_buf as int],
        forall|bid: int|
            0 <= bid < s.domain.buffers@.len() && bid != out_buf as int ==> (
            #[trigger] s.effects.access@[bid]) == Access::In,
        buffer_dtype_at(s, out_buf as int) is Bf16 || buffer_dtype_at(s, out_buf as int) is F32,
        binding(s, l, inp, base, mem),
        contexts.len() == grid_threads(l, inp) > 0,
        block_threads(l) > 0,
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64 == base.params_u64,
        cta_runs.len() == grid_ctas(l, inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> (#[trigger] cta_runs[c]).len() >= 1
                && cta_runs[c].last().events.len() == block_threads(l),
        cta_global_ideal_unique(cta_runs),
        store_coverage(s, inp, contexts[0], grid_events(cta_family_traces(l, inp, cta_runs))),
        grid_completion(mem, after, cta_family_traces(l, inp, cta_runs)),
        forall|pos: Shape| #[trigger]
            inside(buffer_shape(s, inp, out_buf as int), pos) ==> {
                let (c, lt, i) = owner_of(pos);
                let d = buffer_dtype_at(s, out_buf as int);
                &&& 0 <= c < cta_runs.len()
                &&& 0 <= lt < block_threads(l) as int
                &&& 0 <= i < cta_runs[c].last().events[lt].len()
                &&& {
                    let e = cta_runs[c].last().events[lt][i];
                    let bits = le_bytes_to_bits(e.bytes);
                    let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
                    &&& e.is_write
                    &&& event_at(s, inp, base, e, out_buf, pos)
                    &&& valid_event_data(e)
                    &&& d.finite(bits)
                    &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
                    &&& match resolved_policy(s, out_buf as int) {
                        Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                        None => false,
                    }
                    &&& cta_runs[c].last().global_ideal.get(
                        cell_address(s, inp, base, out_buf, pos),
                    ) == Some(ideal_of(pos))
                    &&& quantity::agrees(ref_v, Some(ideal_of(pos)))
                }
            },
        forall|c: int, lt: int, i: int|
            0 <= c < cta_runs.len() && 0 <= lt < block_threads(l) as int && 0 <= i
                < cta_runs[c].last().events[lt].len() ==> {
                let e = #[trigger] cta_runs[c].last().events[lt][i];
                &&& valid_event_data(e)
                &&& if !e.is_write {
                    exists|rb: u32, rp: Shape|
                        rb != out_buf && readable_buffer(s, rb as int) && event_at(
                            s,
                            inp,
                            base,
                            e,
                            rb,
                            rp,
                        )
                } else {
                    exists|pos: Shape|
                        inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos) == (
                            c,
                            lt,
                            i,
                        ) && event_at(s, inp, base, e, out_buf, pos)
                }
            },
    ensures
        ({
            let traces = cta_family_traces(l, inp, cta_runs);
            let words = merged_cta_global_ideal(cta_runs);
            let init = spec_initial_state_for_program(p, mem);
            &&& ideal_image_matches(
                s,
                inp,
                contexts[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..ideal::empty_ideal() },
            )
            &&& run_obligations(
                s,
                inp,
                &observation(s, inp, contexts[0], after, traces, Storage::F32),
            )
        }),
{
    let b = block_threads(l) as int;
    let traces = cta_family_traces(l, inp, cta_runs);
    let words = merged_cta_global_ideal(cta_runs);
    let flat = grid_events(traces);
    let out_sh = buffer_shape(s, inp, out_buf as int);
    let out_d = buffer_dtype_at(s, out_buf as int);
    let init = spec_initial_state_for_program(p, mem);
    {
        let obs = observation(s, inp, contexts[0], after, traces, Storage::F32);
        let st_after = ThreadState { mem: after, ..init };
        let iv_after = IdealValues { words, ..ideal::empty_ideal() };
        reveal(binding);
        reveal(parameters_valid);
        let _p_out = l.params@[out_buf as int];
        assert(contexts[0].params_u64.dom().contains(out_buf));

        // First prove exact final bytes and `element::load` on every output cell `pos`.
        assert forall|pos: Shape| #[trigger] inside(out_sh, pos) implies {
            let (c, lt, i) = owner_of(pos);
            let e = cta_runs[c].last().events[lt][i];
            let ga = cell_address(s, inp, base, out_buf, pos);
            let wd = element::width(out_d);
            &&& ga % (wd as int) == 0
            &&& spec_bytes_initialized(after, ga, wd)
            &&& element::load(out_d, after, ga) == le_bytes_to_bits(e.bytes)
        } by {
            lemma_cta_family_output_cell(
                s,
                l,
                inp,
                base,
                mem,
                cta_runs,
                out_buf,
                owner_of,
                after,
                pos,
            );
        }

        // Ideal image matches on `out_buf`.
        assert forall|pos: Shape| #[trigger] inside(out_sh, pos) implies {
            let reference = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
            &&& reference_value_defined(out_d, reference)
            &&& quantity::agrees(
                reference,
                ideal::ideal_cell(
                    st_after,
                    iv_after,
                    out_d,
                    cell_address(s, inp, contexts[0], out_buf, pos),
                ),
            )
        } by {
            let (c, _, _) = owner_of(pos);
            let ga = cell_address(s, inp, base, out_buf, pos);
            lemma_merged_ideal_lookup(cta_runs, c, ga, ideal_of(pos));
            assert(iv_after.words.get(ga) == Some(ideal_of(pos)));
            assert(ideal::ideal_cell(st_after, iv_after, out_d, ga) == Some(ideal_of(pos)));
        }
        assert(ideal_image_matches(s, inp, contexts[0], st_after, iv_after));

        // Effects & numeric obligations.
        lemma_cta_family_effects(
            s,
            l,
            inp,
            base,
            contexts,
            mem,
            cta_runs,
            out_buf,
            owner_of,
            after,
        );
        assert(acc_dtype_satisfied(s, &obs));
        assert(outputs_numeric_satisfied(s, inp, &obs)) by {
            assert forall|pos: Shape| inside(out_sh, pos) implies output_value_ok(
                s,
                inp,
                &obs,
                out_buf as int,
                pos,
                &s.math.outputs@[0].body,
            ) by {
                let (c, lt, i) = owner_of(pos);
                let e = cta_runs[c].last().events[lt][i];
                let ga = cell_address(s, inp, base, out_buf, pos);
                assert(element::load(out_d, after, ga) == le_bytes_to_bits(e.bytes));
                assert((obs.bits)(out_buf, pos) == le_bytes_to_bits(e.bytes));
            }
        }
    }
}

proof fn lemma_cta_family_effects(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    cta_runs: Seq<Seq<CtaState>>,
    out_buf: u32,
    owner_of: spec_fn(Shape) -> (int, int, int),
    after: Map<int, int>,
)
    requires
        spec_valid(s),
        s.math.outputs@.len() == 1 && s.math.outputs@[0].target == out_buf,
        (out_buf as int) < s.domain.buffers@.len(),
        s.effects.access@[out_buf as int] == Access::Out,
        !s.effects.null_slot_protected@[out_buf as int],
        forall|bid: int|
            0 <= bid < s.domain.buffers@.len() && bid != out_buf as int ==> (
            #[trigger] s.effects.access@[bid]) == Access::In,
        binding(s, l, inp, base, mem),
        contexts.len() == grid_threads(l, inp) > 0,
        block_threads(l) > 0,
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64 == base.params_u64,
        cta_runs.len() == grid_ctas(l, inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> (#[trigger] cta_runs[c]).len() >= 1
                && cta_runs[c].last().events.len() == block_threads(l),
        store_coverage(s, inp, contexts[0], grid_events(cta_family_traces(l, inp, cta_runs))),
        grid_completion(mem, after, cta_family_traces(l, inp, cta_runs)),
        forall|pos: Shape| #[trigger]
            inside(buffer_shape(s, inp, out_buf as int), pos) ==> {
                let (c, lt, i) = owner_of(pos);
                &&& 0 <= c < cta_runs.len()
                &&& 0 <= lt < block_threads(l) as int
                &&& 0 <= i < cta_runs[c].last().events[lt].len()
                &&& cta_runs[c].last().events[lt][i].is_write
                &&& event_at(s, inp, base, cta_runs[c].last().events[lt][i], out_buf, pos)
            },
        forall|c: int, lt: int, i: int|
            0 <= c < cta_runs.len() && 0 <= lt < block_threads(l) as int && 0 <= i
                < cta_runs[c].last().events[lt].len() ==> {
                let e = #[trigger] cta_runs[c].last().events[lt][i];
                e.is_write ==> exists|pos: Shape|
                    inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos) == (c, lt, i)
                        && event_at(s, inp, base, e, out_buf, pos)
            },
    ensures
        effects_satisfied(
            s,
            inp,
            &observation(
                s,
                inp,
                contexts[0],
                after,
                cta_family_traces(l, inp, cta_runs),
                Storage::F32,
            ),
        ),
{
    let b = block_threads(l) as int;
    let traces = cta_family_traces(l, inp, cta_runs);
    let flat = grid_events(traces);
    let out_sh = buffer_shape(s, inp, out_buf as int);
    let obs = observation(s, inp, contexts[0], after, traces, Storage::F32);
    reveal(binding);
    assert(effects_satisfied(s, inp, &obs)) by {
        assert forall|bi: u32, pos: Shape|
            #![trigger (obs.writes)(bi, pos)]
            {
                let w = (obs.writes)(bi, pos);
                if (bi as int) < s.domain.buffers@.len() {
                    let sh = buffer_shape(s, inp, bi as int);
                    if inside(sh, pos) {
                        match access_at(s, bi as int) {
                            Some(Access::In) => w == 0nat && (obs.bits)(bi, pos) == old_bits(
                                inp,
                                bi as int,
                                pos,
                            ),
                            Some(Access::Out) => if null_slot_protected_at(s, bi as int)
                                && pos.len() > 0 && pos[0] == 0 {
                                w == 0nat
                            } else {
                                w == 1nat
                            },
                            Some(Access::InOut) => if null_slot_protected_at(s, bi as int)
                                && pos.len() > 0 && pos[0] == 0 {
                                w == 0nat && (obs.bits)(bi, pos) == old_bits(inp, bi as int, pos)
                            } else {
                                w == 1nat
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
            assert(!null_slot_protected_at(s, out_buf as int));
            let ws = write_indices(s, inp, contexts[0], flat, bi, pos);
            if (bi as int) < s.domain.buffers@.len() && inside(buffer_shape(s, inp, bi as int), pos)
                && bi == out_buf {
                let (c, lt, i) = owner_of(pos);
                let t = c * b + lt;
                assert(0 <= t < traces.len()) by (nonlinear_arith)
                    requires
                        0 <= c < cta_runs.len() && 0 <= lt < b && traces.len() == cta_runs.len()
                            * b,
                        t == c * b + lt,
                ;
                lemma_fundamental_div_mod_converse(t, b, c, lt);
                let k0 = grid_index(traces, t, i);
                lemma_grid_index(traces, t, i);
                assert(ws.contains(k0));
                assert forall|k: int| ws.contains(k) implies k == k0 by {
                    if k != k0 {
                        assert(flat[k].is_write && flat[k0].is_write);
                        assert(flat[k].addr == flat[k0].addr);
                        if k < k0 {
                            assert(false);
                        } else {
                            assert(false);
                        }
                    }
                }
                assert(ws =~= set![k0]);
                assert(ws.len() == 1nat);
            } else {
                assert forall|k: int| !ws.contains(k) by {
                    if ws.contains(k) {
                        assert(event_at(s, inp, contexts[0], flat[k], bi, pos));
                        assert(cell(s, inp, bi, pos));
                        lemma_grid_origin(traces, k);
                        let (t, i) = grid_origin(traces, k);
                        let c = t / b;
                        let lt = t % b;
                        assert(0 <= c < cta_runs.len() && 0 <= lt < b) by (nonlinear_arith)
                            requires
                                0 <= t < cta_runs.len() * b && b > 0,
                                c == t / b && lt == t % b,
                        ;
                        let p_w = choose|pos2: Shape|
                            inside(out_sh, pos2) && owner_of(pos2) == (c, lt, i) && event_at(
                                s,
                                inp,
                                base,
                                flat[k],
                                out_buf,
                                pos2,
                            );
                        lemma_binding_cells_disjoint(s, l, inp, base, mem, bi, pos, out_buf, p_w);
                        let a_bi = cell_address(s, inp, base, bi, pos);
                        let a_out = cell_address(s, inp, base, out_buf, p_w);
                        assert(a_bi == a_out && flat[k].addr == a_bi);
                        assert(element::width(buffer_dtype_at(s, bi as int)) > 0 && element::width(
                            buffer_dtype_at(s, out_buf as int),
                        ) > 0) by {
                            reveal(parameters_valid);
                            let _p_bi = l.params@[bi as int];
                            let _p_out = l.params@[out_buf as int];
                            assert(element::supported(s.domain.buffers@[bi as int].dtype));
                            assert(element::supported(s.domain.buffers@[out_buf as int].dtype));
                        }
                        assert(false);
                    }
                }
                assert(ws =~= Set::<int>::empty());
                assert(ws.len() == 0nat);
                if (bi as int) < s.domain.buffers@.len() && inside(
                    buffer_shape(s, inp, bi as int),
                    pos,
                ) {
                    assert(bi != out_buf);
                    assert(cell(s, inp, bi, pos));
                    assert(readable_buffer(s, bi as int));
                    let ga = cell_address(s, inp, base, bi, pos);
                    let d_bi = buffer_dtype_at(s, bi as int);
                    let wd = element::width(d_bi);
                    assert(d_bi is Bf16 || d_bi is F32) by {
                        reveal(parameters_valid);
                        let _p_bi = l.params@[bi as int];
                        assert(element::supported(s.domain.buffers@[bi as int].dtype));
                    }
                    assert(spec_bytes_initialized(mem, ga, wd));
                    reveal_with_fuel(spec_bytes_initialized, 5);
                    if d_bi is Bf16 {
                        assert(wd == 2 && spec_bytes_initialized(mem, ga, 2));
                        assert(mem.dom().contains(ga) && mem.dom().contains(ga + 1));
                    } else {
                        assert(wd == 4 && spec_bytes_initialized(mem, ga, 4));
                        assert(mem.dom().contains(ga) && mem.dom().contains(ga + 1)
                            && mem.dom().contains(ga + 2) && mem.dom().contains(ga + 3));
                    }
                    assert forall|a: int|
                        ga <= a < ga + wd && #[trigger] mem.dom().contains(
                            a,
                        ) implies after.dom().contains(a) && after[a] == mem[a] by {
                        assert(grid_byte_effect(mem, after, traces, a));
                        if exists|t: int| thread_writes_byte(traces, t, a) {
                            let t = choose|t: int| thread_writes_byte(traces, t, a);
                            let i = choose|i: int|
                                0 <= i < traces[t].len() && writes_byte(traces[t][i], a);
                            let c = t / b;
                            let lt = t % b;
                            assert(0 <= c < cta_runs.len() && 0 <= lt < b) by (nonlinear_arith)
                                requires
                                    0 <= t < cta_runs.len() * b && b > 0,
                                    c == t / b && lt == t % b,
                            ;
                            let p_w = choose|pos2: Shape|
                                inside(out_sh, pos2) && owner_of(pos2) == (c, lt, i) && event_at(
                                    s,
                                    inp,
                                    base,
                                    traces[t][i],
                                    out_buf,
                                    pos2,
                                );
                            lemma_binding_cells_disjoint(
                                s,
                                l,
                                inp,
                                base,
                                mem,
                                bi,
                                pos,
                                out_buf,
                                p_w,
                            );
                            assert(false);
                        }
                    }
                    assert(element::load(d_bi, after, ga) == element::load(d_bi, mem, ga)) by {
                        if d_bi is Bf16 {
                            assert(ga <= ga < ga + wd && ga <= ga + 1 < ga + wd);
                            assert(after.dom().contains(ga) && after[ga] == mem[ga]);
                            assert(after.dom().contains(ga + 1) && after[ga + 1] == mem[ga + 1]);
                        } else {
                            assert(ga <= ga < ga + wd && ga <= ga + 1 < ga + wd && ga <= ga + 2 < ga
                                + wd && ga <= ga + 3 < ga + wd);
                            assert(after.dom().contains(ga) && after[ga] == mem[ga]);
                            assert(after.dom().contains(ga + 1) && after[ga + 1] == mem[ga + 1]);
                            assert(after.dom().contains(ga + 2) && after[ga + 2] == mem[ga + 2]);
                            assert(after.dom().contains(ga + 3) && after[ga + 3] == mem[ga + 3]);
                        }
                    }
                }
            }
        }
    }
}

proof fn lemma_cta_family_output_cell(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    cta_runs: Seq<Seq<CtaState>>,
    out_buf: u32,
    owner_of: spec_fn(Shape) -> (int, int, int),
    after: Map<int, int>,
    pos: Shape,
)
    requires
        (out_buf as int) < s.domain.buffers@.len(),
        buffer_dtype_at(s, out_buf as int) is Bf16 || buffer_dtype_at(s, out_buf as int) is F32,
        binding(s, l, inp, base, mem),
        block_threads(l) > 0,
        cta_runs.len() == grid_ctas(l, inp),
        forall|c: int|
            0 <= c < cta_runs.len() ==> (#[trigger] cta_runs[c]).len() >= 1
                && cta_runs[c].last().events.len() == block_threads(l),
        grid_completion(mem, after, cta_family_traces(l, inp, cta_runs)),
        inside(buffer_shape(s, inp, out_buf as int), pos),
        ({
            let (c, lt, i) = owner_of(pos);
            &&& 0 <= c < cta_runs.len()
            &&& 0 <= lt < block_threads(l) as int
            &&& 0 <= i < cta_runs[c].last().events[lt].len()
            &&& {
                let e = cta_runs[c].last().events[lt][i];
                e.is_write && event_at(s, inp, base, e, out_buf, pos) && valid_event_data(e)
            }
        }),
        forall|c: int, lt: int, i: int|
            0 <= c < cta_runs.len() && 0 <= lt < block_threads(l) as int && 0 <= i
                < cta_runs[c].last().events[lt].len() ==> {
                let e = #[trigger] cta_runs[c].last().events[lt][i];
                e.is_write ==> exists|pos2: Shape|
                    inside(buffer_shape(s, inp, out_buf as int), pos2) && owner_of(pos2) == (
                        c,
                        lt,
                        i,
                    ) && event_at(s, inp, base, e, out_buf, pos2)
            },
    ensures
        ({
            let (c, lt, i) = owner_of(pos);
            let e = cta_runs[c].last().events[lt][i];
            let out_d = buffer_dtype_at(s, out_buf as int);
            let ga = cell_address(s, inp, base, out_buf, pos);
            let wd = element::width(out_d);
            &&& ga % (wd as int) == 0
            &&& spec_bytes_initialized(after, ga, wd)
            &&& element::load(out_d, after, ga) == le_bytes_to_bits(e.bytes)
        }),
{
    let b = block_threads(l) as int;
    let traces = cta_family_traces(l, inp, cta_runs);
    let out_sh = buffer_shape(s, inp, out_buf as int);
    let out_d = buffer_dtype_at(s, out_buf as int);
    let (c, lt, i) = owner_of(pos);
    let t = c * b + lt;
    assert(0 <= t < traces.len()) by (nonlinear_arith)
        requires
            0 <= c < cta_runs.len() && 0 <= lt < b && traces.len() == cta_runs.len() * b,
            t == c * b + lt,
    ;
    lemma_fundamental_div_mod_converse(t, b, c, lt);
    let e = traces[t][i];
    let ga = cell_address(s, inp, base, out_buf, pos);
    let wd = element::width(out_d);
    assert(ga % (wd as int) == 0) by {
        reveal(binding);
        assert(buffer_interval(s, l, inp, base, out_buf));
        let base_out = base.params_u64[out_buf] as int;
        assert(base_out % (wd as int) == 0) by {
            lemma_fundamental_div_mod(base_out, 16);
            assert(wd == 2 || wd == 4);
        }
        let off_idx = offset(out_sh, pos);
        assert(ga == base_out + (wd as int) * off_idx);
        lemma_fundamental_div_mod(base_out, wd as int);
        lemma_fundamental_div_mod_converse(ga, wd as int, base_out / (wd as int) + off_idx, 0);
    }
    assert(e.bytes.len() == wd);
    assert forall|off: int| 0 <= off < e.bytes.len() implies after.dom().contains(ga + off)
        && after[ga + off] == (#[trigger] e.bytes[off]) && 0 <= e.bytes[off] < 256 by {
        let a = ga + off;
        assert(grid_byte_effect(mem, after, traces, a));
        assert(writes_byte(traces[t][i], a));
        assert(thread_writes_byte(traces, t, a));
        assert(latest_store(traces, t, i, a)) by {
            assert forall|j: int| i < j < traces[t].len() implies !writes_byte(
                #[trigger] traces[t][j],
                a,
            ) by {
                if writes_byte(traces[t][j], a) {
                    let p2 = choose|pos2: Shape|
                        inside(out_sh, pos2) && owner_of(pos2) == (c, lt, j) && event_at(
                            s,
                            inp,
                            base,
                            traces[t][j],
                            out_buf,
                            pos2,
                        );
                    assert(p2 != pos);
                    lemma_binding_cells_disjoint(s, l, inp, base, mem, out_buf, pos, out_buf, p2);
                    assert(false);
                }
            }
        }
    }
    let _b0 = e.bytes[0];
    let _b1 = e.bytes[1];
    assert(after.dom().contains(ga) && after[ga] == e.bytes[0] && 0 <= e.bytes[0] < 256);
    assert(after.dom().contains(ga + 1) && after[ga + 1] == e.bytes[1] && 0 <= e.bytes[1] < 256);
    reveal_with_fuel(spec_bytes_initialized, 5);
    if out_d is F32 {
        let _b2 = e.bytes[2];
        let _b3 = e.bytes[3];
        assert(after.dom().contains(ga + 2) && after[ga + 2] == e.bytes[2] && 0 <= e.bytes[2]
            < 256);
        assert(after.dom().contains(ga + 3) && after[ga + 3] == e.bytes[3] && 0 <= e.bytes[3]
            < 256);
        assert(spec_bytes_initialized(after, ga, 4));
    } else {
        assert(wd == 2 && spec_bytes_initialized(after, ga, 2));
    }
    lemma_load_matches_le_bytes(out_d, after, ga, e.bytes);
}

} // verus!
