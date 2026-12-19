//! O(1) inductive verifier for two-pass shifted-exponential normalized
//! weighted-sum counted-loop kernels (`max` pass + `ex2`/`fma`/`add` pass +
//! `rcp`/`mul`/`bf16` epilogue) over a symbolic 1D-CTA x 1D-thread grid.
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::ideal::grid::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use crate::scalar::guidance::Guide;
use crate::scalar::Prepared;
use verikernel_format::encoding_lemmas::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::{self, *};
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grid::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::domain::*;
use verimath_check::graph::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::application::grouped::score;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Expr, OpSpec, Sort, Storage, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

pub(super) mod dot;
pub(super) mod error;
pub(super) mod geometry;
pub(super) mod program;
pub(super) mod spec;
pub(in crate::scalar::replay) mod steps;

use geometry::*;
use program::*;
use spec::*;

verus! {

proof fn lemma_base_sorts(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec, locals: Seq<Sort>)
    requires
        ms.valid(s, l),
    ensures
        ({
            let ids = ms.graph@.ids;
            &&& expr_sort(s, 1, locals, &ids.i) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.j) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.key) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.feature_width) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.query_base) == Some(Sort::Int)
            &&& expr_sort(s, 1, locals, &ids.key_base) == Some(Sort::Int)
        }),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let ids = ms.graph@.ids;
    assert(expr_sort(s, 1, locals, &ids.pair) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.time) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.per_group) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.query) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.i) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.j) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.head) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.group) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.group_base) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.key) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.feature_width) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.query_base) == Some(Sort::Int));
    assert(expr_sort(s, 1, locals, &ids.key_base) == Some(Sort::Int));
}

proof fn lemma_zero_fold_sort(
    s: &OpSpec,
    rank: int,
    locals: Seq<Sort>,
    id: ValueId,
    step: ValueId,
    end: i64,
)
    requires
        score::zero_fold(s.math.nodes@, id, step, end),
        expr_sort(s, rank, seq![Sort::Int, Sort::Real] + locals, &step) == Some(Sort::Real),
    ensures
        expr_sort(s, rank, locals, &id) == Some(Sort::Real),
{
    if let Some(Expr::Fold { init, lo, hi, .. }) = node_at(s.math.nodes@, id) {
        assert(expr_sort(s, rank, locals, &init) == Some(Sort::Real));
        assert(expr_sort(s, rank, locals, &lo) == Some(Sort::Int));
        assert(expr_sort(s, rank, locals, &hi) == Some(Sort::Int));
    }
}

proof fn lemma_dot_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec, locals: Seq<Sort>)
    requires
        ms.valid(s, l),
    ensures
        expr_sort(s, 1, locals, &ms.graph@.dot) == Some(Sort::Real),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let prod = g.product;
    let p = prod.product;
    let inner = seq![Sort::Int, Sort::Real] + locals;
    lemma_base_sorts(s, l, ms, inner);

    assert(readable_buffer(s, ms.q_buf as int));
    assert(readable_buffer(s, ms.k_buf as int));
    assert(scalar_sort(buffer_dtype_at(s, ms.q_buf as int)) == Sort::Real);
    assert(scalar_sort(buffer_dtype_at(s, ms.k_buf as int)) == Sort::Real);

    assert(inner[0] == Sort::Int && inner[1] == Sort::Real);
    assert(expr_sort(s, 1, inner, &prod.left.feature) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.left.index) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.left.coord) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.left.read) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.lhs) == Some(Sort::Real));

    assert(expr_sort(s, 1, inner, &prod.right.feature) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.right.index) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.right.coord) == Some(Sort::Int));
    assert(expr_sort(s, 1, inner, &prod.right.read) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.rhs) == Some(Sort::Real));

    assert(expr_sort(s, 1, inner, &p.sum.term) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.sum.acc) == Some(Sort::Real));
    assert(expr_sort(s, 1, inner, &p.sum.step) == Some(Sort::Real));

    lemma_zero_fold_sort(s, 1, locals, g.dot, p.sum.step, r.width);
}

proof fn lemma_producer_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec, locals: Seq<Sort>)
    requires
        ms.valid(s, l),
    ensures
        expr_sort(s, 1, locals, &ms.graph@.apps.choice) == Some(Sort::Real),
        expr_sort(s, 1, locals, &ms.graph@.ids.key) == Some(Sort::Int),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let a = g.apps;
    lemma_base_sorts(s, l, ms, locals);
    lemma_dot_sort(s, l, ms, locals);

    assert(expr_sort(s, 1, locals, &g.dimension) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &g.divisor) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.score) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.exp) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.mask) == Some(Sort::Bool));
    assert(expr_sort(s, 1, locals, &a.zero) == Some(Sort::Real));
    assert(expr_sort(s, 1, locals, &a.choice) == Some(Sort::Real));
}

proof fn lemma_outer_indices_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec)
    requires
        ms.valid(s, l),
    ensures
        ({
            let outer = seq![Sort::Int, Sort::Real];
            let g = ms.graph@;
            let a = g.apps;
            let ids = g.ids;
            &&& expr_sort(s, 1, outer, &ids.width) == Some(Sort::Int)
            &&& expr_sort(s, 1, outer, &ids.component) == Some(Sort::Int)
            &&& expr_sort(s, 1, outer, &a.mass_index) == Some(Sort::Int)
            &&& expr_sort(s, 1, outer, &a.weight_index) == Some(Sort::Int)
        }),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let a = g.apps;
    let ids = g.ids;
    let outer = seq![Sort::Int, Sort::Real];
    assert(outer[0] == Sort::Int && outer[1] == Sort::Real);
    assert(expr_sort(s, 1, outer, &ids.output) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.width) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.stride) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.row) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.first) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.mass_local) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.weight_local) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.mass_index) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.weight_index) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.component) == Some(Sort::Int));
}

proof fn lemma_outer_steps_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec)
    requires
        ms.valid(s, l),
    ensures
        ({
            let outer = seq![Sort::Int, Sort::Real];
            let a = ms.graph@.apps;
            &&& expr_sort(s, 1, outer, &a.sums.mass.step) == Some(Sort::Real)
            &&& expr_sort(s, 1, outer, &a.sums.numerator.step) == Some(Sort::Real)
        }),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    let a = g.apps;
    let ids = g.ids;
    let outer = seq![Sort::Int, Sort::Real];
    lemma_outer_indices_sort(s, l, ms);
    lemma_producer_sort(s, l, ms, outer);

    assert(readable_buffer(s, ms.v_buf as int));
    assert(scalar_sort(buffer_dtype_at(s, ms.v_buf as int)) == Sort::Real);
    assert(outer[0] == Sort::Int && outer[1] == Sort::Real);

    assert(expr_sort(s, 1, outer, &a.sums.mass.term) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.mass.acc) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.mass.step) == Some(Sort::Real));

    assert(expr_sort(s, 1, outer, &ids.key_at) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &ids.value_base) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.value_index) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.coord) == Some(Sort::Int));
    assert(expr_sort(s, 1, outer, &a.read) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.value) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.weight) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.numerator.term) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.numerator.acc) == Some(Sort::Real));
    assert(expr_sort(s, 1, outer, &a.sums.numerator.step) == Some(Sort::Real));
}

proof fn lemma_root_sort(s: &OpSpec, l: &CoreLaunch, ms: &MatchedSpec)
    requires
        ms.valid(s, l),
    ensures
        output_def_well_formed(s, ms.o_buf, &ms.root),
{
    lemma_thread_row(ms.geom, l, 0);
    let r = ms.geom.row_at(l, 0);
    assert(ms.graph@.shape(s.math.nodes@, r, ms.inputs(), ms.root));
    let g = ms.graph@;
    lemma_outer_steps_sort(s, l, ms);
    let empty = Seq::<Sort>::empty();
    assert(seq![Sort::Int, Sort::Real] + empty =~= seq![Sort::Int, Sort::Real]);
    lemma_zero_fold_sort(s, 1, empty, g.mass, g.apps.sums.mass.step, r.time);
    lemma_zero_fold_sort(s, 1, empty, g.numerator, g.apps.sums.numerator.step, r.time);
    assert(expr_sort(s, 1, empty, &ms.root) == Some(Sort::Real));
    assert(vector_buffer(&s.domain.buffers@[ms.o_buf as int]));
    assert(output_def_well_formed(s, ms.o_buf, &ms.root));
}

proof fn lemma_spec_valid(s: &OpSpec, l: &CoreLaunch, slots: Seq<Option<usize>>, ms: &MatchedSpec)
    requires
        indexed(s, slots),
        numerics_well_formed(s),
        static_vectors(s),
        ms.valid(s, l),
    ensures
        spec_valid(s),
{
    lemma_root_sort(s, l, ms);
    assert forall|i: int| 0 <= i < s.math.outputs@.len() implies {
        let o = #[trigger] s.math.outputs@[i];
        output_def_well_formed(s, o.target, &o.body)
    } by {
        assert(i == 0);
    }
    lemma_indexed_math(s, slots);
    lemma_vector_domain(s);
    lemma_vector_nonempty(s);
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        assert forall|oi: int|
            #![trigger s.math.outputs@[oi]]
            0 <= oi < s.math.outputs@.len() implies {
            let o = s.math.outputs@[oi];
            if 0 <= o.target < s.domain.buffers@.len() {
                let b = &s.domain.buffers@[o.target as int];
                let sh = buffer_shape(s, &inp, o.target as int);
                positive(sh) && forall|p: Shape|
                    inside(sh, p) ==> reference_value_defined(
                        b.dtype,
                        eval_expr(s, &inp, p, Seq::empty(), &o.body),
                    )
            } else {
                false
            }
        } by {
            assert(oi == 0);
            lemma_vector_shape(s, &inp, ms.o_buf as int);
            let sh = buffer_shape(s, &inp, ms.o_buf as int);
            assert forall|p: Shape| inside(sh, p) implies reference_value_defined(
                Storage::Bf16,
                eval_expr(s, &inp, p, Seq::empty(), &ms.root),
            ) by {
                assert(p.len() == 1 && 0 <= p[0] < ms.geom.heads as int * ms.geom.time as int
                    * 128);
                assert(p =~= seq![p[0]]);
                lemma_output_surjective(ms.geom, l, p[0]);
                let t = ms.geom.thread_of_output(p[0]);
                lemma_row_defined(s, l, ms, &inp, t);
            }
        }
    }
}

proof fn lemma_conflict_free(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    mp: &MatchedProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64
                == contexts[0].params_u64,
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            forall|t: int|
                0 <= t < contexts.len() ==> {
                    let evs = #[trigger] traces[t];
                    let r = ms.geom.row_at(l, t as nat);
                    &&& cells::accesses_allowed(s, inp, contexts[t], evs)
                    &&& evs.len() > 0
                    &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
                    &&& evs.last().is_write
                    &&& evs.last().addr == element::at(s, contexts[0], ms.o_buf, seq![r.output])
                    &&& evs.last().width == 2
                }
        }),
    ensures
        conflict_free(
            isolated_traces(kernel_lines(p), contexts, spec_initial_state_for_program(p, mem), ns),
        ),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
        #[trigger] traces[t][i],
        #[trigger] traces[u][j],
    ) by {
        let e = traces[t][i];
        let f = traces[u][j];
        if conflicts(e, f) {
            let a = if e.addr >= f.addr {
                e.addr
            } else {
                f.addr
            };
            assert(e.addr <= a < e.addr + e.width && f.addr <= a < f.addr + f.width);
            assert(cells::accesses_allowed(s, inp, contexts[0], traces[t])) by {
                assert forall|ei: int| 0 <= ei < traces[t].len() implies exists|b: u32, pos: Shape|
                    cells::permitted_at(s, inp, contexts[0], #[trigger] traces[t][ei], b, pos) by {
                    let (b, pos) = choose|b: u32, pos: Shape|
                        cells::permitted_at(s, inp, contexts[t], traces[t][ei], b, pos);
                    assert(cells::permitted_at(s, inp, contexts[0], traces[t][ei], b, pos));
                }
            }
            assert(cells::accesses_allowed(s, inp, contexts[0], traces[u])) by {
                assert forall|ei: int| 0 <= ei < traces[u].len() implies exists|b: u32, pos: Shape|
                    cells::permitted_at(s, inp, contexts[0], #[trigger] traces[u][ei], b, pos) by {
                    let (b, pos) = choose|b: u32, pos: Shape|
                        cells::permitted_at(s, inp, contexts[u], traces[u][ei], b, pos);
                    assert(cells::permitted_at(s, inp, contexts[0], traces[u][ei], b, pos));
                }
            }
            let (b1, p1) = choose|b: u32, pos: Shape|
                cells::permitted_at(s, inp, contexts[0], e, b, pos);
            let (b2, p2) = choose|b: u32, pos: Shape|
                cells::permitted_at(s, inp, contexts[0], f, b, pos);
            assert(cells::owns_byte(s, inp, contexts[0], b1, p1, a));
            assert(cells::owns_byte(s, inp, contexts[0], b2, p2, a));
            crate::model_proofs::effects_ownership::ownership::lemma_unique_owner(
                s,
                inp,
                l.params@,
                contexts[0],
                mem,
                b1,
                p1,
                b2,
                p2,
                a,
            );
            assert(b1 == b2 && p1 == p2);
            // Both events access the same cell; since at least one is a write, the cell's buffer
            // must be `ms.o_buf` (the sole non-`In` buffer), which is not readable.
            assert(b1 == ms.o_buf);
            assert(!readable_buffer(s, ms.o_buf as int));
            assert(e.is_write && f.is_write);
            assert(i == traces[t].len() - 1 && j == traces[u].len() - 1);
            let rt = ms.geom.row_at(l, t as nat);
            let ru = ms.geom.row_at(l, u as nat);
            assert(e.addr == f.addr);
            assert(rt.output == ru.output);
            lemma_output_injective(ms.geom, l, t as nat, u as nat);
        }
    }
}

proof fn lemma_store_coverage(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            forall|t: int|
                0 <= t < contexts.len() ==> {
                    let evs = #[trigger] traces[t];
                    let r = ms.geom.row_at(l, t as nat);
                    &&& evs.len() > 0
                    &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
                    &&& evs.last().is_write
                    &&& evs.last().addr == element::at(s, contexts[0], ms.o_buf, seq![r.output])
                    &&& evs.last().width == 2
                }
        }),
    ensures
        cells::store_coverage(
            s,
            inp,
            contexts[0],
            grid_events(
                isolated_traces(
                    kernel_lines(p),
                    contexts,
                    spec_initial_state_for_program(p, mem),
                    ns,
                ),
            ),
        ),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    let events = grid_events(traces);
    lemma_vector_shape(s, inp, ms.o_buf as int);

    assert forall|b: u32, pos: Shape| #[trigger]
        f32_cell(s, inp, b, pos) && !protected_location(s, b as int, pos) implies exists|i: int|
        0 <= i < events.len() && #[trigger] events[i].is_write && cells::event_at(
            s,
            inp,
            contexts[0],
            events[i],
            b,
            pos,
        ) by {
        assert(b == ms.o_buf);
        assert(pos.len() == 1);
        let idx = pos[0];
        assert(pos =~= seq![idx]);
        assert(0 <= idx < ms.geom.heads as int * ms.geom.time as int * 128);
        lemma_output_surjective(ms.geom, l, idx);
        let t = ms.geom.thread_of_output(idx) as int;
        let last_i = traces[t].len() - 1;
        crate::model_proofs::interference::lemma_grid_index(traces, t, last_i);
        let k = grid_index(traces, t, last_i);
        assert(events[k] == traces[t][last_i]);
        assert(events[k].is_write && cells::event_at(s, inp, contexts[0], events[k], b, pos));
    }

    assert forall|i: int, j: int|
        0 <= i < j < events.len() && #[trigger] events[i].is_write
            && #[trigger] events[j].is_write implies events[i].addr != events[j].addr by {
        lemma_grid_origin(traces, i);
        lemma_grid_origin(traces, j);
        let (t1, i1) = grid_origin(traces, i);
        let (t2, i2) = grid_origin(traces, j);
        assert(i1 == traces[t1].len() - 1);
        assert(i2 == traces[t2].len() - 1);
        assert(t1 != t2);
        if events[i].addr == events[j].addr {
            assert(ms.geom.row_at(l, t1 as nat).output == ms.geom.row_at(l, t2 as nat).output);
            lemma_output_injective(ms.geom, l, t1 as nat, t2 as nat);
        }
    }
}

proof fn lemma_bf16_bytes_eq(w1: int, w2: int)
    requires
        0 <= w1 < 65536,
        0 <= w2 < 65536,
        element::bytes(Storage::Bf16, w1) == seq![w2 % 256, w2 / 256],
    ensures
        w1 == w2,
{
    let b1 = element::bytes(Storage::Bf16, w1);
    assert(b1[0] == w1 % 256);
    assert(b1[1] == (w1 / 256) % 256);
    assert(0 <= w1 / 256 < 256) by {
        lemma_fundamental_div_mod(w1, 256);
        lemma_mod_bound(w1, 256);
    }
    lemma_small_mod((w1 / 256) as nat, 256);
    lemma_fundamental_div_mod(w1, 256);
    lemma_fundamental_div_mod(w2, 256);
}

proof fn lemma_after_cell(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, Cut>,
    pos: Shape,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        contexts.len() > 0,
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        inside(buffer_shape(s, inp, ms.o_buf as int), pos),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& grid_ideal_completion(lines, contexts, init, ns, after, words)
            &&& cells::accesses_allowed(s, inp, contexts[0], grid_events(traces))
            &&& cells::store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& forall|t: int|
                0 <= t < contexts.len() ==> {
                    let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
                    let u = ideal_after(lines, contexts[t], init, ns[t]);
                    let evs = #[trigger] traces[t];
                    let r = ms.geom.row_at(l, t as nat);
                    let e = score::environment(s, inp, r);
                    let xs = ms.inputs().samples(e, r);
                    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
                    let y = exact0.numerator.div(exact0.mass);
                    let o_addr = element::at(s, contexts[0], ms.o_buf, seq![r.output]);
                    let b_word = element::load(Storage::Bf16, end.mem, o_addr);
                    &&& evs.len() > 0
                    &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
                    &&& evs.last().is_write
                    &&& evs.last().addr == o_addr
                    &&& evs.last().width == 2
                    &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
                    &&& u == Some(
                        IdealValues {
                            words: Map::<int, Cut>::empty().insert(o_addr, y),
                            ..u->Some_0
                        },
                    )
                    &&& Storage::Bf16.finite(b_word)
                    &&& 0 <= b_word < 65536
                    &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                        Cut::point(real_dy(ms.abs_tol)),
                    )
                }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            let obs = cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32);
            let state = ThreadState { mem: after, ..init };
            let v_grid = IdealValues { words, ..empty_ideal() };
            let reference = eval_expr(s, inp, pos, Seq::empty(), &ms.root);
            &&& pos.len() == 1
            &&& reference_value_defined(Storage::Bf16, reference)
            &&& verimath_model::opspec::value::quantity::agrees(
                reference,
                ideal_cell(
                    state,
                    v_grid,
                    Storage::Bf16,
                    element::at(s, contexts[0], ms.o_buf, pos),
                ),
            )
            &&& output_value_ok(s, inp, &obs, ms.o_buf as int, pos, &ms.root)
        }),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_after);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    let obs = cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32);
    let state = ThreadState { mem: after, ..init };
    let v_grid = IdealValues { words, ..empty_ideal() };

    lemma_vector_shape(s, inp, ms.o_buf as int);
    assert(pos.len() == 1);
    let idx = pos[0];
    assert(pos =~= seq![idx]);
    assert(0 <= idx < ms.geom.heads as int * ms.geom.time as int * 128);
    lemma_output_surjective(ms.geom, l, idx);
    let t = ms.geom.thread_of_output(idx);
    let ti = t as int;
    let r = ms.geom.row_at(l, t);
    let o_addr = element::at(s, contexts[0], ms.o_buf, seq![r.output]);
    assert(f32_cell(s, inp, ms.o_buf, seq![r.output]));
    assert(!protected_location(s, ms.o_buf as int, seq![r.output]));
    crate::model_proofs::effects_ownership::ownership::lemma_cell_bounds(
        s,
        inp,
        l.params@,
        contexts[0],
        mem,
        ms.o_buf,
        seq![r.output],
    );
    let (tw, iw) = crate::model_proofs::effects_ownership::image::lemma_writer(
        s,
        inp,
        l.params@,
        contexts[0],
        mem,
        after,
        traces,
        ms.o_buf,
        seq![r.output],
    );
    assert(traces[ti].len() > 0);
    crate::model_proofs::effects_ownership::image::lemma_store_unique(
        s,
        inp,
        contexts[0],
        traces,
        tw,
        iw,
        ti,
        traces[ti].len() - 1,
    );
    assert(tw == ti && iw == traces[ti].len() - 1);

    let end = spec_trace_state_after(lines, contexts[ti], init, ns[ti]);
    let b_word = element::load(Storage::Bf16, end.mem, o_addr);
    let obs_word = element::load(Storage::Bf16, after, o_addr);
    lemma_bf16_bytes_eq(obs_word, b_word);
    assert(obs_word == b_word);
    assert((obs.bits)(ms.o_buf, seq![r.output]) == b_word);

    let e = score::environment(s, inp, r);
    let xs = ms.inputs().samples(e, r);
    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    assert(supplied_override(lines, contexts, init, ns, o_addr, y)) by {
        let ut = ideal_after(lines, contexts[ti], init, ns[ti])->Some_0;
        assert(ut.words.contains_pair(o_addr, y));
    }
    assert(words.contains_pair(o_addr, y));
    assert(v_grid.words.get(o_addr) == Some(y));
    assert(ideal_cell(state, v_grid, Storage::Bf16, o_addr) == Some(y));

    assert(input_valid(s, inp)) by {
        reveal(cells::binding);
    }
    lemma_row_satisfied(s, l, ms, inp, &obs, t, b_word);
}

proof fn lemma_after_matches(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    mp: &MatchedProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
)
    requires
        spec_valid(s),
        ms.valid(s, l),
        contexts.len() == grid_threads(l),
        contexts.len() > 0,
        ns.len() == contexts.len(),
        cells::binding(s, inp, l.params@, contexts[0], mem),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& isolated_returns(lines, contexts, init, ns)
            &&& conflict_free(traces)
            &&& cells::accesses_allowed(s, inp, contexts[0], grid_events(traces))
            &&& cells::store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& grid_completion(mem, after, traces)
            &&& forall|t: int|
                0 <= t < contexts.len() ==> {
                    let end = spec_trace_state_after(lines, contexts[t], init, ns[t]);
                    let u = ideal_after(lines, contexts[t], init, ns[t]);
                    let evs = #[trigger] traces[t];
                    let r = ms.geom.row_at(l, t as nat);
                    let e = score::environment(s, inp, r);
                    let xs = ms.inputs().samples(e, r);
                    let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
                    let y = exact0.numerator.div(exact0.mass);
                    let o_addr = element::at(s, contexts[0], ms.o_buf, seq![r.output]);
                    let b_word = element::load(Storage::Bf16, end.mem, o_addr);
                    &&& evs.len() > 0
                    &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
                    &&& evs.last().is_write
                    &&& evs.last().addr == o_addr
                    &&& evs.last().width == 2
                    &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
                    &&& u == Some(
                        IdealValues {
                            words: Map::<int, Cut>::empty().insert(o_addr, y),
                            ..u->Some_0
                        },
                    )
                    &&& Storage::Bf16.finite(b_word)
                    &&& 0 <= b_word < 65536
                    &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
                        Cut::point(real_dy(ms.abs_tol)),
                    )
                }
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
            &&& outputs_numeric_satisfied(
                s,
                inp,
                &cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32),
            )
        }),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_after);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    assert(defined_folds(lines, contexts, init, ns)) by {
        assert forall|t: int| 0 <= t < contexts.len() implies #[trigger] ideal_after(
            lines,
            contexts[t],
            init,
            ns[t],
        ) is Some by {
            assert(traces[t].len() > 0);
        }
    }
    lemma_grid_ideal_exists(lines, contexts, init, ns);
    let (actual, words) = choose|actual: Map<int, int>, words: Map<int, Cut>|
        grid_ideal_completion(lines, contexts, init, ns, actual, words);
    lemma_grid_completion_unique(mem, actual, after, traces);
    assert(actual == after);

    let obs = cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32);
    let state = ThreadState { mem: after, ..init };
    let v_grid = IdealValues { words, ..empty_ideal() };

    assert forall|pos: Shape| #[trigger]
        inside(buffer_shape(s, inp, ms.o_buf as int), pos) implies {
        let reference = eval_expr(s, inp, pos, Seq::empty(), &ms.root);
        &&& pos.len() == 1
        &&& reference_value_defined(Storage::Bf16, reference)
        &&& verimath_model::opspec::value::quantity::agrees(
            reference,
            ideal_cell(state, v_grid, Storage::Bf16, element::at(s, contexts[0], ms.o_buf, pos)),
        )
        &&& output_value_ok(s, inp, &obs, ms.o_buf as int, pos, &ms.root)
    } by {
        lemma_after_cell(s, p, l, ms, inp, contexts, mem, ns, after, words, pos);
    }

    assert(ideal_image_matches(s, inp, contexts[0], state, v_grid)) by {
        reveal(cells::binding);
        assert(contexts[0].params_u64.dom().contains(ms.o_buf));
    }
    assert(grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after));
    assert(outputs_numeric_satisfied(s, inp, &obs));
}

proof fn lemma_grid_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ms: &MatchedSpec,
    mp: &MatchedProgram,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        spec_valid(s),
        static_vectors(s),
        grid_geometry(l),
        !has_joint_site(kernel_lines(p)),
        spec_labels_unique(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        ms.valid(s, l),
        mp.valid(s, p, ms, kernel_lines(p)),
    ensures
        grid_execution(s, p, inp, grid_contexts(l, base, choices), mem),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_step);
    hide(ideal_after);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    let contexts = grid_contexts(l, base, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let step_n = mp.total_steps(ms.geom.time);
    let ns = Seq::new(contexts.len(), |_t: int| step_n);
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_grid_threads(l);
    lemma_grid_context_binding(s, l, inp, base, mem, 0, choices, base.scalar_choices);
    assert(contexts.len() == grid_threads(l) > 0);
    assert(!warp_service(p, contexts));

    assert forall|t: int| 0 <= t < contexts.len() implies {
        let ctx = contexts[t];
        let end = spec_trace_state_after(lines, ctx, init, ns[t]);
        let u = ideal_after(lines, ctx, init, ns[t]);
        let evs = #[trigger] traces[t];
        let r = ms.geom.row_at(l, t as nat);
        let e = score::environment(s, inp, r);
        let xs = ms.inputs().samples(e, r);
        let exact0 = xs.fold(0, ms.geom.time as int, Cut::point(0real));
        let y = exact0.numerator.div(exact0.mass);
        let o_addr = element::at(s, contexts[0], ms.o_buf, seq![r.output]);
        let b_word = element::load(Storage::Bf16, end.mem, o_addr);
        &&& ctx.params_u64 == contexts[0].params_u64
        &&& spec_trace_ends(lines, ctx, init, ns[t], StepOutcome::Terminated(end))
        &&& spec_trace_events(lines, ctx, init, ns[t], evs)
        &&& cells::accesses_allowed(s, inp, ctx, evs)
        &&& evs.len() > 0
        &&& (forall|ei: int| 0 <= ei < evs.len() - 1 ==> !(#[trigger] evs[ei]).is_write)
        &&& evs.last().is_write
        &&& evs.last().addr == o_addr
        &&& evs.last().width == 2
        &&& evs.last().bytes == seq![b_word % 256, b_word / 256]
        &&& u == Some(
            IdealValues { words: Map::<int, Cut>::empty().insert(o_addr, y), ..u->Some_0 },
        )
        &&& Storage::Bf16.finite(b_word)
        &&& 0 <= b_word < 65536
        &&& Cut::point(Storage::Bf16.decode(b_word)).sub(y).abs().le(
            Cut::point(real_dy(ms.abs_tol)),
        )
    } by {
        lemma_grid_context_binding(s, l, inp, base, mem, t as nat, choices, base.scalar_choices);
        assert(contexts[t].params_u64 == contexts[0].params_u64);
        lemma_thread_run(s, l, ms, p, mp, inp, contexts[t], mem, t as nat);
    }

    assert(isolated_returns(lines, contexts, init, ns)) by {
        assert forall|t: nat| t < contexts.len() implies {
            let ctx = contexts[t as int];
            let n = #[trigger] ns[t as int];
            spec_trace_ends(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            )
        } by {
            assert(traces[t as int].len() > 0);
        }
    }

    lemma_conflict_free(s, p, l, ms, mp, inp, contexts, mem, ns);
    lemma_store_coverage(s, p, l, ms, inp, contexts, mem, ns);

    assert(cells::accesses_allowed(s, inp, contexts[0], grid_events(traces))) by {
        let evs = grid_events(traces);
        assert forall|k: int| 0 <= k < evs.len() implies exists|b: u32, pos: Shape|
            cells::permitted_at(s, inp, contexts[0], #[trigger] evs[k], b, pos) by {
            lemma_grid_origin(traces, k);
            let (t, i) = grid_origin(traces, k);
            assert(cells::accesses_allowed(s, inp, contexts[t], traces[t]));
            let (b, pos) = choose|b: u32, pos: Shape|
                cells::permitted_at(s, inp, contexts[t], traces[t][i], b, pos);
            assert(contexts[t].params_u64 == contexts[0].params_u64);
            assert(cells::permitted_at(s, inp, contexts[0], evs[k], b, pos));
        }
    }

    assert forall|after: Map<int, int>| #[trigger] grid_completion(mem, after, traces) implies {
        &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
        &&& outputs_numeric_satisfied(
            s,
            inp,
            &cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32),
        )
    } by {
        lemma_after_matches(s, p, l, ms, mp, inp, contexts, mem, ns, after);
    }

    assert forall|t: int| 0 <= t < contexts.len() implies cells::accesses_allowed(
        s,
        inp,
        #[trigger] contexts[t],
        spec_collect_trace_events(lines, contexts[t], init, ns[t]),
    ) by {
        assert(traces[t] == spec_collect_trace_events(lines, contexts[t], init, ns[t]));
    }

    lemma_grid_return_intro(s, p, l, inp, contexts, mem, ns);
    let after = choose|after: Map<int, int>| grid_return(s, p, inp, contexts, mem, ns, after);
    assert(grid_return(s, p, inp, contexts, mem, ns, after));
}

proof fn lemma_grid_satisfies(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    slots: Seq<Option<usize>>,
    ms: &MatchedSpec,
    mp: &MatchedProgram,
)
    requires
        indexed(s, slots),
        numerics_well_formed(s),
        static_vectors(s),
        kernel_abi_valid(s, p, l),
        grid_geometry(l),
        kernel_program_valid(p, l),
        grid_register_budget(p, l),
        !needs_cta(kernel_lines(p)),
        !has_joint_site(kernel_lines(p)),
        spec_labels_unique(kernel_lines(p)),
        ms.valid(s, l),
        mp.valid(s, p, ms, kernel_lines(p)),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(grid_execution);
    hide(cells::binding);
    lemma_spec_valid(s, l, slots, ms);
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
        base: ThreadContext,
        mem: Map<int, int>,
    |
        cells::binding(s, &inp, l.params@, base, mem) by {
        crate::scalar::truth::lemma_realization(s, l, &inp);
        let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, base, mem);
        assert(cells::binding(s, &inp, l.params@, base, mem));
    }
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        cells::binding(s, &inp, l.params@, base, mem) implies grid_execution(
        s,
        p,
        &inp,
        #[trigger] grid_contexts(l, base, choices),
        mem,
    ) by {
        lemma_grid_execution(s, p, l, ms, mp, &inp, base, mem, choices);
    }
}

/// O(1) entry point for two-pass shifted-exponential normalized weighted-sum kernels.
pub(in crate::scalar) fn check(k: &Prepared, guide: &mut Guide) -> (ok: bool)
    requires
        old(guide).sound(&k.contract),
        indexed(&k.contract, k.outputs@),
        numerics_well_formed(&k.contract),
        static_vectors(&k.contract),
        kernel_abi_valid(&k.contract, &k.program, &k.launch),
        grid_geometry(&k.launch),
        kernel_program_valid(&k.program, &k.launch),
        grid_register_budget(&k.program, &k.launch),
        spec_ast_refines_program(k.launch, k.program, k.module),
        k.module.lines@ == kernel_lines(&k.program),
        !needs_cta(kernel_lines(&k.program)),
        !has_joint_site(kernel_lines(&k.program)),
    ensures
        final(guide).sound(&k.contract),
        ok ==> kernel_satisfies_spec(&k.contract, &k.program, &k.launch),
{
    let Some(ms) = match_spec(&k.contract, &k.launch, guide) else {
        return false;
    };
    let Some(mp) = match_program(&k.contract, &k.program, &ms, &k.module.lines, guide) else {
        return false;
    };
    proof {
        lemma_ast_refines_labels_unique_and_scoped(k.launch, k.program, k.module);
        lemma_grid_satisfies(&k.contract, &k.program, &k.launch, k.outputs@, &ms, &mp);
    }
    true
}

} // verus!
