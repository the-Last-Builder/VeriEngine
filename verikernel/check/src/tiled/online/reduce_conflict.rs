//! Pairwise conflict-freedom and unique write-address proofs across
//! isolated grid traces for online rescaled-monoid reduction kernels.
use super::dot_match::*;
use super::loop_max::*;
use super::prologue_sym::*;
use super::reduce_grid::*;
use super::reduce_helpers::*;
use super::spec::*;
use super::spec_types::*;
use crate::model_proofs::interference::*;
use verikernel_model::effects::element;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{general, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_traces_conflict_free(
    s: &OpSpec,
    sp: &OnlineReduceSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    env: PrologueEnv,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    b_prod: nat,
    ns: Seq<nat>,
)
    requires
        sp.valid(s),
        input_valid(s, inp),
        sp.heads > 0 && sp.seq_dim.eval(inp) > 0,
        layout_matches_launch(env.layout, sp, l, inp, b_prod),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let ctxs = general::grid_contexts(l, inp, base, choices);
            let view = build_view(s, sp, inp, base, mem, b_prod);
            let out_w = element::width(sp.out_dtype) as int;
            let q_end = view.q_base + 2 * (view.q_elems() as int);
            let k_end = view.k_base + 2 * (view.kv_elems() as int);
            let v_end = view.v_base + 2 * (view.kv_elems() as int);
            let o_end = view.out_base + out_w * (view.q_elems() as int);
            &&& view.valid()
            &&& (q_end <= view.out_base || o_end <= view.q_base)
            &&& (k_end <= view.out_base || o_end <= view.k_base)
            &&& (v_end <= view.out_base || o_end <= view.v_base)
            &&& ns.len() == ctxs.len()
            &&& forall|t: int|
                0 <= t < ctxs.len() ==> {
                    let (b, h, i, comp) = env.layout.thread_coords_tuple(view, ctxs[t]);
                    let q_row = (b * (view.heads as int) + h) * (view.seq_len as int) + i;
                    let kv_head = b * (view.kv_heads as int) + h / (view.per_group as int);
                    thread_run_ok(
                        lines,
                        ctxs[t],
                        init,
                        view,
                        sp.mask,
                        sp.abs_tol,
                        q_row,
                        kv_head,
                        i,
                        comp,
                        #[trigger] ns[t],
                    )
                }
        }),
    ensures
        conflict_free(
            isolated_traces(
                kernel_lines(p),
                general::grid_contexts(l, inp, base, choices),
                spec_initial_state_for_program(p, mem),
                ns,
            ),
        ),
{
    hide(spec_valid);
    hide(input_valid);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(view_samples);
    hide(ThreadMemView::valid);
    hide(OnlineReduceSpec::valid);
    hide(thread_run_ok);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let ctxs = general::grid_contexts(l, inp, base, choices);
    let view = build_view(s, sp, inp, base, mem, b_prod);
    let traces = isolated_traces(lines, ctxs, init, ns);
    assert((sp.out_dtype is Bf16 || sp.out_dtype is F32) && view.batch_prod * view.heads
        * view.seq_len <= 16_777_216) by {
        reveal(ThreadMemView::valid);
    }
    lemma_grid_layout_bijection(env.layout, sp, l, inp, base, choices, view);
    let out_w = element::width(sp.out_dtype) as int;
    assert forall|t: int, m: int, u: int, k: int|
        occurrence(traces, t, m) && occurrence(traces, u, k) && t != u implies !conflicts(
        #[trigger] traces[t][m],
        #[trigger] traces[u][k],
    ) by {
        let (bt, ht, it, ct) = env.layout.thread_coords_tuple(view, ctxs[t]);
        let (bu, hu, iu, cu) = env.layout.thread_coords_tuple(view, ctxs[u]);
        lemma_thread_run_events(
            lines,
            ctxs[t],
            init,
            view,
            sp.mask,
            sp.abs_tol,
            (bt * (view.heads as int) + ht) * (view.seq_len as int) + it,
            bt * (view.kv_heads as int) + ht / (view.per_group as int),
            it,
            ct,
            ns[t],
        );
        lemma_thread_run_events(
            lines,
            ctxs[u],
            init,
            view,
            sp.mask,
            sp.abs_tol,
            (bu * (view.heads as int) + hu) * (view.seq_len as int) + iu,
            bu * (view.kv_heads as int) + hu / (view.per_group as int),
            iu,
            cu,
            ns[u],
        );
        let et = traces[t][m];
        let eu = traces[u][k];
        if m < traces[t].len() - 1 {
            assert(view.read_event_valid(traces[t].drop_last()[m]));
        }
        if k < traces[u].len() - 1 {
            assert(view.read_event_valid(traces[u].drop_last()[k]));
        }
        if et.is_write && eu.is_write {
            assert(m == traces[t].len() - 1 && k == traces[u].len() - 1);
            let idxt = ((bt * (view.heads as int) + ht) * (view.seq_len as int) + it) * 128 + ct;
            let idxu = ((bu * (view.heads as int) + hu) * (view.seq_len as int) + iu) * 128 + cu;
            if idxt == idxu {
                let rt = (bt * (view.heads as int) + ht) * (view.seq_len as int) + it;
                let ru = (bu * (view.heads as int) + hu) * (view.seq_len as int) + iu;
                lemma_fundamental_div_mod_converse(idxt, 128, rt, ct);
                lemma_fundamental_div_mod_converse(idxu, 128, ru, cu);
                lemma_fundamental_div_mod_converse(
                    rt,
                    view.seq_len as int,
                    bt * (view.heads as int) + ht,
                    it,
                );
                lemma_fundamental_div_mod_converse(
                    ru,
                    view.seq_len as int,
                    bu * (view.heads as int) + hu,
                    iu,
                );
                lemma_fundamental_div_mod_converse(
                    bt * (view.heads as int) + ht,
                    view.heads as int,
                    bt,
                    ht,
                );
                lemma_fundamental_div_mod_converse(
                    bu * (view.heads as int) + hu,
                    view.heads as int,
                    bu,
                    hu,
                );
                assert(tuple_to_thread(env.layout, view, bt, ht, it, ct) == tuple_to_thread(
                    env.layout,
                    view,
                    bu,
                    hu,
                    iu,
                    cu,
                ));
                assert(false);
            }
            assert(et.addr + et.width <= eu.addr || eu.addr + eu.width <= et.addr)
                by (nonlinear_arith)
                requires
                    idxt != idxu,
                    out_w == 2 || out_w == 4,
                    et.addr == view.out_base + out_w * idxt,
                    eu.addr == view.out_base + out_w * idxu,
                    et.width == out_w && eu.width == out_w,
            ;
        } else if et.is_write && !eu.is_write {
            assert(m == traces[t].len() - 1 && k < traces[u].len() - 1);
            assert(view.read_event_valid(traces[u].drop_last()[k]));
            let idxt = ((bt * (view.heads as int) + ht) * (view.seq_len as int) + it) * 128 + ct;
            assert(view.out_base <= et.addr && et.addr + et.width <= view.out_base + out_w * (
            view.q_elems() as int)) by (nonlinear_arith)
                requires
                    0 <= bt < view.batch_prod as int,
                    0 <= ht < view.heads as int,
                    0 <= it < view.seq_len as int,
                    0 <= ct < 128,
                    idxt == ((bt * (view.heads as int) + ht) * (view.seq_len as int) + it) * 128
                        + ct,
                    view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
                    out_w == 2 || out_w == 4,
                    et.addr == view.out_base + out_w * idxt,
                    et.width == out_w,
            ;
        } else if !et.is_write && eu.is_write {
            assert(m < traces[t].len() - 1 && k == traces[u].len() - 1);
            assert(view.read_event_valid(traces[t].drop_last()[m]));
            let idxu = ((bu * (view.heads as int) + hu) * (view.seq_len as int) + iu) * 128 + cu;
            assert(view.out_base <= eu.addr && eu.addr + eu.width <= view.out_base + out_w * (
            view.q_elems() as int)) by (nonlinear_arith)
                requires
                    0 <= bu < view.batch_prod as int,
                    0 <= hu < view.heads as int,
                    0 <= iu < view.seq_len as int,
                    0 <= cu < 128,
                    idxu == ((bu * (view.heads as int) + hu) * (view.seq_len as int) + iu) * 128
                        + cu,
                    view.q_elems() == view.batch_prod * view.heads * view.seq_len * 128,
                    out_w == 2 || out_w == 4,
                    eu.addr == view.out_base + out_w * idxu,
                    eu.width == out_w,
            ;
        }
    }
}

/// Pure event-level uniqueness of write addresses across flattened traces
/// when each thread emits exactly one write at its final event.
pub(super) proof fn lemma_unique_write_addrs(traces: Seq<Seq<MemoryEvent>>)
    requires
        conflict_free(traces),
        forall|t: int|
            0 <= t < traces.len() ==> {
                let ev = #[trigger] traces[t];
                ev.len() >= 1 && (forall|m: int|
                    0 <= m < ev.len() - 1 ==> !(#[trigger] ev[m]).is_write) && ev.last().is_write
                    && ev.last().width > 0
            },
    ensures
        forall|k1: int, k2: int|
            0 <= k1 < k2 < grid_events(traces).len() && (#[trigger] grid_events(
                traces,
            )[k1]).is_write && (#[trigger] grid_events(traces)[k2]).is_write ==> grid_events(
                traces,
            )[k1].addr != grid_events(traces)[k2].addr,
{
    let flat = grid_events(traces);
    assert forall|k1: int, k2: int|
        0 <= k1 < k2 < flat.len() && (#[trigger] flat[k1]).is_write && (
        #[trigger] flat[k2]).is_write implies flat[k1].addr != flat[k2].addr by {
        lemma_grid_origin(traces, k1);
        lemma_grid_origin(traces, k2);
        let (t1, m1) = grid_origin(traces, k1);
        let (t2, m2) = grid_origin(traces, k2);
        assert(m1 == traces[t1].len() - 1 && m2 == traces[t2].len() - 1);
        assert(t1 != t2);
        assert(!conflicts(traces[t1][m1], traces[t2][m2]));
    }
}

} // verus!
