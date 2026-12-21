//! Assemble per-CTA event ownership and execution obligations for the grid.
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::{WgEpiloguePlan, WgPlan};
use super::grid::*;
use super::terminal::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::ctx::TiledVerifyCtx;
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
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Access, Mode, OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_service(vc: TiledVerifyCtx, plan: WgPlan)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
    ensures
        cta_service_execution(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc),
{
    let s = &vc.s;
    let p = &vc.p;
    let l = &vc.l;
    let inp = &vc.inp;
    let contexts = vc.contexts();
    let ctas = vc.ctas();
    let base = vc.base;
    let mem = vc.mem;
    let svc = vc.svc;
    let lines = vc.lines();
    lemma_grid(vc, plan);
    assert forall|c: int, run: Seq<CtaState>|
        0 <= c < ctas && #[trigger] cta_prefix(
            s,
            p,
            l,
            inp,
            svc,
            c,
            cta_members(l, contexts, c),
            mem,
            run,
        ) implies {
        let place = (svc.placements)(c);
        let members = cta_members(l, contexts, c);
        &&& cta_state_safe(s, l, inp, svc, c, place, lines, members, run.last())
        &&& exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(s, l, inp, svc, c, place, lines, members, run.last(), ext)
    } by {
        lemma_member(vc, plan, c);
        let ctx = cta(vc, c);
        let g = super::lemma_wg_prefix_inv(ctx, plan, run);
        super::lemma_wg_canonical_drain(ctx, plan, run.last(), g);
    }
    assert forall|cta_runs: Seq<Seq<CtaState>>| #[trigger]
        cta_terminal_family(s, p, l, inp, contexts, mem, svc, cta_runs) implies {
        let traces = cta_family_traces(l, inp, cta_runs);
        let words = merged_cta_global_ideal(cta_runs);
        let init = spec_initial_state_for_program(p, mem);
        &&& conflict_free(traces)
        &&& grid_event_data(traces)
        &&& cta_global_ideal_unique(cta_runs)
        &&& (forall|t: int|
            0 <= t < traces.len() ==> accesses_allowed(s, inp, contexts[t], #[trigger] traces[t]))
        &&& store_coverage(s, inp, contexts[0], grid_events(traces))
        &&& (forall|after: Map<int, int>| #[trigger]
            grid_completion(mem, after, traces) ==> {
                &&& ideal_image_matches(
                    s,
                    inp,
                    contexts[0],
                    ThreadState { mem: after, ..init },
                    IdealValues { words, ..verikernel_model::ideal::empty_ideal() },
                )
                &&& run_obligations(
                    s,
                    inp,
                    &observation(s, inp, contexts[0], after, traces, Storage::F32),
                )
            })
    } by {
        lemma_family(vc, plan, cta_runs);
    }
    reveal(cta_service_execution);
}

#[verifier::rlimit(40)]
proof fn lemma_family(vc: TiledVerifyCtx, plan: WgPlan, cta_runs: Seq<Seq<CtaState>>)
    requires
        vc.wf(),
        wg_plan_valid(&vc.s, &vc.p, &vc.l, plan),
        cta_terminal_family(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc, cta_runs),
    ensures
        ({
            let s = &vc.s;
            let p = &vc.p;
            let l = &vc.l;
            let inp = &vc.inp;
            let contexts = vc.contexts();
            let mem = vc.mem;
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
                        IdealValues { words, ..verikernel_model::ideal::empty_ideal() },
                    )
                    &&& run_obligations(
                        s,
                        inp,
                        &observation(s, inp, contexts[0], after, traces, Storage::F32),
                    )
                })
        }),
{
    let s = &vc.s;
    let p = &vc.p;
    let l = &vc.l;
    let inp = &vc.inp;
    let contexts = vc.contexts();
    let ctas = vc.ctas();
    let base = vc.base;
    let mem = vc.mem;
    let svc = vc.svc;
    let lines = vc.lines();
    lemma_grid(vc, plan);
    let lay = plan.layout;
    let out_buf = lay.out_buf;
    let owner_of = |pos: Shape| owner(plan, pos);
    let ideal_of = |pos: Shape| super::terminal::exact(vc, plan, pos);
    assert(cta_runs.len() == ctas) by {
        reveal(cta_terminal_family);
    }
    assert forall|c: int| 0 <= c < ctas implies (#[trigger] cta_runs[c]).len() >= 1
        && cta_runs[c].last().events.len() == block_threads(l) by {
        let _ = lemma_terminal(vc, plan, cta_runs, c);
    }
    assert forall|pos: Shape| #[trigger] inside(buffer_shape(s, inp, out_buf as int), pos) implies {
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
            &&& cta_runs[c].last().global_ideal.get(cell_address(s, inp, base, out_buf, pos))
                == Some(ideal_of(pos))
            &&& quantity::agrees(ref_v, Some(ideal_of(pos)))
        }
    } by {
        lemma_owner(vc, plan, cta_runs, pos);
    }
    assert forall|c: int, lt: int, i: int|
        0 <= c < cta_runs.len() && 0 <= lt < block_threads(l) as int && 0 <= i
            < cta_runs[c].last().events[lt].len() implies {
        let e = #[trigger] cta_runs[c].last().events[lt][i];
        &&& valid_event_data(e)
        &&& if !e.is_write {
            exists|rb: u32, rp: Shape|
                rb != out_buf && readable_buffer(s, rb as int) && event_at(s, inp, base, e, rb, rp)
        } else {
            exists|pos: Shape|
                inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos) == (c, lt, i)
                    && event_at(s, inp, base, e, out_buf, pos)
        }
    } by {
        let ctx = cta(vc, c);
        let st = cta_runs[c].last();
        let e = st.events[lt][i];
        let g = lemma_terminal(vc, plan, cta_runs, c);
        lemma_member(vc, plan, c);
        reveal(wg_epi_inv);
        if lt < 128 {
            assert(lt == 0);
            let (rb, rp) = choose|rb: u32, rp: Shape|
                rb != out_buf && readable_buffer(s, rb as int) && #[trigger] event_at(
                    s,
                    inp,
                    ctx.ctx0(),
                    e,
                    rb,
                    rp,
                );
            assert(event_at(s, inp, base, e, rb, rp));
        } else {
            let pos = match plan.epilogue {
                WgEpiloguePlan::GlobalStore { .. } => {
                    let ct = lt - 128;
                    assert(i < g.epi.stores_done[ct]);
                    lemma_global_inverse(vc, plan, c, ct, i);
                    let (row, col) = wg_cell_coord(ctx, plan, ct, i);
                    seq![row, col]
                },
                WgEpiloguePlan::TmaStoreS2g { .. } => {
                    let m = lay.tile_m as int;
                    let n = lay.tile_n as int;
                    assert(lt == 128 && i < m * n);
                    lemma_fundamental_div_mod(i, n);
                    lemma_div_pos_is_pos(i, n);
                    assert(i / n < m) by (nonlinear_arith)
                        requires
                            i < m * n,
                            n > 0,
                            i == n * (i / n) + i % n,
                            i % n >= 0,
                    ;
                    lemma_inverse(vc, plan, c, i / n, i % n);
                    assert(i == i / n * n + i % n) by (nonlinear_arith)
                        requires
                            i == n * (i / n) + i % n,
                    ;
                    position(ctx, plan, i / n, i % n)
                },
            };
            assert(owner(plan, pos) == (c, lt, i));
            lemma_owner(vc, plan, cta_runs, pos);
            assert(event_at(s, inp, base, e, out_buf, pos));
        }
    }
    assert forall|c: int, a: int|
        0 <= c < cta_runs.len() && #[trigger] cta_runs[c].last().global_ideal.dom().contains(
            a,
        ) implies exists|pos: Shape|
        inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos).0 == c && a
            == cell_address(s, inp, base, out_buf, pos) by {
        let ctx = cta(vc, c);
        let g = lemma_terminal(vc, plan, cta_runs, c);
        lemma_member(vc, plan, c);
        reveal(wg_epi_inv);
        let pos = match plan.epilogue {
            WgEpiloguePlan::GlobalStore { .. } => {
                let (ct, k) = choose|ct: int, k: nat|
                    #![trigger wg_cell_coord(ctx,plan,ct,k as int)]
                    0 <= ct < lay.cons_threads() && k < g.epi.stores_done[ct] && a == cell_address(
                        s,
                        inp,
                        ctx.ctx0(),
                        out_buf,
                        seq![
                            wg_cell_coord(ctx, plan, ct, k as int).0,
                            wg_cell_coord(ctx, plan, ct, k as int).1,
                        ],
                    );
                lemma_global_inverse(vc, plan, c, ct, k as int);
                let (row, col) = wg_cell_coord(ctx, plan, ct, k as int);
                seq![row, col]
            },
            WgEpiloguePlan::TmaStoreS2g { .. } => {
                let (r, j) = choose|r: int, j: int|
                    0 <= r < lay.tile_m && 0 <= j < lay.tile_n && a == #[trigger] wg_out_cell_addr(
                        ctx,
                        plan,
                        r,
                        j,
                    );
                lemma_inverse(vc, plan, c, r, j);
                position(ctx, plan, r, j)
            },
        };
        assert(owner(plan, pos).0 == c && cell_address(s, inp, base, out_buf, pos) == a);
    }
    reveal(TiledVerifyCtx::wf);
    reveal(wg_plan_valid);
    reveal(wg_prelude_valid);
    reveal(ContractionSpec::valid);
    lemma_cta_family_to_obligations(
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
    );
}

} // verus!
