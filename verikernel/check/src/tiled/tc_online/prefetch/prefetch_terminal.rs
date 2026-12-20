//! From a terminal family and its per-CTA invariants to the grid obligations.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_step_epi_geometry::*;
use super::prefetch_terminal_grid::*;
use super::prefetch_terminal_stores::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::ctx::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::IdealValues;
use verikernel_model::interference::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Exact unscaled reduction at a rank-two output coordinate.
pub open spec fn pf_ideal_of(inp: &InputState, lay: PrefetchLayout, pos: Shape) -> Cut {
    Cut::point(
        contraction_exact_real(
            inp,
            lay.lhs_buf as int,
            lay.rhs_buf as int,
            seq![],
            pos[0],
            pos[1],
            lay.k_val as nat,
        ),
    )
}

proof fn lemma_pf_reference_ideal(vc: TiledVerifyCtx, plan: &PrefetchPlan, pos: Shape)
    requires
        vc.wf(),
        plan.lay.valid(&vc.s, &vc.l, &plan.cs),
        inside(buffer_shape(&vc.s, &vc.inp, plan.lay.out_buf as int), pos),
    ensures
        ({
            let v = out_expr_eval(&vc.s, &vc.inp, pos);
            &&& v is Real && v->Real_0.valid
            &&& Cut::point(v->Real_0.x) == pf_ideal_of(&vc.inp, plan.lay, pos)
        }),
{
    assert(input_valid(&vc.s, &vc.inp)) by {
        reveal(TiledVerifyCtx::wf);
        reveal(binding);
    }
    reveal(PrefetchLayout::valid);
    assert(pos.subrange(0, 0) =~= Seq::<int>::empty());
    let v = out_expr_eval(&vc.s, &vc.inp, pos);
    assert(v is Real && v->Real_0.valid);
}

/// Connect the recorded bytes and ideal to the expression in the specification.
proof fn lemma_pf_owner_one(
    vc: TiledVerifyCtx,
    plan: &PrefetchPlan,
    runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PrefetchGhost>,
    pos: Shape,
)
    requires
        vc.wf(),
        plan.lay.valid(&vc.s, &vc.l, &plan.cs),
        pf_terminal_grid(vc, plan),
        runs.len() == vc.ctas(),
        ghosts.len() == vc.ctas(),
        forall|c: int|
            0 <= c < runs.len() ==> pf_returned(
                pf_cta_env(vc, plan, c),
                plan,
                ghosts[c],
                (#[trigger] runs[c]).last(),
            ),
        inside(buffer_shape(&vc.s, &vc.inp, plan.lay.out_buf as int), pos),
    ensures
        ({
            let s = &vc.s;
            let l = &vc.l;
            let inp = &vc.inp;
            let base = vc.base;
            let out = plan.lay.out_buf;
            let owner_of = |pos: Shape| pf_owner_of(plan.lay, ghosts, pos);
            let ideal_of = |q: Shape| pf_ideal_of(inp, plan.lay, q);
            {
                let (c, t, i) = owner_of(pos);
                let d = buffer_dtype_at(s, out as int);
                let st = runs[c].last();
                let e = st.events[t][i];
                let bits = le_bytes_to_bits(e.bytes);
                let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
                &&& 0 <= c < runs.len()
                &&& 0 <= t < block_threads(l) as int
                &&& 0 <= i < st.events[t].len()
                &&& e.is_write && event_at(s, inp, base, e, out, pos) && valid_event_data(e)
                &&& d.finite(bits)
                &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
                &&& match resolved_policy(s, out as int) {
                    Some(pol) => value_within(&pol, d.decode(bits), ref_v),
                    None => false,
                }
                &&& st.global_ideal.get(cell_address(s, inp, base, out, pos)) == Some(ideal_of(pos))
                &&& quantity::agrees(ref_v, Some(ideal_of(pos)))
            }
        }),
{
    let lay = plan.lay;
    lemma_pf_locate(vc, plan, pos);
    let (c, t, i) = pf_owner_of(lay, ghosts, pos);
    let se = pf_cta_env(vc, plan, c);
    let st = runs[c].last();
    let r = pos[0] % (lay.tile_m as int);
    let j = pos[1] % (lay.tile_n as int);
    lemma_pf_tile_pos(vc, plan, c, r, j);
    lemma_pf_stored_cell(se, plan, ghosts[c], st, r, j);
    let e = st.events[t][i];
    let a = cell_address(&vc.s, &vc.inp, vc.base, lay.out_buf, pos);
    assert(event_at(&vc.s, &vc.inp, vc.base, e, lay.out_buf, pos));
    assert(valid_event_data(e)) by {
        reveal(pf_events_inv);
    }
    assert(pf_out_cell_ok(se.rc, pos, e.bytes, st.global_ideal[a]));
    lemma_pf_reference_ideal(vc, plan, pos);
    reveal(pf_out_cell_ok);
    assert(st.global_ideal[a] == pf_ideal_of(&vc.inp, lay, pos));
}

proof fn lemma_pf_event_one(
    vc: TiledVerifyCtx,
    plan: &PrefetchPlan,
    runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PrefetchGhost>,
    idx: (int, int, int),
)
    requires
        pf_terminal_grid(vc, plan),
        runs.len() == vc.ctas(),
        ghosts.len() == vc.ctas(),
        0 <= idx.0 < runs.len(),
        0 <= idx.1 < block_threads(&vc.l),
        0 <= idx.2 < runs[idx.0].last().events[idx.1].len(),
        pf_returned(pf_cta_env(vc, plan, idx.0), plan, ghosts[idx.0], runs[idx.0].last()),
    ensures
        ({
            let s = &vc.s;
            let l = &vc.l;
            let inp = &vc.inp;
            let base = vc.base;
            let out = plan.lay.out_buf;
            let owner_of = |pos: Shape| pf_owner_of(plan.lay, ghosts, pos);
            let (c, t, i) = idx;
            {
                let e = runs[c].last().events[t][i];
                &&& valid_event_data(e)
                &&& if !e.is_write {
                    exists|b: u32, q: Shape|
                        b != out && readable_buffer(s, b as int) && #[trigger] event_at(
                            s,
                            inp,
                            base,
                            e,
                            b,
                            q,
                        )
                } else {
                    exists|pos: Shape|
                        inside(buffer_shape(s, inp, out as int), pos) && owner_of(pos) == (c, t, i)
                            && #[trigger] event_at(s, inp, base, e, out, pos)
                }
            }
        }),
{
    let (c, t, i) = idx;
    let se = pf_cta_env(vc, plan, c);
    let st = runs[c].last();
    let e = st.events[t][i];
    let out = plan.lay.out_buf;
    assert(valid_event_data(e)) by {
        reveal(pf_events_inv);
    }
    if e.is_write {
        let (r, j) = lemma_pf_write_cell(se, plan, ghosts[c], st, t, i);
        let pos = pf_tile_pos(se.rc, r, j);
        lemma_pf_tile_pos(vc, plan, c, r, j);
        lemma_pf_stored_cell(se, plan, ghosts[c], st, r, j);
        assert(pf_owner_of(plan.lay, ghosts, pos) == (c, t, i));
        assert(event_at(&vc.s, &vc.inp, vc.base, e, out, pos));
    } else {
        let ctx = se.rc.ctx0;
        lemma_pf_member(vc, plan, c);
        assert(exists|b: u32, q: Shape|
            b != out && readable_buffer(&vc.s, b as int) && #[trigger] event_at(
                &vc.s,
                &vc.inp,
                ctx,
                e,
                b,
                q,
            )) by {
            reveal(pf_events_inv);
        }
        let (b, q) = choose|b: u32, q: Shape|
            b != out && readable_buffer(&vc.s, b as int) && #[trigger] event_at(
                &vc.s,
                &vc.inp,
                ctx,
                e,
                b,
                q,
            );
        assert(event_at(&vc.s, &vc.inp, vc.base, e, b, q));
    }
}

proof fn lemma_pf_ideal_one(
    vc: TiledVerifyCtx,
    plan: &PrefetchPlan,
    runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PrefetchGhost>,
    c: int,
    a: int,
)
    requires
        pf_terminal_grid(vc, plan),
        runs.len() == vc.ctas(),
        ghosts.len() == vc.ctas(),
        0 <= c < runs.len(),
        runs[c].last().global_ideal.dom().contains(a),
        pf_returned(pf_cta_env(vc, plan, c), plan, ghosts[c], runs[c].last()),
    ensures
        ({
            let s = &vc.s;
            let inp = &vc.inp;
            let base = vc.base;
            let out = plan.lay.out_buf;
            let owner_of = |pos: Shape| pf_owner_of(plan.lay, ghosts, pos);
            exists|pos: Shape|
                inside(buffer_shape(s, inp, out as int), pos) && owner_of(pos).0 == c && a
                    == #[trigger] cell_address(s, inp, base, out, pos)
        }),
{
    let rc = pf_cta_env(vc, plan, c).rc;
    assert(exists|r: int, j: int| pf_in_tile(rc, r, j) && a == #[trigger] pf_local_addr(rc, r, j))
        by {
        reveal(pf_events_inv);
        let (r, j) = choose|r: int, j: int|
            0 <= r < rc.lay.tile_m && 0 <= j < rc.lay.tile_n && a == #[trigger] pf_out_cell_addr(
                rc,
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + j,
            );
        assert(a == pf_local_addr(rc, r, j));
    }
    let (r, j) = choose|r: int, j: int|
        pf_in_tile(rc, r, j) && a == #[trigger] pf_local_addr(rc, r, j);
    lemma_pf_tile_pos(vc, plan, c, r, j);
    let pos = pf_tile_pos(rc, r, j);
    assert(pf_owner_of(plan.lay, ghosts, pos).0 == c);
    assert(a == cell_address(&vc.s, &vc.inp, vc.base, plan.lay.out_buf, pos));
}

/// A terminal run per CTA determines the complete output image and all accesses.
pub proof fn lemma_pf_terminal_family(
    vc: TiledVerifyCtx,
    plan: &PrefetchPlan,
    runs: Seq<Seq<CtaState>>,
    ghosts: Seq<PrefetchGhost>,
)
    requires
        vc.wf(),
        pf_plan_valid(plan, &vc.s, &vc.p, &vc.l, vc.lines()),
        cta_terminal_family(&vc.s, &vc.p, &vc.l, &vc.inp, vc.contexts(), vc.mem, vc.svc, runs),
        ghosts.len() == vc.ctas(),
        forall|c: int|
            0 <= c < vc.ctas() ==> pf_cta_inv(
                pf_cta_env(vc, plan, c),
                plan,
                ghosts[c],
                (#[trigger] runs[c]).last(),
            ),
    ensures
        ({
            let s = &vc.s;
            let p = &vc.p;
            let l = &vc.l;
            let inp = &vc.inp;
            let mem = vc.mem;
            let contexts = vc.contexts();
            {
                let traces = cta_family_traces(l, inp, runs);
                let words = merged_cta_global_ideal(runs);
                let init = spec_initial_state_for_program(p, mem);
                &&& conflict_free(traces)
                &&& grid_event_data(traces)
                &&& cta_global_ideal_unique(runs)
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
            }
        }),
{
    let p = &vc.p;
    let mem = vc.mem;
    let contexts = vc.contexts();
    lemma_pf_terminal_grid(vc, plan);
    assert(runs.len() == vc.ctas() && (forall|c: int|
        0 <= c < runs.len() ==> {
            let run = #[trigger] runs[c];
            &&& run.len() >= 1
            &&& cta_terminal(vc.lines(), run.last())
        })) by {
        reveal(cta_terminal_family);
        reveal(cta_prefix);
    }
    assert forall|c: int| 0 <= c < runs.len() implies pf_returned(
        pf_cta_env(vc, plan, c),
        plan,
        ghosts[c],
        (#[trigger] runs[c]).last(),
    ) by {
        lemma_pf_returned(vc, plan, c, ghosts[c], runs[c].last());
    }
    let s = &vc.s;
    let l = &vc.l;
    let inp = &vc.inp;
    let base = vc.base;
    let out = plan.lay.out_buf;
    let owner_of = |pos: Shape| pf_owner_of(plan.lay, ghosts, pos);
    let ideal_of = |pos: Shape| pf_ideal_of(inp, plan.lay, pos);
    assert(plan.lay.valid(s, l, &plan.cs)) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert forall|pos: Shape| #[trigger] inside(buffer_shape(s, inp, out as int), pos) implies {
        let (c, t, i) = owner_of(pos);
        let d = buffer_dtype_at(s, out as int);
        let st = runs[c].last();
        let e = st.events[t][i];
        let bits = le_bytes_to_bits(e.bytes);
        let ref_v = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
        &&& 0 <= c < runs.len()
        &&& 0 <= t < block_threads(l) as int
        &&& 0 <= i < st.events[t].len()
        &&& e.is_write && event_at(s, inp, base, e, out, pos) && valid_event_data(e)
        &&& d.finite(bits)
        &&& (!s.numerics.require_finite || reference_finite_storable(d, ref_v))
        &&& match resolved_policy(s, out as int) {
            Some(pol) => value_within(&pol, d.decode(bits), ref_v),
            None => false,
        }
        &&& st.global_ideal.get(cell_address(s, inp, base, out, pos)) == Some(ideal_of(pos))
        &&& quantity::agrees(ref_v, Some(ideal_of(pos)))
    } by {
        lemma_pf_owner_one(vc, plan, runs, ghosts, pos);
    }
    assert forall|c: int, t: int, i: int|
        0 <= c < runs.len() && 0 <= t < block_threads(l) && 0 <= i
            < runs[c].last().events[t].len() implies {
        let e = #[trigger] runs[c].last().events[t][i];
        &&& valid_event_data(e)
        &&& if !e.is_write {
            exists|b: u32, q: Shape|
                b != out && readable_buffer(s, b as int) && #[trigger] event_at(
                    s,
                    inp,
                    base,
                    e,
                    b,
                    q,
                )
        } else {
            exists|pos: Shape|
                inside(buffer_shape(s, inp, out as int), pos) && owner_of(pos) == (c, t, i)
                    && #[trigger] event_at(s, inp, base, e, out, pos)
        }
    } by {
        lemma_pf_event_one(vc, plan, runs, ghosts, (c, t, i));
    }
    assert forall|c: int, a: int|
        0 <= c < runs.len() && #[trigger] runs[c].last().global_ideal.dom().contains(
            a,
        ) implies exists|pos: Shape|
        inside(buffer_shape(s, inp, out as int), pos) && owner_of(pos).0 == c && a
            == #[trigger] cell_address(s, inp, base, out, pos) by {
        lemma_pf_ideal_one(vc, plan, runs, ghosts, c, a);
    }
    assert(binding(s, l, inp, base, mem)) by {
        reveal(TiledVerifyCtx::wf);
    }
    assert forall|t: int| 0 <= t < contexts.len() implies (#[trigger] contexts[t]).params_u64
        == base.params_u64 by {}
    assert forall|c: int| 0 <= c < runs.len() implies (#[trigger] runs[c]).len() >= 1
        && runs[c].last().events.len() == block_threads(l) by {}
    reveal(PrefetchLayout::valid);
    lemma_cta_family_to_obligations(
        s,
        p,
        l,
        inp,
        base,
        contexts,
        mem,
        runs,
        out,
        owner_of,
        ideal_of,
    );
}

} // verus!
