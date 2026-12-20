//! Terminal event ownership and exact output values for the CTA family.
use super::cta_ctx::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_terminal_geom::*;
use super::cta_tma_tiles::*;
use super::spec_nd_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::online::spec_eval_out::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal;
use verikernel_model::ideal::IdealValues;
use verikernel_model::interference::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// The terminal proof needs the shared invariant and the run's final event log.
pub open spec fn tc_final(ctx: TcCtaCtx, run: Seq<CtaState>, g: TcCtaGhost) -> bool {
    &&& ctx.wf()
    &&& run.len() >= 1
    &&& cta_terminal(ctx.lines(), run.last())
    &&& tc_cta_inv(ctx, run.last(), g)
}

proof fn lemma_terminal_summary(ctx: TcCtaCtx, run: Seq<CtaState>, g: TcCtaGhost)
    requires
        tc_final(ctx, run, g),
    ensures
        run.last().events.len() == block_threads(&ctx.l),
        ctx.members()[0].params_u64 == ctx.base.params_u64,
        forall|ti: int|
            0 <= ti < ctx.geo().n_wgs * ctx.geo().d_halves ==> #[trigger] g.epi.store_retired[ti],
{
    lemma_prologue_geo_facts(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_output_shape(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_lines(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let st = run.last();
    assert(ctx.lines()[st.threads[0].pc as int] is Ret);
    assert(st.threads[0].pc == ctx.plan.pcs.ret_pc as nat);
    assert(tc_th_epi_ok(ctx, st, g, 0));
}

proof fn lemma_terminal_cell(ctx: TcCtaCtx, run: Seq<CtaState>, ghosts: Seq<TcCtaGhost>, pos: Shape)
    requires
        tc_final(ctx, run, ghosts[ctx.c]),
        inside(buffer_shape(&ctx.s, &ctx.inp, ctx.sp().out_buf as int), pos),
        ctx.c == tc_output_cta(ctx, pos),
    ensures
        ({
            let i = tc_owner_of(ctx, ghosts, pos).2;
            let e = run.last().events[0][i];
            let bits = le_bytes_to_bits(e.bytes);
            let val = out_expr_eval(&ctx.s, &ctx.inp, pos);
            let y = tc_out_ideal(ctx, pos[2], pos[3]);
            &&& 0 <= i < run.last().events[0].len()
            &&& e.is_write && valid_event_data(e)
            &&& event_at(&ctx.s, &ctx.inp, ctx.base, e, ctx.sp().out_buf, pos)
            &&& Storage::Bf16.finite(bits)
            &&& reference_finite_storable(Storage::Bf16, val)
            &&& match resolved_policy(&ctx.s, ctx.sp().out_buf as int) {
                Some(pol) => value_within(&pol, Storage::Bf16.decode(bits), val),
                None => false,
            }
            &&& run.last().global_ideal.get(e.addr) == Some(y)
            &&& quantity::agrees(val, Some(y))
        }),
{
    let g = ghosts[ctx.c];
    let st = run.last();
    let sp = ctx.sp();
    lemma_terminal_summary(ctx, run, g);
    lemma_owner_index(ctx, pos);
    lemma_epi_dtype(ctx);
    lemma_output_shape(ctx);
    let w = (pos[2] % (ctx.geo().br as int)) / 64;
    let dh = pos[3] / 64;
    let k = (pos[2] % 64) * 64 + pos[3] % 64;
    lemma_owner_forward(ctx, ghosts, w, dh, k);
    lemma_prologue_geo_facts(ctx);
    let ti = w * (ctx.geo().d_halves as int) + dh;
    let i = g.epi.store_ev_base[ti] + k;
    let e = st.events[0][i];
    reveal(tc_inv_events);
    lemma_q_tile_geom(ctx, w, dh);
    assert(g.epi.store_retired[ti]);
    assert(0 <= i < st.events[0].len());
    assert(event_at(&ctx.s, &ctx.inp, ctx.members()[0], e, sp.out_buf, pos));
    assert(valid_event_data(e));
    let bits = le_bytes_to_bits(e.bytes);
    assert(bits == e.bytes[0] + 256 * e.bytes[1] && 0 <= bits < 65536) by {
        reveal_with_fuel(le_bytes_to_bits, 3);
        assert(e.bytes.skip(1)[0] == e.bytes[1] && e.bytes.skip(1).skip(1).len() == 0);
    }
    assert(tc_out_bf16_ok(ctx, pos[2], pos[3], bits as u16));
    let val = out_expr_eval(&ctx.s, &ctx.inp, pos);
    let y = tc_out_ideal(ctx, pos[2], pos[3]);
    assert(input_valid(&ctx.s, &ctx.inp)) by {
        reveal(TcCtaCtx::wf);
        reveal(binding);
    }
    reveal(TcOnlineSpec::valid);
    lemma_out_storable_and_within(
        Storage::Bf16,
        val,
        y,
        Storage::Bf16.decode(bits),
        sp.abs_tol,
        sp.rel_tol,
        sp.scale,
    );
}

proof fn lemma_terminal_event(
    ctx: TcCtaCtx,
    run: Seq<CtaState>,
    ghosts: Seq<TcCtaGhost>,
    lt: int,
    i: int,
)
    requires
        tc_final(ctx, run, ghosts[ctx.c]),
        0 <= lt < block_threads(&ctx.l),
        0 <= i < run.last().events[lt].len(),
    ensures
        ({
            let s = &ctx.s;
            let inp = &ctx.inp;
            let base = ctx.base;
            let out_buf = ctx.sp().out_buf;
            let e = run.last().events[lt][i];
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
                exists|p: Shape|
                    inside(buffer_shape(s, inp, out_buf as int), p) && #[trigger] tc_owner_of(
                        ctx,
                        ghosts,
                        p,
                    ) == (ctx.c, lt, i) && event_at(s, inp, base, e, out_buf, p)
            }
        }),
{
    let g = ghosts[ctx.c];
    lemma_terminal_summary(ctx, run, g);
    lemma_output_shape(ctx);
    reveal(tc_inv_events);
    assert(lt == 0);
    let e = run.last().events[0][i];
    let sp = ctx.sp();
    if e.is_write {
        let (w, dh, k) = choose|w: int, dh: int, k: int|
            0 <= w < ctx.geo().n_wgs && 0 <= dh < ctx.geo().d_halves && 0 <= k < 4096
                && g.epi.store_retired[w * (ctx.geo().d_halves as int) + dh] && i
                == g.epi.store_ev_base[w * (ctx.geo().d_halves as int) + dh] + k && event_at(
                &ctx.s,
                &ctx.inp,
                ctx.members()[0],
                e,
                sp.out_buf,
                #[trigger] tc_out_pos(ctx, w, dh, k),
            );
        lemma_owner_forward(ctx, ghosts, w, dh, k);
        assert(event_at(&ctx.s, &ctx.inp, ctx.base, e, sp.out_buf, tc_out_pos(ctx, w, dh, k)));
    } else {
        let (rb, rp) = choose|rb: u32, rp: Shape|
            (rb == sp.q_buf || rb == sp.k_buf || rb == sp.v_buf) && readable_buffer(
                &ctx.s,
                rb as int,
            ) && #[trigger] event_at(&ctx.s, &ctx.inp, ctx.members()[0], e, rb, rp);
        assert(event_at(&ctx.s, &ctx.inp, ctx.base, e, rb, rp));
    }
}

/// Lift the final invariant of each CTA to the grid execution contract.
pub proof fn lemma_tc_terminal_family(
    ctx: TcCtaCtx,
    cta_runs: Seq<Seq<CtaState>>,
    ghosts: Seq<TcCtaGhost>,
)
    requires
        ctx.wf(),
        cta_runs.len() == grid_ctas(&ctx.l, &ctx.inp),
        ghosts.len() == cta_runs.len(),
        forall|c: int|
            0 <= c < cta_runs.len() ==> tc_final(
                TcCtaCtx { c, ..ctx },
                #[trigger] cta_runs[c],
                ghosts[c],
            ),
    ensures
        ({
            let s = &ctx.s;
            let p = &ctx.p;
            let l = &ctx.l;
            let inp = &ctx.inp;
            let contexts = ctx.grid_ctxs();
            let mem = ctx.mem;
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
    let s = &ctx.s;
    let p = &ctx.p;
    let l = &ctx.l;
    let inp = &ctx.inp;
    let contexts = ctx.grid_ctxs();
    let mem = ctx.mem;
    let base = ctx.base;
    let out_buf = ctx.sp().out_buf;
    let owner_of = |pos: Shape| tc_owner_of(ctx, ghosts, pos);
    let ideal_of = |pos: Shape|
        tc_nd_row_samples(s, inp, &ctx.sp(), pos[0], pos[1], pos[2], pos[3]).fold(
            0,
            ctx.sp().seq_len as int,
            Cut::point(0real),
        );
    let ideal_of = |pos: Shape| ideal_of(pos).numerator.div(ideal_of(pos).mass);
    lemma_epi_dtype(ctx);
    lemma_output_shape(ctx);
    lemma_prologue_geo_facts(ctx);
    assert(binding(s, l, inp, base, mem) && 0 < grid_ctas(l, inp)) by {
        reveal(TcCtaCtx::wf);
    }
    assert(0 < grid_threads(l, inp)) by (nonlinear_arith)
        requires
            0 < grid_ctas(l, inp),
            0 < block_threads(l),
            grid_threads(l, inp) == grid_ctas(l, inp) * block_threads(l),
    ;
    assert forall|c: int| 0 <= c < cta_runs.len() implies (#[trigger] cta_runs[c]).len() >= 1
        && cta_runs[c].last().events.len() == block_threads(l) by {
        lemma_terminal_summary(TcCtaCtx { c, ..ctx }, cta_runs[c], ghosts[c]);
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
        lemma_owner_index(ctx, pos);
        let c = tc_output_cta(ctx, pos);
        let cc = TcCtaCtx { c, ..ctx };
        lemma_terminal_cell(cc, cta_runs[c], ghosts, pos);
        assert(buffer_dtype_at(s, out_buf as int) == Storage::Bf16);
        assert(tc_owner_of(cc, ghosts, pos) == owner_of(pos));
        assert(tc_out_ideal(cc, pos[2], pos[3]) == ideal_of(pos)) by {
            lemma_owner_index(cc, pos);
            assert(cc.cta_batch() == pos[0] && cc.cta_head() == pos[1]);
        }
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
            exists|pos: Shape| #[trigger]
                inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos) == (c, lt, i)
                    && event_at(s, inp, base, e, out_buf, pos)
        }
    } by {
        lemma_terminal_event(TcCtaCtx { c, ..ctx }, cta_runs[c], ghosts, lt, i);
    }
    assert forall|c: int, a: int|
        0 <= c < cta_runs.len() && #[trigger] cta_runs[c].last().global_ideal.dom().contains(
            a,
        ) implies exists|pos: Shape|
        inside(buffer_shape(s, inp, out_buf as int), pos) && owner_of(pos).0 == c && a
            == cell_address(s, inp, base, out_buf, pos) by {
        let cc = TcCtaCtx { c, ..ctx };
        lemma_terminal_summary(cc, cta_runs[c], ghosts[c]);
        reveal(tc_inv_events);
        let (w, dh, k) = choose|w: int, dh: int, k: int|
            0 <= w < cc.geo().n_wgs && 0 <= dh < cc.geo().d_halves && 0 <= k < 4096
                && ghosts[c].epi.store_retired[w * (cc.geo().d_halves as int) + dh] && a
                == cell_address(
                s,
                inp,
                cc.members()[0],
                out_buf,
                #[trigger] tc_out_pos(cc, w, dh, k),
            );
        lemma_owner_forward(cc, ghosts, w, dh, k);
        assert(a == cell_address(s, inp, base, out_buf, tc_out_pos(cc, w, dh, k)));
    }
    reveal(TcOnlineSpec::valid);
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
