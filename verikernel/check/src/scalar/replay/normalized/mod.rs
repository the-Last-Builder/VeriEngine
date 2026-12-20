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

mod after;
mod after_cell;
mod conflict;
mod coverage;
pub(super) mod dot;
pub(super) mod error;
pub(super) mod geometry;
pub(super) mod program;
mod sorts_dot;
mod sorts_outer;
pub(super) mod spec;
pub(in crate::scalar::replay) mod steps;

use after::*;
use conflict::*;
use coverage::*;
use geometry::*;
use program::*;
use sorts_outer::*;
use spec::*;

verus! {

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
