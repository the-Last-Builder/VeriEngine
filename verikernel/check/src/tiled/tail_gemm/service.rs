//! Universal execution for a fixed asynchronous service and for every
//! legal tensor-map binding, scalar stream and hardware placement.
use super::simulation::*;
use super::terminal::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::satisfaction::{self, general, grid as static_grid, *};
use verimath_model::opspec::semantics::*;

verus! {

impl Service {
    pub proof fn execute(self)
        requires
            self.valid(),
        ensures
            self.execution(self.p),
    {
        let s = &self.s;
        let p = &self.p;
        let l = &self.l;
        let inp = &self.inp;
        let ctx = self.ctx;
        let mem = self.mem;
        let svc = self.svc;
        reveal(cta_service_execution);
        assert forall|c: int, run: Seq<CtaState>|
            0 <= c < grid_ctas(l, inp) && #[trigger] cta_prefix(
                s,
                p,
                l,
                inp,
                svc,
                c,
                cta_members(l, ctx, c),
                mem,
                run,
            ) implies {
            let b = self.at(c).b;
            &&& cta_state_safe(s, l, inp, svc, c, b.place(), kernel_lines(p), b.ctx, run.last())
            &&& exists|e: Seq<CtaState>| #[trigger]
                cta_extension(s, l, inp, svc, c, b.place(), kernel_lines(p), b.ctx, run.last(), e)
        } by {
            self.block(c);
            let r = self.at(c);
            r.all_prefixes(run);
            let e = choose|e: Seq<CtaState>| #[trigger] r.b.extension(r.d.a, run.last(), e);
            assert(cta_extension(
                s,
                l,
                inp,
                svc,
                c,
                r.b.place(),
                kernel_lines(p),
                r.b.ctx,
                run.last(),
                e,
            ));
        }
        assert forall|a: Family| #[trigger]
            cta_terminal_family(s, p, l, inp, ctx, mem, svc, a) implies {
            let b = self.reference_family(a);
            &&& cta_terminal_family(s, &self.q, l, inp, ctx, mem, svc, b)
            &&& cta_family_traces(l, inp, a) == cta_family_traces(l, inp, b)
            &&& cta_global_ideal_unique(a)
            &&& merged_cta_global_ideal(a) == merged_cta_global_ideal(b)
        } by {
            let t = self.family(a);
            let b = self.reference_family(a);
            assert(self.terminal(self.q, b));
            merge(a, b);
        }
    }

    pub open spec fn reference_family(self, a: Family) -> Family {
        choose|b: Family| #[trigger]
            self.terminal(self.q, b) && agrees(a, b) && cta_family_traces(&self.l, &self.inp, a)
                == cta_family_traces(&self.l, &self.inp, b)
    }
}

pub proof fn transfer(s: &OpSpec, p: &KernelProgram, q: &KernelProgram, l: &CoreLaunch, d: Change)
    requires
        d.valid(),
        d.a.scheduled(),
        d.a.lines == kernel_lines(p),
        d.b.lines == kernel_lines(q),
        block_threads(l) == 128,
        !cells::pointers(s, l.params@),
        l.tensor_maps@.len() > 0,
        forall|mem: Map<int, int>| #[trigger]
            spec_initial_state_for_program(p, mem) == spec_initial_state_for_program(q, mem),
        general::abi_valid(s, p, l),
        general::program_valid(p, l),
        general::block_register_budget(p, l),
        satisfaction::kernel_satisfies_spec(s, q, l),
    ensures
        satisfaction::kernel_satisfies_spec(s, p, l),
{
    assert(!satisfaction::static_kernel_prelude(s, q, l));
    assert(general::kernel_satisfies_spec(s, q, l));
    assert(d.a.site(d.a.k));
    assert(d.b.site(d.b.k));
    assert(satisfaction::needs_cta(kernel_lines(p)));
    assert(satisfaction::needs_cta(kernel_lines(q)));
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        binding(s, l, &inp, base, mem) implies execution(
        s,
        p,
        l,
        &inp,
        #[trigger] grid_contexts(l, &inp, base, choices),
        mem,
    ) by {
        let ctx = grid_contexts(l, &inp, base, choices);
        assert(execution(s, q, l, &inp, ctx, mem));
        reveal(execution);
        assert forall|svc: AsyncService| #[trigger]
            async_service_configured(l, &inp, svc) implies cta_service_execution(
            s,
            p,
            l,
            &inp,
            ctx,
            mem,
            svc,
        ) by {
            let e = Service { s: *s, p: *p, q: *q, l: *l, inp, ctx, mem, svc, d };
            e.execute();
        }
    }
    assert(general::kernel_satisfies_spec(s, p, l));
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
        e: static_grid::cta::Environment,
    | #[trigger]
        cells::binding(s, &inp, l.params@, base, mem) && #[trigger] static_grid::cta::configured(
            l,
            e,
        ) implies static_grid::cta::execution(
        s,
        p,
        l,
        &inp,
        #[trigger] verikernel_model::geometry::grid_contexts(l, base, choices),
        mem,
        e,
    ) by {
        assert(cells::pointers(s, l.params@));
    }
}

} // verus!
