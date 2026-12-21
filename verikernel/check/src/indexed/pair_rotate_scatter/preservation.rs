//! Uniqueness of the terminal lengths fixes the traces for one hardware
//! choice stream. Byte completion then fixes the entire memory image.
//! The frame applies to every return, including the protected page.
use super::*;
use crate::model_proofs::global_effects::core::*;
use crate::model_proofs::operational_state::*;

verus! {

pub open spec fn frame(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    c: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> bool {
    forall|ns: Seq<nat>, after: Map<int, int>| #[trigger]
        g::grid_return(s, p, inp, c, mem, ns, after) ==> forall|q: Shape| #[trigger]
            g::cell(s, inp, 6, q) && tensors::slot(q) != mapping::selected(inp) ==> {
                let a = g::cell_address(s, inp, c[0], 6, q);
                forall|k: int| a <= k < a + 4 ==> #[trigger] byte_unchanged(mem, after, k)
            }
}

pub open spec fn guarantee(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch) -> bool {
    forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        g::binding(s, l, &inp, base, mem) ==> frame(
            s,
            p,
            &inp,
            #[trigger] g::grid_contexts(l, &inp, base, choices),
            mem,
        )
}

proof fn lengths(h: Grid, ns: Seq<nat>, ms: Seq<nat>)
    requires
        isolated_returns(h.lines(), h.contexts(), h.init(), ns),
        isolated_returns(h.lines(), h.contexts(), h.init(), ms),
    ensures
        ns == ms,
{
    let l = h.lines();
    let z = h.init();
    assert forall|i: int| 0 <= i < ns.len() implies #[trigger] ns[i] == ms[i] by {
        let t = i as nat;
        let c = h.contexts()[i];
        let n = ns[t as int];
        let m = ms[t as int];
        let a = StepOutcome::Terminated(spec_trace_state_after(l, c, z, n));
        let b = StepOutcome::Terminated(spec_trace_state_after(l, c, z, m));
        assert(spec_trace_ends(l, c, z, n, a));
        assert(spec_trace_ends(l, c, z, m, b));
        lemma_trace_length_unique(l, c, z, n, m, a, b);
    }
    assert(ns =~= ms);
}

pub proof fn prove(h: Grid)
    requires
        geometry::setup(h),
        exists|ns: Seq<nat>, after: Map<int, int>|
            {
                &&& #[trigger] g::grid_return(&h.s, &h.p, &h.inp, h.contexts(), h.mem, ns, after)
                &&& forall|p: Shape| #[trigger]
                    h.valid(h.pos(p)) && (h.keep)(p) ==> image::preserved(h, after, p)
            },
    ensures
        frame(&h.s, &h.p, &h.inp, h.contexts(), h.mem),
{
    hide(program::program);
    hide(tensors::formula);
    let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
        {
            &&& #[trigger] g::grid_return(&h.s, &h.p, &h.inp, h.contexts(), h.mem, ns, after)
            &&& forall|p: Shape| #[trigger]
                h.valid(h.pos(p)) && (h.keep)(p) ==> image::preserved(h, after, p)
        };
    let c = h.contexts();
    assert(h.out() == 6);
    assert forall|ms: Seq<nat>, end: Map<int, int>| #[trigger]
        g::grid_return(&h.s, &h.p, &h.inp, c, h.mem, ms, end) implies forall|q: Shape| #[trigger]
        g::cell(&h.s, &h.inp, 6, q) && tensors::slot(q) != mapping::selected(&h.inp) ==> {
            let a = g::cell_address(&h.s, &h.inp, c[0], 6, q);
            forall|k: int| a <= k < a + 4 ==> #[trigger] byte_unchanged(h.mem, end, k)
        } by {
        lengths(h, ns, ms);
        lemma_grid_completion_unique(
            h.mem,
            after,
            end,
            isolated_traces(h.lines(), c, h.init(), ns),
        );
        assert forall|q: Shape| #[trigger]
            g::cell(&h.s, &h.inp, 6, q) && tensors::slot(q) != mapping::selected(
                &h.inp,
            ) implies image::preserved(h, end, q) by {
            assert(h.valid(h.pos(q)));
            assert((h.keep)(q));
            assert(h.pos(q).width(&h.s) == 4);
        }
    }
}

} // verus!
