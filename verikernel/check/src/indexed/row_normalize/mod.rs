//! Weighted RMS normalization with optional residual addition. One full
//! warp reduces a row and revisits the same stripes to publish the result.
use super::code::Op;
use super::layout::*;
use super::rounding::*;
use super::trace::{Run, Snapshot, Source};
use super::*;
use config::*;
use row::Row;
use verikernel_model::machine::*;
use verikernel_model::satisfaction::grid::joint;
use verikernel_model::warp::rounds::{self, WarpState};

mod accumulation;
mod butterfly;
mod config;
mod exchange;
mod execution;
mod fold;
mod geometry;
mod graph;
mod history;
mod mean;
mod newton;
mod output;
mod program;
mod projection;
mod publish;
mod read;
mod reduction;
mod reference;
mod refinement;
mod reload;
mod root;
mod row;
mod scaling;
mod seed;
mod stages;
mod state;
mod stripe;
mod tolerance;
mod traversal;
mod warp;
mod witness;

verus! {

proof fn all(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, c: Config)
    requires
        contract::valid(s),
        launch::ready(s, p, l, true),
        tensors(s, c),
        graph::graph(s, c),
        geometry::launch(l),
        program::program(c, p, kernel_lines(p)),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(well_formed);
    hide(outputs_defined);
    hide(program::program);
    hide(graph::graph);
    hide(tensors);
    hide(launch::ready);
    hide(contract::valid);
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        g::binding(s, l, &inp, base, mem) implies contract::finished(
        s,
        p,
        l,
        &inp,
        #[trigger] g::grid_contexts(l, &inp, base, choices),
        mem,
    ) by {
        let h = Grid {
            s: *s,
            p: *p,
            l: *l,
            inp,
            base,
            mem,
            choices,
            owner: |q: Shape| geometry::owner(q),
            keep: |_: Shape| false,
        };
        assert(h.owner =~= (|q: Shape| geometry::owner(q)));
        assert(h.keep =~= (|_: Shape| false));
        execution::grid(h, c);
    }
    contract::certify(s, p, l, true);
}

pub(super) fn verify(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, m: &VerifiedPtxModule) -> (ok:
    bool)
    requires
        m.lines@ == kernel_lines(p),
        contract::valid(s),
        launch::ready(s, p, l, true),
    ensures
        ok ==> kernel_satisfies_spec(s, p, l),
{
    if !geometry::check(l) {
        return false;
    }
    let Some(c) = config::recognize(s) else {
        return false;
    };
    if !graph::recognize(s, c) || !program::recognize(c, p, &m.lines) {
        return false;
    }
    proof {
        all(s, p, l, c);
    }
    true
}

} // verus!
