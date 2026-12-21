//! A warp copies a contiguous stripe of one indirectly selected row.
//! The CTA can include inactive warps in its final group of four rows.
use super::layout::*;
use super::*;

mod execution;
mod geometry;
mod program;
mod reference;

verus! {

proof fn run(h: Grid, n: u64)
    requires
        contract::valid(&h.s),
        launch::ready(&h.s, &h.p, &h.l, false),
        reference::tensors(&h.s, n),
        geometry::layout(h),
        program::program(&h.p, h.lines()),
        g::binding(&h.s, &h.l, &h.inp, h.base, h.mem),
    ensures
        outputs_defined(&h.s, &h.inp),
        g::execution(&h.s, &h.p, &h.l, &h.inp, h.contexts(), h.mem),
{
    hide(well_formed);
    hide(program::program);
    hide(reference::tensors);
    reveal(g::binding);
    contract::dimensions(&h.s, &h.inp);
    geometry::count(h);
    contract::begin(h);
    geometry::assign(h, n);
    assert(execution::setup(h, n));
    assert forall|t: int| 0 <= t < h.contexts().len() implies #[trigger] completion::returns(
        h,
        t,
    ) by {
        execution::execute(h, n, t);
    }
    completion::scalar(h);
}

proof fn all(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, n: u64)
    requires
        contract::valid(s),
        launch::ready(s, p, l, false),
        reference::tensors(s, n),
        geometry::launch(l),
        program::program(p, kernel_lines(p)),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(well_formed);
    hide(outputs_defined);
    hide(program::program);
    hide(reference::tensors);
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
        run(h, n);
    }
    contract::certify(s, p, l, false);
}

pub(super) fn verify(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, m: &VerifiedPtxModule) -> (ok:
    bool)
    requires
        m.lines@ == kernel_lines(p),
        contract::valid(s),
        launch::ready(s, p, l, false),
    ensures
        ok ==> kernel_satisfies_spec(s, p, l),
{
    if !geometry::check(l) || !program::check_program(p, &m.lines) {
        return false;
    }
    let Some(n) = reference::recognize(s) else {
        return false;
    };
    proof {
        all(s, p, l, n);
    }
    true
}

} // verus!
