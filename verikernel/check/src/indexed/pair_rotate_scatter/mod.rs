//! Rotate a pair of split coordinates and scatter a key and value into
//! a paged, in-place tensor. Unselected cells retain their original bytes.
use super::layout::*;
use super::*;

mod bits;
mod error;
mod execution;
mod frame;
mod geometry;
mod graph;
mod lookup;
mod mapping;
mod preservation;
mod program;
mod reference;
mod rotation;
mod tensors;
mod values;

verus! {

proof fn run(h: Grid)
    requires
        contract::valid(&h.s),
        launch::ready(&h.s, &h.p, &h.l, false),
        tensors::tensors(&h.s),
        tensors::formula(&h.s),
        geometry::layout(h),
        program::program(&h.p, h.lines()),
        g::binding(&h.s, &h.l, &h.inp, h.base, h.mem),
    ensures
        outputs_defined(&h.s, &h.inp),
        g::execution(&h.s, &h.p, &h.l, &h.inp, h.contexts(), h.mem),
        preservation::frame(&h.s, &h.p, &h.inp, h.contexts(), h.mem),
{
    hide(well_formed);
    hide(program::program);
    hide(tensors::tensors);
    hide(tensors::formula);
    reveal(g::binding);
    contract::dimensions(&h.s, &h.inp);
    geometry::count(h);
    contract::begin(h);
    assert(geometry::setup(h));
    geometry::assign(h);
    assert forall|t: int| 0 <= t < h.contexts().len() implies #[trigger] completion::returns(
        h,
        t,
    ) by {
        execution::execute(h, t);
    }
    completion::scalar(h);
    preservation::prove(h);
}

proof fn all(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        contract::valid(s),
        launch::ready(s, p, l, false),
        tensors::tensors(s),
        tensors::formula(s),
        geometry::launch(l),
        program::program(p, kernel_lines(p)),
    ensures
        kernel_satisfies_spec(s, p, l),
        preservation::guarantee(s, p, l),
{
    hide(well_formed);
    hide(outputs_defined);
    hide(program::program);
    hide(tensors::tensors);
    hide(tensors::formula);
    hide(launch::ready);
    hide(contract::valid);
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        g::binding(s, l, &inp, base, mem) implies preservation::frame(
        s,
        p,
        &inp,
        g::grid_contexts(l, &inp, base, choices),
        mem,
    ) && contract::finished(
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
            keep: |q: Shape| tensors::slot(q) != mapping::selected(&inp),
        };
        assert(h.owner =~= (|q: Shape| geometry::owner(q)));
        assert(h.keep =~= (|q: Shape| tensors::slot(q) != mapping::selected(&h.inp)));
        run(h);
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
        ok ==> preservation::guarantee(s, p, l),
{
    if !geometry::check(l) || !program::check_program(p, &m.lines) {
        return false;
    }
    if !tensors::recognize(s) {
        return false;
    }
    proof {
        all(s, p, l);
    }
    true
}

} // verus!
