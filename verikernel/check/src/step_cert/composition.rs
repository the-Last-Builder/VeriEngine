//! Dispatch and sequential composition over a single runtime shape assignment.
//! Each selected kernel is a witness from the byte-level certification theorem.
use super::shape::*;
use super::*;
use crate::model_proofs::satisfaction::core::*;
use crate::model_proofs::satisfaction_grid::grid::*;
use crate::scalar::verdict::*;
use verikernel_format::{launch::*, operator::*, program::*};
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::global_effects::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::{MemoryEvent, ThreadContext};
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub ghost struct Selected {
    pub index: int,
    pub spec: OpSpec,
    pub program: KernelProgram,
    pub launch: CoreLaunch,
}

pub open spec fn fits(step: &Step, st: &Stage, env: Env, s: &OpSpec) -> bool {
    &&& forall|i: int|
        0 <= i < s.domain.dims@.len() ==> {
            let d = #[trigger] s.domain.dims@[i];
            &&& d.min <= env(i as u32) <= d.max
            &&& d.multiple_of > 0 && env(i as u32) % (d.multiple_of as int) == 0
        }
    &&& st.bindings@.len() == s.domain.buffers@.len() == s.effects.access@.len()
    &&& forall|i: int|
        0 <= i < st.bindings@.len() ==> {
            let a = #[trigger] st.bindings@[i];
            let v = s.domain.buffers@[i];
            let slot = step.slots@[a.slot as int];
            &&& a.slot < step.slots@.len()
            &&& a.access == s.effects.access@[i]
            &&& v.dtype == slot.dtype
            &&& shape(v.shape@, env) == Seq::new(
                slot.shape@.len(),
                |d: int| shape::value(contract::effective(st, i, slot.shape@[d]), env),
            )
        }
}

proof fn legal_at(maxima: Seq<u64>, env: Env, i: int)
    requires
        shape::legal(maxima, env),
        0 <= i < maxima.len(),
    ensures
        1 <= env(i as u32) <= maxima[i],
{
    assert(shape::valid_value(maxima, env, i));
}

proof fn fit(step: &Step, st: &Stage, env: Env, s: &OpSpec, b: Bucket)
    requires
        shape::legal(step.maxima@, env),
        st.axis < step.maxima@.len(),
        contract::conforms(step, st, b, s),
        dispatch::hit(b, env(st.axis as u32)),
    ensures
        fits(step, st, env, s),
{
    assert forall|i: int| 0 <= i < s.domain.dims@.len() implies {
        let d = #[trigger] s.domain.dims@[i];
        &&& d.min <= env(i as u32) <= d.max
        &&& d.multiple_of > 0 && env(i as u32) % (d.multiple_of as int) == 0
    } by {
        assert(i < step.maxima@.len());
        legal_at(step.maxima@, env, i);
        assert(env(i as u32) % 1 == 0);
    };
    assert forall|i: int| 0 <= i < st.bindings@.len() implies {
        let a = #[trigger] st.bindings@[i];
        let v = s.domain.buffers@[i];
        let slot = step.slots@[a.slot as int];
        &&& a.slot < step.slots@.len()
        &&& a.access == s.effects.access@[i]
        &&& v.dtype == slot.dtype
        &&& shape(v.shape@, env) == Seq::new(
            slot.shape@.len(),
            |d: int| shape::value(contract::effective(st, i, slot.shape@[d]), env),
        )
    } by {
        let v = s.domain.buffers@[i];
        let slot = step.slots@[st.bindings@[i].slot as int];
        let actual = shape(v.shape@, env);
        let expected = Seq::new(
            slot.shape@.len(),
            |d: int| shape::value(contract::effective(st, i, slot.shape@[d]), env),
        );
        assert forall|d: int| 0 <= d < v.shape@.len() implies #[trigger] actual[d]
            == expected[d] by {
            shape::axis_refines(
                contract::effective(st, i, slot.shape@[d]),
                v.shape@[d],
                st.axis,
                b,
                env,
            );
        };
        assert(actual =~= expected);
    };
}

pub open spec fn selected(
    step: &Step,
    i: int,
    env: Env,
    ks: Seq<CheckedKernel>,
    x: Selected,
) -> bool {
    let st = &step.stages@[i];
    let b = st.buckets@[x.index];
    &&& dispatch::unique(st.buckets@, st.buckets@.len() as int, env(st.axis as u32), x.index)
    &&& canonical_spec(x.spec, b.spec@)
    &&& canonical_program(x.program, b.program@)
    &&& canonical_launch(x.launch, b.launch@)
    &&& kernel_satisfies_spec(&x.spec, &x.program, &x.launch)
    &&& spec_ptx_refines_program(x.launch, x.program, ks[x.index].bytes())
    &&& x.launch.target_arch == step.target
    &&& wiring::ready(step, i)
    &&& contract::conforms(step, st, b, &x.spec)
    &&& fits(step, st, env, &x.spec)
}

pub proof fn select(step: &Step, i: int, env: Env, ks: Seq<CheckedKernel>) -> (x: Selected)
    requires
        certify::layer(step, i, ks),
        shape::legal(step.maxima@, env),
    ensures
        selected(step, i, env, ks, x),
{
    let st = &step.stages@[i];
    let v = env(st.axis as u32);
    let n = ks.len() as int;
    legal_at(step.maxima@, env, st.axis as int);
    assert(dispatch::covered(st.buckets@, n, v));
    let j = choose|j: int| dispatch::unique(st.buckets@, n, v, j);
    let b = st.buckets@[j];
    let ptx = ks[j].bytes();
    assert(crate::scalar::verdict::certified(b.spec@, b.program@, b.launch@, ptx));
    let (spec, program, launch) = choose|s: OpSpec, p: KernelProgram, l: CoreLaunch|
        #![trigger canonical_spec(s, b.spec@), canonical_program(p, b.program@), canonical_launch(l, b.launch@)]
        {
            &&& canonical_spec(s, b.spec@)
            &&& canonical_program(p, b.program@)
            &&& canonical_launch(l, b.launch@)
            &&& kernel_satisfies_spec(&s, &p, &l)
            &&& spec_ptx_refines_program(l, p, ptx)
        };
    fit(step, st, env, &spec, b);
    Selected { index: j, spec, program, launch }
}

pub open spec fn plan(
    step: &Step,
    env: Env,
    ks: Seq<Vec<CheckedKernel>>,
    xs: Seq<Selected>,
) -> bool {
    &&& xs.len() == step.stages@.len()
    &&& forall|i: int| 0 <= i < xs.len() ==> selected(step, i, env, ks[i]@, #[trigger] xs[i])
    &&& wiring::complete(step)
}

/// A single shape assignment simultaneously selects every stage in order.
/// All reads have a source, including those of overwritten activation scratch.
pub proof fn compose(step: &Step, env: Env, ks: Seq<Vec<CheckedKernel>>) -> (xs: Seq<Selected>)
    requires
        certify::composed(step, ks),
        shape::legal(step.maxima@, env),
    ensures
        plan(step, env, ks, xs),
{
    let xs = Seq::new(ks.len(), |i: int| choose|x: Selected| selected(step, i, env, ks[i]@, x));
    assert forall|i: int| 0 <= i < xs.len() implies selected(
        step,
        i,
        env,
        ks[i]@,
        #[trigger] xs[i],
    ) by {
        let x = select(step, i, env, ks[i]@);
        assert(exists|z: Selected| selected(step, i, env, ks[i]@, z));
    };
    xs
}

pub type Choices = spec_fn(nat, nat) -> int;

/// Physical grid and the completed global memory from which a stage
/// observation was obtained. Keep this provenance when composing stages.
pub ghost struct Grid {
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub ns: Seq<nat>,
    pub after: Map<int, int>,
    pub events: Seq<Seq<MemoryEvent>>,
}

pub open spec fn witness(
    x: &Selected,
    u: &InputState,
    stream: Choices,
    e: &Execution,
    g: Grid,
) -> bool {
    let s = &x.spec;
    let l = &x.launch;
    let contexts = general::grid_contexts(l, u, g.base, stream);
    &&& contexts.len() > 0
    &&& grid::executed(s, &x.program, l, u, contexts, g.mem, g.ns, g.after)
    &&& grid_completion(g.mem, g.after, g.events)
    &&& if static_abi_launch(s, l) {
        &&& cells::binding(s, u, l.params@, g.base, g.mem)
        &&& *e == cells::image::observation(s, u, contexts[0], g.after, g.events, Storage::F32)
    } else {
        &&& general::binding(s, l, u, g.base, g.mem)
        &&& *e == general::observation(s, u, contexts[0], g.after, g.events, Storage::F32)
    }
}

pub open spec fn realized(x: &Selected, u: &InputState, stream: Choices, e: &Execution) -> bool {
    &&& run_obligations(&x.spec, u, e)
    &&& exists|g: Grid| #[trigger] witness(x, u, stream, e, g)
}

/// Realizability still requires legal data values at the kernel boundary.
/// This is independent of the shape and access guarantees above.
pub proof fn execute(x: &Selected, input: &InputState, choices: Choices) -> (run: Execution)
    requires
        kernel_satisfies_spec(&x.spec, &x.program, &x.launch),
        input_valid(&x.spec, input),
    ensures
        realized(x, input, choices, &run),
{
    let s = &x.spec;
    let l = &x.launch;
    let (base, mem, ns, after) = lemma_kernel_realization(s, &x.program, l, input, choices);
    let contexts = general::grid_contexts(l, input, base, choices);
    let events = lemma_observation(s, &x.program, l, input, contexts, mem, ns, after);
    let run = if static_abi_launch(s, l) {
        cells::image::observation(s, input, contexts[0], after, events, Storage::F32)
    } else {
        general::observation(s, input, contexts[0], after, events, Storage::F32)
    };
    let g = Grid { base, mem, ns, after, events };
    assert(witness(x, input, choices, &run, g));
    run
}

} // verus!
