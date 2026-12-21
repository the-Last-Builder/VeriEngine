//! Projection from one shared store into each selected kernel. The input
//! bits are the previous stage's actual outputs or the caller's initial data.
//! The caller is responsible for value ranges and uniqueness predicates.
use super::composition::*;
use super::*;
use crate::scalar::verdict::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub ghost struct Image {
    pub buffers: spec_fn(usize, Shape) -> int,
    pub pages: frame::Memory,
}

pub ghost struct Plan<'a> {
    pub step: &'a Step<'a>,
    pub kernels: Seq<Vec<CheckedKernel<'a>>>,
    pub env: shape::Env,
    pub ops: Seq<Selected>,
    pub order: spec_fn(int) -> allreduce::Order,
    pub choices: spec_fn(int, int) -> Choices,
}

pub open spec fn scheduled(p: &Plan) -> bool {
    &&& certify::composed(p.step, p.kernels)
    &&& shape::legal(p.step.maxima@, p.env)
    &&& composition::plan(p.step, p.env, p.kernels, p.ops)
}

pub proof fn schedule<'a>(
    checked: &CheckedStep<'a>,
    env: shape::Env,
    order: spec_fn(int) -> allreduce::Order,
    choices: spec_fn(int, int) -> Choices,
) -> (p: Plan<'a>)
    requires
        certify::composed(checked.source(), checked.implementations()),
        shape::legal(checked.source().maxima@, env),
    ensures
        p.step == checked.source(),
        p.kernels == checked.implementations(),
        p.env == env,
        p.order == order,
        p.choices == choices,
        scheduled(&p),
{
    let step = checked.source();
    let kernels = checked.implementations();
    let ops = compose(step, env, kernels);
    Plan { step, kernels, env, ops, order, choices }
}

pub open spec fn view(p: &Plan, m: Image, slot: usize, c: Shape) -> int {
    match p.step.slots@[slot as int].role {
        Role::Concat { left, right } => {
            let width = shape::value(p.step.slots@[left as int].shape@[0], p.env);
            if c[0] < width {
                (m.buffers)(left, c)
            } else {
                (m.buffers)(right, seq![c[0] - width])
            }
        },
        _ => (m.buffers)(slot, c),
    }
}

pub open spec fn read(p: &Plan, i: int, m: Image, rank: int, arg: int, c: Shape) -> int {
    let st = &p.step.stages@[i];
    let a = st.bindings@[arg];
    if let Some(index) = a.page {
        (m.pages)(Page { slot: a.slot, index }, c)
    } else if let Some(r) = &st.reduction {
        view(p, m, a.slot, seq![partition::index(r, rank, c[0])])
    } else {
        view(p, m, a.slot, c)
    }
}

pub open spec fn dimensions(p: &Plan, i: int, arg: int) -> Shape {
    let st = &p.step.stages@[i];
    let slot = p.step.slots@[st.bindings@[arg].slot as int];
    Seq::new(
        slot.shape@.len(),
        |d: int| shape::value(contract::effective(st, arg, slot.shape@[d]), p.env),
    )
}

pub open spec fn input(p: &Plan, i: int, m: Image, rank: int) -> InputState {
    let s = &p.ops[i].spec;
    InputState {
        dims: p.env,
        scalar_bits: |id: u32| (p.env)(s.domain.scalars@[id as int].binds_dim->Some_0),
        tensors: |arg: u32|
            bit_tensor(
                dimensions(p, i, arg as int),
                true,
                |c: Shape| read(p, i, m, rank, arg as int, c),
            ),
    }
}

pub open spec fn data(s: &OpSpec, u: &InputState, arg: int) -> bool {
    let b = &s.domain.buffers@[arg];
    let t = (u.tensors)(arg as u32);
    &&& forall|c: Shape|
        inside(t.dims, c) ==> input_bits_value_ok(b.dtype, #[trigger] (t.at)(c), b.value_range)
    &&& match b.elem_invariant {
        Some(inv) => elem_invariant_ok(inv, b.dtype, t, t.dims),
        None => true,
    }
}

pub open spec fn admissible(p: &Plan, i: int, m: Image, rank: int) -> bool {
    let args = p.step.stages@[i].bindings@;
    forall|j: int|
        0 <= j < args.len() && (#[trigger] args[j]).access != Access::Out ==> data(
            &p.ops[i].spec,
            &input(p, i, m, rank),
            j,
        )
}

proof fn extent_positive(p: &Plan, a: Axis)
    requires
        scheduled(p),
        shape::valid_axis(a, p.step.maxima@.len() as int),
    ensures
        shape::value(a, p.env) > 0,
{
    if let Axis::Rows { dim, width } = a {
        assert(shape::valid_value(p.step.maxima@, p.env, dim as int));
        assert((p.env)(dim as u32) * width > 0) by (nonlinear_arith)
            requires
                (p.env)(dim as u32) > 0,
                width > 0,
        ;
    }
}

pub proof fn geometry(p: &Plan, i: int, j: int)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        0 <= j < p.step.stages@[i].bindings@.len(),
    ensures
        positive(dimensions(p, i, j)),
        dimensions(p, i, j) == shape(p.ops[i].spec.domain.buffers@[j].shape@, p.env),
{
    let st = &p.step.stages@[i];
    let a = st.bindings@[j];
    let slot = p.step.slots@[a.slot as int];
    assert(selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(partition::valid(p.step, st));
    assert(shape::valid_slot(&slot, p.step.maxima@.len() as int));
    let sh = dimensions(p, i, j);
    assert forall|d: int| 0 <= d < sh.len() implies #[trigger] sh[d] > 0 by {
        let b = slot.shape@[d];
        assert(shape::valid_axis(b, p.step.maxima@.len() as int));
        extent_positive(p, contract::effective(st, j, b));
    }
}

proof fn scalar_value(s: &OpSpec, u: &InputState, k: int, dim: u32)
    requires
        0 <= k < s.domain.scalars@.len(),
        s.domain.scalars@[k].binds_dim == Some(dim),
        s.domain.scalars@[k].dtype == Storage::U32,
        s.domain.scalars@[k].value_range is None,
        dim < s.domain.dims@.len(),
        1 <= (u.dims)(dim) <= u32::MAX,
        (u.scalar_bits)(k as u32) == (u.dims)(dim),
    ensures
        scalar_input_ok(s, u, k),
{
    reveal(vstd::arithmetic::power::pow);
    assert(pow2(32) == 4294967296) by (compute);
    assert(Storage::U32.finite((u.dims)(dim)));
    assert(Storage::U32.decode((u.dims)(dim)) == (u.dims)(dim) as real);
}

proof fn scalar_ok(p: &Plan, i: int, m: Image, rank: int, k: int)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        0 <= k < p.ops[i].spec.domain.scalars@.len(),
    ensures
        scalar_input_ok(&p.ops[i].spec, &input(p, i, m, rank), k),
{
    let st = &p.step.stages@[i];
    let s = &p.ops[i].spec;
    let u = &input(p, i, m, rank);
    assert(selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(well_formed(s));
    let sc = s.domain.scalars@[k];
    let dim = sc.binds_dim->Some_0;
    assert(sc.binds_dim == Some(dim));
    assert(dim < s.domain.dims@.len());
    assert(dim < p.step.maxima@.len());
    assert(shape::valid_value(p.step.maxima@, p.env, dim as int));
    assert(p.step.maxima@[dim as int] <= u32::MAX);
    assert(0 <= k <= u32::MAX);
    scalar_value(s, u, k, dim);
}

proof fn argument_ok(p: &Plan, i: int, m: Image, rank: int, j: int)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        admissible(p, i, m, rank),
        0 <= j < p.ops[i].spec.domain.buffers@.len(),
    ensures
        buffer_input_ok(&p.ops[i].spec, &input(p, i, m, rank), j),
{
    let st = &p.step.stages@[i];
    let s = &p.ops[i].spec;
    let u = &input(p, i, m, rank);
    assert(selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(well_formed(s));
    geometry(p, i, j);
    let t = (u.tensors)(j as u32);
    assert(t.defined && t.dims == buffer_shape(s, u, j));
    let a = st.bindings@[j];
    if a.access != Access::Out {
        assert(data(s, u, j));
    }
}

pub proof fn prepared(p: &Plan, i: int, m: Image, rank: int)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        admissible(p, i, m, rank),
    ensures
        input_valid(&p.ops[i].spec, &input(p, i, m, rank)),
{
    let st = &p.step.stages@[i];
    let s = &p.ops[i].spec;
    let u = &input(p, i, m, rank);
    assert(selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(well_formed(s));
    assert forall|k: int| 0 <= k < s.domain.scalars@.len() implies #[trigger] scalar_input_ok(
        s,
        u,
        k,
    ) by {
        scalar_ok(p, i, m, rank, k);
    }
    assert forall|j: int| 0 <= j < s.domain.buffers@.len() implies #[trigger] buffer_input_ok(
        s,
        u,
        j,
    ) by {
        argument_ok(p, i, m, rank, j);
    }
    assert forall|d: int| 0 <= d < s.domain.dims@.len() implies #[trigger] dim_assignment_ok(
        s,
        u,
        d,
    ) by {
        let b = s.domain.dims@[d];
        assert(b.multiple_of > 0);
    }
    assert(domain_assumptions(s, u));
    assert(constraints_hold(s, u));
}

} // verus!
