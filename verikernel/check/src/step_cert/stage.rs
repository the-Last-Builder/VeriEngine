//! One store transition performs a local launch on each participating rank.
//! Only a verified collective result can escape a reduction into shared scratch.
use super::flow::*;
use super::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub open spec fn ranks(st: &Stage) -> nat {
    match &st.reduction {
        Some(r) => r.world_size as nat,
        None => 1,
    }
}

pub open spec fn allowed(p: &Plan, i: int, m: Image) -> bool {
    let st = &p.step.stages@[i];
    &&& forall|k: int| 0 <= k < ranks(st) ==> #[trigger] admissible(p, i, m, k)
    &&& st.reduction is Some ==> allreduce::permutation(&(p.order)(i), ranks(st) as int)
}

pub open spec fn inputs(p: &Plan, i: int, m: Image) -> Seq<InputState> {
    Seq::new(ranks(&p.step.stages@[i]), |k: int| input(p, i, m, k))
}

pub open spec fn runs(p: &Plan, i: int, m: Image) -> Seq<Execution> {
    Seq::new(
        ranks(&p.step.stages@[i]),
        |k: int|
            choose|run: Execution| #[trigger]
                composition::realized(&p.ops[i], &input(p, i, m, k), (p.choices)(i, k), &run),
    )
}

pub open spec fn line(p: &Plan, i: int, m: Image) -> partial::Line {
    |j: int| Storage::F32.decode(view(p, m, p.step.stages@[i].bindings@[0].slot, seq![j]))
}

pub open spec fn total(p: &Plan, i: int, m: Image) -> int {
    allreduce::sum(&(p.order)(i), collective::words(runs(p, i, m)))
}

pub open spec fn result(p: &Plan, i: int, m: Image, arg: u32, c: Shape) -> int {
    if p.step.stages@[i].reduction is Some {
        total(p, i, m)
    } else {
        (runs(p, i, m)[0].bits)(arg, c)
    }
}

pub open spec fn advance(p: &Plan, i: int, m: Image) -> Image {
    let st = &p.step.stages@[i];
    let args = st.bindings@;
    Image {
        buffers: |slot: usize, c: Shape|
            if wiring::produces(st, slot, None) {
                let arg = choose|a: int|
                    0 <= a < args.len() && wiring::writes(#[trigger] args[a], slot, None);
                result(p, i, m, arg as u32, c)
            } else {
                (m.buffers)(slot, c)
            },
        pages: frame::apply(args, runs(p, i, m)[0], m.pages),
    }
}

pub open spec fn observed(p: &Plan, i: int, m: Image, k: int) -> bool {
    let s = &p.ops[i].spec;
    let u = &inputs(p, i, m)[k];
    &&& input_valid(s, u)
    &&& composition::realized(&p.ops[i], u, (p.choices)(i, k), &runs(p, i, m)[k])
}

pub proof fn launch(p: &Plan, i: int, m: Image, k: int)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        allowed(p, i, m),
        0 <= k < ranks(&p.step.stages@[i]),
    ensures
        observed(p, i, m, k),
{
    let x = &p.ops[i];
    let u = &input(p, i, m, k);
    prepared(p, i, m, k);
    let stream = (p.choices)(i, k);
    let run = composition::execute(x, u, stream);
    assert(exists|e: Execution| #[trigger] composition::realized(x, u, stream, &e));
}

pub(super) proof fn slice(p: &Plan, i: int, m: Image, k: int, r: &Reduction)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        allowed(p, i, m),
        0 <= k < r.world_size,
        p.step.stages@[i].reduction == Some(*r),
    ensures
        partial::sliced(r, k, &inputs(p, i, m)[k], line(p, i, m)),
{
    let x = &p.ops[i];
    let st = &p.step.stages@[i];
    let u = &inputs(p, i, m)[k];
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, *x));
    assert(partition::valid(p.step, st));
    assert(wiring::allowed(p.step, i, st.bindings@[0]));
    assert(st.bindings@[0].page is None);
    launch(p, i, m, k);
    let sh = seq![r.width as int];
    assert(buffer_shape(&x.spec, u, 0) =~= sh);
    assert(buffer_input_ok(&x.spec, u, 0));
    assert forall|j: int| 0 <= j < r.width implies Storage::F32.decode(
        #[trigger] old_bits(u, 0, seq![j]),
    ) == line(p, i, m)(partition::index(r, k, j)) by {
        assert(inside(sh, seq![j]));
        assert(old_bits(u, 0, seq![j]) == read(p, i, m, k, 0, seq![j]));
    }
}

pub open spec fn reduced(p: &Plan, i: int, m: Image) -> bool {
    let st = &p.step.stages@[i];
    match &st.reduction {
        Some(r) => {
            let actual = total(p, i, m);
            let n = partition::start(r, r.world_size as int);
            &&& Storage::F32.finite(actual)
            &&& abs(Storage::F32.decode(actual) - partial::series(line(p, i, m), 0, n))
                <= parallel::bound(r)
        },
        None => true,
    }
}

pub proof fn run(p: &Plan, i: int, m: Image)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        allowed(p, i, m),
    ensures
        0 < ranks(&p.step.stages@[i]),
        forall|k: int| 0 <= k < ranks(&p.step.stages@[i]) ==> #[trigger] observed(p, i, m, k),
        reduced(p, i, m),
{
    let s = &p.ops[i].spec;
    let st = &p.step.stages@[i];
    assert(partition::valid(p.step, st));
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert forall|k: int| 0 <= k < ranks(st) implies #[trigger] observed(p, i, m, k) by {
        launch(p, i, m, k);
    }
    if let Some(r) = &st.reduction {
        let us = inputs(p, i, m);
        let es = runs(p, i, m);
        let x = line(p, i, m);
        assert forall|k: int| 0 <= k < es.len() implies {
            &&& input_valid(s, &us[k])
            &&& run_obligations(s, &us[k], &#[trigger] es[k])
            &&& partial::sliced(r, k, &us[k], x)
        } by {
            assert(observed(p, i, m, k));
            slice(p, i, m, k, r);
        }
        collective::equivalence(s, r, us, es, x, &(p.order)(i));
    }
}

} // verus!
