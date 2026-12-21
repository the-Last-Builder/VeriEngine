//! A successful check binds every stage and guard to the original three
//! canonical frames and the PTX authorized by the kernel verifier.
use super::*;
use crate::scalar::verdict::*;
use verikernel_format::launch::*;
use verikernel_model::launch::{CoreLaunch, TargetArch};
use vstd::prelude::*;

verus! {

pub open spec fn authorized(step: &Step, st: &Stage, b: Bucket, k: &CheckedKernel) -> bool {
    &&& contract::canonical_contract(step, st, b)
    &&& forall|l: CoreLaunch| #[trigger]
        canonical_launch(l, b.launch@) ==> l.target_arch == step.target
    &&& k.bound_to(b.spec@, b.program@, b.launch@)
    &&& certified(b.spec@, b.program@, b.launch@, k.bytes())
}

pub open spec fn layer(step: &Step, i: int, kernels: Seq<CheckedKernel>) -> bool {
    let st = &step.stages@[i];
    &&& wiring::ready(step, i)
    &&& partition::valid(step, st)
    &&& st.axis < step.maxima@.len()
    &&& dispatch::cover(st.buckets@, st.buckets@.len() as int, step.maxima@[st.axis as int] as int)
    &&& kernels.len() == st.buckets@.len()
    &&& forall|j: int|
        0 <= j < kernels.len() ==> authorized(step, st, st.buckets@[j], &#[trigger] kernels[j])
}

pub open spec fn composed(step: &Step, kernels: Seq<Vec<CheckedKernel>>) -> bool {
    &&& shape::domain(step)
    &&& views::layout(step.slots@)
    &&& 0 < kernels.len() == step.stages@.len()
    &&& forall|i: int| 0 <= i < kernels.len() ==> layer(step, i, (#[trigger] kernels[i])@)
    &&& wiring::complete(step)
}

fn arch_matches(a: TargetArch, b: TargetArch) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!((a, b), (TargetArch::Sm90, TargetArch::Sm90) |
        (TargetArch::Sm90a, TargetArch::Sm90a) |
        (TargetArch::Sm120, TargetArch::Sm120) |
        (TargetArch::Sm120a, TargetArch::Sm120a))
}

fn kernel<'a>(step: &Step, st: &Stage, b: &Bucket<'a>, idx: usize) -> (res: Result<
    CheckedKernel<'a>,
    Issue,
>)
    ensures
        res is Ok ==> authorized(step, st, *b, &res->Ok_0),
{
    contract::check(step, st, b, idx)?;
    let Ok(l) = read_launch(b.launch) else { return Err(Issue::InvalidKernel { bucket: idx }) };
    if !arch_matches(step.target, l.target_arch) {
        return Err(Issue::WrongTarget { bucket: idx });
    }
    match verify(b.spec, b.program, b.launch, None).verdict {
        Verdict::Pass(k) => Ok(k),
        Verdict::Inconclusive(_) => Err(Issue::Inconclusive { bucket: idx }),
        _ => Err(Issue::InvalidKernel { bucket: idx }),
    }
}

fn check_stage<'a>(step: &Step<'a>, i: usize) -> (res: Result<Vec<CheckedKernel<'a>>, Issue>)
    requires
        i < step.stages@.len(),
    ensures
        res is Ok ==> layer(step, i as int, res->Ok_0@),
{
    let st = &step.stages[i];
    if st.axis >= step.maxima.len() {
        return Err(Issue::InvalidAxis);
    }
    wiring::check_stage(step, i)?;
    partition::check(step, st)?;
    dispatch::check(&st.buckets, step.maxima[st.axis])?;
    let mut row = Vec::new();
    let mut j = 0usize;
    while j < st.buckets.len()
        invariant
            j == row@.len() <= st.buckets@.len(),
            forall|p: int| 0 <= p < j ==> authorized(step, st, st.buckets@[p], &#[trigger] row@[p]),
        decreases st.buckets.len() - j,
    {
        row.push(kernel(step, st, &st.buckets[j], j)?);
        j += 1;
    }
    Ok(row)
}

/// Only a fully checked step can authorize downstream packaging.
pub struct CheckedStep<'a> {
    step: &'a Step<'a>,
    kernels: Vec<Vec<CheckedKernel<'a>>>,
    layout: layout::Layout,
}

impl<'a> CheckedStep<'a> {
    pub closed spec fn source(&self) -> &Step<'a> {
        self.step
    }

    pub closed spec fn implementations(&self) -> Seq<Vec<CheckedKernel<'a>>> {
        self.kernels@
    }

    pub fn step(&self) -> (s: &'a Step<'a>)
        ensures
            s == self.source(),
    {
        self.step
    }

    pub fn layout(&self) -> (l: &layout::Layout)
        ensures
            l == self.physical(),
    {
        &self.layout
    }

    pub closed spec fn physical(&self) -> &layout::Layout {
        &self.layout
    }

    pub fn kernels(&self) -> (k: &[Vec<CheckedKernel<'a>>])
        ensures
            k@ == self.implementations(),
    {
        self.kernels.as_slice()
    }
}

/// Check the entire step. Failures after the last stage concern declared
/// outputs or the exact set of modified physical pages.
pub fn verify_step<'a>(step: &'a Step<'a>) -> (res: Result<CheckedStep<'a>, StepError>)
    ensures
        res is Ok ==> res->Ok_0.source() == step && composed(step, res->Ok_0.implementations())
            && res->Ok_0.physical().describes(step.slots@),
{
    if step.stages.is_empty() {
        return Err(StepError { stage: 0, issue: Issue::EmptyStep });
    }
    if let Err(issue) = shape::check(step) {
        return Err(StepError { stage: 0, issue });
    }
    if let Err(issue) = views::check(&step.slots) {
        return Err(StepError { stage: 0, issue });
    }
    let layout = match layout::build(&step.slots) {
        Ok(l) => l,
        Err(issue) => return Err(StepError { stage: 0, issue }),
    };
    let mut kernels = Vec::<Vec<CheckedKernel>>::new();
    let mut i = 0usize;
    while i < step.stages.len()
        invariant
            i == kernels@.len() <= step.stages@.len(),
            forall|p: int| 0 <= p < i ==> layer(step, p, (#[trigger] kernels@[p])@),
        decreases step.stages.len() - i,
    {
        match check_stage(step, i) {
            Ok(row) => kernels.push(row),
            Err(issue) => return Err(StepError { stage: i, issue }),
        }
        i += 1;
    }
    if let Err(issue) = wiring::check_outputs(step) {
        return Err(StepError { stage: i, issue });
    }
    Ok(CheckedStep { step, kernels, layout })
}

} // verus!
