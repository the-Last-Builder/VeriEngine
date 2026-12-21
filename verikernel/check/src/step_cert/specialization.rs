//! Replace a complete table of static grids by one runtime grid expression.
//! Re-encode the substituted descriptor at each point, including every ABI
//! and resource field. Two entries with equal PTX alone need not agree.
use super::*;
use crate::access::same_bytes;
use crate::scalar::verdict::*;
use verikernel_format::launch::*;
use verikernel_model::launch::{CoreLaunch, DimExpr};
use vstd::prelude::*;

verus! {

pub open spec fn grid_x(base: CoreLaunch, x: u64) -> CoreLaunch {
    CoreLaunch {
        grid: vstd::array::spec_array_update(base.grid, 0, DimExpr::Const { val: x }),
        ..base
    }
}

pub open spec fn point(b: Bucket, k: &CheckedKernel, base: CoreLaunch, ptx: Seq<u8>) -> bool {
    &&& b.min == b.max
    &&& canonical_launch(grid_x(base, b.min), b.launch@)
    &&& k.bound_to(b.spec@, b.program@, b.launch@) ==> certified(
        b.spec@,
        b.program@,
        b.launch@,
        ptx,
    )
}

pub open spec fn uniform(
    st: &Stage,
    ks: Seq<CheckedKernel>,
    base: CoreLaunch,
    ptx: Seq<u8>,
) -> bool {
    &&& 0 < ks.len() == st.buckets@.len()
    &&& canonical_launch(base, st.buckets@[0].launch@)
    &&& forall|i: int| 0 <= i < ks.len() ==> point(st.buckets@[i], &#[trigger] ks[i], base, ptx)
}

/// On success, grid.x can use this stage's dispatch parameter in place
/// of the first launch's constant. The returned PTX works at every point.
pub fn parameterize<'a, 'k>(checked: &'k CheckedStep<'a>, i: usize) -> (res: Option<
    (CoreLaunch, &'k [u8]),
>)
    ensures
        res is Some ==> {
            &&& i < checked.source().stages@.len()
            &&& i < checked.implementations().len()
            &&& uniform(
                &checked.source().stages@[i as int],
                checked.implementations()[i as int]@,
                res->Some_0.0,
                res->Some_0.1@,
            )
        },
{
    let step = checked.step();
    let kernels = checked.kernels();
    if i >= step.stages.len() || i >= kernels.len() {
        return None;
    }
    let st = &step.stages[i];
    let ks = kernels[i].as_slice();
    if ks.is_empty() || st.buckets.len() != ks.len() {
        return None;
    }
    let Ok(mut base) = read_launch(st.buckets[0].launch) else { return None };
    let initial = base.grid;
    let ghost original = base;
    let bytes = ks[0].emit();
    let mut i = 0usize;
    while i < ks.len()
        invariant
            0 < ks.len() == st.buckets@.len(),
            i <= ks.len(),
            base == original,
            initial == base.grid,
            forall|j: int| 0 <= j < i ==> point(st.buckets@[j], &#[trigger] ks@[j], base, bytes@),
        decreases ks.len() - i,
    {
        let b = &st.buckets[i];
        if b.min != b.max || !same_bytes(bytes, ks[i].emit()) {
            return None;
        }
        base.grid[0] = DimExpr::Const { val: b.min };
        let Ok(actual) = freeze_launch(&base) else { return None };
        if !same_bytes(b.launch, actual.as_slice()) {
            return None;
        }
        proof {
            assert(base == grid_x(original, b.min));
            assert(point(*b, &ks@[i as int], original, bytes@));
        }
        base.grid = initial;
        i += 1;
    }
    Some((base, bytes))
}

/// Evaluating the compact grid at any legal axis value obtains exactly
/// the canonical launch frame authorized by the unique selected bucket.
pub proof fn select(
    step: &Step,
    i: int,
    ks: Seq<CheckedKernel>,
    base: CoreLaunch,
    ptx: Seq<u8>,
    x: u64,
) -> (j: int)
    requires
        0 <= i < step.stages@.len(),
        certify::layer(step, i, ks),
        uniform(&step.stages@[i], ks, base, ptx),
        1 <= x <= step.maxima@[step.stages@[i].axis as int],
    ensures
        dispatch::unique(step.stages@[i].buckets@, ks.len() as int, x as int, j),
        canonical_launch(grid_x(base, x), step.stages@[i].buckets@[j].launch@),
        ({
            let b = step.stages@[i].buckets@[j];
            certified(b.spec@, b.program@, b.launch@, ptx)
        }),
{
    let st = &step.stages@[i];
    let n = ks.len() as int;
    assert(dispatch::covered(st.buckets@, n, x as int));
    let j = choose|j: int| dispatch::unique(st.buckets@, n, x as int, j);
    assert(point(st.buckets@[j], &ks[j], base, ptx));
    assert(certify::authorized(step, st, st.buckets@[j], &ks[j]));
    j
}

} // verus!
