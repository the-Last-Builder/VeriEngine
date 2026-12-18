//! Each contiguous CTA slice retains its own physical service witness.
use super::*;

verus! {

pub open spec fn blocks(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    n: int,
) -> bool {
    &&& runs.len() == n * l.block[0]
    &&& forall|c: int|
        0 <= c < n ==> #[trigger] replay::block::returned(
            s,
            p,
            l,
            c,
            runs.subrange(c * l.block[0], c * l.block[0] + l.block[0]),
        )
}

pub open spec fn assembled(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
) -> bool {
    &&& blocks(s, p, l, runs, grid_ctas(l) as int)
    &&& runs.len() == grid_threads(l)
    &&& paired(runs, w, f)
}

pub(super) proof fn lemma_extend_blocks(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    runs: Seq<Run>,
    added: Seq<Run>,
    c: int,
)
    requires
        grid_geometry(l),
        0 <= c < grid_ctas(l),
        blocks(s, p, l, runs, c),
        replay::block::returned(s, p, l, c, added),
    ensures
        blocks(s, p, l, runs + added, c + 1),
{
    let next = runs + added;
    let width = l.block[0] as int;
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(width, c, 1);
    assert(next.len() == (c + 1) * width);
    assert forall|j: int| 0 <= j < c + 1 implies #[trigger] replay::block::returned(
        s,
        p,
        l,
        j,
        next.subrange(j * width, j * width + width),
    ) by {
        let start = j * width;
        if j < c {
            vstd::arithmetic::mul::lemma_mul_inequality(0, j, width);
            vstd::arithmetic::mul::lemma_mul_inequality(j + 1, c, width);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(width, j, 1);
            assert(next.subrange(start, start + width) =~= runs.subrange(start, start + width));
            assert(replay::block::returned(s, p, l, j, runs.subrange(start, start + width)));
        } else {
            assert(j == c);
            assert(next.subrange(start, start + width) =~= added);
        }
    }
}

} // verus!
