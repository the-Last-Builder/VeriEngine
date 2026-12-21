//! Select service witnesses once per block, then project their warps into
//! the same global observation used for full-warp replay.
use super::super::ledger::group as ledger;
use super::super::replay::{block, group as replay};
use super::*;
use verikernel_model::satisfaction::grid::{cta, joint};
use verikernel_model::warp::rounds::WarpState;

verus! {

proof fn lemma_lanes(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: cta::Environment,
    runs: Seq<Run>,
    blocks: Seq<cta::Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
)
    requires
        cta::family(l, p, contexts, mem, e, blocks, ns, ends),
        runs.len() == grid_threads(l),
        forall|c: int|
            0 <= c < blocks.len() ==> block::represents(
                s,
                l,
                inp,
                cta::members(l, contexts, c),
                runs.subrange(c * l.block[0], c * l.block[0] + l.block[0]),
                #[trigger] blocks[c],
            ),
    ensures
        group::observed(s, inp, contexts, runs, ends),
{
    hide(cta::returned);
    hide(replay::represents);
    hide(group::observed);
    let w = cta::warps(l);
    vstd::arithmetic::mul::lemma_mul_inequality(1, blocks.len() as int, w);
    crate::model_proofs::satisfaction_grid::cta::lemma_member(
        l,
        p,
        contexts,
        mem,
        e,
        blocks,
        ns,
        ends,
        0,
    );
    assert forall|g: int| 0 <= g < ends.len() implies replay::represents(
        s,
        inp,
        joint::members(contexts, g),
        ledger::rows(runs, g),
        #[trigger] ends[g],
    ) by {
        crate::model_proofs::satisfaction_grid::cta::lemma_member(
            l,
            p,
            contexts,
            mem,
            e,
            blocks,
            ns,
            ends,
            g,
        );
        let c = g / w;
        let h = g % w;
        let start = c * l.block[0];
        let local = runs.subrange(start, start + l.block[0]);
        crate::model_proofs::satisfaction_grid::cta::lemma_extent(l, c, contexts);
        vstd::arithmetic::mul::lemma_mul_is_associative(c, w, 32);
        assert(start + 32 * h == 32 * g);
        assert(ledger::rows(runs, g) =~= local.subrange(32 * h, 32 * h + 32));
        assert(block::represents(s, l, inp, cta::members(l, contexts, c), local, blocks[c]));
        assert(ends[g] == blocks[c].end.xs[h].group.warp);
    }
    group::lemma_lanes(s, inp, contexts, runs, ends);
}

pub(super) proof fn lemma_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    e: cta::Environment,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        spec_valid(s),
        static_vectors(s),
        grid_geometry(l),
        l.block[0] % 32 == 0,
        cells::binding(s, inp, l.params@, base, mem),
        cta::configured(l, e),
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) != Some(Access::InOut),
        paired(runs, w, f),
        covered(s, w),
        outputs::verified(s, w, f),
        runs.len() == grid_threads(l),
        forall|c: int|
            0 <= c < grid_ctas(l) ==> #[trigger] block::returned(
                s,
                p,
                l,
                c,
                runs.subrange(c * l.block[0], c * l.block[0] + l.block[0]),
            ),
    ensures
        cta::execution(s, p, l, inp, grid_contexts(l, base, choices), mem, e),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_initial_state_for_program);
    hide(cta::returned);
    hide(block::represents);
    hide(group::observed);
    hide(joint::observed);
    hide(joint::memory::framed);
    lemma_grid_initial_state(s, p, l, inp, base, mem);
    let contexts = grid_contexts(l, base, choices);
    let width = l.block[0] as int;
    let blocks = Seq::new(
        grid_ctas(l) as nat,
        |c: int|
            {
                let members = cta::members(l, contexts, c);
                let local = runs.subrange(c * width, c * width + width);
                choose|r: cta::Return| #[trigger]
                    cta::returned(l, p, members, mem, (e.placements)(c), (e.requests)(c), r)
                        && block::represents(s, l, inp, members, local, r)
            },
    );
    assert forall|c: int| 0 <= c < blocks.len() implies {
        let members = cta::members(l, contexts, c);
        let local = runs.subrange(c * width, c * width + width);
        &&& cta::returned(
            l,
            p,
            members,
            mem,
            (e.placements)(c),
            (e.requests)(c),
            #[trigger] blocks[c],
        )
        &&& block::represents(s, l, inp, members, local, blocks[c])
    } by {
        crate::model_proofs::satisfaction_grid::cta::lemma_extent(l, c, contexts);
        let members = cta::members(l, contexts, c);
        let local = runs.subrange(c * width, c * width + width);
        assert(block::returned(s, p, l, c, local));
        assert(block::returned_for(
            s,
            p,
            l,
            inp,
            members,
            mem,
            (e.placements)(c),
            (e.requests)(c),
            local,
        ));
    }
    let n = cta::warps(l);
    let count = (blocks.len() * n) as nat;
    let ns = Seq::new(count, |g: int| blocks[g / n].end.xs[g % n].group.round);
    let ends = Seq::new(count, |g: int| blocks[g / n].end.xs[g % n].group.warp);
    vstd::arithmetic::mul::lemma_mul_inequality(1, blocks.len() as int, n);
    assert(cta::family(l, p, contexts, mem, e, blocks, ns, ends));
    lemma_lanes(s, p, l, inp, contexts, mem, e, runs, blocks, ns, ends);
    crate::model_proofs::satisfaction_grid::cta_memory::lemma_framed(
        l,
        p,
        contexts,
        mem,
        e,
        blocks,
        ns,
        ends,
    );
    let (after, words) = group::lemma_observation(
        s,
        p,
        l,
        inp,
        base,
        mem,
        choices,
        runs,
        w,
        f,
        ns,
        ends,
    );
    assert(cta::completed(s, p, l, inp, contexts, mem, e, blocks, ns, after, ends, words));
}

} // verus!
