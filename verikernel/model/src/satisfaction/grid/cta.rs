//! CTA-local shared state never contributes to another block's launch.
//! Each block has an independent placement, request stream, and physical
//! service witness. Only the final global effects are merged across blocks.
use super::*;
use crate::launch::placement::{self, Placement};
use crate::satisfaction::grouped::{
    self,
    barrier::{self, service, Cta},
    realization::{self, dispatch::timeline, Live, Requests},
};
use crate::warp::rounds::WarpState;
use verimath_model::analysis::Cut;

pub mod memory;
pub mod progress;

verus! {

/// Placement is a launch choice, not a successful-execution filter. Requests
/// need no validation: any preference not offered by the target is ignored.
pub ghost struct Environment {
    pub placements: spec_fn(int) -> Placement,
    pub requests: spec_fn(int) -> Requests,
}

pub open spec fn configured(l: &CoreLaunch, e: Environment) -> bool {
    forall|c: int| 0 <= c < grid_ctas(l) ==> placement::admissible(l, #[trigger] (e.placements)(c))
}

pub proof fn lemma_environment(l: &CoreLaunch) -> (e: Environment)
    requires
        placement::static_shared(l),
    ensures
        configured(l, e),
{
    let p = placement::lemma_placement(l, 0);
    Environment {
        placements: |_: int| p,
        requests: |_: int| |_: crate::satisfaction::grouped::publication::Issue| Seq::empty(),
    }
}

pub open spec fn warps(l: &CoreLaunch) -> int {
    l.block[0] as int / 32
}

pub open spec fn members(l: &CoreLaunch, contexts: Seq<ThreadContext>, c: int) -> Seq<ThreadContext>
    recommends
        0 <= c < grid_ctas(l),
        contexts.len() == grid_threads(l),
{
    let start = c * l.block[0];
    contexts.subrange(start, start + l.block[0])
}

/// Physical service obtains every response from the reached warp, shared
/// history and target rules. No callback is consulted for a work result.
pub open spec fn launch(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> Cta {
    Cta {
        contexts,
        lines: kernel_lines(p),
        init: spec_initial_state_for_program(p, mem),
        warps: warps(l) as nat,
        work: |_, _| None,
    }
}

pub proof fn lemma_extent(l: &CoreLaunch, c: int, contexts: Seq<ThreadContext>)
    requires
        grid_geometry(l),
        0 <= c < grid_ctas(l),
        contexts.len() == grid_threads(l),
    ensures
        0 <= c * l.block[0],
        c * l.block[0] + l.block[0] <= grid_threads(l),
        members(l, contexts, c).len() == l.block[0],
{
    crate::geometry::lemma_grid_index(l, c as nat, (l.block[0] - 1) as nat);
    vstd::arithmetic::mul::lemma_mul_inequality(0, c, l.block[0] as int);
}

pub proof fn lemma_launch(
    l: &CoreLaunch,
    p: &KernelProgram,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    mem: Map<int, int>,
    c: int,
)
    requires
        grid_geometry(l),
        l.block[0] % 32 == 0,
        0 <= c < grid_ctas(l),
    ensures
        ({
            let contexts = members(l, grid_contexts(l, base, choices), c);
            let b = launch(l, p, contexts, mem);
            &&& 1 <= warps(l) <= 32 && 32 * warps(l) == l.block[0]
            &&& barrier::fixed(b) && b.contexts[0].target_arch == l.target_arch
            &&& forall|t: int|
                0 <= t < l.block[0] ==> #[trigger] contexts[t] == grid_context(
                    l,
                    base,
                    (c * l.block[0] + t) as nat,
                    choices,
                )
        }),
{
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    lemma_extent(l, c, grid_contexts(l, base, choices));
    let contexts = members(l, grid_contexts(l, base, choices), c);
    let b = launch(l, p, contexts, mem);
    let a = barrier::lemma_launch(l, p, base, choices, mem, c as nat, b.work);
    assert(a.contexts =~= contexts) by {
        assert forall|t: int| 0 <= t < l.block[0] implies #[trigger] contexts[t]
            == a.contexts[t] by {
            crate::geometry::lemma_grid_index(l, c as nat, t as nat);
        }
    }
    assert(a == b);
    assert(a.contexts[0] == grid_context(l, base, (c * l.block[0]) as nat, choices));
}

/// A completed sequence is a proof witness. `realization::outcome` proves
/// progress and the same end image for every eligible service history.
pub ghost struct Return {
    pub done: Seq<int>,
    pub end: Live,
}

pub open spec fn returned(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    place: Placement,
    q: Requests,
    r: Return,
) -> bool {
    let b = launch(l, p, contexts, mem);
    &&& realization::execute(l, place, b, q, r.done) == Some(r.end)
    &&& grouped::finished(service::groups(r.end.xs))
    &&& r.end.xs.len() == warps(l)
    &&& needs_monitor(b.lines) ==> timeline::ordered(
        b,
        realization::trace(l, place, b, q, r.done)->Some_0,
    )
}

pub open spec fn family(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
) -> bool {
    let w = warps(l);
    &&& grid_geometry(l) && l.block[0] % 32 == 0 && contexts.len() == grid_threads(l)
    &&& blocks.len() == grid_ctas(l) && 0 < w
    &&& ends.len() == ns.len() == blocks.len() * w
    &&& forall|c: int|
        0 <= c < blocks.len() ==> returned(
            l,
            p,
            members(l, contexts, c),
            mem,
            (e.placements)(c),
            (e.requests)(c),
            #[trigger] blocks[c],
        )
    &&& forall|g: int|
        0 <= g < ends.len() ==> {
            let x = blocks[g / w].end.xs[g % w].group;
            &&& #[trigger] ends[g] == x.warp && ns[g] == x.round
        }
}

pub open spec fn completed(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    after: Map<int, int>,
    ends: Seq<WarpState>,
    words: Map<int, Cut>,
) -> bool {
    &&& family(l, p, contexts, mem, e, blocks, ns, ends)
    &&& joint::observed(s, p, inp, contexts, mem, after, ends, words)
}

pub open spec fn execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
) -> bool {
    exists|
        blocks: Seq<Return>,
        ns: Seq<nat>,
        after: Map<int, int>,
        ends: Seq<WarpState>,
        words: Map<int, Cut>,
    | #[trigger]
        completed(s, p, l, inp, contexts, mem, e, blocks, ns, after, ends, words)
}

/// Project a global warp back to the *one* block run that supplied all
/// its peers, rather than choosing a new execution for each inspected byte.
pub proof fn lemma_member(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    g: int,
)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        0 <= g < ends.len(),
    ensures
        ({
            let w = warps(l);
            let c = g / w;
            let h = g % w;
            let lanes = members(l, contexts, c);
            let b = launch(l, p, lanes, mem);
            let r = blocks[c];
            &&& contexts.len() == 32 * ends.len()
            &&& 0 <= c < blocks.len() && 0 <= h < w
            &&& g == c * w + h && b.warps == w
            &&& returned(l, p, lanes, mem, (e.placements)(c), (e.requests)(c), r)
            &&& ends[g] == r.end.xs[h].group.warp && ns[g] == r.end.xs[h].group.round
            &&& joint::members(contexts, g) == joint::members(lanes, h)
        }),
{
    // Projection uses the family witness, not another execution or monitor check.
    hide(returned);
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    let w = warps(l);
    let c = g / w;
    let h = g % w;
    let width = l.block[0] as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(g, w);
    vstd::arithmetic::mul::lemma_mul_is_associative(blocks.len() as int, w, 32);
    vstd::arithmetic::mul::lemma_mul_is_associative(c, w, 32);
    assert(0 <= c < blocks.len()) by {
        if c >= blocks.len() {
            vstd::arithmetic::mul::lemma_mul_inequality(blocks.len() as int, c, w);
        }
    }
    lemma_extent(l, c, contexts);
    assert(returned(
        l,
        p,
        members(l, contexts, c),
        mem,
        (e.placements)(c),
        (e.requests)(c),
        blocks[c],
    ));
    let lanes = members(l, contexts, c);
    assert(c * width + h * 32 == g * 32);
    assert(lanes.len() == width);
    assert(joint::members(contexts, g) =~= joint::members(lanes, h));
}

} // verus!
