//! One service history for all legal inputs, placements and matrix requests.
//! Register facts and staged shared data are projections of that same history.
use super::{
    banks::Warp,
    fragments::shared::{events, Shared},
    *,
};
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::satisfaction::{
    grid::{cta, joint},
    grouped::{barrier::Cta, realization::*},
};
use verikernel_model::warp::rounds;
use verimath_check::graph::formula::*;

pub(super) mod observation;

verus! {

/// One physical selection and the checker clocks before it ran.
pub ghost struct Selection {
    pub b: Cta,
    pub pre: dispatch::run::Trace,
    pub y: Live,
    pub rounds: Seq<usize>,
    pub g: usize,
    pub n: usize,
    pub pc: usize,
}

/// The complete quantified input to a block, independent of the service log.
pub ghost struct Invocation {
    pub inp: InputState,
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub choices: spec_fn(nat, nat) -> int,
    pub place: Placement,
    pub requests: Requests,
}

impl Invocation {
    pub(super) open spec fn valid(self, k: &Prepared) -> bool {
        cells::binding(&k.contract, &self.inp, k.launch.params@, self.base, self.mem)
            && placement::admissible(&k.launch, self.place)
    }

    pub(super) open spec fn block(self, k: &Prepared, c: int) -> Cta {
        let l = &k.launch;
        cta::launch(
            l,
            &k.program,
            cta::members(l, grid_contexts(l, self.base, self.choices), c),
            self.mem,
        )
    }
}

pub(super) open spec fn ordinal(l: &CoreLaunch, c: int, h: int) -> int {
    c * cta::warps(l) + h
}

/// These shape facts are needed by erased Rust as well. They do not depend on
/// finding a satisfying input, or on nonemptiness of a quantifier domain.
pub(super) open spec fn positioned(l: &CoreLaunch, c: int, h: int, a: &Warp) -> bool {
    &&& a.lanes@.len() == 32 && a.pairs@.len() == 32
    &&& forall|i: int|
        0 <= i < 32 ==> #[trigger] a.coords@[i] == thread_coords(
            l,
            (ordinal(l, c, h) * 32 + i) as nat,
        )
}

pub(super) open spec fn projected(
    k: &Prepared,
    c: int,
    x: Invocation,
    ws: Seq<Warp>,
    z: Live,
) -> bool {
    let b = x.block(k, c);
    &&& z.xs.len() == ws.len() && z.views.len() == ws.len()
    &&& forall|h: int|
        0 <= h < ws.len() ==> {
            let a = #[trigger] ws[h];
            let y = z.xs[h].group;
            &&& a.steps == y.round
            &&& a.ready(
                &k.contract,
                &x.inp,
                &k.launch,
                x.place,
                joint::members(b.contexts, h),
                y.warp,
                z.views[h],
            )
        }
}

pub(super) open spec fn reached(
    k: &Prepared,
    c: int,
    ws: Seq<Warp>,
    shared: &Shared,
    epoch: usize,
    g: int,
    end: Option<Option<nat>>,
    done: Seq<int>,
    x: Invocation,
) -> bool {
    let b = x.block(k, c);
    let result = execute(&k.launch, x.place, b, x.requests, done);
    let z = result->Some_0;
    &&& result is Some && service::fresh(z)
    &&& epochs::frontier(b, z.xs, epoch as nat, g, end)
    &&& projected(k, c, x, ws, z)
    &&& events::represents(
        &k.launch,
        x.place,
        shared.view(),
        z.seen,
        epoch,
        old_at(&k.contract, &x.inp),
    )
}

pub(super) open spec fn running(
    k: &Prepared,
    c: int,
    ws: Seq<Warp>,
    shared: &Shared,
    epoch: usize,
    g: int,
    end: Option<Option<nat>>,
    done: Seq<int>,
) -> bool {
    let l = &k.launch;
    &&& grid_geometry(l) && l.block[0] % 32 == 0 && 0 <= c < grid_ctas(l)
    &&& static_vectors(&k.contract) && k.module.lines@ == kernel_lines(&k.program) && k.jumps.bound(
        k.module.lines@,
    )
    &&& 0 <= g <= ws.len() == cta::warps(l) && shared.valid()
    &&& forall|h: int| 0 <= h < ws.len() ==> positioned(l, c, h, &(#[trigger] ws[h]))
    &&& forall|x: Invocation|
        x.valid(k) ==> #[trigger] reached(k, c, ws, shared, epoch, g, end, done, x)
}

/// All lane bindings refer to the original image. The block index selects a
/// contiguous slice, not a new choice stream starting at global thread zero.
pub(super) proof fn lemma_context(k: &Prepared, c: int, x: Invocation, h: int)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        0 <= c < grid_ctas(&k.launch),
        x.valid(k),
        0 <= h < cta::warps(&k.launch),
    ensures
        ({
            let l = &k.launch;
            let u = ordinal(l, c, h);
            let b = x.block(k, c);
            let members = joint::members(b.contexts, h);
            &&& u >= 0 && u * 32 + 32 <= grid_threads(l)
            &&& members == joint::members(grid_contexts(l, x.base, x.choices), u)
            &&& rounds::participants(members) && members[0].target_arch == l.target_arch
            &&& forall|i: int|
                0 <= i < 32 ==> {
                    let ctx = #[trigger] members[i];
                    &&& ctx.coords == thread_coords(l, (u * 32 + i) as nat)
                    &&& cells::binding(&k.contract, &x.inp, l.params@, ctx, x.mem)
                }
        }),
{
    hide(cells::binding);
    hide(placement::admissible);
    hide(kernel_lines);
    let l = &k.launch;
    let u = ordinal(l, c, h);
    let contexts = grid_contexts(l, x.base, x.choices);
    let b = x.block(k, c);
    let members = joint::members(b.contexts, h);
    crate::model_proofs::satisfaction_grid::cta::lemma_extent(l, c, contexts);
    vstd::arithmetic::mul::lemma_mul_is_associative(c, cta::warps(l), 32);
    assert(u * 32 == c * l.block[0] + 32 * h);
    crate::model_proofs::satisfaction_grid::joint::lemma_members(l, x.base, x.choices, u);
    assert(members =~= joint::members(contexts, u));
    assert forall|i: int| 0 <= i < 32 implies {
        let ctx = #[trigger] members[i];
        &&& ctx.coords == thread_coords(l, (u * 32 + i) as nat)
        &&& cells::binding(&k.contract, &x.inp, l.params@, ctx, x.mem)
    } by {
        lemma_grid_context_binding(
            &k.contract,
            l,
            &x.inp,
            x.base,
            x.mem,
            (u * 32 + i) as nat,
            x.choices,
            x.base.scalar_choices,
        );
    }
}

proof fn lemma_begin(k: &Prepared, c: int, ws: Seq<Warp>, shared: &Shared, x: Invocation)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        0 <= c < grid_ctas(&k.launch),
        x.valid(k),
        static_vectors(&k.contract),
        ws.len() == cta::warps(&k.launch),
        shared.view() == Map::empty(),
        forall|h: int|
            0 <= h < ws.len() ==> (#[trigger] ws[h]).initial(k, ordinal(&k.launch, c, h)),
    ensures
        reached(k, c, ws, shared, 0, 0, None, Seq::empty(), x),
{
    hide(execute);
    hide(service::fresh);
    hide(events::represents);
    hide(placement::admissible);
    hide(cells::binding);
    hide(Warp::ready);
    hide(Warp::initial);
    hide(kernel_lines);
    hide(spec_initial_state_for_program);
    let b = x.block(k, c);
    let l = &k.launch;
    crate::model_proofs::satisfaction_grid::cta::lemma_launch(
        l,
        &k.program,
        x.base,
        x.choices,
        x.mem,
        c,
    );
    let z = service::lemma_start(b, l, x.place, x.requests);
    events::lemma_empty(l, x.place, old_at(&k.contract, &x.inp));
    assert forall|h: int| 0 <= h < ws.len() implies {
        let a = #[trigger] ws[h];
        let y = z.xs[h].group;
        &&& a.steps == y.round
        &&& a.ready(
            &k.contract,
            &x.inp,
            l,
            x.place,
            joint::members(b.contexts, h),
            y.warp,
            z.views[h],
        )
    } by {
        lemma_context(k, c, x, h);
        ws[h].lemma_start(k, ordinal(l, c, h), &x.inp, x.base, x.mem, x.choices, x.place);
        assert(ws[h].steps == 0) by {
            reveal(Warp::initial);
        }
    }
}

pub(super) fn begin(k: &Prepared, c: u64) -> (out: Result<(Vec<Warp>, Shared), Stop>)
    requires
        grid_geometry(&k.launch),
        k.launch.block[0] % 32 == 0,
        c < grid_ctas(&k.launch),
        static_vectors(&k.contract),
        k.module.lines@ == kernel_lines(&k.program),
        k.jumps.bound(k.module.lines@),
    ensures
        out is Ok ==> running(k, c as int, out->Ok_0.0@, &out->Ok_0.1, 0, 0, None, Seq::empty()),
{
    let l = &k.launch;
    let count = (l.block[0] / 32) as usize;
    if count == 0 || count > 32 {
        return Err(Stop::RegisterLimit);
    }
    let Some(start) = c.checked_mul(count as u64) else {
        return Err(Stop::RegisterLimit);
    };
    let mut ws = Vec::<Warp>::with_capacity(count);
    while ws.len() < count
        invariant
            ws.len() <= count <= 32,
            l == &k.launch,
            start == c * cta::warps(l),
            forall|h: int|
                0 <= h < ws.len() ==> (#[trigger] ws@[h]).initial(k, ordinal(l, c as int, h)),
        decreases count - ws.len(),
    {
        let Some(u) = start.checked_add(ws.len() as u64) else {
            return Err(Stop::RegisterLimit);
        };
        let a = Warp::new(k, u)?;
        ws.push(a);
    }
    let shared = Shared::empty();
    proof {
        assert forall|x: Invocation| x.valid(k) implies #[trigger] reached(
            k,
            c as int,
            ws@,
            &shared,
            0,
            0,
            None,
            Seq::empty(),
            x,
        ) by {
            lemma_begin(k, c as int, ws@, &shared, x);
        }
    }
    Ok((ws, shared))
}

/// A change of generation requires an actual visit to this PC by every warp.
/// The sparse map is reused: no read, write or register is replayed here.
pub(super) proof fn lemma_release(
    k: &Prepared,
    c: int,
    ws: Seq<Warp>,
    shared: &Shared,
    epoch: usize,
    pc: nat,
    done: Seq<int>,
)
    requires
        running(k, c, ws, shared, epoch, ws.len() as int, Some(Some(pc)), done),
        epoch < usize::MAX,
    ensures
        running(k, c, ws, shared, (epoch + 1) as usize, 0, None, done),
{
    hide(execute);
    hide(service::fresh);
    hide(events::represents);
    hide(projected);
    hide(Invocation::valid);
    hide(positioned);
    assert forall|x: Invocation| x.valid(k) implies #[trigger] reached(
        k,
        c,
        ws,
        shared,
        (epoch + 1) as usize,
        0,
        None,
        done,
        x,
    ) by {
        assert(reached(k, c, ws, shared, epoch, ws.len() as int, Some(Some(pc)), done, x));
        let b = x.block(k, c);
        let z = execute(&k.launch, x.place, b, x.requests, done)->Some_0;
        epochs::lemma_next(b, z.xs, epoch as nat, pc);
        events::lemma_advance(
            &k.launch,
            x.place,
            shared.view(),
            z.seen,
            epoch,
            old_at(&k.contract, &x.inp),
        );
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::launch::TargetArch;

    #[test]
    fn each_block_owns_all_and_only_its_warps() {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.grid[0] = DimExpr::Const { val: 3 };
        l.block[0] = 96;
        let mut k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&program(Vec::new())).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        let (ws, _) = begin(&k, 2).unwrap();
        assert_eq!(ws.len(), 3);
        for (g, w) in ws.iter().enumerate() {
            for (i, coords) in w.coords.iter().enumerate() {
                assert_eq!(
                    (coords.cta_x, coords.tid_x, coords.lane_id),
                    (2, (32 * g + i) as u32, i as u32)
                );
            }
        }
        assert!(matches!(begin(&k, 3), Err(Stop::Control { pc: 0 })));
        assert!(matches!(begin(&k, u64::MAX), Err(Stop::RegisterLimit)));
        k.launch.block[0] = 33;
        assert!(matches!(begin(&k, 0), Err(Stop::Control { pc: 0 })));
    }
}
