//! Actual one-warp entry, register setup, fresh initialization and guard reuse.
//! The register prefix is a successful physical dispatch, not a caller-picked
//! endpoint. Freshness outside the dispatch history is an enclosing obligation.
use super::*;
use crate::geometry;
use crate::satisfaction::{
    self,
    grid::cta,
    grouped::realization::{self, Requests},
};
use tile::{
    binding,
    parameter::{self, setup},
};

pub mod panel;

verus! {

/// One legal choice of block and service streams. Neither a post-state nor
/// a guard result, descriptor address or release decision is an input.
pub ghost struct Entry {
    pub program: KernelProgram,
    pub base: ThreadContext,
    pub choices: spec_fn(nat, nat) -> int,
    pub memory: Map<int, int>,
    pub block: int,
    pub requests: Requests,
    pub dst: Reg64,
    pub map: binding::Descriptor,
    pub init: Arm,
    pub copy: Arm,
    pub lane: int,
}

impl Entry {
    pub open spec fn cta(self, g: Projection) -> barrier::Cta {
        let l = &g.launch;
        let cs = geometry::grid_contexts(l, self.base, self.choices);
        cta::launch(l, &self.program, cta::members(l, cs, self.block), self.memory)
    }

    pub open spec fn parameter(self, g: Projection) -> Option<Live> {
        let b = self.cta(g);
        parameter::step(&g.launch, g.placement, g.binding, b, realization::initial(b), 0)
    }

    pub open spec fn setup(self, g: Projection) -> Option<run::Trace> {
        let order = Seq::new((self.init.header - 1) as nat, |_: int| 0int);
        run::steps(
            &g.launch,
            g.placement,
            self.cta(g),
            self.requests,
            run::empty(self.parameter(g)->Some_0),
            order,
        )
    }

    pub open spec fn prefix(self, g: Projection) -> bool {
        let l = &g.launch;
        &&& geometry::grid_geometry(l) && l.block[0] == 32 && 0 <= self.block < geometry::grid_ctas(
            l,
        )
        &&& spec_mem_well_formed(self.memory) && placement::admissible(l, g.placement)
        &&& binding::descriptor(l, g.binding, self.map.map.map_id) == Some(self.map)
        &&& self.dst.id < self.program.reg_rd_count
        &&& g.lines == satisfaction::kernel_lines(&self.program)
        &&& 1 <= self.init.header < g.lines.len()
        &&& g.lines[0] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamTensorMap { dst_rd: self.dst, param_id: self.map.param_id },
        })
        &&& forall|i: int| 1 <= i < self.init.header ==> #[trigger] setup::register_only(g.lines[i])
        &&& self.setup(g) is Some
    }

    /// The two branches must use the same actual predicate register.
    /// Only its value at the first branch is supplied.
    pub open spec fn instructions(self, g: Projection) -> bool {
        let z = self.setup(g)->Some_0.live;
        let d = self.init;
        let t = z.xs[0].group.warp.threads[self.lane];
        let a = g.initial.address;
        &&& self.prefix(g)
        &&& g.initial == phase::start(a, 1)
        &&& d.at(g.lines, z.xs[0].group.warp, self.lane, d.header)
        &&& d.join == d.header + 2 && d.join + 2 < g.lines.len()
        &&& g.lines[d.header as int + 1] matches FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target, expected_arrivals: 1 },
        } && resolve_target(&g.launch, g.placement, spec_with_pc(t, d.header + 1), target) == Some(
            a,
        )
        &&& g.lines[d.join as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceProxyAsyncSharedCta,
        })
        &&& g.lines[d.join as int + 2] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
        &&& self.copy.valid(g.lines) && self.copy.header == d.join + 3
        &&& self.copy.join == self.copy.header + 3
        &&& g.lines[self.copy.header as int]->BranchIf_pred
            == g.lines[d.header as int]->BranchIf_pred
    }

    /// The word selected by the init, its join, the fence and the CTA
    /// acquire all use the same entry and service stream. Each partial
    /// projection below is justified by `lemma_guard`.
    #[verifier::opaque]
    pub open spec fn fetch(self, g: Projection) -> Fetch {
        let b = self.cta(g);
        let z = self.setup(g)->Some_0.live;
        let d = self.init;
        let before = d.next(z, 0, self.lane);
        let initialized = d.next(before, 0, self.lane);
        let fence = d.next(initialized, 0, self.lane);
        let after = packet::control(b, fence, 0);
        let t = before.xs[0].group.warp.threads[self.lane];
        let init = issue::issue(&g.launch, g.placement, b.lines, t, None)->Some_0;
        let path = seq![0int];
        let publication = Publication {
            cta: b,
            choices: self.requests,
            warp: 0,
            lane: self.lane,
            before,
            prior: None,
            init,
            initialized,
            intervening: path,
            fence,
            after,
        };
        let tr = run::steps(&g.launch, g.placement, b, self.requests, run::empty(after), path);
        Fetch { publication, prefix: path, live: tr->Some_0.live, warp: 0, lane: self.lane }
    }
}

pub proof fn lemma_setup(g: Projection, e: Entry)
    requires
        e.prefix(g),
    ensures
        ({
            let b = e.cta(g);
            let t = e.setup(g)->Some_0;
            &&& b.warps == 1 && b.lines == g.lines && b.init.mem == e.memory
            &&& e.parameter(g) is Some
            &&& parameter::loaded(
                &g.launch,
                g.binding,
                b,
                realization::initial(b),
                0,
                e.parameter(g)->Some_0,
                e.dst,
                e.map,
            )
            &&& setup::clean(b, t.live, e.init.header)
            &&& parameter::ready(&g.launch, g.placement, b, t.live, 0)
            &&& t.paths.len() == 1 && t.paths[0].len() + 1 == e.init.header
            &&& forall|i: int|
                0 <= i < t.paths[0].len() ==> setup::local(
                    b,
                    #[trigger] t.paths[0][i],
                    (i + 1) as nat,
                )
        }),
{
    hide(parameter::step);
    hide(parameter::loaded);
    hide(parameter::ready);
    hide(realization::initial);
    hide(geometry::grid_contexts);
    hide(satisfaction::kernel_lines);
    hide(placement::admissible);
    hide(binding::descriptor);
    hide(run::steps);
    hide(setup::clean);
    hide(setup::local);
    let b = e.cta(g);
    let y = parameter::lemma_entry(
        &g.launch,
        &e.program,
        e.base,
        e.choices,
        e.memory,
        e.block,
        0,
        g.placement,
        g.binding,
        e.dst,
        e.map,
    );
    assert(e.parameter(g) == Some(y));
    assert forall|i: int| 0 <= i < 32 implies {
        let t = #[trigger] y.xs[0].group.warp.threads[i];
        t.pc == 1 && t.mem == b.init.mem
    } by {}
    setup::lemma_start(&g.launch, g.placement, b, y);
    let order = Seq::new((e.init.header - 1) as nat, |_: int| 0int);
    let tr = setup::lemma_prefix(&g.launch, g.placement, b, e.requests, y, order);
    assert(e.setup(g) == Some(tr));
}

/// The control path is derived from the reached register-only prefix,
/// including the packet before the proxy fence and the first CTA release.
pub proof fn lemma_guard(g: Projection, e: Entry)
    requires
        e.instructions(g),
    ensures
        ({
            let pre = e.fetch(g);
            let b = e.cta(g);
            let z = e.setup(g)->Some_0.live;
            let w = pre.publication;
            &&& b.warps == 1 && b.lines == g.lines && b.init.mem == e.memory
            &&& 0 <= e.lane < 32
            &&& w.cta == b && w.choices == e.requests && pre.lane == e.lane && pre.warp == 0
            &&& w.before == e.init.next(z, 0, e.lane)
            &&& dispatch::apply(&g.launch, g.placement, b, e.requests, z, 0) == Some(w.before)
            &&& w.prior is None && w.init.phase == g.initial
            &&& publication::published(&g.launch, g.placement, w)
            &&& pre.prefix == seq![0int] && pre.live.seen == Map::empty()
            &&& pre.live.xs[0].visits == seq![e.init.join + 2]
            &&& pre.live.views[0].len() == 32 && guard(g, pre, e.copy)
            &&& forall|q: Request| #[trigger] prior(pre, q)
            &&& forall|a: int|
                0 <= a < 32 ==> (#[trigger] pre.live.xs[0].group.warp.threads[a]) == spec_with_pc(
                    z.xs[0].group.warp.threads[a],
                    e.copy.header,
                )
        }),
{
    hide(Entry::cta);
    hide(Entry::prefix);
    hide(Entry::setup);
    hide(parameter::loaded);
    hide(resolve_target);
    hide(placement::admissible);
    hide(dispatch::coherent);
    hide(dispatch::apply);
    hide(guard);
    hide(prior);
    hide(Arm::next);
    hide(Arm::valid);
    hide(issue::issue);
    hide(packet::control);
    hide(publication::published);
    hide(run::steps);
    hide(spec_state_well_formed);
    hide(rounds::full);
    lemma_setup(g, e);
    let b = e.cta(g);
    let z = e.setup(g)->Some_0.live;
    let lane = e.lane;
    assert(producer::attached(&g.launch, b));
    assert(publication::reserved(z.seen, g.initial.address));
    let (w, y) = publication::entry::lemma_entry(
        &g.launch,
        g.placement,
        b,
        e.requests,
        z,
        lane,
        e.init,
        g.initial.address,
        lane,
    );
    let pre = reentry::lemma_guard(g, z, e.init, e.copy, w, y, lane);
    reveal(Entry::fetch);
    assert(e.fetch(g) == pre);
    assert(z.xs[0].visits == Seq::<nat>::empty());
    assert(y.xs[0].visits =~= seq![e.init.join + 2]);
}

} // verus!
