//! One converged `cvta.param.u64` selection, separate from scalar dispatch.
//! Neither the destination bits nor a map ID are inputs to the transition.
//! Outside entry the enclosing execution supplies the reached CTA snapshot.
use super::*;
use crate::geometry::*;
use crate::satisfaction::{
    self,
    grid::cta,
    grouped::{
        self,
        barrier::{self, Cta, Local},
        publication::Issue,
        realization::{self, dispatch, Live},
        Group,
    },
};
use crate::warp::{
    self,
    rounds::{self, words},
};

mod controls;
pub mod setup;

verus! {

/// The launch fixes both the physical warp membership and the register
/// capacities. A stale lane may not be replaced by a copy of lane zero.
pub open spec fn ready(l: &CoreLaunch, p: Placement, b: Cta, z: Live, g: int) -> bool {
    let c = b.contexts[0];
    let w = z.xs[g].group.warp;
    &&& barrier::eligible(b, z.xs, g) && dispatch::coherent(z)
    &&& grid_geometry(l) && b.warps * 32 == l.block[0] && placement::admissible(l, p)
    &&& c.target_arch == l.target_arch && c.coords.cta_x < grid_ctas(l) == c.coords.ncta_x
    &&& c.coords.cta_y == 0 && c.coords.cta_z == 0 && c.coords.ncta_y == 1 && c.coords.ncta_z == 1
    &&& rounds::full(w) && z.views[g].len() == 32 && warp::warp_ready(b.lines, w.threads)
    &&& forall|a: int| 0 <= a < 32 ==> spec_same_register_shape(b.init, #[trigger] w.threads[a])
}

pub open spec fn step(
    l: &CoreLaunch,
    p: Placement,
    binding: Binding,
    b: Cta,
    z: Live,
    g: int,
) -> Option<Live> {
    let x = z.xs[g];
    let w = x.group.warp;
    let loads = Seq::new(
        32,
        |a: int| load_param(l, binding, b.lines, b.contexts[32 * g + a], w.threads[a]),
    );
    if ready(l, p, b, z, g) && (forall|a: int| 0 <= a < 32 ==> (#[trigger] loads[a]) is Some) {
        let threads = Seq::new(32, |a: int| loads[a]->Some_0);
        let warp = rounds::WarpState { threads, ..w };
        let group = Group { round: x.group.round + 1, warp, ..x.group };
        Some(Live { xs: z.xs.update(g, Local { group, ..x }), ..z })
    } else {
        None
    }
}

pub open spec fn frame(b: Cta, z: Live, g: int, y: Live) -> bool {
    let x = z.xs[g];
    let t = y.xs[g];
    let u = x.group.warp;
    let v = t.group.warp;
    &&& barrier::eligible(b, y.xs, g) && dispatch::coherent(y)
    &&& y.seen == z.seen && y.views == z.views && y.xs.len() == z.xs.len()
    &&& forall|h: int| 0 <= h < b.warps && h != g ==> #[trigger] y.xs[h] == z.xs[h]
    &&& t.visits == x.visits && t.group.round == x.group.round + 1 && t.group.status is Ready
    &&& rounds::full(v) && v.ideals == u.ideals && v.traces == u.traces
    &&& y.views[g] == words::advance(b.lines, u, z.views[g])
}

/// Identify the same fetched parameter and the same address in every
/// lane, without identifying the other registers or the lane-local bytes.
pub open spec fn loaded(
    l: &CoreLaunch,
    binding: Binding,
    b: Cta,
    z: Live,
    g: int,
    y: Live,
    dst: Reg64,
    d: Descriptor,
) -> bool {
    let u = z.xs[g].group.warp;
    let v = y.xs[g].group.warp;
    &&& descriptor(l, binding, d.map.map_id) == Some(d)
    &&& d.address % 64 == 0 && 0 < d.address && d.address + 128 <= 18446744073709551616
    &&& dst.id < b.init.rd.len()
    &&& forall|a: int|
        0 <= a < 32 ==> {
            let c = b.contexts[32 * g + a];
            let s = u.threads[a];
            let t = #[trigger] v.threads[a];
            &&& c.target_arch == l.target_arch && c.coords.tid_x == 32 * g + a && c.coords.lane_id
                == a
            &&& c.coords.cta_x == b.contexts[0].coords.cta_x
            &&& s.pc == u.threads[0].pc && s.pc < b.lines.len()
            &&& b.lines[s.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::LoadParamTensorMap { dst_rd: dst, param_id: d.param_id },
            })
            &&& load_param(l, binding, b.lines, c, s) == Some(t)
            &&& t == spec_with_pc(spec_set_rd(s, dst.id, d.address), s.pc + 1)
            &&& t.pc == s.pc + 1 && spec_current_rd(t, dst) == Ok(d.address)
            &&& t.rd == s.rd.update(dst.id as int, Some(d.address))
            &&& t.r == s.r && t.h == s.h && t.f == s.f && t.p == s.p
            &&& t.mem == s.mem && t.scalar_ordinal == s.scalar_ordinal
            &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
        }
}

proof fn lemma_frame(
    l: &CoreLaunch,
    p: Placement,
    binding: Binding,
    b: Cta,
    z: Live,
    g: int,
    y: Live,
)
    requires
        step(l, p, binding, b, z, g) == Some(y),
    ensures
        frame(b, z, g, y),
{
    hide(placement::admissible);
    hide(grouped::publication::separated);
    hide(barrier::fixed);
    hide(descriptor);
    let x = z.xs[g];
    let w = x.group.warp;
    let loads = Seq::new(
        32,
        |a: int| load_param(l, binding, b.lines, b.contexts[32 * g + a], w.threads[a]),
    );
    assert(loads[0] is Some);
    assert(words::advance(b.lines, w, z.views[g]) =~= z.views[g]) by {
        assert forall|a: int| 0 <= a < 32 implies #[trigger] words::advance(
            b.lines,
            w,
            z.views[g],
        )[a] == z.views[g][a] by {
            assert(w.threads[a].pc == w.threads[0].pc);
        }
    }
    assert forall|i: Issue| #[trigger] y.seen.dom().contains(i) implies 0 <= i.0 < y.xs.len() && i.1
        < y.xs[i.0].group.round by {
        assert(i.1 < z.xs[i.0].group.round);
    }
    assert forall|k: int| 0 <= k < y.xs[g].visits.len() implies #[trigger] barrier::released(
        b,
        y.xs,
        k,
        y.xs[g].visits[k],
    ) by {
        assert(barrier::released(b, z.xs, k, x.visits[k]));
        assert forall|h: int| 0 <= h < y.xs.len() implies {
            let visits = (#[trigger] y.xs[h]).visits;
            &&& k < visits.len() && visits[k] == x.visits[k]
        } by {
            assert(y.xs[h].visits == z.xs[h].visits);
        }
    }
}

pub proof fn lemma_commit(
    l: &CoreLaunch,
    p: Placement,
    binding: Binding,
    b: Cta,
    z: Live,
    g: int,
    dst: Reg64,
    d: Descriptor,
) -> (y: Live)
    requires
        ready(l, p, b, z, g),
        descriptor(l, binding, d.map.map_id) == Some(d),
        dst.id < b.init.rd.len(),
        b.lines[z.xs[g].group.warp.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamTensorMap { dst_rd: dst, param_id: d.param_id },
        }),
    ensures
        step(l, p, binding, b, z, g) == Some(y),
        frame(b, z, g, y),
        loaded(l, binding, b, z, g, y, dst, d),
        z.xs[g].group.warp.threads[0].pc + 1 < b.lines.len() ==> ready(l, p, b, y, g),
{
    hide(descriptor);
    hide(load_param);
    hide(placement::admissible);
    hide(dispatch::coherent);
    hide(words::advance);
    hide(barrier::released);
    lemma_descriptor(l, binding, d.map.map_id, d);
    let w = z.xs[g].group.warp;
    let m = grouped::members(b.contexts, g);
    assert(rounds::participants(m));
    let loads = Seq::new(
        32,
        |a: int| load_param(l, binding, b.lines, b.contexts[32 * g + a], w.threads[a]),
    );
    assert forall|a: int| 0 <= a < 32 implies {
        let s = w.threads[a];
        let r = #[trigger] loads[a];
        let t = r->Some_0;
        &&& r is Some && spec_state_well_formed(t) && spec_same_register_shape(s, t)
        &&& t == spec_with_pc(spec_set_rd(s, dst.id, d.address), s.pc + 1)
    } by {
        assert(m[a] == b.contexts[32 * g + a]);
        assert(w.threads[a].pc == w.threads[0].pc);
        lemma_load_param(l, binding, b.lines, m[a], w.threads[a], dst, d);
    }
    assert(forall|a: int| 0 <= a < 32 ==> (#[trigger] loads[a]) is Some);
    let y = step(l, p, binding, b, z, g)->Some_0;
    lemma_frame(l, p, binding, b, z, g, y);
    let v = y.xs[g].group.warp;
    assert forall|a: int| 0 <= a < 32 implies {
        let t = #[trigger] v.threads[a];
        &&& loads[a] == Some(t) && m[a] == b.contexts[32 * g + a]
        &&& m[a].coords.tid_x == 32 * g + a
        &&& w.threads[a].pc == w.threads[0].pc
        &&& spec_current_rd(t, dst) == Ok(d.address)
    } by {
        assert(loads[a] is Some);
        assert(m[a] == b.contexts[32 * g + a]);
    }
    y
}

/// Invert any success, including one at a repeated PC with old `%rd` bits.
pub proof fn lemma_step(
    l: &CoreLaunch,
    p: Placement,
    binding: Binding,
    b: Cta,
    z: Live,
    g: int,
    y: Live,
) -> (result: (Reg64, Descriptor))
    requires
        step(l, p, binding, b, z, g) == Some(y),
    ensures
        ready(l, p, b, z, g),
        frame(b, z, g, y),
        loaded(l, binding, b, z, g, y, result.0, result.1),
        z.xs[g].group.warp.threads[0].pc + 1 < b.lines.len() ==> ready(l, p, b, y, g),
{
    hide(load_param);
    hide(descriptor);
    hide(frame);
    hide(loaded);
    hide(placement::admissible);
    let w = z.xs[g].group.warp;
    let s = w.threads[0];
    let loads = Seq::new(
        32,
        |a: int| load_param(l, binding, b.lines, b.contexts[32 * g + a], w.threads[a]),
    );
    assert(loads[0] is Some);
    let d = lemma_loaded(l, binding, b.lines, b.contexts[32 * g], s, loads[0]->Some_0);
    let dst = b.lines[s.pc as int]->Inst_inst->LoadParamTensorMap_dst_rd;
    lemma_commit(l, p, binding, b, z, g, dst, d);
    (dst, d)
}

/// No live-state or instruction-result premise. The entire block, including
/// every unselected warp, starts from the program's actual register banks.
pub proof fn lemma_entry(
    l: &CoreLaunch,
    prog: &KernelProgram,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    mem: Map<int, int>,
    block: int,
    g: int,
    p: Placement,
    binding: Binding,
    dst: Reg64,
    d: Descriptor,
) -> (y: Live)
    requires
        grid_geometry(l),
        l.block[0] % 32 == 0,
        0 <= block < grid_ctas(l),
        0 <= g < cta::warps(l),
        spec_mem_well_formed(mem),
        placement::admissible(l, p),
        descriptor(l, binding, d.map.map_id) == Some(d),
        dst.id < prog.reg_rd_count,
        satisfaction::kernel_lines(prog)[0] == (FlatPtxLine::Inst {
            inst: KernelInst::LoadParamTensorMap { dst_rd: dst, param_id: d.param_id },
        }),
    ensures
        ({
            let contexts = cta::members(l, grid_contexts(l, base, choices), block);
            let b = cta::launch(l, prog, contexts, mem);
            let z = realization::initial(b);
            let w = y.xs[g].group.warp;
            &&& b.lines == satisfaction::kernel_lines(prog) && b.init
                == spec_initial_state_for_program(prog, mem)
            &&& ready(l, p, b, z, g) && step(l, p, binding, b, z, g) == Some(y)
            &&& frame(b, z, g, y) && loaded(l, binding, b, z, g, y, dst, d)
            &&& ready(l, p, b, y, g) && y.xs[g].group.round == 1
            &&& forall|a: int|
                0 <= a < 32 ==> {
                    let t = #[trigger] w.threads[a];
                    &&& t == spec_with_pc(spec_set_rd(b.init, dst.id, d.address), 1)
                    &&& spec_state_reg_counts_match(t, prog) && t.pc == 1 && spec_current_rd(t, dst)
                        == Ok(d.address)
                }
        }),
{
    hide(descriptor);
    hide(load_param);
    hide(step);
    hide(placement::admissible);
    hide(spec_lower_body);
    hide(words::advance);
    cta::lemma_launch(l, prog, base, choices, mem, block);
    lemma_initial_state_well_formed(prog, mem);
    let contexts = cta::members(l, grid_contexts(l, base, choices), block);
    let b = cta::launch(l, prog, contexts, mem);
    let z = realization::initial(b);
    assert(contexts[0] == grid_context(l, base, (block * l.block[0]) as nat, choices));
    lemma_grid_index(l, block as nat, 0);
    assert(b.lines.len() >= 2);
    assert(ready(l, p, b, z, g));
    lemma_commit(l, p, binding, b, z, g, dst, d)
}

} // verus!
