//! Simulation of an arbitrary CTA step, including concurrent TMA service.
use super::identity_step::*;
use super::inflight::*;
use super::load_service::*;
use super::rendezvous::{self, *};
use super::scalar_frame::*;
use super::simulation::*;

verus! {

pub ghost struct Move {
    pub b: Block,
    pub d: Change,
    pub z: Sync,
    pub u: CtaState,
    pub i: nat,
}

impl Move {
    pub open spec fn valid(self) -> bool {
        let a = self.d.a;
        &&& self.d.valid() && self.b.ctx.len() == 128
        &&& self.d.related(self.z, self.i)
        &&& a.scheduled() ==> self.d.synced(self.z, self.i)
        &&& !a.scheduled() ==> !a.extra(self.i)
        &&& self.b.step(a, self.z.x, self.u)
        &&& forall|t: int| 0 <= t < 128 ==> spec_state_well_formed(#[trigger] self.z.x.threads[t])
    }

    pub open spec fn follows(self, p: (CtaState, Epoch, nat)) -> bool {
        let (v, e, k) = p;
        let s = Sync { e, x: self.u, y: v };
        &&& self.b.step(self.d.b, self.z.y, v)
        &&& self.d.related(s, k)
        &&& self.d.a.scheduled() ==> self.d.synced(s, k)
    }

    pub open spec fn result(self) -> bool {
        let a = self.d.a;
        let i = self.i;
        &&& (exists|p: (CtaState, Epoch, nat)| #[trigger] self.follows(p)) || (a.scheduled()
            && a.extra(i) && self.u == a.early(self.z.x, i)) || (!a.scheduled() && self.d.related(
            self.z.pair(self.u, self.z.y),
            i,
        ))
    }

    proof fn intermediate(self, t: int)
        requires
            self.valid(),
            self.i != 0,
            0 <= t < 128,
            self.b.single(self.d.a, self.z.x, self.u, t),
        ensures
            self.result(),
    {
        let z = self.z;
        let d = self.d;
        let a = d.a;
        let x = z.x;
        let y = z.y;
        let i = self.i;
        let u = self.u;
        let pc = x.threads[t].pc;
        assert(a.follows(pc, i));
        assert(a.inside(pc));
        a.classify(pc);
        if !a.extra(pc) || a.scheduled() {
            reveal(cta_step_single_thread);
            assert(a.site(pc));
            assert(!(spec_step(a.lines, self.b.ctx[t], x.threads[t]) is Next));
            assert(false);
        }
        identity_step(self.b, a, x, u, t);
        assert(pc != i);
        assert forall|j: int| 0 <= j < 128 implies a.follows((#[trigger] u.threads[j]).pc, i) by {
            if j != t {
                assert(x.threads[j] == u.threads[j]);
            }
        }
        let ids = if i == a.entry() {
            Set::empty()
        } else {
            a.ids()
        };
        assert forall|j: int| 0 <= j < 128 implies {
            &&& lane_agrees(#[trigger] u.threads[j], y.threads[j], ids)
            &&& outside_ids(u.ideal_regs[j], y.ideal_regs[j], ids)
        } by {
            assert(lane_agrees(x.threads[j], y.threads[j], ids));
            assert(outside_ids(x.ideal_regs[j], y.ideal_regs[j], ids));
        }
        assert(d.related(z.pair(u, y), i));
    }

    proof fn exterior(self, v: CtaState)
        requires
            self.valid(),
            self.i == 0,
            cta_state_shapes(self.u, 128),
            self.d.a.outside(self.u),
            self.d.a.legal(self.u),
            self.z.pair(self.u, v).aligned(),
        ensures
            self.d.synced(self.z.pair(self.u, v), 0),
    {
        let z = self.z.pair(self.u, v);
        z.shapes();
        assert(self.d.b.outside(v));
    }

    proof fn group(self, pc: nat)
        requires
            self.valid(),
            self.b.warpgroup(self.d.a, self.z.x, self.u, pc),
        ensures
            self.result(),
    {
        let z = self.z;
        let d = self.d;
        let x = z.x;
        let i = self.i;
        let r = d.a;
        let b = self.b;
        let u = self.u;
        b.scope(r, x, u, 0, pc);
        r.classify(pc);
        assert(x.threads[0].pc == pc);
        if r.extra(pc) {
            assert(r.scheduled());
            if i == 0 {
                assert(!r.inside(pc));
                assert(false);
            }
            d.poised(z, i);
            assert(i == pc);
            d.extra_step(b, z, i, u);
        } else {
            if i != 0 && !r.scheduled() {
                z.reverse(d, i);
                d.flip().poised(z.flip(), i);
            }
            d.match_group(b, z, u, i, pc);
            let p = choose|p: (CtaState, Epoch, nat)| #[trigger] d.paired_step(b, z, u, pc, p);
            b.group(d.b, z.y, p.0, pc);
            assert(self.follows(p));
        }
    }

    pub proof fn simulate(self)
        requires
            self.valid(),
        ensures
            self.result(),
    {
        let z = self.z;
        let b = self.b;
        let d = self.d;
        let x = z.x;
        let u = self.u;
        let i = self.i;
        let r = d.a;
        b.cases(r, x, u);
        if exists|t: int| 0 <= t < 128 && #[trigger] b.single(r, x, u, t) {
            let t = choose|t: int| 0 <= t < 128 && #[trigger] b.single(r, x, u, t);
            if i != 0 {
                self.intermediate(t);
                return;
            }
            assert(!r.inside(x.threads[t].pc));
            let a = Single { b, d, z, u, t };
            a.transfer();
            let v = choose|v: CtaState| #[trigger] a.matches(v);
            self.exterior(v);
            b.one(d.b, z.y, v, t);
            assert(self.follows((v, z.e, 0)));
        } else if exists|pc: nat| #[trigger] b.warpgroup(r, x, u, pc) {
            let pc = choose|pc: nat| #[trigger] b.warpgroup(r, x, u, pc);
            self.group(pc);
        } else if exists|c: Chunk| #[trigger] c.step(b, x, u) {
            let c = choose|c: Chunk| #[trigger] c.step(b, x, u);
            c.transfer(b, d, z, u, i);
            let v = choose|v: CtaState| #[trigger]
                c.step(b, z.y, v) && d.related(z.pair(u, v), i) && (d.synced(z, i) ==> d.synced(
                    z.pair(u, v),
                    i,
                ));
            b.chunk(d.b, z.y, v, c);
            assert(self.follows((v, z.e, i)));
        } else {
            let pc = choose|pc: nat| #[trigger] barrier(r, x, u, pc);
            r.classify(pc);
            assert(x.threads[0].pc == pc);
            if i != 0 {
                assert(r.follows(pc, i));
                assert(r.inside(pc));
                assert(r.site(pc));
                assert(false);
            }
            rendezvous::transfer(d, z, u, pc);
            let v = barrier_post(z.y, pc);
            self.exterior(v);
            barrier_step(b, d.b, z.y, v, pc);
            assert(self.follows((v, z.e, 0)));
        }
    }
}

} // verus!
