//! Preserve the monitored execution after one reached selection. The sole
//! runtime providers are the two slices returned by physical service.
use super::{selection::*, *};
use crate::scalar::replay::{
    banks::Warp,
    fragments::shared::Shared,
    operand_rows::Rows,
    packet::serve as joint,
    picks::Pick,
    retirement::proxy::Attempt,
    service as local,
    witness::{self, observation},
};
use verikernel_model::satisfaction::grouped::{
    barrier::warpgroup,
    realization::{self as physical, *},
};
use verikernel_model::warp::retirement as ordering;

verus! {

enum Providers {
    Ordinary(Option<Vec<Key>>),
    Packet(Option<Rows>),
}

impl Providers {
    spec fn keys(self) -> Seq<Key> {
        match self {
            Self::Ordinary(Some(v)) => v@,
            Self::Packet(Some(r)) => r.a@ + r.b@,
            _ => Seq::empty(),
        }
    }

    spec fn supplied(
        self,
        k: &Prepared,
        c: int,
        done: Seq<int>,
        g: int,
        n: int,
        pc: usize,
        x: Invocation,
    ) -> bool {
        match self {
            Self::Ordinary(v) => n == 1 && issue::recorded(k, c, done, g, pc, v, x),
            Self::Packet(rows) => joint::recorded(k, c, done, g, n, pc, rows, x),
        }
    }
}

proof fn lemma_physical(
    k: &Prepared,
    c: int,
    x: Invocation,
    done: Seq<int>,
    g: int,
    n: int,
    pc: usize,
    z: Live,
    src: Providers,
) -> (y: Live)
    requires
        x.valid(k),
        src.supplied(k, c, done, g, n, pc, x),
        execute(&k.launch, x.place, x.block(k, c), x.requests, done) == Some(z),
        local::fresh(z),
        0 <= g && (n == 1 || n == 4) && g + n <= z.xs.len(),
        pc < k.module.lines@.len(),
        ({
            let line = k.module.lines@[pc as int];
            line is Inst && warpgroup::collective(line->Inst_inst) ==> n == 4
        }),
    ensures
        ({
            let b = x.block(k, c);
            let l = &k.launch;
            let log = trace(l, x.place, b, x.requests, done);
            let e = y.seen.get((g, z.xs[g].group.round));
            let line = k.module.lines@[pc as int];
            &&& log is Some && log->Some_0.live == z
            &&& trace(l, x.place, b, x.requests, done.push(g)) == Some(
                run::record(b, log->Some_0, g, y),
            )
            &&& dispatch::apply(l, x.place, b, x.requests, z, g) == Some(y)
            &&& warpgroup::width(b, z.xs, g) == n
            &&& observation::exact(l, x.place, src.keys(), e)
            &&& e is Some ==> {
                let op = line->Inst_inst;
                &&& line is Inst && (op is StMatrixX4B16 || op is LdMatrixX4B16 || ordering::issue(
                    op,
                ))
            }
        }),
{
    hide(Invocation::valid);
    hide(Invocation::block);
    hide(execute);
    hide(trace);
    hide(dispatch::apply);
    hide(run::record);
    hide(warpgroup::width);
    hide(observation::exact);
    hide(physical::service);
    let b = x.block(k, c);
    let l = &k.launch;
    let p = x.place;
    let id = (g, z.xs[g].group.round);
    assert(!z.seen.dom().contains(id));
    match src {
        Providers::Ordinary(v) => {
            let y = observation::lemma_ordinary(k, c, done, g, pc, v, x, z);
            if v is Some {
                assert(matrix::effect(l, p, k.module.lines@[pc as int], v->Some_0@, y.seen[id]));
            }
            y
        },
        Providers::Packet(rows) => {
            let y = execute(l, p, b, x.requests, done.push(g))->Some_0;
            if let Some(r) = rows {
                let op = physical::packet::fetched(b, z.xs[g]);
                assert(warpgroup::collective(op));
                assert(n == 4);
                observation::lemma_packet(l, p, b, z, g, &r, y);
            } else {
                observation::lemma_empty(l, p);
            }
            y
        },
    }
}

proof fn lemma_follow(
    k: &Prepared,
    c: int,
    ws: Seq<Warp>,
    shared: &Shared,
    epoch: usize,
    cur: issue::Cursor,
    done: Seq<int>,
    g: usize,
    n: usize,
    pc: usize,
    src: Providers,
    a: Option<Attempt>,
    before: &Monitor,
    mid: &Monitor,
    after: &Monitor,
    x: Invocation,
)
    requires
        witness::running(k, c, ws, shared, epoch, cur.g as int, cur.boundary(), done),
        x.valid(k),
        before.follows(k, c, done, x),
        cur.g <= g && (n == 1 || n == 4) && g + n <= ws.len(),
        pc < k.module.lines@.len(),
        ({
            let line = k.module.lines@[pc as int];
            line is Inst && warpgroup::collective(line->Inst_inst) ==> n == 4
        }),
        forall|h: int| g <= h < g + n ==> (#[trigger] ws[h]).pc == pc,
        src.supplied(k, c, done, g as int, n as int, pc, x),
        observed(before, mid, clocks(ws), g, n, pc, k.module.lines@[pc as int], a),
        applied(mid, after, a, src.keys()),
        before.decisions.captured(k, ws, g, n, &after.decisions),
    ensures
        after.follows(k, c, done.push(g as int), x),
{
    hide(witness::positioned);
    hide(Warp::ready);
    hide(Invocation::valid);
    hide(local::fresh);
    hide(Providers::supplied);
    hide(observation::exact);
    hide(stampable);
    hide(dispatch::apply);
    hide(run::record);
    hide(trace);
    hide(warpgroup::width);
    hide(warpgroup::collective);
    hide(kernel_lines);
    let l = &k.launch;
    let b = x.block(k, c);
    let r = trace(l, x.place, b, x.requests, done)->Some_0;
    let z = r.live;
    let i = g as int;
    assert(witness::reached(k, c, ws, shared, epoch, cur.g as int, cur.boundary(), done, x));
    assert(b.lines == k.module.lines@);
    assert(z.xs.len() == ws.len());
    observation::lemma_window(k, c, x, ws, z, cur.g as int, epoch, cur.boundary(), i, n as int, pc);
    let y = lemma_physical(k, c, x, done, i, n as int, pc, z, src);
    let step = witness::Selection { b, pre: r, y, rounds: clocks(ws), g, n, pc };
    assert(step.issued_at(l, x.place, x.requests));
    advance::lemma_step(l, x.place, x.requests, step, before, mid, after, a, src.keys());
    convergence::lemma_selection(k, x, c, ws, step, &before.decisions, &after.decisions);
}

impl Monitor {
    pub(in crate::scalar::replay) fn serve(
        &mut self,
        guide: &mut Guide,
        k: &Prepared,
        ws: &mut Vec<Warp>,
        shared: &mut Shared,
        epoch: usize,
        cur: issue::Cursor,
        pick: &Pick,
        Ghost(c): Ghost<int>,
        Ghost(done): Ghost<Seq<int>>,
    ) -> (out: Result<issue::Cursor, Stop>)
        requires
            old(guide).sound(&k.contract),
            old(self).sized(old(ws)@.len() as int),
            witness::running(
                k,
                c,
                old(ws)@,
                old(shared),
                epoch,
                cur.g as int,
                cur.boundary(),
                done,
            ),
            pick.valid(&k.module, old(ws)@, cur.g),
            forall|x: Invocation| x.valid(k) ==> #[trigger] old(self).follows(k, c, done, x),
        ensures
            final(guide).sound(&k.contract),
            out is Ok ==> {
                let next = out->Ok_0;
                let prefix = done.push(pick.active as int);
                &&& final(ws)@.len() == old(ws)@.len()
                &&& final(self).sized(final(ws)@.len() as int)
                &&& witness::running(
                    k,
                    c,
                    final(ws)@,
                    final(shared),
                    epoch,
                    next.g as int,
                    next.boundary(),
                    prefix,
                )
                &&& forall|x: Invocation|
                    x.valid(k) ==> #[trigger] final(self).follows(k, c, prefix, x)
            },
    {
        hide(Invocation::valid);
        hide(Monitor::follows);
        hide(witness::running);
        hide(issue::recorded);
        hide(joint::recorded);
        let g = pick.active;
        let n = pick.width;
        let pc = ws[g].pc;
        assert(witness::positioned(&k.launch, c, g as int, &ws@[g as int]) && k.jumps.bound(
            k.module.lines@,
        )) by {
            reveal(witness::running);
        }
        let event = self.select(k, ws.as_slice(), g, n)?;
        let ghost mid = *self;
        let (next, src) = if pick.packet {
            let r = joint::serve(k, ws, shared, epoch, cur, g, n, Ghost(c), Ghost(done))?;
            (cur, Providers::Packet(r))
        } else {
            let (next, v) = issue::serve(
                guide,
                k,
                ws,
                shared,
                epoch,
                cur,
                g,
                Ghost(c),
                Ghost(done),
            )?;
            (next, Providers::Ordinary(v))
        };
        let empty: &[Key] = &[];
        let result = match &src {
            Providers::Packet(Some(r)) => self.record(&event, r.a.as_slice(), r.b.as_slice()),
            Providers::Ordinary(Some(v)) => self.record(&event, v.as_slice(), empty),
            _ => self.record(&event, empty, empty),
        };
        if let Err(reason) = result {
            return Err(Stop::Ordering { pc, reason });
        }
        if let Providers::Packet(Some(_)) = &src {
            // The recorded issue installed a complete D fragment. Observe
            // its symbolic post-state at the issuing PC, before in-place reuse.
            // This neither reads a physical register nor releases pending D.
            assert(witness::positioned(&k.launch, c, g as int, &ws@[g as int])) by {
                reveal(witness::running);
            }
            guide.observe(&k.contract, pc, &k.shifts, &ws[g].lanes[0].bank);
        }
        proof {
            assert(empty@ =~= Seq::<Key>::empty());
            assert(applied(&mid, self, event, src.keys()));
            assert forall|x: Invocation| x.valid(k) implies #[trigger] self.follows(
                k,
                c,
                done.push(g as int),
                x,
            ) by {
                assert(src.supplied(k, c, done, g as int, n as int, pc, x));
                lemma_follow(
                    k,
                    c,
                    old(ws)@,
                    old(shared),
                    epoch,
                    cur,
                    done,
                    g,
                    n,
                    pc,
                    src,
                    event,
                    old(self),
                    &mid,
                    self,
                    x,
                );
            }
        }
        Ok(next)
    }
}

} // verus!
