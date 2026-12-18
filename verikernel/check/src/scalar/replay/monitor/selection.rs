//! Observe the old warp bank before service. Commit only the provider keys
//! returned by that same service. A stop discards the entire CTA witness.
use super::*;
use crate::scalar::replay::{banks::Warp, retirement::proxy::Attempt};

pub(in crate::scalar::replay) mod advance;

verus! {

pub(in crate::scalar::replay) open spec fn clocks(ws: Seq<Warp>) -> Seq<usize> {
    Seq::new(ws.len(), |h: int| ws[h].steps)
}

pub(in crate::scalar::replay) closed spec fn observed(
    before: &Monitor,
    after: &Monitor,
    rounds: Seq<usize>,
    g: usize,
    n: usize,
    pc: usize,
    line: FlatPtxLine,
    a: Option<Attempt>,
) -> bool {
    let ss = &before.streams;
    &&& after.table == before.table
    &&& match line {
        FlatPtxLine::Inst { inst } => {
            &&& after.streams.moved(ss, g, g + n, inst)
            &&& (a is Some <==> inst is StMatrixX4B16 || inst is LdMatrixX4B16 || issue(inst))
            &&& a is Some ==> a->Some_0.id() == ss.view()[g as int].next(rounds[g as int], pc)
            &&& forall|hs: Seq<History>| #[trigger]
                ss.represents(hs) && (forall|h: int|
                    g <= h < g + n ==> {
                        let s = ss.view()[h].next(rounds[h], pc);
                        &&& at(#[trigger] hs[h], s)
                        &&& hs[h].ops[s.index as int] == inst
                    }) ==> {
                    &&& after.streams.represents(hs)
                    &&& a is Some ==> a->Some_0.describes(hs[g as int])
                }
        },
        _ => after.streams == *ss && a is None,
    }
}

impl Monitor {
    pub(super) fn select(&mut self, k: &Prepared, ws: &[Warp], g: usize, n: usize) -> (out: Result<
        Option<Attempt>,
        Stop,
    >)
        requires
            old(self).sized(ws.len() as int),
            0 < n && g + n <= ws.len(),
            ws@[g as int].lanes.len() == 32,
            ws@[g as int].pc < k.module.lines.len(),
            k.jumps.bound(k.module.lines@),
        ensures
            out is Ok ==> {
                let pc = ws@[g as int].pc;
                &&& observed(
                    old(self),
                    final(self),
                    clocks(ws@),
                    g,
                    n,
                    pc,
                    k.module.lines@[pc as int],
                    out->Ok_0,
                )
                &&& old(self).decisions.captured(k, ws@, g, n, &final(self).decisions)
                &&& final(self).sized(ws.len() as int)
            },
    {
        let pc = ws[g].pc;
        let event = match self.observe(ws, g, n, pc, &k.module.lines[pc]) {
            Ok(a) => a,
            Err(reason) => return Err(Stop::Ordering { pc, reason }),
        };
        self.decisions.observe(k, ws, g, n)?;
        Ok(event)
    }

    pub(in crate::scalar::replay) fn observe(
        &mut self,
        ws: &[Warp],
        g: usize,
        n: usize,
        pc: usize,
        line: &FlatPtxLine,
    ) -> (out: Result<Option<Attempt>, Error>)
        ensures
            out is Ok ==> old(self).same_decisions(final(self)),
            out is Ok ==> observed(old(self), final(self), clocks(ws@), g, n, pc, *line, out->Ok_0),
    {
        match line {
            FlatPtxLine::Inst { inst } => self.streams.observe(ws, g, n, pc, inst),
            _ => Ok(None),
        }
    }
}

pub(in crate::scalar::replay) closed spec fn applied(
    observed: &Monitor,
    after: &Monitor,
    a: Option<Attempt>,
    keys: Seq<Key>,
) -> bool {
    &&& observed.streams == after.streams
    &&& match a {
        Some(event) => forall|
            l: &CoreLaunch,
            p: Placement,
            hs: Seq<History>,
            ps: Seq<History>,
            ns: Seq<History>,
        | #[trigger]
            rows::step(l, p, &observed.table, hs, ps, ns, &event, keys) ==> rows::covered(
                l,
                p,
                &after.table,
                hs,
                ns,
            ),
        None => after.table == observed.table,
    }
}

impl Monitor {
    pub(in crate::scalar::replay) fn record(
        &mut self,
        a: &Option<Attempt>,
        first: &[Key],
        second: &[Key],
    ) -> (out: Result<(), Error>)
        ensures
            out is Ok ==> old(self).same_decisions(final(self)),
            out is Ok ==> applied(old(self), final(self), *a, first@ + second@),
    {
        match a {
            Some(event) => rows::record(&mut self.table, event, first, second),
            None => Ok(()),
        }
    }
}

} // verus!
