//! Observe a selected window before moving its cursors. Register ordering is
//! per warp, but only the leader supplies an attempt to the physical row table.
//! Discard the replay on error: earlier members may already have advanced.
use super::*;
use crate::scalar::replay::banks::Warp;

verus! {

pub struct Streams {
    bank: Vec<Stream>,
}

impl Streams {
    pub closed spec fn view(&self) -> Seq<Stream> {
        self.bank@
    }

    pub open spec fn position(&self, h: int) -> (usize, usize, usize) {
        self.view()[h].position()
    }

    pub open spec fn represents(&self, hs: Seq<History>) -> bool {
        &&& self.view().len() == hs.len()
        &&& forall|h: int|
            0 <= h < hs.len() ==> {
                let s = #[trigger] self.view()[h];
                let (warp, count, _) = s.position();
                &&& warp == h && count <= hs[h].ops.len()
                &&& s.represents(hs[h])
                &&& register_order(hs[h].ops.take(count as int))
            }
    }

    pub fn new(n: usize) -> (out: Option<Self>)
        ensures
            out is Some <==> 1 <= n <= 32,
            out is Some ==> {
                let ss = out->Some_0;
                &&& ss.view().len() == n
                &&& forall|h: int|
                    0 <= h < n ==> #[trigger] ss.position(h) == (h as usize, 0usize, 0usize)
                &&& forall|hs: Seq<History>| hs.len() == n ==> #[trigger] ss.represents(hs)
            },
    {
        if n == 0 || n > 32 {
            return None;
        }
        let mut bank = Vec::<Stream>::with_capacity(n);
        while bank.len() < n
            invariant
                bank.len() <= n,
                forall|h: int|
                    0 <= h < bank.len() ==> {
                        let s = #[trigger] bank@[h];
                        &&& s.position() == (h as usize, 0usize, 0usize)
                        &&& forall|x: History| #[trigger] s.represents(x)
                    },
            decreases n - bank.len(),
        {
            let h = bank.len();
            bank.push(Stream::empty(h));
        }
        Some(Streams { bank })
    }

    pub fn as_slice(&self) -> (ss: &[Stream])
        ensures
            ss@ == self.view(),
            forall|hs: Seq<History>| #[trigger] self.represents(hs) ==> represented(ss, hs),
    {
        self.bank.as_slice()
    }

    pub(in crate::scalar::replay) open spec fn matches_window(
        &self,
        hs: Seq<History>,
        ws: &[Warp],
        g: usize,
        n: usize,
        pc: usize,
        inst: KernelInst,
    ) -> bool {
        forall|h: int|
            g <= h < g + n ==> {
                let s = self.view()[h].next(ws@[h].steps, pc);
                &&& at(#[trigger] hs[h], s)
                &&& hs[h].ops[s.index as int] == inst
            }
    }

    pub open spec fn moved(&self, pre: &Self, g: usize, end: int, inst: KernelInst) -> bool {
        &&& self.view().len() == pre.view().len()
        &&& forall|h: int|
            0 <= h < self.view().len() ==> {
                let after = #[trigger] self.view()[h];
                let before = pre.view()[h];
                if g <= h < end {
                    let (warp, count, generation) = before.position();
                    &&& after.position().0 == warp
                    &&& after.position().1 == count + 1
                    &&& after.position().2 == generation + if inst is BarSync {
                        1int
                    } else {
                        0int
                    }
                } else {
                    after == before
                }
            }
    }

    /// The caller owns fetch, participation, and the physical history of the CTA.
    pub(in crate::scalar::replay) fn observe(
        &mut self,
        ws: &[Warp],
        g: usize,
        n: usize,
        pc: usize,
        inst: &KernelInst,
    ) -> (out: Result<Option<Attempt>, Error>)
        ensures
            out is Ok ==> {
                let a = out->Ok_0;
                &&& ws.len() == old(self).view().len() && (n == 1 || n == 4) && g + n <= ws.len()
                &&& final(self).moved(old(self), g, g + n, *inst)
                &&& (a is Some <==> *inst is StMatrixX4B16 || *inst is LdMatrixX4B16 || issue(
                    *inst,
                ))
                &&& a is Some ==> a->Some_0.id() == old(self).view()[g as int].next(
                    ws@[g as int].steps,
                    pc,
                )
                &&& forall|hs: Seq<History>| #[trigger]
                    old(self).represents(hs) && old(self).matches_window(hs, ws, g, n, pc, *inst)
                        ==> {
                        &&& final(self).represents(hs)
                        &&& a is Some ==> a->Some_0.describes(hs[g as int])
                    }
            },
    {
        if ws.len() != self.bank.len() || (n != 1 && n != 4) || g >= ws.len() || n > ws.len() - g {
            return Err(Error::Position);
        }
        let mut leader: Option<Attempt> = None;
        let mut i = g;
        while i < g + n
            invariant
                ws.len() == old(self).view().len(),
                n == 1 || n == 4,
                g <= i <= g + n <= ws.len(),
                self.moved(old(self), g, i as int, *inst),
                g < i ==> (leader is Some <==> *inst is StMatrixX4B16 || *inst is LdMatrixX4B16
                    || issue(*inst)),
                leader is Some ==> leader->Some_0.id() == old(self).view()[g as int].next(
                    ws@[g as int].steps,
                    pc,
                ),
                forall|hs: Seq<History>| #[trigger]
                    old(self).represents(hs) && old(self).matches_window(hs, ws, g, n, pc, *inst)
                        ==> {
                        &&& self.represents(hs)
                        &&& leader is Some ==> leader->Some_0.describes(hs[g as int])
                    },
            decreases g + n - i,
        {
            let ghost before = *self;
            assert(before.view()[i as int] == old(self).view()[i as int]);
            let attempt = self.bank[i].advance(ws[i].steps, pc, inst)?;
            if i == g {
                leader = attempt;
            }
            proof {
                assert forall|hs: Seq<History>| #[trigger]
                    old(self).represents(hs) && old(self).matches_window(
                        hs,
                        ws,
                        g,
                        n,
                        pc,
                        *inst,
                    ) implies {
                    &&& self.represents(hs)
                    &&& leader is Some ==> leader->Some_0.describes(hs[g as int])
                } by {
                    let x = hs[i as int];
                    let s = before.view()[i as int];
                    assert(s.represents(x));
                    assert(at(x, s.next(ws@[i as int].steps, pc)));
                    assert(self.view()[i as int].represents(x));
                }
            }
            i += 1;
        }
        Ok(leader)
    }

    pub fn drained(&self) -> (ok: bool)
        ensures
            ok ==> forall|hs: Seq<History>| #[trigger]
                self.represents(hs) ==> forall|h: int|
                    0 <= h < hs.len() && self.position(h).1 == #[trigger] hs[h].ops.len() ==> {
                        let ops = hs[h].ops;
                        &&& register_order(ops)
                        &&& forall|j: int| #[trigger] issued(ops, j) ==> guaranteed(ops, j)
                    },
    {
        let mut i = 0;
        while i < self.bank.len()
            invariant
                i <= self.bank.len(),
                forall|hs: Seq<History>| #[trigger]
                    self.represents(hs) ==> forall|h: int|
                        0 <= h < i && self.position(h).1 == #[trigger] hs[h].ops.len() ==> {
                            let ops = hs[h].ops;
                            &&& register_order(ops)
                            &&& forall|j: int| #[trigger] issued(ops, j) ==> guaranteed(ops, j)
                        },
            decreases self.bank.len() - i,
        {
            let s = &self.bank[i];
            let regs = s.registers();
            let clock = regs.clock();
            if !clock.drained() {
                return false;
            }
            proof {
                assert forall|hs: Seq<History>| #[trigger]
                    self.represents(hs) && self.position(i as int).1
                        == hs[i as int].ops.len() implies {
                    let ops = hs[i as int].ops;
                    &&& register_order(ops)
                    &&& forall|j: int| #[trigger] issued(ops, j) ==> guaranteed(ops, j)
                } by {
                    let x = hs[i as int];
                    assert(s.represents(x));
                    assert(x.ops.take(x.ops.len() as int) =~= x.ops);
                    assert(regs.represents(x.ops));
                    assert(clock.represents(x.ops));
                }
            }
            i += 1;
        }
        true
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
    use verikernel_model::{
        ir::{F32Operand, KernelInst::*, Reg64, RegF32},
        launch::TargetArch,
    };

    fn group() -> Vec<Warp> {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 128;
        let p = program(vec![LoadParamU64 {
            dst_rd: Reg64 { id: 0 },
            param_id: 1,
        }]);
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        (0..4).map(|g| Warp::new(&k, g).unwrap()).collect()
    }

    fn ss() -> KernelInst {
        WgmmaMmaAsyncSsBf16 {
            d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_a: false,
            trans_b: false,
        }
    }

    #[test]
    fn last_members_unfenced_accumulator_rejects_the_issue() {
        let mut ws = group();
        let mut ss_bank = Streams::new(ws.len()).unwrap();
        ss_bank.observe(&ws, 0, 4, 0, &WgmmaFence).unwrap();
        ws[3].steps = 1;
        let write = MovF32 {
            dst_f: RegF32 { id: 3 },
            src_f32: F32Operand::Bits { bits: 0 },
        };
        ss_bank.observe(&ws, 3, 1, 1, &write).unwrap();
        for w in &mut ws {
            w.steps = 2;
        }
        assert_eq!(
            ss_bank.observe(&ws, 0, 4, 2, &ss()),
            Err(Error::Register(RegisterError::MissingFence))
        );
    }

    #[test]
    fn idle_release_preserves_the_last_producers_obligation_and_a_commit_is_not_a_wait() {
        use crate::scalar::replay::monitor::Monitor;
        use verikernel_model::ir::{FlatPtxLine::Inst, Reg32};

        fn handoff(last_proxy: bool, wait: bool) -> Result<bool, Error> {
            let mut ws = group();
            let mut m = Monitor::new(ws.len()).unwrap();
            let rows: Vec<_> = (0..128).map(|i| (0, 16 * i)).collect();
            let store = Inst {
                inst: StMatrixX4B16 {
                    addr_r: Reg32 { id: 4 },
                    vals_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
                    trans: false,
                },
            };
            let bar = Inst { inst: BarSync };
            for h in 0..4 {
                m.observe(&ws, h, 1, 0, &bar)?;
                ws[h].steps += 1;
            }
            m.release(0, 0)?;
            for h in 0..4 {
                let a = m.observe(&ws, h, 1, 1, &store)?;
                m.record(&a, &rows[32 * h..32 * (h + 1)], &[])?;
                ws[h].steps += 1;
                if h != 3 || last_proxy {
                    m.observe(
                        &ws,
                        h,
                        1,
                        2,
                        &Inst {
                            inst: FenceProxyAsyncSharedCta,
                        },
                    )?;
                    ws[h].steps += 1;
                }
                m.observe(&ws, h, 1, 3, &bar)?;
                ws[h].steps += 1;
            }
            m.release(1, 3)?;
            let mut collective = |pc, inst| {
                let event = m.observe(&ws, 0, 4, pc, &Inst { inst })?;
                if event.is_some() {
                    m.record(&event, &rows, &rows[112..])?;
                }
                for w in &mut ws {
                    w.steps += 1;
                }
                Ok::<(), Error>(())
            };
            collective(4, WgmmaFence)?;
            collective(5, ss())?;
            collective(6, WgmmaCommitGroup)?;
            if wait {
                collective(7, WgmmaWaitGroup { max_pending: 0 })?;
            }
            let done = m.drained();
            for h in 0..4 {
                m.observe(&ws, h, 1, 8, &bar)?;
            }
            m.release(2, 8)?;
            Ok(done)
        }

        assert_eq!(handoff(true, true), Ok(true));
        assert_eq!(handoff(false, true), Err(Error::MissingProxy));
        assert_eq!(handoff(true, false), Err(Error::Pending));
    }

    #[test]
    fn each_round_is_local_and_commit_is_not_retirement() {
        let mut ws = group();
        let mut streams = Streams::new(ws.len()).unwrap();
        for (w, round) in ws.iter_mut().zip([10, 1, 25, 3]) {
            w.steps = round;
        }
        assert_eq!(streams.observe(&ws, 0, 4, 0, &WgmmaFence), Ok(None));
        for (w, round) in ws.iter_mut().zip([12, 5, 26, 9]) {
            w.steps = round;
        }
        let issue = streams.observe(&ws, 0, 4, 1, &ss()).unwrap().unwrap();
        assert_eq!(
            issue.site(),
            Site {
                warp: 0,
                round: 12,
                pc: 1,
                generation: 0,
                index: 1
            }
        );
        for w in &mut ws {
            w.steps += 1;
        }
        for h in 0..ws.len() {
            streams
                .observe(&ws, h, 1, 2, &FenceProxyAsyncSharedCta)
                .unwrap();
        }
        for w in &mut ws {
            w.steps += 1;
        }
        streams.observe(&ws, 0, 4, 3, &WgmmaCommitGroup).unwrap();
        assert!(!streams.drained());
        for w in &mut ws {
            w.steps += 1;
        }
        streams
            .observe(&ws, 0, 4, 4, &WgmmaWaitGroup { max_pending: 0 })
            .unwrap();
        assert!(streams.drained());
        for w in &mut ws {
            w.steps += 1;
        }
        for h in 0..ws.len() {
            streams.observe(&ws, h, 1, 5, &BarSync).unwrap();
        }
        assert!(Release::check(streams.as_slice(), 0, 5).is_some());
    }
}
