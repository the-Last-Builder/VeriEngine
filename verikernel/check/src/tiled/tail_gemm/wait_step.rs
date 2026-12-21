//! Model-level forwarding through a wait with any number of prior groups.
//! A consumer can use the same physical and ideal accumulator as the next
//! accumulating MMA, whether the latest result is pending or in a register.
use super::overlap::*;
use super::simulation::*;
use verikernel_model::ideal::*;
use verimath_model::{analysis::Cut, opspec::Storage};

verus! {

pub ghost struct Lane {
    pub group: int,
    pub t: int,
    pub dst: u32,
}

impl Lane {
    pub open spec fn at(self, x: CtaState) -> Consumer {
        Consumer {
            group: self.group,
            thread: self.t,
            reg: self.dst,
            cutoff: (x.next_wgmma_group[self.group] - 1) as nat,
            threads: x.threads,
            ideals: x.ideal_regs,
        }
    }

    pub open spec fn source(self, x: CtaState) -> (Option<int>, Option<Cut>) {
        self.at(x).source(x.pending_wgmmas)
    }

    pub open spec fn initialized(self, x: CtaState) -> bool {
        let (bits, ideal) = self.source(x);
        &&& bits is Some && ideal is Some
        &&& Storage::F32.finite(bits->Some_0)
        &&& ideal->Some_0.wf()
    }

    /// The three inputs selected at a scale-D instruction in cta_step_warpgroup.
    pub open spec fn operand(self, x: CtaState) -> (bool, u32, Option<Cut>) {
        let d = RegF32 { id: self.dst };
        let t = self.t;
        let lane = t - 128 * self.group;
        let th = x.threads[t];
        let iv = IdealValues { regs: x.ideal_regs[t], words: x.global_ideal };
        match wgmma_latest_pending(x.pending_wgmmas, self.group, d.id) {
            Some(p) => (
                p.result_words[lane].dom().contains(d.id) && p.result_ideals[lane].dom().contains(
                    d.id,
                ),
                if p.result_words[lane].dom().contains(d.id) {
                    p.result_words[lane][d.id] as u32
                } else {
                    0u32
                },
                p.result_ideals[lane].get(d.id),
            ),
            None => (
                spec_current_f(th, d) is Ok,
                match spec_current_f(th, d) {
                    Ok(bits) => bits as u32,
                    Err(_) => 0u32,
                },
                ideal_reg(th, iv, d),
            ),
        }
    }

    pub proof fn decode(self, x: CtaState)
        requires
            self.initialized(x),
            0 <= self.t < x.threads.len(),
            self.dst < x.threads[self.t].f.len(),
        ensures
            self.operand(x) == (true, self.source(x).0->Some_0 as u32, self.source(x).1),
    {
        let d = RegF32 { id: self.dst };
        if wgmma_latest_pending(x.pending_wgmmas, self.group, d.id) is None {
            assert(spec_current_f(x.threads[self.t], d) == Ok(self.source(x).0->Some_0));
        }
    }
}

pub ghost struct Wait {
    pub block: Block,
    pub lines: Seq<FlatPtxLine>,
    pub pc: nat,
    pub pre: CtaState,
    pub post: CtaState,
}

impl Wait {
    pub open spec fn executed(self, g: int) -> bool {
        let b = self.block;
        &&& 0 <= g < self.pre.next_wgmma_group.len()
        &&& self.pre.next_wgmma_group[g] > 0
        &&& self.pc < self.lines.len()
        &&& self.lines[self.pc as int] == wait_one_line()
        &&& cta_step_warpgroup(
            &b.l,
            b.svc,
            b.c,
            b.place(),
            self.lines,
            self.pre,
            self.post,
            g,
            self.pc,
        )
    }

    /// Only the PC change distinguishes a member's post-retirement register
    /// file from the corresponding physical CTA thread.
    pub proof fn project(self, a: Lane)
        requires
            self.executed(a.group),
            a.at(self.pre).valid(self.pre.pending_wgmmas),
        ensures
            self.post.pending_wgmmas == a.at(self.pre).kept(self.pre.pending_wgmmas),
            self.post.next_wgmma_group == self.pre.next_wgmma_group,
            self.post.threads.len() == self.pre.threads.len(),
            self.post.threads[a.t].f.len() == self.pre.threads[a.t].f.len(),
            self.post.ideal_regs.len() == self.pre.ideal_regs.len(),
            self.post.threads[a.t].pc == self.pc + 1,
            self.post.threads[a.t].f == a.at(self.pre).after(
                self.pre.pending_wgmmas,
            ).threads[a.t].f,
            self.post.ideal_regs == a.at(self.pre).after(self.pre.pending_wgmmas).ideals,
            a.source(self.post) == a.source(self.pre),
            a.initialized(self.pre) ==> a.operand(self.post) == a.operand(self.pre) && a.operand(
                self.post,
            ).0,
    {
        let x = self.pre;
        let y = self.post;
        let c = a.at(x);
        let q = x.pending_wgmmas;
        let z = c.after(q);
        retire_prefix(c, q);
        reveal(cta_step_warpgroup);
        assert(y.threads[a.t] == spec_with_pc(z.threads[a.t], self.pc + 1));
        assert(y.ideal_regs == z.ideals);
        assert(y.pending_wgmmas == c.kept(q));
        assert(a.source(y) == z.source(c.kept(q)));
        if a.initialized(x) {
            a.decode(x);
            a.decode(y);
        }
    }
}

} // verus!
