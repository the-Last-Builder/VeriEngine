//! One pipeline iteration ending in issue, commit and wait-one. Derive the
//! queue split from actual warpgroup steps, including the first iteration
//! with no predecessor. Arithmetic bounds belong to the chosen MMA tile.
use super::group_rotation::*;
use super::simulation::*;
use super::wait_step::*;
use verikernel_model::warp::retirement;

verus! {

pub ghost struct Iteration {
    pub before: CtaState,
    pub issued: CtaState,
    pub wait: Wait,
}

impl Iteration {
    pub open spec fn instruction(self) -> KernelInst {
        self.wait.lines[self.wait.pc - 2]->Inst_inst
    }

    pub open spec fn launched(self, a: Lane) -> bool {
        let w = self.wait;
        let b = w.block;
        let g = a.group;
        let pc = (w.pc - 2) as nat;
        &&& 2 <= w.pc < w.lines.len()
        &&& w.lines[pc as int] is Inst
        &&& retirement::issue(self.instruction())
        &&& wgmma_scale_d(self.instruction())
        &&& regf32_seq_set(wgmma_d_regs(self.instruction())).contains(a.dst)
        &&& cta_step_warpgroup(
            &b.l,
            b.svc,
            b.c,
            b.place(),
            w.lines,
            self.before,
            self.issued,
            g,
            pc,
        )
    }

    pub open spec fn executes(self, a: Lane) -> bool {
        let w = self.wait;
        let b = w.block;
        &&& self.launched(a)
        &&& w.lines[w.pc - 1] == commit()
        &&& cta_step_warpgroup(
            &b.l,
            b.svc,
            b.c,
            b.place(),
            w.lines,
            self.issued,
            w.pre,
            a.group,
            (w.pc - 1) as nat,
        )
        &&& w.executed(a.group)
    }

    pub open spec fn fresh(self) -> PendingWgmma {
        self.issued.pending_wgmmas.last()
    }

    pub open spec fn tagged(self, a: Lane) -> PendingWgmma {
        PendingWgmma { group_id: Some(self.before.next_wgmma_group[a.group]), ..self.fresh() }
    }

    pub open spec fn issued_result(self, a: Lane) -> bool {
        let q = self.fresh();
        let lane = a.t - 128 * a.group;
        &&& a.slot(self.issued)
        &&& self.issued.pending_wgmmas == self.before.pending_wgmmas.push(q)
        &&& self.issued.next_wgmma_group == self.before.next_wgmma_group
        &&& self.issued.threads[a.t].f == self.before.threads[a.t].f
        &&& self.issued.ideal_regs == self.before.ideal_regs
        &&& q.group_id is None && q.warpgroup == a.group
        &&& q.d_reg_ids.contains(a.dst)
        &&& q.result_words.len() == 128 && q.result_ideals.len() == 128
        &&& q.result_words[lane].dom().contains(a.dst)
        &&& q.result_ideals[lane].dom().contains(a.dst)
    }

    #[verifier::rlimit(30)]
    proof fn issue(self, a: Lane)
        requires
            self.launched(a),
            a.slot(self.before),
        ensures
            self.issued_result(a),
    {
        let x = self.before;
        let y = self.issued;
        let i = self.instruction();
        let pc = (self.wait.pc - 2) as nat;
        assert(self.wait.lines[pc as int] == (FlatPtxLine::Inst { inst: i }));
        assert(!(i is WgmmaCommitGroup || i is WgmmaWaitGroup || i is WgmmaFence
            || i is SetMaxNReg));
        reveal(cta_step_warpgroup);
        let q = self.fresh();
        let t = a.t - 128 * a.group;
        assert(y.pending_wgmmas == x.pending_wgmmas.push(q));
        assert(y.threads[a.t] == spec_with_pc(x.threads[a.t], pc + 1));
        assert(q.d_reg_ids == regf32_seq_set(wgmma_d_regs(i)));
        assert(0 <= t < 128);
        assert forall|j: int| 0 <= j < 128 implies (#[trigger] q.result_words[j]).dom()
            == q.d_reg_ids by {
            assert(q.result_ideals[j].dom() == q.result_words[j].dom());
        }
        assert forall|j: int| 0 <= j < 128 implies (#[trigger] q.result_ideals[j]).dom()
            == q.d_reg_ids by {
            assert(q.result_ideals[j].dom() == q.result_words[j].dom());
        }
    }

    /// No previously committed group receives a new identifier. Both the
    /// floating result and its exact counterpart survive tagging unchanged.
    #[verifier::rlimit(20)]
    proof fn tag(self, a: Lane)
        requires
            self.executes(a),
            a.boundary(self.before),
            self.issued_result(a),
        ensures
            a.slot(self.wait.pre),
            self.wait.pre.next_wgmma_group[a.group] == self.before.next_wgmma_group[a.group] + 1,
            self.wait.pre.pending_wgmmas == self.before.pending_wgmmas + seq![self.tagged(a)],
            self.wait.pre.threads[a.t].f == self.before.threads[a.t].f,
            self.wait.pre.ideal_regs == self.before.ideal_regs,
            a.source(self.wait.pre) == a.source(self.issued),
    {
        let w = self.wait;
        let v = self.issued;
        let z = w.pre;
        let old = self.before.pending_wgmmas;
        let n = old.len() as int;
        let p = self.tagged(a);
        let g = a.group;
        reveal(cta_step_warpgroup);
        assert(z.threads[a.t] == spec_with_pc(v.threads[a.t], w.pc));
        assert(v.pending_wgmmas[n] == self.fresh());
        assert(z.pending_wgmmas[n] == p);
        assert forall|i: int| 0 <= i < n implies (#[trigger] z.pending_wgmmas[i]) == old[i] by {
            assert(v.pending_wgmmas[i] == old[i]);
            assert(old[i].group_id is Some);
        }
        assert(z.pending_wgmmas =~= old + seq![p]);
        assert(z.pending_wgmmas.last() == p);
        assert(wgmma_latest_pending(z.pending_wgmmas, g, a.dst) == Some(p));
        assert(wgmma_latest_pending(v.pending_wgmmas, g, a.dst) == Some(self.fresh()));
    }

    /// The result from the just-issued MMA is forwarded to the next
    /// iteration. The earlier group alone updates the retired registers.
    pub proof fn step(self, a: Lane, op: KernelInst)
        requires
            self.executes(a),
            a.boundary(self.before),
            a.initialized(self.issued),
            forall|d: u32| #[trigger] self.fresh().d_reg_ids.contains(d) ==> !inst_touches_f(op, d),
            forall|d: u32| #[trigger] self.fresh().a_reg_ids.contains(d) ==> !inst_writes_r(op, d),
        ensures
            a.boundary(self.wait.post),
            self.wait.post.pending_wgmmas == seq![self.tagged(a)],
            self.wait.post.next_wgmma_group[a.group] == self.before.next_wgmma_group[a.group] + 1,
            self.wait.post.threads[a.t].f == a.at(self.wait.pre).after(
                self.before.pending_wgmmas,
            ).threads[a.t].f,
            self.wait.post.ideal_regs == a.at(self.wait.pre).after(
                self.before.pending_wgmmas,
            ).ideals,
            a.operand(self.wait.post) == a.operand(self.issued) && a.operand(self.wait.post).0,
            wgmma_reg_hazard_free(self.wait.post.pending_wgmmas, a.t, op),
            forall|bad: KernelInst| #[trigger]
                inst_touches_f(bad, a.dst) ==> !wgmma_reg_hazard_free(
                    self.wait.post.pending_wgmmas,
                    a.t,
                    bad,
                ),
    {
        self.issue(a);
        self.tag(a);
        let p = self.tagged(a);
        let q = seq![p];
        let n = self.before.next_wgmma_group[a.group];
        a.decode(self.wait.pre);
        a.decode(self.issued);
        assert(a.batch(q, n));
        assert forall|i: int| 0 <= i < q.len() implies {
            let v = #[trigger] q[i];
            &&& forall|d: u32| #[trigger] v.d_reg_ids.contains(d) ==> !inst_touches_f(op, d)
            &&& forall|d: u32| #[trigger] v.a_reg_ids.contains(d) ==> !inst_writes_r(op, d)
        } by {
            assert(i == 0);
        }
        rotate(a, self.before, self.wait, q, op);
        assert forall|bad: KernelInst| #[trigger]
            inst_touches_f(bad, a.dst) implies !wgmma_reg_hazard_free(
            self.wait.post.pending_wgmmas,
            a.t,
            bad,
        ) by {
            conflict(a, self.wait.post, bad, 0, a.dst);
        }
    }
}

} // verus!
