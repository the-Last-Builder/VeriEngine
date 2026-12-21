//! Explicit state and shared-row footprint of a pending SS issue.
use super::group_frame::*;
use super::group_state::*;
use super::simulation::*;
use verikernel_model::warp::descriptor;
use vstd::set_lib::*;

verus! {

pub open spec fn rows(b: Block, w: int, n: int) -> Set<int> {
    set_int_range(0, 4294967296).filter(
        |a: int|
            exists|row: int, k: int|
                descriptor::coordinate(n, row, k) && #[trigger] general_wgmma_row(
                    &b.l,
                    b.place(),
                    w,
                    n,
                    row,
                    k,
                ) == Some(a),
    )
}

impl Group {
    pub open spec fn witness(self, x: CtaState, u: CtaState) -> bool {
        let i = self.pc;
        let inst = self.d.a.at(i)->Inst_inst;
        let n = wgmma_n_dim(inst);
        let d = regf32_seq_set(wgmma_d_regs(inst));
        let q = self.u.pending_wgmmas.last();
        let w = x.threads.subrange(0, 128);
        let a = spec_current_rd(w[0], inst->WgmmaMmaAsyncSsBf16_desc_a)->Ok_0;
        let b = spec_current_rd(w[0], wgmma_desc_b(inst))->Ok_0;
        &&& q.warpgroup == 0 && q.n_dim == n as u32 && q.group_id is None
        &&& q.smem_rows == rows(self.b, a, 64).union(rows(self.b, b, n))
        &&& q.d_reg_ids == d && q.a_reg_ids == Set::<u32>::empty()
        &&& q.result_words.len() == 128 && q.result_ideals.len() == 128
        &&& (forall|t: int| 0 <= t < 128 ==> (#[trigger] q.result_words[t]).dom() == d)
        &&& (forall|t: int| 0 <= t < 128 ==> (#[trigger] q.result_ideals[t]).dom() == d)
        &&& u == CtaState {
            threads: registers(x, i),
            vclock: clocks(x),
            tma_acquired: acquired(x),
            pending_wgmmas: x.pending_wgmmas.push(q),
            wgmma_ordinal: x.wgmma_ordinal.update(0, x.wgmma_ordinal[0] + 1),
            ..x
        }
    }

    #[verifier::rlimit(40)]
    pub proof fn witness_transfer(self)
        requires
            self.valid(),
            self.framed(),
        ensures
            self.witness(self.z.y, self.result()),
            self.witness(self.z.x, self.u),
    {
        let x = self.z.x;
        let y = self.z.y;
        let u = self.u;
        let v = self.result();
        let q = u.pending_wgmmas.last();
        self.d.a.classify(self.pc);
        assert(clocks(y) =~= v.vclock);
        assert(x.threads.subrange(0, 128) =~= x.threads);
        assert(y.threads.subrange(0, 128) =~= y.threads);
        assert(x.threads[0].rd == y.threads[0].rd);
        assert(acquired(x) =~= acquired(y));
        reveal(cta_step_warpgroup);
        assert(u.pending_wgmmas == x.pending_wgmmas.push(q));
        assert forall|k: int| 0 <= k < 128 implies (#[trigger] q.result_words[k]).dom()
            == regf32_seq_set(wgmma_d_regs(self.d.a.at(self.pc)->Inst_inst)) by {
            assert(q.result_ideals[k].dom() == q.result_words[k].dom());
        }
        assert forall|k: int| 0 <= k < 128 implies (#[trigger] q.result_ideals[k]).dom()
            == regf32_seq_set(wgmma_d_regs(self.d.a.at(self.pc)->Inst_inst)) by {
            assert(q.result_ideals[k].dom() == q.result_words[k].dom());
        }
        assert(self.witness(x, u));
    }
}

} // verus!
