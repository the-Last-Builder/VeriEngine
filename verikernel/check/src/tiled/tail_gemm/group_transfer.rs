//! Transfer warpgroup instructions with the very same pending result
//! witness, descriptor addresses, accumulator inputs and rounding stream.
use super::collective_times::*;
use super::group_frame::*;
use super::group_state::*;
use super::simulation::*;
use verikernel_model::fragments::warpgroup as wg;

verus! {

pub open spec fn tile(b: Block, x: CtaState, r: Reg64, n: int) -> bool {
    general_wgmma_tile_readable(
        &b.l,
        b.place(),
        x.threads.subrange(0, 128),
        joined(x),
        tma_acq_join_range(x.tma_acquired, 0, 128),
        x,
        smem_halves(x.smem),
        r,
        n,
    )
}

impl Group {
    pub proof fn readable(self, r: Reg64, n: int)
        requires
            self.valid(),
            self.framed(),
            tile(self.b, self.z.x, r, n),
        ensures
            tile(self.b, self.z.y, r, n),
    {
        let x = self.z.x;
        let y = self.z.y;
        self.descriptors(r);
        assert(x.threads.subrange(0, 128) =~= x.threads);
        assert(y.threads.subrange(0, 128) =~= y.threads);
        assert(spec_current_rd(x.threads[0], r) == spec_current_rd(y.threads[0], r));
        let a = tma_acq_join_range(x.tma_acquired, 0, 128);
        assert forall|p: int|
            smem_byte_readable(joined(x), a, x, p, true) implies #[trigger] smem_byte_readable(
            joined(y),
            a,
            y,
            p,
            true,
        ) by {}
    }

    #[verifier::rlimit(60)]
    pub proof fn product(self)
        requires
            self.valid(),
            self.framed(),
        ensures
            self.b.warpgroup(self.d.b, self.z.y, self.result(), self.pc),
    {
        let x = self.z.x;
        let y = self.z.y;
        let v = self.result();
        let i = self.pc;
        self.d.a.classify(i);
        self.d.b.budget();
        self.d.constants();
        synchronize(y, i);
        assert(x.threads.subrange(0, 128) =~= x.threads);
        assert(y.threads.subrange(0, 128) =~= y.threads);
        assert(Seq::new(
            128,
            |t: int|
                if 0 <= t < 128 {
                    joined(y).update(0, joined(y)[0] + 1)
                } else {
                    y.vclock[t]
                },
        ) =~= v.vclock);
        reveal(cta_step_warpgroup);
        assert(self.d.a.at(i) is Inst);
        let inst = self.d.a.at(i)->Inst_inst;
        assert(inst is WgmmaMmaAsyncSsBf16);
        self.readable(inst->WgmmaMmaAsyncSsBf16_desc_a, 64);
        self.readable(wgmma_desc_b(inst), wgmma_n_dim(inst));
        reveal(spec_wgmma_reg_cap_ok);
        assert(spec_wgmma_reg_cap_ok(
            &self.b.l,
            self.d.b.lines,
            y.wg_reg_cap,
            0,
            wgmma_n_dim(inst),
        ));
        self.witness_transfer();
        let q = y.pending_wgmmas;
        assert forall|h: int| 0 <= h < q.len() implies (#[trigger] q[h]).n_dim == wgmma_n_dim(
            inst,
        ) as u32 by {
            assert(q[h].n_dim == self.d.b.width() as u32);
        }
        assert forall|t: int, j: int|
            #![trigger y.threads[t], wgmma_d_regs(inst)[j]]
            0 <= t < 128 && 0 <= j < wgmma_d_regs(inst).len() implies wgmma_d_regs(inst)[j].id
            < y.threads[t].f.len() by {
            assert(y.threads[t].f.len() == x.threads[t].f.len());
        }
        let pw = self.u.pending_wgmmas.last();
        reveal(Group::cell);
        assert forall|row: int, col: int|
            #![trigger wg::d_slot(row,col)]
            0 <= row < 64 && 0 <= col < wgmma_n_dim(inst) implies self.cell(y, row, col) by {
            self.cell_transfer(row, col);
        }
        let d = regf32_seq_set(wgmma_d_regs(inst));
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] pw.result_words[t]).dom() == d && (
        #[trigger] pw.result_ideals[t]).dom() == d by {}
        assert(v.pending_wgmmas == y.pending_wgmmas.push(pw));
    }
}

} // verus!
