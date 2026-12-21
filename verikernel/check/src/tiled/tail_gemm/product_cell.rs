//! Match a result slot even when commits have changed the physical registers.
//! The input fragments and forwarded accumulator agree in both word and ideal.
use super::group_frame::*;
use super::simulation::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::{value::quantity, Storage};

verus! {

proof fn member(d: Seq<RegF32>, i: int)
    requires
        0 <= i < d.len(),
    ensures
        regf32_seq_set(d).contains(d[i].id),
    decreases d.len(),
{
    if i + 1 == d.len() {
        assert(d.last() == d[i]);
    } else {
        member(d.drop_last(), i);
        assert(d.drop_last()[i] == d[i]);
    }
}

impl Ring {
    pub proof fn latest(self, x: CtaState, i: nat, d: u32)
        requires
            self.active(x, i),
            i != self.entry(),
            self.ids().contains(d),
        ensures
            wgmma_latest_pending(x.pending_wgmmas, 0, d) == Some(x.pending_wgmmas.last()),
    {
        let q = x.pending_wgmmas;
        assert(q.len() > 0);
        assert(q.last() == q[q.len() - 1]);
        assert(q.last().d_reg_ids == self.ids());
    }
}

impl Group {
    #[verifier::opaque]
    pub open spec fn cell(self, pre: CtaState, row: int, col: int) -> bool {
        let pw = self.u.pending_wgmmas.last();
        let b = self.b;
        let l = &b.l;
        let place = b.place();
        let svc = b.svc;
        let c = b.c;
        let g = 0int;
        let leader = 0int;
        let wg_pre = pre.threads.subrange(0, 128);
        let inst = self.d.a.at(self.pc)->Inst_inst;
        let halves = smem_halves(pre.smem);
        let n_dim = wgmma_n_dim(inst);
        let d_regs = wgmma_d_regs(inst);
        let scale_d = wgmma_scale_d(inst);
        let wb = spec_current_rd(wg_pre[0], wgmma_desc_b(inst))->Ok_0;
        let ord = pre.wgmma_ordinal[0];
        let (t, i) = wg::d_slot(row, col);
        let d_reg = d_regs[i];
        let pre_iv = IdealValues { regs: pre.ideal_regs[leader + t], words: pre.global_ideal };
        let a_seq = Seq::new(
            16,
            |k: int|
                match inst {
                    KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                        let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                        halves[general_wgmma_half_addr(l, place, wa, 64, row, k)]
                    },
                    KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                        let (u, j, h) = wg::a_slot(row, k);
                        verikernel_model::fragments::bf16_half(
                            spec_current_r(wg_pre[u], a_r4[j])->Ok_0 as u32,
                            h,
                        )
                    },
                    _ => 0u16,
                },
        );
        let b_seq = Seq::new(
            16,
            |k: int| halves[general_wgmma_half_addr(l, place, wb, n_dim, col, k)],
        );
        let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(
            pre.pending_wgmmas,
            g,
            d_reg.id,
        ) {
            Some(prev_pw) => (
                prev_pw.result_words[t].dom().contains(d_reg.id)
                    && prev_pw.result_ideals[t].dom().contains(d_reg.id),
                if prev_pw.result_words[t].dom().contains(d_reg.id) {
                    prev_pw.result_words[t][d_reg.id] as u32
                } else {
                    0u32
                },
                prev_pw.result_ideals[t].get(d_reg.id),
            ),
            None => (
                spec_current_f(wg_pre[t], d_reg) is Ok,
                match spec_current_f(wg_pre[t], d_reg) {
                    Ok(v) => v as u32,
                    Err(_) => 0u32,
                },
                ideal_reg(wg_pre[t], pre_iv, d_reg),
            ),
        };
        let acc_bits = if scale_d {
            c_bits
        } else {
            0u32
        };
        let acc_ideal = if scale_d {
            c_ideal_opt->Some_0
        } else {
            Cut::point(0real)
        };
        let dot_ideal = acc_ideal.add(
            quantity::sum_cuts(
                16,
                |k: int|
                    {
                        let ak = match inst {
                            KernelInst::WgmmaMmaAsyncSsBf16 { desc_a, .. } => {
                                let wa = spec_current_rd(wg_pre[0], desc_a)->Ok_0;
                                smem_ideal_typed(
                                    Storage::Bf16,
                                    pre.smem_ideal,
                                    general_wgmma_half_addr(l, place, wa, 64, row, k),
                                )->Some_0
                            },
                            KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } => {
                                let (u, j, h) = wg::a_slot(row, k);
                                pre.packed_regs[leader + u][(a_r4[j].id, h)]
                            },
                            _ => Cut::point(0real),
                        };
                        let bk = smem_ideal_typed(
                            Storage::Bf16,
                            pre.smem_ideal,
                            general_wgmma_half_addr(l, place, wb, n_dim, col, k),
                        )->Some_0;
                        ak.mul(bk)
                    },
            ),
        );
        let dot = Bf16Dot { a: a_seq, b: b_seq, c: acc_bits };
        let resolved = resolve_bf16_dot(
            dot,
            l.target_arch,
            (svc.wgmma_choices)(c, g, ord, row, col),
        );
        &&& (scale_d ==> c_ok && c_ideal_opt is Some)
        &&& resolved is Some
        &&& pw.result_words[t][d_reg.id] == resolved->Some_0 as int
        &&& pw.result_ideals[t][d_reg.id] == dot_ideal
    }

    #[verifier::rlimit(40)]
    proof fn source_cell(self, row: int, col: int)
        requires
            self.valid(),
            self.framed(),
            0 <= row < 64,
            0 <= col < wgmma_n_dim(self.d.a.at(self.pc)->Inst_inst),
        ensures
            self.cell(self.z.x, row, col),
    {
        reveal(cta_step_warpgroup);
        reveal(Group::cell);
        let x = self.z.x;
        let q = self.u.pending_wgmmas;
        let pw = q.last();
        assert(q == x.pending_wgmmas.push(pw));
        let (t, i) = wg::d_slot(row, col);
        assert(0 <= t < 128);
    }

    #[verifier::rlimit(25)]
    pub proof fn cell_transfer(self, row: int, col: int)
        requires
            self.valid(),
            self.framed(),
            0 <= row < 64,
            0 <= col < wgmma_n_dim(self.d.a.at(self.pc)->Inst_inst),
        ensures
            self.cell(self.z.y, row, col),
    {
        hide(super::inflight::registers_agree);
        hide(super::clocks::Sync::valid);
        hide(Ring::site);

        self.source_cell(row, col);
        let x = self.z.x;
        let y = self.z.y;
        let pc = self.pc;
        let r = self.d.a;
        self.d.constants();
        let op = r.at(pc)->Inst_inst;
        let slots = wgmma_d_regs(op);
        let (t, i) = wg::d_slot(row, col);
        assert(0 <= i < slots.len());
        assert(0 <= t < 128);
        member(slots, i);
        let id = slots[i].id;
        if pc != r.entry() {
            r.latest(x, pc, id);
            self.d.b.latest(y, pc, id);
        } else {
            assert(x.pending_wgmmas =~= y.pending_wgmmas);
        }
        let lane = super::wait_step::Lane { group: 0, t, dst: id };
        assert(lane.operand(x) == lane.operand(y));
        assert(x.threads.subrange(0, 128) =~= x.threads);
        assert(y.threads.subrange(0, 128) =~= y.threads);
        assert(x.threads[0].rd == y.threads[0].rd);
        assert(spec_current_rd(x.threads[0], wgmma_desc_b(op)) == spec_current_rd(
            y.threads[0],
            wgmma_desc_b(op),
        ));
        let ra = op->WgmmaMmaAsyncSsBf16_desc_a;
        assert(spec_current_rd(x.threads[0], ra) == spec_current_rd(y.threads[0], ra));
        assert(x.smem == y.smem && x.smem_ideal == y.smem_ideal);
        assert(x.wgmma_ordinal == y.wgmma_ordinal);
        assert(op is WgmmaMmaAsyncSsBf16);
        reveal(Group::cell);
        assert forall|a: spec_fn(int) -> u16, c: spec_fn(int) -> u16|
            (forall|k: int| #[trigger] a(k) == #[trigger] c(k)) implies #[trigger] Seq::new(16, a)
            == #[trigger] Seq::new(16, c) by {
            assert(a =~= c);
        }
        assert forall|a: spec_fn(int) -> Cut, c: spec_fn(int) -> Cut|
            (forall|k: int| #[trigger]
                a(k) == #[trigger] c(k)) implies #[trigger] quantity::sum_cuts(16, a)
            == #[trigger] quantity::sum_cuts(16, c) by {
            assert(a =~= c);
        }
    }
}

} // verus!
