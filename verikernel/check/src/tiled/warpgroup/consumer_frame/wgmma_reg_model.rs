//! Model-level `SetMaxNReg { regs, is_inc: true }` step & wait-safety lemma for Consumer WG `d.g`.
use super::wgmma_queue::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Model-level `SetMaxNReg { regs, is_inc: true }` step & blocking wait safety on warpgroup `d.g`.
pub proof fn lemma_wg_model_setmaxnreg_inc(d: WgWgmmaDesc, pre: CtaState, regs: u32)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        pre.threads.len() % 128 == 0,
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        d.spc < d.lines.len(),
        d.lines[d.spc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SetMaxNReg { regs, is_inc: true },
        }),
        d.l.target_arch.spec_supports_setmaxnreg(),
        24 <= regs <= 256 && regs % 8 == 0,
        d.l.maxnreg is Some && 24 <= d.l.maxnreg->Some_0 <= 256 && d.l.maxnreg->Some_0 % 8 == 0,
        regs >= d.l.maxnreg->Some_0,
        !pre.wg_reg_cap.dom().contains(d.g as nat),
        forall|t: int|
            128 * d.g <= t < 128 * d.g + 128 ==> (#[trigger] pre.threads[t]).pc == d.spc
                && pre.wg_branch_history[t] == pre.wg_branch_history[128 * d.g],
    ensures
        spec_setmaxnreg_inc_wait_safe(&d.l, d.lines, pre, pre.threads.len(), d.g, d.spc),
        forall|post: CtaState| #[trigger]
            cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc) ==> {
                let n = pre.threads.len();
                let leader = 128 * d.g;
                post == (CtaState {
                    threads: Seq::new(
                        n,
                        |t: int|
                            if leader <= t < leader + 128 {
                                spec_with_pc(pre.threads[t], d.spc + 1)
                            } else {
                                pre.threads[t]
                            },
                    ),
                    wg_reg_cap: pre.wg_reg_cap.insert(d.g as nat, regs as nat),
                    ..pre
                })
            },
        ({
            let n = pre.threads.len();
            let n_wgs = (n / 128) as nat;
            let base = d.l.maxnreg->Some_0 as nat;
            let next_cap = pre.wg_reg_cap.insert(d.g as nat, regs as nat);
            let hw = verikernel_model::hardware::spec_hw_profile(d.l.target_arch);
            (spec_cta_wg_reg_sum(next_cap, n_wgs, base) <= n_wgs * 128 * base
                && spec_cta_wg_reg_sum(next_cap, n_wgs, base) <= hw.caps.max_regs_per_cta as nat)
                ==> exists|post: CtaState| #[trigger]
                cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc)
        }),
{
    reveal(spec_setmaxnreg_inc_wait_safe);
    reveal(spec_setmaxnreg_pre_ok);
    reveal(spec_wg_regs);
    let n = pre.threads.len();
    let leader = 128 * d.g;
    let n_wgs = (n / 128) as nat;
    let base = d.l.maxnreg->Some_0 as nat;
    let next_cap = pre.wg_reg_cap.insert(d.g as nat, regs as nat);
    let hw = verikernel_model::hardware::spec_hw_profile(d.l.target_arch);
    let wg_pre = pre.threads.subrange(leader, leader + 128);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pre.wg_branch_history[128 * d.g + lt])
        == pre.wg_branch_history[128 * d.g] by {
        let _ = pre.threads[128 * d.g + lt];
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_pre[lt]).pc == d.spc by {
        let _ = pre.threads[128 * d.g + lt];
    }
    let post = CtaState {
        threads: Seq::new(
            n,
            |t: int|
                if leader <= t < leader + 128 {
                    spec_with_pc(pre.threads[t], d.spc + 1)
                } else {
                    pre.threads[t]
                },
        ),
        wg_reg_cap: next_cap,
        ..pre
    };
    assert forall|p2: CtaState| #[trigger]
        cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, p2, d.g, d.spc) implies p2
        == post by {
        reveal(cta_step_warpgroup);
        assert(p2.threads =~= post.threads);
    }
    if spec_cta_wg_reg_sum(next_cap, n_wgs, base) <= n_wgs * 128 * base && spec_cta_wg_reg_sum(
        next_cap,
        n_wgs,
        base,
    ) <= hw.caps.max_regs_per_cta as nat {
        reveal(cta_step_warpgroup);
        let ths = post.threads;
        assert forall|f: spec_fn(int) -> ThreadState|
            (forall|t: int| 0 <= t < n ==> #[trigger] f(t) == ths[t]) implies (#[trigger] Seq::new(
            n,
            f,
        )) == ths by {
            assert(Seq::new(n, f) =~= ths);
        }
        assert(cta_step_warpgroup(&d.l, d.svc, d.c, d.place, d.lines, pre, post, d.g, d.spc));
    }
}

} // verus!
