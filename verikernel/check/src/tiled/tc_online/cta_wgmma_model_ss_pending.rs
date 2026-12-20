//! Construct the pending shared-memory operand issue.
use super::cta_wgmma_model::*;
use super::cta_wgmma_model_ss::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::*;
use verikernel_model::hardware::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

#[verifier::opaque]
pub(super) open spec fn wgmma_ss_pack_pw(
    env: WgModelEnv,
    a: WgSsArgs,
    pre: CtaState,
) -> PendingWgmma {
    let leader = 128 * a.wg;
    let halves = smem_halves(pre.smem);
    let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[a.wg];
    let d_set = regf32_seq_set(a.d_regs);
    let a_rows = set_int_range(0, 4294967296).filter(
        |x: int|
            exists|row: int, k: int|
                wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                    &env.l,
                    env.place,
                    wa,
                    64,
                    row,
                    k,
                ) == Some(x),
    );
    let b_rows = set_int_range(0, 4294967296).filter(
        |x: int|
            exists|col: int, k: int|
                wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(
                    &env.l,
                    env.place,
                    wb,
                    64,
                    col,
                    k,
                ) == Some(x),
    );
    let slot_of = |id: u32|
        choose|i: int| 0 <= i < a.d_regs.len() && (#[trigger] a.d_regs[i]).id == id;
    let cell_w = |lt: int, ai: int| -> int
        {
            let (row, col) = wg::d_coord(lt, ai);
            let d_reg = a.d_regs[ai];
            let a_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k)],
            );
            let b_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k)],
            );
            let acc = if !a.scale_d {
                0u32
            } else {
                match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                    Some(prev) => prev.result_words[lt][d_reg.id] as u32,
                    None => spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
                }
            };
            resolve_bf16_dot(
                Bf16Dot { a: a_seq, b: b_seq, c: acc },
                env.l.target_arch,
                (env.svc.wgmma_choices)(env.c, a.wg, ord, row, col),
            )->Some_0 as int
        };
    let cell_i = |lt: int, ai: int| -> Cut
        {
            let (row, col) = wg::d_coord(lt, ai);
            let d_reg = a.d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
            let acc = if !a.scale_d {
                Cut::point(0real)
            } else {
                match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                    Some(prev) => prev.result_ideals[lt][d_reg.id],
                    None => ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
                }
            };
            acc.add(
                quantity::sum_cuts(
                    16,
                    |k: int|
                        smem_ideal_typed(
                            Storage::Bf16,
                            pre.smem_ideal,
                            general_wgmma_half_addr(&env.l, env.place, wa, 64, row, k),
                        )->Some_0.mul(
                            smem_ideal_typed(
                                Storage::Bf16,
                                pre.smem_ideal,
                                general_wgmma_half_addr(&env.l, env.place, wb, 64, col, k),
                            )->Some_0,
                        ),
                ),
            )
        };
    PendingWgmma {
        warpgroup: a.wg as nat,
        n_dim: 64u32,
        group_id: None,
        smem_rows: a_rows.union(b_rows),
        d_reg_ids: d_set,
        a_reg_ids: Set::empty(),
        result_words: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_w(lt, slot_of(id)))),
        result_ideals: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_i(lt, slot_of(id)))),
    }
}

pub(super) proof fn lemma_wg_ss_pack_pw_props(env: WgModelEnv, a: WgSsArgs, pre: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n,
        a.d_regs.len() == 32,
        forall|i: int, j: int|
            0 <= i < j < 32 ==> (#[trigger] a.d_regs[i]).id != (#[trigger] a.d_regs[j]).id,
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < 64 ==> #[trigger] wgmma_ss_cell_ready(
                env,
                a,
                pre,
                row,
                col,
            ),
    ensures
        ({
            let leader = 128 * a.wg;
            let pw = wgmma_ss_pack_pw(env, a, pre);
            let d_set = regf32_seq_set(a.d_regs);
            let wa = spec_current_rd(pre.threads[leader], a.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            &&& pw.warpgroup == a.wg as nat && pw.n_dim == 64 && pw.group_id is None
            &&& pw.d_reg_ids == d_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                    && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|x: int|
                pw.smem_rows.contains(x) <==> (0 <= x < 4294967296 && ((exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(x)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(64, col, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wb,
                        64,
                        col,
                        k,
                    ) == Some(x)))))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < 64 ==> #[trigger] wgmma_ss_cell_ok(
                    env,
                    a,
                    pre,
                    pw,
                    row,
                    col,
                ))
        }),
{
    reveal(wgmma_ss_pack_pw);
    let pw = wgmma_ss_pack_pw(env, a, pre);
    let d_set = regf32_seq_set(a.d_regs);
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < 64 implies #[trigger] wgmma_ss_cell_ok(
        env,
        a,
        pre,
        pw,
        row,
        col,
    ) by {
        assert(wgmma_ss_cell_ready(env, a, pre, row, col));
        reveal(wgmma_ss_cell_ready);
        reveal(wgmma_ss_cell_ok);
        lemma_d_slot_bounds(row, col, 64);
        let (lt, ai) = wg::d_slot(row, col);
        lemma_regf32_seq_set_contains(a.d_regs, ai);
        assert((choose|i: int|
            0 <= i < a.d_regs.len() && (#[trigger] a.d_regs[i]).id == a.d_regs[ai].id) == ai);
    }
}

} // verus!
