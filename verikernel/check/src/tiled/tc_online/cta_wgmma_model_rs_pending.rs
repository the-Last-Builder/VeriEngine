//! Construct the pending register and shared-memory operand issue.
use super::cta_wgmma_model::*;
use super::cta_wgmma_model_rs::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::*;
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
pub(super) open spec fn wgmma_rs_pack_pw(
    env: WgModelEnv,
    a: WgRsArgs,
    pre: CtaState,
) -> PendingWgmma {
    let leader = 128 * a.wg;
    let halves = smem_halves(pre.smem);
    let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[a.wg];
    let n_dim = a.n_dim as int;
    let d_set = regf32_seq_set(a.d_regs);
    let a_set = Set::empty().insert(a.a_r4[0].id).insert(a.a_r4[1].id).insert(a.a_r4[2].id).insert(
        a.a_r4[3].id,
    );
    let b_rows = set_int_range(0, 4294967296).filter(
        |x: int|
            exists|col: int, k: int|
                wgmma_desc::coordinate(n_dim, col, k) && #[trigger] general_wgmma_row(
                    &env.l,
                    env.place,
                    wb,
                    n_dim,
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
                |k: int|
                    {
                        let (u, j, h) = wg::a_slot(row, k);
                        bf16_half(
                            spec_current_r(pre.threads[leader + u], a.a_r4[j])->Ok_0 as u32,
                            h,
                        )
                    },
            );
            let b_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k)],
            );
            let acc = match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                Some(prev) => prev.result_words[lt][d_reg.id] as u32,
                None => spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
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
            let acc = match wgmma_latest_pending(pre.pending_wgmmas, a.wg, d_reg.id) {
                Some(prev) => prev.result_ideals[lt][d_reg.id],
                None => ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
            };
            acc.add(
                quantity::sum_cuts(
                    16,
                    |k: int|
                        {
                            let (u, j, h) = wg::a_slot(row, k);
                            pre.packed_regs[leader + u][(a.a_r4[j].id, h)].mul(
                                smem_ideal_typed(
                                    Storage::Bf16,
                                    pre.smem_ideal,
                                    general_wgmma_half_addr(&env.l, env.place, wb, n_dim, col, k),
                                )->Some_0,
                            )
                        },
                ),
            )
        };
    PendingWgmma {
        warpgroup: a.wg as nat,
        n_dim: a.n_dim,
        group_id: None,
        smem_rows: b_rows,
        d_reg_ids: d_set,
        a_reg_ids: a_set,
        result_words: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_w(lt, slot_of(id)))),
        result_ideals: Seq::new(128, |lt: int| Map::new(d_set, |id: u32| cell_i(lt, slot_of(id)))),
    }
}

pub(super) proof fn lemma_wg_rs_pack_pw_props(env: WgModelEnv, a: WgRsArgs, pre: CtaState)
    requires
        cta_state_shapes(pre, env.n),
        0 <= a.wg && 128 * a.wg + 128 <= env.n,
        a.n_dim == 64 || a.n_dim == 128,
        a.d_regs.len() == (a.n_dim / 2) as nat,
        forall|i: int, j: int|
            0 <= i < j < a.d_regs.len() ==> (#[trigger] a.d_regs[i]).id != (
            #[trigger] a.d_regs[j]).id,
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < a.n_dim as int ==> #[trigger] wgmma_rs_cell_ready(
                env,
                a,
                pre,
                row,
                col,
            ),
    ensures
        ({
            let leader = 128 * a.wg;
            let pw = wgmma_rs_pack_pw(env, a, pre);
            let d_set = regf32_seq_set(a.d_regs);
            let a_set = Set::empty().insert(a.a_r4[0].id).insert(a.a_r4[1].id).insert(
                a.a_r4[2].id,
            ).insert(a.a_r4[3].id);
            let wb = spec_current_rd(pre.threads[leader], a.desc_b)->Ok_0;
            let n_dim = a.n_dim as int;
            &&& pw.warpgroup == a.wg as nat && pw.n_dim == a.n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_set && pw.a_reg_ids == a_set
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_set
                    && pw.result_ideals[lt].dom() == d_set)
            &&& (forall|x: int|
                pw.smem_rows.contains(x) <==> (0 <= x < 4294967296 && exists|col: int, k: int|
                    wgmma_desc::coordinate(n_dim, col, k) && #[trigger] general_wgmma_row(
                        &env.l,
                        env.place,
                        wb,
                        n_dim,
                        col,
                        k,
                    ) == Some(x)))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < n_dim ==> #[trigger] wgmma_rs_cell_ok(
                    env,
                    a,
                    pre,
                    pw,
                    row,
                    col,
                ))
        }),
{
    reveal(wgmma_rs_pack_pw);
    let pw = wgmma_rs_pack_pw(env, a, pre);
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < a.n_dim as int implies #[trigger] wgmma_rs_cell_ok(
        env,
        a,
        pre,
        pw,
        row,
        col,
    ) by {
        assert(wgmma_rs_cell_ready(env, a, pre, row, col));
        reveal(wgmma_rs_cell_ready);
        reveal(wgmma_rs_cell_ok);
        lemma_d_slot_bounds(row, col, a.n_dim);
        let (lt, ai) = wg::d_slot(row, col);
        lemma_regf32_seq_set_contains(a.d_regs, ai);
        assert((choose|i: int|
            0 <= i < a.d_regs.len() && (#[trigger] a.d_regs[i]).id == a.d_regs[ai].id) == ai);
    }
}

} // verus!
