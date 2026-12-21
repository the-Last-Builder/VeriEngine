//! Opaque `PendingWgmma` predicates (`wg_cell_dot_ok`, `wg_cell_ready`, `wg_pack_pw`)
//! and per-cell property lemma for general-warpgroup `WgmmaMmaAsyncSsBf16` packing.
use super::wgmma_queue::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::fragments::warpgroup as wg;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::quantity;
use verimath_model::opspec::Storage;
use vstd::prelude::*;
use vstd::set_lib::*;

verus! {

/// Opaque per-cell postcondition of `WgmmaMmaAsyncSsBf16` on warpgroup `d.g` at `(row, col)`.
#[verifier::opaque]
pub open spec fn wg_cell_dot_ok(
    d: WgWgmmaDesc,
    pre: CtaState,
    pw: PendingWgmma,
    row: int,
    col: int,
) -> bool {
    let leader = 128 * d.g;
    let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[d.g];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = d.d_regs[ai];
    let a_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k)],
    );
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k)],
    );
    let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
    let (c_bits, c_ideal) = match wgmma_latest_pending(pre.pending_wgmmas, d.g, d_reg.id) {
        Some(prev_pw) => (
            prev_pw.result_words[lt][d_reg.id] as u32,
            prev_pw.result_ideals[lt][d_reg.id],
        ),
        None => (
            spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
            ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
        ),
    };
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    let resolved = resolve_bf16_dot(
        dot,
        d.l.target_arch,
        (d.svc.wgmma_choices)(d.c, d.g, ord, row, col),
    );
    let terms = |k: int|
        smem_ideal_typed(
            Storage::Bf16,
            pre.smem_ideal,
            general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k),
        )->Some_0.mul(
            smem_ideal_typed(
                Storage::Bf16,
                pre.smem_ideal,
                general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k),
            )->Some_0,
        );
    &&& resolved is Some
    &&& pw.result_words[lt][d_reg.id] == resolved->Some_0 as int
    &&& pw.result_ideals[lt][d_reg.id] == c_ideal.add(quantity::sum_cuts(16, terms))
}

/// Opaque per-cell readiness precondition of `WgmmaMmaAsyncSsBf16` on warpgroup `d.g`.
#[verifier::opaque]
pub open spec fn wg_cell_ready(d: WgWgmmaDesc, pre: CtaState, row: int, col: int) -> bool {
    let leader = 128 * d.g;
    let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
    let halves = smem_halves(pre.smem);
    let ord = pre.wgmma_ordinal[d.g];
    let (lt, ai) = wg::d_slot(row, col);
    let d_reg = d.d_regs[ai];
    let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
    let a_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k)],
    );
    let b_seq = Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k)],
    );
    let (c_ok, c_bits, c_ideal_opt) = match wgmma_latest_pending(
        pre.pending_wgmmas,
        d.g,
        d_reg.id,
    ) {
        Some(prev_pw) => (
            prev_pw.result_words[lt].dom().contains(d_reg.id)
                && prev_pw.result_ideals[lt].dom().contains(d_reg.id),
            if prev_pw.result_words[lt].dom().contains(d_reg.id) {
                prev_pw.result_words[lt][d_reg.id] as u32
            } else {
                0u32
            },
            prev_pw.result_ideals[lt].get(d_reg.id),
        ),
        None => (
            spec_current_f(pre.threads[leader + lt], d_reg) is Ok,
            match spec_current_f(pre.threads[leader + lt], d_reg) {
                Ok(v) => v as u32,
                Err(_) => 0u32,
            },
            ideal_reg(pre.threads[leader + lt], pre_iv, d_reg),
        ),
    };
    let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
    &&& c_ok
    &&& c_ideal_opt is Some
    &&& resolve_bf16_dot(
        dot,
        d.l.target_arch,
        (d.svc.wgmma_choices)(d.c, d.g, ord, row, col),
    ) is Some
}

/// Matching instruction check at `d.spc` for `WgmmaMmaAsyncSsBf16`.
pub open spec fn wg_issue_inst_matches(d: WgWgmmaDesc) -> bool {
    &&& d.spc < d.lines.len()
    &&& match d.lines[d.spc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs: dr,
                desc_a: da,
                desc_b: db,
                n_dim: nd,
                scale_d,
                trans_a,
                trans_b,
            },
        } => dr@ == d.d_regs && da == d.desc_a && db == d.desc_b && nd == d.n_dim && scale_d
            && !trans_a && !trans_b,
        _ => false,
    }
}

#[verifier::opaque]
pub open spec fn wg_pack_pw(d: WgWgmmaDesc, pre: CtaState) -> PendingWgmma {
    let leader = 128 * d.g;
    let halves = smem_halves(pre.smem);
    let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
    let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
    let ord = pre.wgmma_ordinal[d.g];
    let d_id_set = regf32_seq_set(d.d_regs);
    let a_rows = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|row: int, k: int|
                wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                    &d.l,
                    d.place,
                    wa,
                    64,
                    row,
                    k,
                ) == Some(a),
    );
    let b_rows = set_int_range(0, 4294967296).filter(
        |a: int|
            exists|col: int, k: int|
                wgmma_desc::coordinate(d.n_dim as int, col, k) && #[trigger] general_wgmma_row(
                    &d.l,
                    d.place,
                    wb,
                    d.n_dim as int,
                    col,
                    k,
                ) == Some(a),
    );
    let slot_of_id = |id: u32| choose|i: int| 0 <= i < d.d_regs.len() && d.d_regs[i].id == id;
    let cell_word = |lt: int, ai: int| -> int
        {
            let (row, col) = wg::d_coord(lt, ai);
            let d_reg = d.d_regs[ai];
            let a_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k)],
            );
            let b_seq = Seq::new(
                16,
                |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k)],
            );
            let c_bits = match wgmma_latest_pending(pre.pending_wgmmas, d.g, d_reg.id) {
                Some(prev_pw) => prev_pw.result_words[lt][d_reg.id] as u32,
                None => spec_current_f(pre.threads[leader + lt], d_reg)->Ok_0 as u32,
            };
            let dot = Bf16Dot { a: a_seq, b: b_seq, c: c_bits };
            resolve_bf16_dot(
                dot,
                d.l.target_arch,
                (d.svc.wgmma_choices)(d.c, d.g, ord, row, col),
            )->Some_0 as int
        };
    let cell_ideal = |lt: int, ai: int| -> Cut
        {
            let (row, col) = wg::d_coord(lt, ai);
            let d_reg = d.d_regs[ai];
            let pre_iv = IdealValues { regs: pre.ideal_regs[leader + lt], words: pre.global_ideal };
            let acc_ideal = match wgmma_latest_pending(pre.pending_wgmmas, d.g, d_reg.id) {
                Some(prev_pw) => prev_pw.result_ideals[lt][d_reg.id],
                None => ideal_reg(pre.threads[leader + lt], pre_iv, d_reg)->Some_0,
            };
            acc_ideal.add(
                quantity::sum_cuts(
                    16,
                    |k: int|
                        smem_ideal_typed(
                            Storage::Bf16,
                            pre.smem_ideal,
                            general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k),
                        )->Some_0.mul(
                            smem_ideal_typed(
                                Storage::Bf16,
                                pre.smem_ideal,
                                general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k),
                            )->Some_0,
                        ),
                ),
            )
        };
    PendingWgmma {
        warpgroup: d.g as nat,
        n_dim: d.n_dim,
        group_id: None,
        smem_rows: a_rows.union(b_rows),
        d_reg_ids: d_id_set,
        a_reg_ids: Set::empty(),
        result_words: Seq::new(
            128,
            |lt: int| Map::new(d_id_set, |id: u32| cell_word(lt, slot_of_id(id))),
        ),
        result_ideals: Seq::new(
            128,
            |lt: int| Map::new(d_id_set, |id: u32| cell_ideal(lt, slot_of_id(id))),
        ),
    }
}

#[verifier::opaque]
pub open spec fn wg_pack_a_seq(d: WgWgmmaDesc, halves: Map<int, u16>, wa: int, row: int) -> Seq<
    u16,
> {
    Seq::new(16, |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k)])
}

#[verifier::opaque]
pub open spec fn wg_pack_b_seq(d: WgWgmmaDesc, halves: Map<int, u16>, wb: int, col: int) -> Seq<
    u16,
> {
    Seq::new(
        16,
        |k: int| halves[general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k)],
    )
}

#[verifier::opaque]
pub open spec fn wg_pack_sum_cuts(
    d: WgWgmmaDesc,
    smem_ideal: Map<int, (Storage, Cut)>,
    wa: int,
    wb: int,
    row: int,
    col: int,
) -> Cut {
    quantity::sum_cuts(
        16,
        |k: int|
            smem_ideal_typed(
                Storage::Bf16,
                smem_ideal,
                general_wgmma_half_addr(&d.l, d.place, wa, 64, row, k),
            )->Some_0.mul(
                smem_ideal_typed(
                    Storage::Bf16,
                    smem_ideal,
                    general_wgmma_half_addr(&d.l, d.place, wb, d.n_dim as int, col, k),
                )->Some_0,
            ),
    )
}

pub proof fn lemma_wg_pack_pw_props(d: WgWgmmaDesc, pre: CtaState)
    requires
        cta_state_shapes(pre, pre.threads.len()),
        0 <= d.g && 128 * d.g + 128 <= pre.threads.len(),
        spec_wgmma_bf16_width(d.n_dim as int),
        d.d_regs.len() == (d.n_dim as int) / 2,
        forall|i: int, j: int|
            0 <= i < j < d.d_regs.len() ==> (#[trigger] d.d_regs[i]).id != (
            #[trigger] d.d_regs[j]).id,
        forall|row: int, col: int|
            0 <= row < 64 && 0 <= col < d.n_dim as int ==> #[trigger] wg_cell_ready(
                d,
                pre,
                row,
                col,
            ),
    ensures
        ({
            let leader = 128 * d.g;
            let pw = wg_pack_pw(d, pre);
            let d_id_set = regf32_seq_set(d.d_regs);
            let wa = spec_current_rd(pre.threads[leader], d.desc_a)->Ok_0;
            let wb = spec_current_rd(pre.threads[leader], d.desc_b)->Ok_0;
            &&& pw.warpgroup == d.g as nat && pw.n_dim == d.n_dim && pw.group_id is None
            &&& pw.d_reg_ids == d_id_set && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == d_id_set)
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == d_id_set)
            &&& (forall|a: int|
                pw.smem_rows.contains(a) <==> (0 <= a < 4294967296 && ((exists|row: int, k: int|
                    wgmma_desc::coordinate(64, row, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wa,
                        64,
                        row,
                        k,
                    ) == Some(a)) || (exists|col: int, k: int|
                    wgmma_desc::coordinate(d.n_dim as int, col, k) && #[trigger] general_wgmma_row(
                        &d.l,
                        d.place,
                        wb,
                        d.n_dim as int,
                        col,
                        k,
                    ) == Some(a)))))
            &&& (forall|row: int, col: int|
                0 <= row < 64 && 0 <= col < d.n_dim as int ==> #[trigger] wg_cell_dot_ok(
                    d,
                    pre,
                    pw,
                    row,
                    col,
                ))
        }),
{
    reveal(wg_pack_pw);
    let pw = wg_pack_pw(d, pre);
    let d_id_set = regf32_seq_set(d.d_regs);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_words[lt]).dom() == d_id_set
        && (#[trigger] pw.result_ideals[lt]).dom() == d_id_set by {}
    assert forall|row: int, col: int|
        0 <= row < 64 && 0 <= col < d.n_dim as int implies #[trigger] wg_cell_dot_ok(
        d,
        pre,
        pw,
        row,
        col,
    ) by {
        assert(wg_cell_ready(d, pre, row, col));
        reveal(wg_cell_ready);
        reveal(wg_cell_dot_ok);
        lemma_d_slot_bounds(row, col, d.n_dim);
        let (lt, ai) = wg::d_slot(row, col);
        lemma_regf32_seq_set_contains(d.d_regs, ai);
        let slot_of_id = |id: u32| choose|i: int| 0 <= i < d.d_regs.len() && d.d_regs[i].id == id;
        assert(slot_of_id(d.d_regs[ai].id) == ai);
    }
}

} // verus!
