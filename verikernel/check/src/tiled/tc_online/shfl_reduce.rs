//! Two-step warp butterfly reductions (`offset = 1` then `offset = 2`) over
//! `cta_step_warp` (`KernelInst::ShflSyncBflyF32`) for each 4-lane row group
//! `4 * r + {0, 1, 2, 3}` (`r in 0..8`): exact 4-lane `max_f32` and 4-lane
//! `add_rn_f32` with finite error bounds and exact ideal `Cut` propagation.
use super::shfl_aux::*;
use super::types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Per-group 4-lane `max_f32` butterfly postcondition for row group `r in 0..8`.
pub open spec fn shfl4_max_row_ok(
    st: CtaState,
    g: int,
    acc_f: RegF32,
    r: int,
    v: Shfl4LaneVals,
) -> bool {
    let im = cut_max(cut_max(v.i0, v.i1), cut_max(v.i2, v.i3));
    exists|mw: int|
        {
            &&& #[trigger] Storage::F32.finite(mw)
            &&& Storage::F32.decode(mw) == max(
                max(Storage::F32.decode(v.w0), Storage::F32.decode(v.w1)),
                max(Storage::F32.decode(v.w2), Storage::F32.decode(v.w3)),
            )
            &&& im.wf()
            &&& v.i0.le(im) && v.i1.le(im) && v.i2.le(im) && v.i3.le(im)
            &&& forall|q: int|
                0 <= q < 4 ==> {
                    &&& spec_current_f(#[trigger] st.threads[32 * g + 4 * r + q], acc_f) == Ok(mw)
                    &&& cta_ideal_f(st, 32 * g + 4 * r + q, acc_f) == Some(im)
                }
        }
}

/// Per-group 4-lane `add_rn_f32` butterfly postcondition for row group `r in 0..8`.
pub open spec fn shfl4_add_row_ok(
    st: CtaState,
    g: int,
    acc_f: RegF32,
    r: int,
    v: Shfl4LaneVals,
) -> bool {
    let t = Storage::F32;
    let a0 = t.decode(v.w0);
    let a1 = t.decode(v.w1);
    let a2 = t.decode(v.w2);
    let a3 = t.decode(v.w3);
    let isum = v.i0.add(v.i1).add(v.i2).add(v.i3);
    exists|sw: int|
        {
            &&& #[trigger] t.finite(sw)
            &&& abs(t.decode(sw) - (a0 + a1 + a2 + a3)) <= (3real / 16777216real) * (abs(a0) + abs(
                a1,
            ) + abs(a2) + abs(a3)) + 4real * two(-149)
            &&& (a0 >= 0real && a1 >= 0real && a2 >= 0real && a3 >= 0real ==> t.decode(sw) >= a0
                && t.decode(sw) >= a1 && t.decode(sw) >= a2 && t.decode(sw) >= a3)
            &&& isum.wf()
            &&& forall|q: int|
                0 <= q < 4 ==> {
                    &&& spec_current_f(#[trigger] st.threads[32 * g + 4 * r + q], acc_f) == Ok(sw)
                    &&& cta_ideal_f(st, 32 * g + 4 * r + q, acc_f) == Some(isum)
                }
        }
}

/// Shared trace-shape and butterfly-step preconditions for `shfl4_{max,add}_reduce`.
#[verifier::opaque]
pub open spec fn shfl4_trace_steps_ok(
    ctx: ShflWarpCtx,
    tr: Shfl4ReduceTrace,
    acc_f: RegF32,
    peer_f: RegF32,
) -> bool {
    let n = ctx.contexts.len();
    &&& acc_f.id != peer_f.id
    &&& 0 <= ctx.g && 32 * ctx.g + 32 <= n
    &&& cta_state_shapes(tr.st0, n) && cta_state_shapes(tr.st1, n)
    &&& cta_state_shapes(tr.st2, n) && cta_state_shapes(tr.st3, n)
    &&& cta_state_shapes(tr.st4, n)
    &&& warp_holds_shfl4(tr.st0, ctx.g, acc_f, tr.init_vals)
    &&& tr.pc_shfl1 < ctx.lines.len() && tr.pc_shfl2 < ctx.lines.len()
    &&& ctx.lines[tr.pc_shfl1 as int] == (FlatPtxLine::Inst {
        inst: KernelInst::ShflSyncBflyF32 {
            dst_f: peer_f,
            src_f: acc_f,
            offset: 1,
            clamp: 31,
            membermask: u32::MAX,
        },
    })
    &&& ctx.lines[tr.pc_shfl2 as int] == (FlatPtxLine::Inst {
        inst: KernelInst::ShflSyncBflyF32 {
            dst_f: peer_f,
            src_f: acc_f,
            offset: 2,
            clamp: 31,
            membermask: u32::MAX,
        },
    })
    &&& cta_step_warp(
        &ctx.l,
        ctx.svc,
        ctx.c,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        tr.st0,
        tr.st1,
        ctx.g,
        tr.pc_shfl1,
    )
    &&& cta_step_warp(
        &ctx.l,
        ctx.svc,
        ctx.c,
        ctx.place,
        ctx.lines,
        ctx.contexts,
        tr.st2,
        tr.st3,
        ctx.g,
        tr.pc_shfl2,
    )
}

/// Extracts all 4 lanes of group `r` from `warp_holds_shfl4`.
proof fn lemma_extract_shfl4_group(
    st: CtaState,
    g: int,
    acc_f: RegF32,
    vals: Seq<Shfl4LaneVals>,
    r: int,
)
    requires
        warp_holds_shfl4(st, g, acc_f, vals),
        0 <= r < 8,
    ensures
        ({
            let leader = 32 * g;
            let v = vals[r];
            &&& spec_current_f(st.threads[leader + 4 * r + 0], acc_f) == Ok(v.w0)
            &&& spec_current_f(st.threads[leader + 4 * r + 1], acc_f) == Ok(v.w1)
            &&& spec_current_f(st.threads[leader + 4 * r + 2], acc_f) == Ok(v.w2)
            &&& spec_current_f(st.threads[leader + 4 * r + 3], acc_f) == Ok(v.w3)
            &&& Storage::F32.finite(v.w0) && Storage::F32.finite(v.w1)
            &&& Storage::F32.finite(v.w2) && Storage::F32.finite(v.w3)
            &&& cta_ideal_f(st, leader + 4 * r + 0, acc_f) == Some(v.i0) && v.i0.wf()
            &&& cta_ideal_f(st, leader + 4 * r + 1, acc_f) == Some(v.i1) && v.i1.wf()
            &&& cta_ideal_f(st, leader + 4 * r + 2, acc_f) == Some(v.i2) && v.i2.wf()
            &&& cta_ideal_f(st, leader + 4 * r + 3, acc_f) == Some(v.i3) && v.i3.wf()
        }),
{
    reveal(warp_holds_shfl4);
    assert(shfl4_word(vals[r], 0) == vals[r].w0);
    assert(shfl4_word(vals[r], 1) == vals[r].w1);
    assert(shfl4_word(vals[r], 2) == vals[r].w2);
    assert(shfl4_word(vals[r], 3) == vals[r].w3);
}

/// Pure arithmetic error bound for 2-level F32 tree sum `(a0 + a1) + (a2 + a3)`.
proof fn lemma_add4_tree_err(
    a0: real,
    a1: real,
    a2: real,
    a3: real,
    s01: real,
    s23_sw: (real, real),
)
    requires
        abs(s01 - (a0 + a1)) <= abs(a0 + a1) / 16777216real + two(-149),
        abs(s23_sw.0 - (a2 + a3)) <= abs(a2 + a3) / 16777216real + two(-149),
        abs(s23_sw.1 - (s01 + s23_sw.0)) <= abs(s01 + s23_sw.0) / 16777216real + two(-149),
        0real < two(-149),
    ensures
        abs(s23_sw.1 - (a0 + a1 + a2 + a3)) <= (3real / 16777216real) * (abs(a0) + abs(a1) + abs(a2)
            + abs(a3)) + 4real * two(-149),
{
    let s23 = s23_sw.0;
    let sw = s23_sw.1;
    let e01 = s01 - (a0 + a1);
    let e23 = s23 - (a2 + a3);
    let e_fin = sw - (s01 + s23);
    let mag = abs(a0) + abs(a1) + abs(a2) + abs(a3);
    assert(abs(sw - (a0 + a1 + a2 + a3)) <= (3real / 16777216real) * mag + 4real * two(-149))
        by (nonlinear_arith)
        requires
            mag == abs(a0) + abs(a1) + abs(a2) + abs(a3),
            abs(e01) <= abs(a0 + a1) / 16777216real + two(-149),
            abs(e23) <= abs(a2 + a3) / 16777216real + two(-149),
            abs(e_fin) <= abs(s01 + s23) / 16777216real + two(-149),
            sw - (a0 + a1 + a2 + a3) == e01 + e23 + e_fin,
            s01 == a0 + a1 + e01,
            s23 == a2 + a3 + e23,
            0real < two(-149),
    ;
}

/// Two-step butterfly `max_f32` reduction (`offset = 1` then `offset = 2`) over
/// `cta_step_warp` sets all 4 lanes of every row group `4*r + {0,1,2,3}` (`r in 0..8`)
/// to the exact bit-identical 4-lane maximum word and ideal `Cut`.
pub proof fn lemma_shfl4_max_reduce(
    ctx: ShflWarpCtx,
    tr: Shfl4ReduceTrace,
    acc_f: RegF32,
    peer_f: RegF32,
)
    requires
        shfl4_trace_steps_ok(ctx, tr, acc_f, peer_f),
        warp_lanes_max_combined(ctx.l.target_arch, tr.st1, tr.st2, ctx.g, acc_f, peer_f),
        warp_lanes_max_combined(ctx.l.target_arch, tr.st3, tr.st4, ctx.g, acc_f, peer_f),
    ensures
        forall|r: int|
            0 <= r < 8 ==> #[trigger] shfl4_max_row_ok(tr.st4, ctx.g, acc_f, r, tr.init_vals[r]),
{
    reveal(shfl4_trace_steps_ok);
    reveal(warp_lanes_max_combined);
    let arch = ctx.l.target_arch;
    let leader = 32 * ctx.g;
    let i1 = ctx.lines[tr.pc_shfl1 as int]->Inst_inst;
    let i2 = ctx.lines[tr.pc_shfl2 as int]->Inst_inst;
    lemma_shfl_bfly_step_warp(ctx, tr.st0, tr.st1, tr.pc_shfl1, i1);
    lemma_shfl_bfly_step_warp(ctx, tr.st2, tr.st3, tr.pc_shfl2, i2);
    assert forall|r: int| 0 <= r < 8 implies #[trigger] shfl4_max_row_ok(
        tr.st4,
        ctx.g,
        acc_f,
        r,
        tr.init_vals[r],
    ) by {
        lemma_extract_shfl4_group(tr.st0, ctx.g, acc_f, tr.init_vals, r);
        let v = tr.init_vals[r];
        lemma_shfl4_peers(r, 0);
        lemma_shfl4_peers(r, 1);
        lemma_shfl4_peers(r, 2);
        lemma_shfl4_peers(r, 3);
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 0], peer_f) == Ok(v.w1));
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 1], peer_f) == Ok(v.w0));
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 2], peer_f) == Ok(v.w3));
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 3], peer_f) == Ok(v.w2));
        let m01 = lemma_max_f32_comm(arch, v.w0, v.w1);
        let m23 = lemma_max_f32_comm(arch, v.w2, v.w3);
        let mw = lemma_max_f32_comm(arch, m01, m23);
        lemma_cut_max_props(v.i0, v.i1);
        lemma_cut_max_props(v.i2, v.i3);
        let im01 = cut_max(v.i0, v.i1);
        let im23 = cut_max(v.i2, v.i3);
        lemma_cut_max_props(im01, im23);
        let im = cut_max(im01, im23);
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 0], acc_f) == Ok(m01));
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 1], acc_f) == Ok(m01));
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 2], acc_f) == Ok(m23));
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 3], acc_f) == Ok(m23));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 0], peer_f) == Ok(m23));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 1], peer_f) == Ok(m23));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 2], peer_f) == Ok(m01));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 3], peer_f) == Ok(m01));
        assert(forall|q: int|
            0 <= q < 4 ==> {
                &&& spec_current_f(#[trigger] tr.st4.threads[leader + 4 * r + q], acc_f) == Ok(mw)
                &&& cta_ideal_f(tr.st4, leader + 4 * r + q, acc_f) == Some(im)
            });
    }
}

/// Two-step butterfly `add_rn_f32` reduction (`offset = 1` then `offset = 2`) over
/// `cta_step_warp` computes the bit-identical 4-lane F32 sum (with explicit finite error
/// bound) and exact ideal `Cut` sum `((i0 + i1) + i2) + i3` across all 4 lanes.
pub proof fn lemma_shfl4_add_reduce(
    ctx: ShflWarpCtx,
    tr: Shfl4ReduceTrace,
    acc_f: RegF32,
    peer_f: RegF32,
    lane_cap: real,
)
    requires
        shfl4_trace_steps_ok(ctx, tr, acc_f, peer_f),
        0real <= lane_cap <= 1000000real,
        forall|r: int, q: int|
            0 <= r < 8 && 0 <= q < 4 ==> abs(
                Storage::F32.decode(#[trigger] shfl4_word(tr.init_vals[r], q)),
            ) <= lane_cap,
        warp_lanes_add_combined(ctx.l.target_arch, tr.st1, tr.st2, ctx.g, acc_f, peer_f),
        warp_lanes_add_combined(ctx.l.target_arch, tr.st3, tr.st4, ctx.g, acc_f, peer_f),
    ensures
        forall|r: int|
            0 <= r < 8 ==> #[trigger] shfl4_add_row_ok(tr.st4, ctx.g, acc_f, r, tr.init_vals[r]),
{
    reveal(shfl4_trace_steps_ok);
    reveal(warp_lanes_add_combined);
    let arch = ctx.l.target_arch;
    let leader = 32 * ctx.g;
    let t = Storage::F32;
    let i1 = ctx.lines[tr.pc_shfl1 as int]->Inst_inst;
    let i2 = ctx.lines[tr.pc_shfl2 as int]->Inst_inst;
    lemma_shfl_bfly_step_warp(ctx, tr.st0, tr.st1, tr.pc_shfl1, i1);
    lemma_shfl_bfly_step_warp(ctx, tr.st2, tr.st3, tr.pc_shfl2, i2);
    lemma_scale(-149);
    assert(two(-149) < 1real) by {
        vstd::arithmetic::power2::lemma_pow2_strictly_increases(0, 149);
        assert(vstd::arithmetic::power2::pow2(0) == 1nat) by (compute);
        reveal(vstd::arithmetic::power::pow);
        vstd::arithmetic::power2::lemma_pow2(149);
        assert(two(-149) < 1real) by (nonlinear_arith)
            requires
                two(-149) == 1real / (vstd::arithmetic::power2::pow2(149) as real),
                vstd::arithmetic::power2::pow2(149) > 1nat,
        ;
    }
    assert forall|r: int| 0 <= r < 8 implies #[trigger] shfl4_add_row_ok(
        tr.st4,
        ctx.g,
        acc_f,
        r,
        tr.init_vals[r],
    ) by {
        lemma_extract_shfl4_group(tr.st0, ctx.g, acc_f, tr.init_vals, r);
        let v = tr.init_vals[r];
        assert(shfl4_word(tr.init_vals[r], 0) == v.w0 && shfl4_word(tr.init_vals[r], 1) == v.w1
            && shfl4_word(tr.init_vals[r], 2) == v.w2 && shfl4_word(tr.init_vals[r], 3) == v.w3);
        lemma_shfl4_peers(r, 0);
        lemma_shfl4_peers(r, 1);
        lemma_shfl4_peers(r, 2);
        lemma_shfl4_peers(r, 3);
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 0], peer_f) == Ok(v.w1));
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 1], peer_f) == Ok(v.w0));
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 2], peer_f) == Ok(v.w3));
        assert(spec_current_f(tr.st1.threads[leader + 4 * r + 3], peer_f) == Ok(v.w2));
        let a0 = t.decode(v.w0);
        let a1 = t.decode(v.w1);
        let a2 = t.decode(v.w2);
        let a3 = t.decode(v.w3);
        let s01 = lemma_add_rn_f32_comm_err(arch, v.w0, v.w1);
        let s23 = lemma_add_rn_f32_comm_err(arch, v.w2, v.w3);
        let sw = lemma_add_rn_f32_comm_err(arch, s01, s23);
        addition::lemma_add(v.i0, v.i1);
        addition::lemma_add(v.i2, v.i3);
        addition::lemma_add(v.i0.add(v.i1), v.i2);
        addition::lemma_add(v.i0.add(v.i1).add(v.i2), v.i3);
        addition::lemma_add(v.i0.add(v.i1), v.i2.add(v.i3));
        addition::lemma_add_assoc(v.i0.add(v.i1), v.i2, v.i3);
        let isum = v.i0.add(v.i1).add(v.i2).add(v.i3);
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 0], acc_f) == Ok(s01));
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 1], acc_f) == Ok(s01));
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 2], acc_f) == Ok(s23));
        assert(spec_current_f(tr.st2.threads[leader + 4 * r + 3], acc_f) == Ok(s23));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 0], peer_f) == Ok(s23));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 1], peer_f) == Ok(s23));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 2], peer_f) == Ok(s01));
        assert(spec_current_f(tr.st3.threads[leader + 4 * r + 3], peer_f) == Ok(s01));
        lemma_add4_tree_err(a0, a1, a2, a3, t.decode(s01), (t.decode(s23), t.decode(sw)));
        assert(forall|q: int|
            0 <= q < 4 ==> {
                &&& spec_current_f(#[trigger] tr.st4.threads[leader + 4 * r + q], acc_f) == Ok(sw)
                &&& cta_ideal_f(tr.st4, leader + 4 * r + q, acc_f) == Some(isum)
            });
    }
}

} // verus!
