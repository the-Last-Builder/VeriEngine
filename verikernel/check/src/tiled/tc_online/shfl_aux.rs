//! Shared predicates, butterfly peer geometry, and scalar `max_f32`/`add_rn_f32`
//! commutativity & rounding lemmas supporting `shfl_reduce`.
use super::types::*;
use crate::model_proofs::hardware_rounding::binary as hw_bin;
use crate::model_proofs::hardware_rounding::fused as hw_fused;
use crate::model_proofs::hardware_rounding::rounding as hw_rnd;
use crate::model_proofs::warp::shuffle as warp_shfl_proofs;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::shuffle as warp_shfl;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

/// Completed-real maximum matching `ideal::ideal_transfer` for `MaxF32`.
pub open spec fn cut_max(a: Cut, b: Cut) -> Cut {
    if a.le(b) {
        b
    } else {
        a
    }
}

/// Ideal `Cut` of F32 register `reg` in thread `t` of `st`.
pub open spec fn cta_ideal_f(st: CtaState, t: int, reg: RegF32) -> Option<Cut> {
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    ideal_reg(st.threads[t], iv, reg)
}

/// Bundled 5-state trace for a 2-step 4-lane butterfly reduction:
/// `st0 --shfl(1)--> st1 --combine--> st2 --shfl(2)--> st3 --combine--> st4`.
pub ghost struct Shfl4ReduceTrace {
    pub st0: CtaState,
    pub st1: CtaState,
    pub st2: CtaState,
    pub st3: CtaState,
    pub st4: CtaState,
    pub pc_shfl1: nat,
    pub pc_shfl2: nat,
    pub init_vals: Seq<Shfl4LaneVals>,
}

pub open spec fn shfl4_word(v: Shfl4LaneVals, q: int) -> int {
    if q == 0 {
        v.w0
    } else if q == 1 {
        v.w1
    } else if q == 2 {
        v.w2
    } else {
        v.w3
    }
}

pub open spec fn shfl4_ideal(v: Shfl4LaneVals, q: int) -> Cut {
    if q == 0 {
        v.i0
    } else if q == 1 {
        v.i1
    } else if q == 2 {
        v.i2
    } else {
        v.i3
    }
}

/// Opaque predicate: all 32 lanes of warp `g` hold `vals[r]` in `acc_f`.
#[verifier::opaque]
pub open spec fn warp_holds_shfl4(
    st: CtaState,
    g: int,
    acc_f: RegF32,
    vals: Seq<Shfl4LaneVals>,
) -> bool {
    let leader = 32 * g;
    &&& vals.len() == 8
    &&& 0 <= leader && leader + 32 <= st.threads.len()
    &&& st.ideal_regs.len() == st.threads.len()
    &&& forall|r: int, q: int|
        #![trigger shfl4_word(vals[r], q)]
        #![trigger st.threads[leader + 4 * r + q]]
        0 <= r < 8 && 0 <= q < 4 ==> {
            let w = shfl4_word(vals[r], q);
            let ic = shfl4_ideal(vals[r], q);
            &&& spec_current_f(st.threads[leader + 4 * r + q], acc_f) == Ok(w)
            &&& Storage::F32.finite(w)
            &&& cta_ideal_f(st, leader + 4 * r + q, acc_f) == Some(ic)
            &&& ic.wf()
        }
}

/// Opaque predicate: every lane of warp `g` combined `acc_f = max_f32(acc_f, peer_f)`.
#[verifier::opaque]
pub open spec fn warp_lanes_max_combined(
    arch: TargetArch,
    pre: CtaState,
    post: CtaState,
    g: int,
    acc_f: RegF32,
    peer_f: RegF32,
) -> bool {
    let leader = 32 * g;
    &&& 0 <= leader && leader + 32 <= pre.threads.len()
    &&& post.threads.len() == pre.threads.len()
    &&& post.ideal_regs.len() == pre.ideal_regs.len() == pre.threads.len()
    &&& post.global_ideal == pre.global_ideal
    &&& forall|lane: int|
        0 <= lane < 32 ==> match (
            spec_current_f(#[trigger] pre.threads[leader + lane], acc_f),
            spec_current_f(pre.threads[leader + lane], peer_f),
            cta_ideal_f(pre, leader + lane, acc_f),
            cta_ideal_f(pre, leader + lane, peer_f),
            spec_current_f(post.threads[leader + lane], acc_f),
        ) {
            (Ok(a), Ok(b), Some(ia), Some(ib), Ok(out)) => {
                &&& max_f32(arch, a, b).allows(out)
                &&& cta_ideal_f(post, leader + lane, acc_f) == Some(cut_max(ia, ib))
            },
            _ => false,
        }
}

/// Opaque predicate: every lane of warp `g` combined `acc_f = add_rn_f32(acc_f, peer_f)`.
#[verifier::opaque]
pub open spec fn warp_lanes_add_combined(
    arch: TargetArch,
    pre: CtaState,
    post: CtaState,
    g: int,
    acc_f: RegF32,
    peer_f: RegF32,
) -> bool {
    let leader = 32 * g;
    &&& 0 <= leader && leader + 32 <= pre.threads.len()
    &&& post.threads.len() == pre.threads.len()
    &&& post.ideal_regs.len() == pre.ideal_regs.len() == pre.threads.len()
    &&& post.global_ideal == pre.global_ideal
    &&& forall|lane: int|
        0 <= lane < 32 ==> match (
            spec_current_f(#[trigger] pre.threads[leader + lane], acc_f),
            spec_current_f(pre.threads[leader + lane], peer_f),
            cta_ideal_f(pre, leader + lane, acc_f),
            cta_ideal_f(pre, leader + lane, peer_f),
            spec_current_f(post.threads[leader + lane], acc_f),
        ) {
            (Ok(a), Ok(b), Some(ia), Some(ib), Ok(out)) => {
                &&& add_rn_f32(arch, a, b).allows(out)
                &&& cta_ideal_f(post, leader + lane, acc_f) == Some(ia.add(ib))
            },
            _ => false,
        }
}

/// Bit-vector butterfly peer identities within each 4-lane group `4 * r + {0, 1, 2, 3}`.
pub proof fn lemma_shfl4_peers(r: int, q: int)
    requires
        0 <= r < 8,
        0 <= q < 4,
    ensures
        warp_shfl::shuffle_peer(4 * r + q, 1) == 4 * r + (if q == 0 {
            1int
        } else if q == 1 {
            0int
        } else if q == 2 {
            3int
        } else {
            2int
        }),
        warp_shfl::shuffle_peer(4 * r + q, 2) == 4 * r + (if q == 0 {
            2int
        } else if q == 1 {
            3int
        } else if q == 2 {
            0int
        } else {
            1int
        }),
{
    let l = (4 * r + q) as u32;
    let ru = r as u32;
    let qu = q as u32;
    assert(l == 4u32 * ru + qu);
    assert((l ^ 1u32) == 4u32 * ru + (if qu == 0u32 {
        1u32
    } else if qu == 1u32 {
        0u32
    } else if qu == 2u32 {
        3u32
    } else {
        2u32
    })) by (bit_vector)
        requires
            ru < 8u32,
            qu < 4u32,
            l == 4u32 * ru + qu,
    ;
    assert((l ^ 2u32) == 4u32 * ru + (if qu == 0u32 {
        2u32
    } else if qu == 1u32 {
        3u32
    } else if qu == 2u32 {
        0u32
    } else {
        1u32
    })) by (bit_vector)
        requires
            ru < 8u32,
            qu < 4u32,
            l == 4u32 * ru + qu,
    ;
}

/// Exact characterization of `cta_step_warp` on `KernelInst::ShflSyncBflyF32`.
pub proof fn lemma_shfl_bfly_step_warp(
    ctx: ShflWarpCtx,
    pre: CtaState,
    post: CtaState,
    pc: nat,
    inst: KernelInst,
)
    requires
        cta_state_shapes(pre, ctx.contexts.len()),
        cta_state_shapes(post, ctx.contexts.len()),
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place,
            ctx.lines,
            ctx.contexts,
            pre,
            post,
            ctx.g,
            pc,
        ),
        ctx.lines[pc as int] == (FlatPtxLine::Inst { inst }),
        inst matches KernelInst::ShflSyncBflyF32 { offset, clamp: 31, membermask: u32::MAX, .. }
            && offset < 32,
    ensures
        ({
            let dst = inst->ShflSyncBflyF32_dst_f;
            let src = inst->ShflSyncBflyF32_src_f;
            let offset = inst->ShflSyncBflyF32_offset;
            let leader = 32 * ctx.g;
            &&& post.global_ideal == pre.global_ideal
            &&& (forall|lane: int|
                0 <= lane < 32 ==> {
                    let peer = warp_shfl::shuffle_peer(lane, offset);
                    &&& 0 <= peer < 32
                    &&& spec_current_f(#[trigger] post.threads[leader + lane], dst)
                        == spec_current_f(pre.threads[leader + peer], src)
                    &&& cta_ideal_f(post, leader + lane, dst) == cta_ideal_f(
                        pre,
                        leader + peer,
                        src,
                    )
                    &&& (dst.id != src.id ==> spec_current_f(post.threads[leader + lane], src)
                        == spec_current_f(pre.threads[leader + lane], src) && cta_ideal_f(
                        post,
                        leader + lane,
                        src,
                    ) == cta_ideal_f(pre, leader + lane, src))
                })
        }),
{
    reveal(cta_step_warp);
    let leader = 32 * ctx.g;
    let w_pre = pre.threads.subrange(leader, leader + 32);
    let w_post = post.threads.subrange(leader, leader + 32);
    let w_iv_pre = Seq::new(
        32,
        |lane: int| IdealValues { regs: pre.ideal_regs[leader + lane], words: pre.global_ideal },
    );
    let w_iv_post = Seq::new(
        32,
        |lane: int| IdealValues { regs: post.ideal_regs[leader + lane], words: post.global_ideal },
    );
    let dst = inst->ShflSyncBflyF32_dst_f;
    let src = inst->ShflSyncBflyF32_src_f;
    let offset = inst->ShflSyncBflyF32_offset;
    assert forall|lane: int| 0 <= lane < 32 implies {
        let peer = warp_shfl::shuffle_peer(lane, offset);
        &&& 0 <= peer < 32
        &&& spec_current_f(#[trigger] post.threads[leader + lane], dst) == spec_current_f(
            pre.threads[leader + peer],
            src,
        )
        &&& cta_ideal_f(post, leader + lane, dst) == cta_ideal_f(pre, leader + peer, src)
        &&& (dst.id != src.id ==> spec_current_f(post.threads[leader + lane], src)
            == spec_current_f(pre.threads[leader + lane], src) && cta_ideal_f(
            post,
            leader + lane,
            src,
        ) == cta_ideal_f(pre, leader + lane, src))
    } by {
        warp_shfl_proofs::lemma_shuffle_lane(ctx.lines, w_pre, w_post, lane);
        warp_shfl_proofs::lemma_ideal_shuffle_lane(
            ctx.lines,
            w_pre,
            w_post,
            w_iv_pre,
            w_iv_post,
            lane,
        );
        let peer = warp_shfl::shuffle_peer(lane, offset);
        assert(w_pre[lane] == pre.threads[leader + lane] && w_pre[peer] == pre.threads[leader
            + peer] && w_post[lane] == post.threads[leader + lane]);
        if dst.id != src.id {
            if src.id < w_pre[lane].f.len() {
                assert(w_post[lane].f[src.id as int] == w_pre[lane].f[src.id as int]);
            }
            assert(w_iv_post[lane].regs.get(src.id) == w_iv_pre[lane].regs.get(src.id));
        }
    }
}

/// Bit-level commutativity of `max_f32`.
pub proof fn lemma_max_f32_comm(arch: TargetArch, a: int, b: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        max_f32(arch, a, b) == ScalarResult::Finite(set![y]),
        max_f32(arch, b, a) == ScalarResult::Finite(set![y]),
        Storage::F32.finite(y),
        Storage::F32.decode(y) == max(Storage::F32.decode(a), Storage::F32.decode(b)),
{
    let t = Storage::F32;
    let y1 = hw_rnd::lemma_max_singleton(arch, a, b);
    let y2 = hw_rnd::lemma_max_singleton(arch, b, a);
    if y1 != y2 {
        reveal(magnitude);
        lemma_layout(a);
        lemma_layout(b);
        lemma_significand(a);
        lemma_significand(b);
        lemma_binary_value(t, a);
        lemma_binary_value(t, b);
        lemma_rat_compare(binary_value(t, a), binary_value(t, b));
        if t.decode(a) == 0real {
            assert(a % 0x80000000 == 0 && b % 0x80000000 == 0) by (nonlinear_arith)
                requires
                    t.decode(a) == 0real && t.decode(b) == 0real,
                    magnitude(a) == abs(t.decode(a)) && magnitude(b) == abs(t.decode(b)),
                    spacing((a % 0x80000000) / 8388608) > 0real,
                    spacing((b % 0x80000000) / 8388608) > 0real,
                    magnitude(a) == (((a % 0x80000000) % 8388608) + if (a % 0x80000000) / 8388608
                        == 0 {
                        0int
                    } else {
                        8388608int
                    }) as real * spacing((a % 0x80000000) / 8388608),
                    magnitude(b) == (((b % 0x80000000) % 8388608) + if (b % 0x80000000) / 8388608
                        == 0 {
                        0int
                    } else {
                        8388608int
                    }) as real * spacing((b % 0x80000000) / 8388608),
                    0 <= a % 0x80000000 && 0 <= b % 0x80000000,
            ;
            assert(a == 0 || a == t.sign_bit());
            assert(b == 0 || b == t.sign_bit());
            assert(false);
        } else if a < b {
            lemma_f32_magnitude_order(a, b);
            assert(false);
        } else {
            lemma_f32_magnitude_order(b, a);
            assert(false);
        }
    }
    y1
}

/// Commutativity and upper-bound properties of `cut_max`.
pub proof fn lemma_cut_max_props(a: Cut, b: Cut)
    requires
        a.wf() && b.wf(),
    ensures
        cut_max(a, b).wf(),
        cut_max(a, b) == cut_max(b, a),
        a.le(cut_max(a, b)) && b.le(cut_max(a, b)),
{
    lemma_order(a, b);
}

/// Commutativity, rounding error bound, and non-negative monotonicity of `add_rn_f32`.
pub proof fn lemma_add_rn_f32_comm_err(arch: TargetArch, a: int, b: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        abs(Storage::F32.decode(a) + Storage::F32.decode(b)) <= 10000000real,
    ensures
        add_rn_f32(arch, a, b) == ScalarResult::Finite(set![y]),
        add_rn_f32(arch, b, a) == ScalarResult::Finite(set![y]),
        Storage::F32.finite(y),
        abs(Storage::F32.decode(y) - (Storage::F32.decode(a) + Storage::F32.decode(b))) <= abs(
            Storage::F32.decode(a) + Storage::F32.decode(b),
        ) / 16777216real + two(-149),
        Storage::F32.decode(a) >= 0real && Storage::F32.decode(b) >= 0real ==> Storage::F32.decode(
            y,
        ) >= Storage::F32.decode(a) && Storage::F32.decode(y) >= Storage::F32.decode(b),
{
    let t = Storage::F32;
    assert(10000000real < two(128) - two(103)) by {
        vstd::arithmetic::power2::lemma_pow2_adds(25, 103);
        vstd::arithmetic::power2::lemma_pow2_strictly_increases(25, 103);
        assert(vstd::arithmetic::power2::pow2(25) == 33554432nat) by (compute);
        assert(two(128) == (vstd::arithmetic::power2::pow2(128) as real) && two(103) == (
        vstd::arithmetic::power2::pow2(103) as real)) by {
            reveal(vstd::arithmetic::power::pow);
            vstd::arithmetic::power2::lemma_pow2(128);
            vstd::arithmetic::power2::lemma_pow2(103);
        }
        assert(10000000real < two(128) - two(103)) by (nonlinear_arith)
            requires
                two(128) == (vstd::arithmetic::power2::pow2(128) as real),
                two(103) == (vstd::arithmetic::power2::pow2(103) as real),
                vstd::arithmetic::power2::pow2(128) == vstd::arithmetic::power2::pow2(25)
                    * vstd::arithmetic::power2::pow2(103),
                vstd::arithmetic::power2::pow2(103) > vstd::arithmetic::power2::pow2(25),
                vstd::arithmetic::power2::pow2(25) == 33554432nat,
        ;
    }
    let y1 = hw_bin::lemma_add_singleton(arch, a, b);
    let y2 = hw_bin::lemma_add_singleton(arch, b, a);
    let x1 = rat_add(binary_value(t, a), binary_value(t, b));
    let x2 = rat_add(binary_value(t, b), binary_value(t, a));
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    lemma_rat_add(binary_value(t, a), binary_value(t, b));
    lemma_rat_add(binary_value(t, b), binary_value(t, a));
    let nz = a >= t.sign_bit() && b >= t.sign_bit();
    hw_fused::lemma_word(x1, nz, y1);
    hw_fused::lemma_word(x2, nz, y2);
    lemma_cell_error(y1, x1, nz);
    lemma_distance(y1, x1);
    lemma_scale(-149);
    if t.decode(a) >= 0real && t.decode(b) >= 0real {
        lemma_rn_cell_nearest(y1, a, x1, nz);
        lemma_rn_cell_nearest(y1, b, x1, nz);
        lemma_distance(a, x1);
        lemma_distance(b, x1);
    }
    y1
}

} // verus!
