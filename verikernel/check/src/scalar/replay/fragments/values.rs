//! One meaning for a live packed pair, from conversion through shared
//! exchange to the contraction. No interpretation is inferred from bits
//! alone; both current ideal halves must be present in the same lane.
use super::*;
use crate::scalar::float::{self, packed::*};
use verikernel_model::hardware::scalar::packed as hw;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::warp::{
    self,
    rounds::{words::Packed, *},
};
use verimath_check::numerics::affine::{self, Cell};
use verimath_model::analysis::Cut;

verus! {

/// A packed register has one physical word and two independently tracked
/// realizations, low half first. Stale or unavailable projections cannot bind.
pub open spec fn pair(
    s: ThreadState,
    v: Packed,
    id: u32,
    x: [Float; 2],
    at: spec_fn(Cell) -> real,
) -> bool {
    &&& id < s.r.len()
    &&& s.r[id as int] matches Some(n) && {
        &&& 0 <= n <= u32::MAX
        &&& forall|h: int|
            0 <= h < 2 ==> {
                let k = (id, h);
                &&& v.dom().contains(k)
                &&& bf16_models(#[trigger] x[h], at, bf16_half(n as u32, h), v[k])
            }
    }
}

/// None carries no numerical fact. A consumer must first resolve its
/// physical lane, register ID and half to a present entry with `packed_at`.
pub open spec fn represents(
    bank: &[Vec<Option<[Float; 2]>>],
    w: WarpState,
    views: Seq<Packed>,
    at: spec_fn(Cell) -> real,
) -> bool {
    &&& full(w) && views.len() == 32 && bank.len() == 32
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let row = bank[l]@;
            &&& row.len() == (#[trigger] w.threads[l]).r.len()
            &&& forall|id: u32|
                id < row.len() && (#[trigger] row[id as int]) is Some ==> pair(
                    w.threads[l],
                    views[l],
                    id,
                    row[id as int]->Some_0,
                    at,
                )
        }
}

pub proof fn lemma_source(
    bank: &[Vec<Option<[Float; 2]>>],
    w: WarpState,
    views: Seq<Packed>,
    at: spec_fn(Cell) -> real,
    regs: Seq<Reg32>,
    slot: (int, int, int),
    x: Float,
) -> (word: u32)
    requires
        represents(bank, w, views, at),
        packed_at(bank, regs, slot, x),
    ensures
        ({
            let (l, i, h) = slot;
            let id = regs[i].id;
            let k = (id, h);
            let r = warp::r_bank(w.threads);
            &&& 0 <= l < 32 && 0 <= i < regs.len() && 0 <= h < 2
            &&& readable(r, l, id) && r[l][id as int] == Some(word)
            &&& spec_current_r(w.threads[l], regs[i]) == Ok(word as int)
            &&& views[l].get(k) == Some(Cut::point(affine::eval(x.ideal, at)))
            &&& bf16_models(x, at, bf16_half(word, h), views[l][k])
        }),
{
    let (l, i, h) = slot;
    let id = regs[i].id;
    let a = bank[l]@[id as int]->Some_0;
    assert(pair(w.threads[l], views[l], id, a, at));
    assert(a[h] == x);
    let word = w.threads[l].r[id as int]->Some_0 as u32;
    crate::model_proofs::warp::core::lemma_word(w.threads[l].r, id as int, word);
    word
}

/// The instruction names high before low, while the next fragment consumes
/// halves by increasing bit offset.
pub fn cast_pair(arch: TargetArch, hi: Float, lo: Float) -> (out: Option<[Float; 2]>)
    ensures
        out is Some ==> cast_correct(arch, hi, (out->Some_0)[1]) && cast_correct(
            arch,
            lo,
            (out->Some_0)[0],
        ),
{
    let low = cast(arch, lo)?;
    let high = cast(arch, hi)?;
    Some([low, high])
}

pub open spec fn operand(
    w: WarpState,
    l: int,
    r: RegF32,
    x: Float,
    at: spec_fn(Cell) -> real,
) -> bool {
    let s = w.threads[l];
    spec_current_f(s, r) matches Ok(n) && float::models(x, at, n, ideal_reg(s, w.ideals[l], r))
}

/// A successful computation establishes input-side readiness, not just an
/// implication about an already successful numerical reply.
pub proof fn lemma_input(
    w: WarpState,
    l: int,
    r: RegF32,
    x: Float,
    y: Float,
    at: spec_fn(Cell) -> real,
    arch: TargetArch,
)
    requires
        full(w),
        0 <= l < 32,
        operand(w, l, r, x, at),
        cast_correct(arch, x, y),
    ensures
        hw::source(w.threads[l], r),
{
    let s = w.threads[l];
    let n = spec_current_f(s, r)->Ok_0;
    assert(float::models(x, at, n, Some(Cut::point(affine::eval(x.ideal, at)))));
}

/// No chosen cast result: relate the computed pair to every actual step.
pub proof fn lemma_cast(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    dst: Reg32,
    rh: RegF32,
    rl: RegF32,
    post: WarpState,
    after: Seq<Packed>,
    l: int,
    hi: Float,
    lo: Float,
    at: spec_fn(Cell) -> real,
    x: [Float; 2],
)
    requires
        hw::step(lines, c, w, v, dst, rh, rl, post, after),
        0 <= l < 32,
        operand(w, l, rh, hi, at),
        operand(w, l, rl, lo, at),
        cast_correct(c[l].target_arch, hi, x[1]),
        cast_correct(c[l].target_arch, lo, x[0]),
    ensures
        pair(post.threads[l], after[l], dst.id, x, at),
{
    hide(hw::ready);
    hide(verikernel_model::hardware::scalar::cvt_rn_bf16x2_f32);
    hide(ideal_reg);
    hide(bf16_models);
    hide(cast_correct);
    let s = w.threads[l];
    let a = spec_current_f(s, rh)->Ok_0;
    let b = spec_current_f(s, rl)->Ok_0;
    let vh = ideal_reg(s, w.ideals[l], rh)->Some_0;
    let vl = ideal_reg(s, w.ideals[l], rl)->Some_0;
    let word = crate::model_proofs::hardware_packed::lemma_lane(
        lines,
        c,
        w,
        v,
        dst,
        rh,
        rl,
        post,
        after,
        l,
    );
    lemma_packed(c[l].target_arch, hi, lo, x[1], x[0], at, a, b, vh, vl);
    assert(hw::response(c[l], s, rh, rl).allows(word));
    assert forall|h: int| 0 <= h < 2 implies bf16_models(
        #[trigger] x[h],
        at,
        bf16_half(word as u32, h),
        after[l][(dst.id, h)],
    ) by {
        assert(h == 0 || h == 1);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::immediate;

    #[test]
    fn casts_preserve_half_order_and_both_failure_directions() {
        let hi = immediate(3.0f32.to_bits()).unwrap();
        let lo = immediate((-0.5f32).to_bits()).unwrap();
        let large = immediate(f32::MAX.to_bits()).unwrap();
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let [low, high] = cast_pair(arch, hi, lo).unwrap();
            assert!(affine::equivalent(low.ideal, lo.ideal));
            assert!(affine::equivalent(high.ideal, hi.ideal));
            assert!(cast_pair(arch, hi, large).is_none());
            assert!(cast_pair(arch, large, lo).is_none());
        }
    }
}
