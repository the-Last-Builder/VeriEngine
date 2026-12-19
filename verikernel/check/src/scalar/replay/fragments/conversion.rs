//! Commit a packed conversion to the address and numerical projections together.
//! A successful lane write describes the checked operands, not a choice of bits.
use super::{values, Float, TargetArch};
use crate::scalar::{
    address::{self, shared, AddrBank},
    float::packed::*,
    registers,
};
use verikernel_model::fragments::*;
use verikernel_model::hardware::scalar::packed as hw;
use verikernel_model::ir::*;
use verikernel_model::launch::{placement::Placement, CoreLaunch};
use verikernel_model::operational::*;
use verikernel_model::warp::{
    self,
    rounds::{words::Packed, *},
};
use verimath_check::graph::formula::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::{semantics::InputState, OpSpec};
use vstd::prelude::*;

verus! {

pub open spec fn cast_write(
    arch: TargetArch,
    inst: KernelInst,
    f: Seq<Option<Float>>,
    addr: &AddrBank,
    updated: &AddrBank,
    row: Seq<Option<[Float; 2]>>,
    next: Seq<Option<[Float; 2]>>,
) -> bool {
    match inst {
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
            let i = dst_r.id as int;
            &&& i < row.len() && i < next.len()
            &&& hi_f.id < f.len() && lo_f.id < f.len()
            &&& shared::packed_write(addr, updated, dst_r)
            &&& next == row.update(i, next[i])
            &&& f[hi_f.id as int] matches Some(hi) && f[lo_f.id as int] matches Some(lo)
                && next[i] matches Some(x) && cast_correct(arch, hi, x[1]) && cast_correct(
                arch,
                lo,
                x[0],
            )
        },
        _ => false,
    }
}

/// Check both sources and compute both halves before the first write. The
/// address installation is the last fallible operation, even on mismatched banks.
pub fn cast_lane(
    arch: TargetArch,
    inst: &KernelInst,
    f: &[Option<Float>],
    addr: &mut AddrBank,
    row: &mut Vec<Option<[Float; 2]>>,
) -> (ok: bool)
    ensures
        ok ==> cast_write(arch, *inst, f@, old(addr), final(addr), old(row)@, final(row)@),
        !ok ==> *final(addr) == *old(addr) && final(row)@ == old(row)@,
{
    hide(cast_correct);
    let KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } = inst else { return false };
    let i = dst_r.id as usize;
    if i >= row.len() || hi_f.id as usize >= f.len() || lo_f.id as usize >= f.len() {
        return false;
    }
    let Some(hi) = f[hi_f.id as usize] else { return false };
    let Some(lo) = f[lo_f.id as usize] else { return false };
    let Some(x) = values::cast_pair(arch, hi, lo) else { return false };
    if !shared::install_packed(addr, *dst_r) {
        return false;
    }
    row.set(i, Some(x));
    true
}

/// Forget stale halves on a non-packed definition. Moves and selections
/// that transport a packed value need the corresponding source projection.
pub fn clear_lane(row: &mut Vec<Option<[Float; 2]>>, dst: Reg32) -> (ok: bool)
    ensures
        ok <==> dst.id < old(row)@.len(),
        ok ==> final(row)@ == old(row)@.update(dst.id as int, None),
        !ok ==> final(row)@ == old(row)@,
{
    if dst.id as usize >= row.len() {
        return false;
    }
    row.set(dst.id as usize, None);
    true
}

/// The F and address sequences are ghost projections of the replay lanes.
/// The packed rows are the same banks consumed by fragment gathers.
pub open spec fn transfer(
    s: &OpSpec,
    launch: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    inst: KernelInst,
    f: Seq<Seq<Option<Float>>>,
    addr: Seq<AddrBank>,
    updated: Seq<AddrBank>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
) -> bool {
    &&& values::represents(bank, w, v, old_at(s, inp))
    &&& c.len() == 32 && f.len() == 32 && addr.len() == 32 && updated.len() == 32 && next.len()
        == 32
    &&& forall|l: int|
        #![trigger updated[l]]
        0 <= l < 32 ==> {
            &&& registers::represented(f[l], old_at(s, inp), w.threads[l], w.ideals[l])
            &&& address::placed(s, launch, p, &addr[l], c[l], w.threads[l])
            &&& cast_write(c[l].target_arch, inst, f[l], &addr[l], &updated[l], bank[l]@, next[l]@)
        }
}

/// A common reached fetch and participant order do not imply readiness.
/// Derive castability from the two successful computations in every lane.
pub proof fn lemma_progress(
    s: &OpSpec,
    launch: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
    f: Seq<Seq<Option<Float>>>,
    addr: Seq<AddrBank>,
    updated: Seq<AddrBank>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
) -> (out: (WarpState, Seq<Packed>))
    requires
        participants(c),
        warp::warp_ready(lines, w.threads),
        lines[w.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::CvtRnBf16x2F32 { dst_r: dst, hi_f: hi, lo_f: lo },
        }),
        transfer(
            s,
            launch,
            p,
            inp,
            c,
            w,
            v,
            KernelInst::CvtRnBf16x2F32 { dst_r: dst, hi_f: hi, lo_f: lo },
            f,
            addr,
            updated,
            bank,
            next,
        ),
    ensures
        hw::ready(lines, c, w, v, dst, hi, lo),
        hw::step(lines, c, w, v, dst, hi, lo, out.0, out.1),
{
    hide(cast_correct);
    hide(crate::scalar::float::models);
    hide(hw::source);
    hide(hw::step);
    assert forall|l: int| 0 <= l < 32 implies {
        let t = #[trigger] w.threads[l];
        &&& dst.id < t.r.len()
        &&& hw::source(t, hi) && hw::source(t, lo)
    } by {
        assert(shared::packed_write(&addr[l], &updated[l], dst));
        let a = f[l][hi.id as int]->Some_0;
        let b = f[l][lo.id as int]->Some_0;
        let x = next[l]@[dst.id as int]->Some_0;
        registers::lemma_read(f[l], old_at(s, inp), w.threads[l], w.ideals[l], hi, a);
        registers::lemma_read(f[l], old_at(s, inp), w.threads[l], w.ideals[l], lo, b);
        values::lemma_input(w, l, hi, a, x[1], old_at(s, inp), c[l].target_arch);
        values::lemma_input(w, l, lo, b, x[0], old_at(s, inp), c[l].target_arch);
    }
    crate::model_proofs::hardware_packed::lemma_progress(lines, c, w, v, dst, hi, lo)
}

proof fn lemma_pair_frame(
    pre: ThreadState,
    t: ThreadState,
    v: Packed,
    after: Packed,
    id: u32,
    x: [Float; 2],
    at: spec_fn(Cell) -> real,
)
    requires
        values::pair(pre, v, id, x, at),
        id < t.r.len(),
        t.r[id as int] == pre.r[id as int],
        forall|h: int| 0 <= h < 2 ==> #[trigger] after.get((id, h)) == v.get((id, h)),
    ensures
        values::pair(t, after, id, x, at),
{
    hide(bf16_models);
    let n = t.r[id as int]->Some_0;
    assert forall|h: int| 0 <= h < 2 implies #[trigger] after.dom().contains((id, h)) by {
        assert(bf16_models(x[h], at, bf16_half(n as u32, h), v[(id, h)]));
        assert(after.get((id, h)) == v.get((id, h)));
    }
    assert forall|h: int| 0 <= h < 2 implies bf16_models(
        #[trigger] x[h],
        at,
        bf16_half(n as u32, h),
        after[(id, h)],
    ) by {
        assert(after.get((id, h)) == v.get((id, h)));
    }
}

/// Project every admitted tuple of words, not just the progress witness.
pub proof fn lemma_step(
    s: &OpSpec,
    launch: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    w: WarpState,
    v: Seq<Packed>,
    dst: Reg32,
    hi: RegF32,
    lo: RegF32,
    f: Seq<Seq<Option<Float>>>,
    addr: Seq<AddrBank>,
    updated: Seq<AddrBank>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
    post: WarpState,
    after: Seq<Packed>,
)
    requires
        hw::step(lines, c, w, v, dst, hi, lo, post, after),
        transfer(
            s,
            launch,
            p,
            inp,
            c,
            w,
            v,
            KernelInst::CvtRnBf16x2F32 { dst_r: dst, hi_f: hi, lo_f: lo },
            f,
            addr,
            updated,
            bank,
            next,
        ),
    ensures
        values::represents(next, post, after, old_at(s, inp)),
        post.ideals == w.ideals && post.traces == w.traces,
        forall|l: int|
            0 <= l < 32 ==> {
                let t = #[trigger] post.threads[l];
                &&& address::placed(s, launch, p, &updated[l], c[l], t)
                &&& registers::represented(f[l], old_at(s, inp), t, post.ideals[l])
                &&& t == hw::write(w.threads[l], dst, spec_current_r(t, dst)->Ok_0)
                &&& forall|key: (u32, int)|
                    key.0 != dst.id ==> #[trigger] after[l].get(key) == v[l].get(key)
            },
{
    hide(hw::ready);
    hide(hw::response);
    hide(cast_correct);
    hide(crate::scalar::float::models);
    hide(values::pair);
    assert forall|l: int| 0 <= l < 32 implies {
        let t = #[trigger] post.threads[l];
        let row = next[l]@;
        &&& address::placed(s, launch, p, &updated[l], c[l], t)
        &&& registers::represented(f[l], old_at(s, inp), t, post.ideals[l])
        &&& t == hw::write(w.threads[l], dst, spec_current_r(t, dst)->Ok_0)
        &&& forall|key: (u32, int)|
            key.0 != dst.id ==> #[trigger] after[l].get(key) == v[l].get(key)
        &&& row.len() == t.r.len()
        &&& forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                t,
                after[l],
                id,
                row[id as int]->Some_0,
                old_at(s, inp),
            )
    } by {
        let pre = w.threads[l];
        let t = post.threads[l];
        let word = crate::model_proofs::hardware_packed::lemma_lane(
            lines,
            c,
            w,
            v,
            dst,
            hi,
            lo,
            post,
            after,
            l,
        );
        shared::lemma_packed(s, launch, p, &addr[l], &updated[l], c[l], pre, dst, word);
        address::lemma_frame(s, &updated[l], c[l], spec_set_r(pre, dst.id, word), t);
        registers::lemma_frame(f[l], old_at(s, inp), pre, w.ideals[l], t, post.ideals[l]);
        let a = f[l][hi.id as int]->Some_0;
        let b = f[l][lo.id as int]->Some_0;
        let row = next[l]@;
        let x = row[dst.id as int]->Some_0;
        registers::lemma_read(f[l], old_at(s, inp), pre, w.ideals[l], hi, a);
        registers::lemma_read(f[l], old_at(s, inp), pre, w.ideals[l], lo, b);
        values::lemma_cast(lines, c, w, v, dst, hi, lo, post, after, l, a, b, old_at(s, inp), x);
        assert forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some implies values::pair(
            t,
            after[l],
            id,
            row[id as int]->Some_0,
            old_at(s, inp),
        ) by {
            if id != dst.id {
                let y = row[id as int]->Some_0;
                assert(row[id as int] == bank[l]@[id as int]);
                lemma_pair_frame(pre, t, v[l], after[l], id, y, old_at(s, inp));
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::immediate;
    use verikernel_model::launch::{CoreSharedDecl, DimExpr, SharedElemKind};
    use verimath_check::numerics::affine;

    fn cast(dst: u32, hi: u32, lo: u32) -> KernelInst {
        KernelInst::CvtRnBf16x2F32 {
            dst_r: Reg32 { id: dst },
            hi_f: RegF32 { id: hi },
            lo_f: RegF32 { id: lo },
        }
    }

    fn check(slot: Option<[Float; 2]>, low: Float, high: Float) {
        let [a, b] = slot.unwrap();
        assert!(affine::equivalent(a.ideal, low.ideal));
        assert!(affine::equivalent(b.ideal, high.ideal));
    }

    #[test]
    fn half_order_alias_reuse_and_clear() {
        let a = immediate(3.25f32.to_bits()).unwrap();
        let b = immediate((-0.5f32).to_bits()).unwrap();
        let f = [Some(a), Some(b)];
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let mut addr = address::empty(2, 0, 0);
            let mut row = vec![None; 2];
            assert!(cast_lane(arch, &cast(1, 0, 1), &f, &mut addr, &mut row));
            assert!(cast_lane(arch, &cast(0, 1, 1), &f, &mut addr, &mut row));
            check(row[0], b, b);
            check(row[1], b, a);
            assert!(cast_lane(arch, &cast(0, 1, 0), &f, &mut addr, &mut row));
            assert!(!clear_lane(&mut row, Reg32 { id: 2 }));
            check(row[0], a, b);
            assert!(clear_lane(&mut row, Reg32 { id: 0 }));
            assert!(row[0].is_none());
            check(row[1], b, a);
            let near = immediate(3.25f32.to_bits() + 1).unwrap();
            let f = [Some(near), Some(b)];
            assert!(cast_lane(arch, &cast(1, 0, 1), &f, &mut addr, &mut row));
            check(row[1], b, near);
            let [low, high] = row[1].unwrap();
            assert_eq!(low.error.m, 0);
            assert!(high.error.m > 0);
        }
    }

    #[test]
    fn failures_preserve_both_banks_and_success_retires_shared_address() {
        let arch = TargetArch::Sm90;
        let launch = CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: arch,
            block: [32, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 16,
            dynamic_smem_bytes: 0,
            max_smem_limit: 16,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![CoreSharedDecl {
                region_id: 7,
                name: b"x".to_vec(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 16,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            }],
        };
        let mut addr = address::empty(1, 0, 0);
        let dst = Reg32 { id: 0 };
        assert!(shared::install_base(&launch, &mut addr, dst, 7));
        let a = immediate(2f32.to_bits()).unwrap();
        let b = immediate(5f32.to_bits()).unwrap();
        let f = [Some(a), Some(b), None, immediate(f32::MAX.to_bits())];
        let mut row = Vec::new();
        assert!(!cast_lane(arch, &cast(0, 0, 1), &f, &mut addr, &mut row));
        assert_eq!(shared::relative(&launch, &addr, dst, 1), Some((7, 0)));
        let prior = values::cast_pair(arch, b, a);
        row.extend([prior, prior]);
        for inst in [
            cast(0, 2, 1),
            cast(0, 0, 2),
            cast(0, 3, 1),
            cast(0, 0, 3),
            cast(0, 4, 1),
            cast(0, 0, u32::MAX),
            cast(1, 0, 1),
            cast(u32::MAX, 0, 1),
            KernelInst::MovU32 {
                dst_r: dst,
                src_u32: U32Operand::Imm { val: 0 },
            },
        ] {
            assert!(!cast_lane(arch, &inst, &f, &mut addr, &mut row));
            assert_eq!(shared::relative(&launch, &addr, dst, 1), Some((7, 0)));
            check(row[0], a, b);
            check(row[1], a, b);
        }
        assert!(cast_lane(arch, &cast(0, 0, 1), &f, &mut addr, &mut row));
        assert_eq!(shared::relative(&launch, &addr, dst, 1), None);
        check(row[0], b, a);
    }
}
