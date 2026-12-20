//! Symbolic register file (`PfSymFile`), thread agreement predicate, and
//! register extraction/subsumption lemmas for prefetched 2D contractions.
use super::prefetch_sym::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Abstract symbolic register file at one PC.
#[derive(Debug, PartialEq, Eq)]
pub struct PfSymFile {
    pub r: Vec<PfSymU32>,
    pub rd: Vec<PfSymU64>,
    pub p: Vec<PfSymPred>,
    pub f: Vec<PfSymF32>,
}

/// Bundled context for `PfSymFile::agrees`.
pub ghost struct PfAgreeCtx {
    pub l: CoreLaunch,
    pub place: Placement,
    pub ctx: ThreadContext,
    pub ec: PfEvalCtx,
}

impl PfSymFile {
    pub fn clone_file(&self) -> (out: Self)
        ensures
            out.r@ == self.r@ && out.rd@ == self.rd@ && out.p@ == self.p@ && out.f@ == self.f@,
    {
        let mut r: Vec<PfSymU32> = Vec::with_capacity(self.r.len());
        let mut i: usize = 0;
        while i < self.r.len()
            invariant
                0 <= i <= self.r.len() && r@.len() == i,
                forall|j: int| 0 <= j < i ==> r@[j] == self.r@[j],
            decreases self.r.len() - i,
        {
            r.push(self.r[i]);
            i = i + 1;
        }
        let mut rd: Vec<PfSymU64> = Vec::with_capacity(self.rd.len());
        let mut i: usize = 0;
        while i < self.rd.len()
            invariant
                0 <= i <= self.rd.len() && rd@.len() == i,
                forall|j: int| 0 <= j < i ==> rd@[j] == self.rd@[j],
            decreases self.rd.len() - i,
        {
            rd.push(self.rd[i]);
            i = i + 1;
        }
        let mut p: Vec<PfSymPred> = Vec::with_capacity(self.p.len());
        let mut i: usize = 0;
        while i < self.p.len()
            invariant
                0 <= i <= self.p.len() && p@.len() == i,
                forall|j: int| 0 <= j < i ==> p@[j] == self.p@[j],
            decreases self.p.len() - i,
        {
            p.push(self.p[i]);
            i = i + 1;
        }
        let mut f: Vec<PfSymF32> = Vec::with_capacity(self.f.len());
        let mut i: usize = 0;
        while i < self.f.len()
            invariant
                0 <= i <= self.f.len() && f@.len() == i,
                forall|j: int| 0 <= j < i ==> f@[j] == self.f@[j],
            decreases self.f.len() - i,
        {
            f.push(self.f[i]);
            i = i + 1;
        }
        proof {
            assert(r@ =~= self.r@ && rd@ =~= self.rd@ && p@ =~= self.p@ && f@ =~= self.f@);
        }
        PfSymFile { r, rd, p, f }
    }

    pub fn empty(n_r: usize, n_rd: usize, n_p: usize, n_f: usize) -> (out: Self)
        ensures
            out.r@.len() == n_r && out.rd@.len() == n_rd && out.p@.len() == n_p && out.f@.len()
                == n_f,
            forall|i: int| 0 <= i < n_r ==> out.r@[i] == PfSymU32::Unknown,
            forall|i: int| 0 <= i < n_rd ==> out.rd@[i] == PfSymU64::Unknown,
            forall|i: int| 0 <= i < n_p ==> out.p@[i] == PfSymPred::Unknown,
            forall|i: int| 0 <= i < n_f ==> out.f@[i] == PfSymF32::Unknown,
    {
        PfSymFile {
            r: vec![PfSymU32::Unknown; n_r],
            rd: vec![PfSymU64::Unknown; n_rd],
            p: vec![PfSymPred::Unknown; n_p],
            f: vec![PfSymF32::Unknown; n_f],
        }
    }

    #[verifier::opaque]
    pub open spec fn agrees(&self, a: PfAgreeCtx, th: ThreadState, iv: IdealValues) -> bool {
        &&& self.r@.len() == th.r.len() && self.rd@.len() == th.rd.len()
        &&& self.p@.len() == th.p.len() && self.f@.len() == th.f.len()
        &&& (forall|i: int|
            0 <= i < self.r@.len() ==> match pf_eval_u32(
                &a.l,
                a.place,
                a.ctx,
                a.ec,
                #[trigger] self.r@[i],
            ) {
                Some(v) => 0 <= v < 4294967296 && th.r[i] == Some(v),
                None => true,
            })
        &&& (forall|i: int|
            0 <= i < self.rd@.len() ==> match pf_eval_u64(
                &a.l,
                a.place,
                a.ctx,
                a.ec,
                #[trigger] self.rd@[i],
            ) {
                Some(v) => 0 <= v < 18446744073709551616 && th.rd[i] == Some(v),
                None => true,
            })
        &&& (forall|i: int|
            0 <= i < self.p@.len() ==> match pf_eval_pred(a.ctx, a.ec, #[trigger] self.p@[i]) {
                Some(b) => th.p[i] == Some(b),
                None => true,
            })
        &&& (forall|i: int|
            0 <= i < self.f@.len() ==> match pf_eval_f32(a.ec, #[trigger] self.f@[i]) {
                Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && th.f[i]
                    == Some(bits) && ideal_reg(th, iv, RegF32 { id: i as u32 }) == Some(cut) && (
                self.f@[i] matches PfSymF32::Acc(k) && (k as int) < a.ec.acc_has_override.len()
                    && a.ec.acc_has_override[k as int] ==> iv.regs.get(i as u32) == Some(cut)),
                None => true,
            })
    }
}

/// Subsumption between two symbolic files at the same iteration.
pub open spec fn pf_sym_subsumes(a: PfSymFile, b: PfSymFile) -> bool {
    &&& a.r@.len() == b.r@.len() && a.rd@.len() == b.rd@.len()
    &&& a.p@.len() == b.p@.len() && a.f@.len() == b.f@.len()
    &&& (forall|i: int| 0 <= i < a.r@.len() ==> b.r@[i] == PfSymU32::Unknown || a.r@[i] == b.r@[i])
    &&& (forall|i: int|
        0 <= i < a.rd@.len() ==> b.rd@[i] == PfSymU64::Unknown || a.rd@[i] == b.rd@[i])
    &&& (forall|i: int| 0 <= i < a.p@.len() ==> b.p@[i] == PfSymPred::Unknown || a.p@[i] == b.p@[i])
    &&& (forall|i: int| 0 <= i < a.f@.len() ==> b.f@[i] == PfSymF32::Unknown || a.f@[i] == b.f@[i])
}

/// Subsumption at loop entry (`iter == 0`, turning initial constants/zeros into loop carries).
pub open spec fn pf_sym_loop_entry_u32(stages: u32, pre: PfSymU32, hdr: PfSymU32) -> bool {
    let pref = (stages - 1) as u32;
    hdr == PfSymU32::Unknown || pre == hdr || (pre == PfSymU32::Const(0) && (hdr == PfSymU32::LoopK
        || hdr == PfSymU32::CSlot || hdr == PfSymU32::CPar)) || (pre == PfSymU32::Const(pref) && hdr
        == PfSymU32::PSlot) || (pre == PfSymU32::Const(1) && hdr == PfSymU32::PPar) || (pre
        == PfSymU32::Const((pref * 64) as u32) && hdr == PfSymU32::LoopKProd)
}

/// Subsumption at loop backedge (`iter -> iter + 1`).
pub open spec fn pf_sym_loop_back_u32(end: PfSymU32, hdr: PfSymU32) -> bool {
    hdr == PfSymU32::Unknown || (end == hdr && super::prefetch_sym_loop::pf_sym_u32_iter_inv(hdr))
        || (end == PfSymU32::LoopKNext && hdr == PfSymU32::LoopK) || (end == PfSymU32::LoopKProdNext
        && hdr == PfSymU32::LoopKProd) || (end == PfSymU32::CSlotAdv && hdr == PfSymU32::CSlot) || (
    end == PfSymU32::CParAdv && hdr == PfSymU32::CPar) || (end == PfSymU32::PSlotAdv && hdr
        == PfSymU32::PSlot) || (end == PfSymU32::PParAdv && hdr == PfSymU32::PPar)
}

pub proof fn lemma_pf_agrees_subsumes(
    a: PfSymFile,
    b: PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
)
    requires
        pf_sym_subsumes(a, b),
        a.agrees(ac, th, iv),
    ensures
        b.agrees(ac, th, iv),
{
    reveal(PfSymFile::agrees);
}

/// Verified non-overflowing `u32 * u32 -> u64` multiplication.
pub fn pf_mul_u64(a: u32, b: u32) -> (out: u64)
    ensures
        out as int == (a as int) * (b as int),
{
    proof {
        assert((a as int) * (b as int) <= u64::MAX as int) by (nonlinear_arith)
            requires
                0 <= a as int <= u32::MAX as int,
                0 <= b as int <= u32::MAX as int,
        ;
    }
    (a as u64) * (b as u64)
}

pub proof fn lemma_pf_agrees_dims(st: &PfSymFile, ac: PfAgreeCtx, th: ThreadState, iv: IdealValues)
    requires
        st.agrees(ac, th, iv),
    ensures
        th.r.len() == st.r@.len(),
        th.rd.len() == st.rd@.len(),
        th.p.len() == st.p@.len(),
        th.f.len() == st.f@.len(),
{
    reveal(PfSymFile::agrees);
}

/// Verified structural equality for `PfSymU32`.
pub fn eq_pf_u32(a: PfSymU32, b: PfSymU32) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (PfSymU32::Unknown, PfSymU32::Unknown)
        | (PfSymU32::TidX, PfSymU32::TidX)
        | (PfSymU32::LaneId, PfSymU32::LaneId)
        | (PfSymU32::WarpId, PfSymU32::WarpId)
        | (PfSymU32::QuadId, PfSymU32::QuadId)
        | (PfSymU32::LaneMod4, PfSymU32::LaneMod4)
        | (PfSymU32::PairCol, PfSymU32::PairCol)
        | (PfSymU32::LaneLo16, PfSymU32::LaneLo16)
        | (PfSymU32::LaneHi16, PfSymU32::LaneHi16)
        | (PfSymU32::CtaX, PfSymU32::CtaX)
        | (PfSymU32::CtaY, PfSymU32::CtaY)
        | (PfSymU32::LoopK, PfSymU32::LoopK)
        | (PfSymU32::LoopKNext, PfSymU32::LoopKNext)
        | (PfSymU32::LoopKProd, PfSymU32::LoopKProd)
        | (PfSymU32::LoopKProdNext, PfSymU32::LoopKProdNext)
        | (PfSymU32::CSlot, PfSymU32::CSlot)
        | (PfSymU32::CSlotOff8, PfSymU32::CSlotOff8)
        | (PfSymU32::CSlotPlus1, PfSymU32::CSlotPlus1)
        | (PfSymU32::CSlotAdv, PfSymU32::CSlotAdv)
        | (PfSymU32::CPar, PfSymU32::CPar)
        | (PfSymU32::CParFlip, PfSymU32::CParFlip)
        | (PfSymU32::CParAdv, PfSymU32::CParAdv)
        | (PfSymU32::PSlot, PfSymU32::PSlot)
        | (PfSymU32::PSlotOff8, PfSymU32::PSlotOff8)
        | (PfSymU32::PSlotPlus1, PfSymU32::PSlotPlus1)
        | (PfSymU32::PSlotAdv, PfSymU32::PSlotAdv)
        | (PfSymU32::PPar, PfSymU32::PPar)
        | (PfSymU32::PParFlip, PfSymU32::PParFlip)
        | (PfSymU32::PParAdv, PfSymU32::PParAdv) => true,
        (PfSymU32::Const(x), PfSymU32::Const(y))
        | (PfSymU32::LaneColPlus(x), PfSymU32::LaneColPlus(y))
        | (PfSymU32::MBase(x), PfSymU32::MBase(y)) => x == y,
        (
            PfSymU32::NBasePlus { tile_n: t1, off: o1 },
            PfSymU32::NBasePlus { tile_n: t2, off: o2 },
        ) => t1 == t2 && o1 == o2,
        (
            PfSymU32::LocalRow { row_mode: m1, extra: e1 },
            PfSymU32::LocalRow { row_mode: m2, extra: e2 },
        ) => m1 == m2 && e1 == e2,
        (PfSymU32::RowOff { tile_m: t1, extra: e1 }, PfSymU32::RowOff { tile_m: t2, extra: e2 })
        | (
            PfSymU32::ColOff { tile_n: t1, extra: e1 },
            PfSymU32::ColOff { tile_n: t2, extra: e2 },
        ) => { t1 == t2 && e1 == e2 },
        (
            PfSymU32::FlatOut { tile_m: m1, tile_n: n1, r_extra: r1, c_extra: c1, stride_n: s1 },
            PfSymU32::FlatOut { tile_m: m2, tile_n: n2, r_extra: r2, c_extra: c2, stride_n: s2 },
        ) => m1 == m2 && n1 == n2 && r1 == r2 && c1 == c2 && s1 == s2,
        (
            PfSymU32::SmemAddr { region: r1, slot_kind: k1, stride: s1, off: o1 },
            PfSymU32::SmemAddr { region: r2, slot_kind: k2, stride: s2, off: o2 },
        )
        | (
            PfSymU32::GmmaShr4 { region: r1, slot_kind: k1, stride: s1, off: o1 },
            PfSymU32::GmmaShr4 { region: r2, slot_kind: k2, stride: s2, off: o2 },
        )
        | (
            PfSymU32::GmmaLo14 { region: r1, slot_kind: k1, stride: s1, off: o1 },
            PfSymU32::GmmaLo14 { region: r2, slot_kind: k2, stride: s2, off: o2 },
        ) => r1 == r2 && k1 == k2 && s1 == s2 && o1 == o2,
        (
            PfSymU32::SwzLin { row_mode: m1, row_extra: r1, col_off: c1 },
            PfSymU32::SwzLin { row_mode: m2, row_extra: r2, col_off: c2 },
        )
        | (
            PfSymU32::SwzShr7 { row_mode: m1, row_extra: r1, col_off: c1 },
            PfSymU32::SwzShr7 { row_mode: m2, row_extra: r2, col_off: c2 },
        )
        | (
            PfSymU32::SwzMask { row_mode: m1, row_extra: r1, col_off: c1 },
            PfSymU32::SwzMask { row_mode: m2, row_extra: r2, col_off: c2 },
        )
        | (
            PfSymU32::SwzShl4 { row_mode: m1, row_extra: r1, col_off: c1 },
            PfSymU32::SwzShl4 { row_mode: m2, row_extra: r2, col_off: c2 },
        )
        | (
            PfSymU32::SwzOff { row_mode: m1, row_extra: r1, col_off: c1 },
            PfSymU32::SwzOff { row_mode: m2, row_extra: r2, col_off: c2 },
        ) => m1 == m2 && r1 == r2 && c1 == c2,
        (
            PfSymU32::SwzAddr {
                region: g1,
                slot_kind: k1,
                stride: s1,
                off: o1,
                row_mode: m1,
                row_extra: r1,
                col_off: c1,
            },
            PfSymU32::SwzAddr {
                region: g2,
                slot_kind: k2,
                stride: s2,
                off: o2,
                row_mode: m2,
                row_extra: r2,
                col_off: c2,
            },
        ) => g1 == g2 && k1 == k2 && s1 == s2 && o1 == o2 && m1 == m2 && r1 == r2 && c1 == c2,
        _ => false,
    }
}

/// Verified structural equality for `PfSymU64`.
pub fn eq_pf_u64(a: PfSymU64, b: PfSymU64) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (PfSymU64::Unknown, PfSymU64::Unknown) => true,
        (PfSymU64::PtrBuf(x), PfSymU64::PtrBuf(y)) => x == y,
        (
            PfSymU64::TmaDesc { param_id: p1, map_id: m1 },
            PfSymU64::TmaDesc { param_id: p2, map_id: m2 },
        ) => p1 == p2 && m1 == m2,
        (
            PfSymU64::WideOut { tile_m: m1, tile_n: n1, r_extra: r1, c_extra: c1, stride_n: s1 },
            PfSymU64::WideOut { tile_m: m2, tile_n: n2, r_extra: r2, c_extra: c2, stride_n: s2 },
        ) => m1 == m2 && n1 == n2 && r1 == r2 && c1 == c2 && s1 == s2,
        (
            PfSymU64::GlobalOut {
                buf_id: b1,
                tile_m: m1,
                tile_n: n1,
                r_extra: r1,
                c_extra: c1,
                stride_n: s1,
            },
            PfSymU64::GlobalOut {
                buf_id: b2,
                tile_m: m2,
                tile_n: n2,
                r_extra: r2,
                c_extra: c2,
                stride_n: s2,
            },
        ) => b1 == b2 && m1 == m2 && n1 == n2 && r1 == r2 && c1 == c2 && s1 == s2,
        (
            PfSymU64::GmmaWide { region: r1, slot_kind: k1, stride: s1, off: o1 },
            PfSymU64::GmmaWide { region: r2, slot_kind: k2, stride: s2, off: o2 },
        ) => r1 == r2 && k1 == k2 && s1 == s2 && o1 == o2,
        (
            PfSymU64::GmmaDesc { region: r1, slot_kind: k1, stride: s1, off: o1, sub_off: u1 },
            PfSymU64::GmmaDesc { region: r2, slot_kind: k2, stride: s2, off: o2, sub_off: u2 },
        ) => r1 == r2 && k1 == k2 && s1 == s2 && o1 == o2 && u1 == u2,
        _ => false,
    }
}

/// Verified structural equality for `PfSymPred`.
pub fn eq_pf_pred(a: PfSymPred, b: PfSymPred) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!((a, b),
        (PfSymPred::Unknown, PfSymPred::Unknown)
        | (PfSymPred::IsLeader, PfSymPred::IsLeader)
        | (PfSymPred::LoopCond, PfSymPred::LoopCond)
        | (PfSymPred::HasMore, PfSymPred::HasMore)
        | (PfSymPred::CWrap, PfSymPred::CWrap)
        | (PfSymPred::PWrap, PfSymPred::PWrap))
}

/// Verified structural equality for `PfSymF32`.
pub fn eq_pf_f32(a: PfSymF32, b: PfSymF32) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (PfSymF32::Unknown, PfSymF32::Unknown) | (PfSymF32::Zero, PfSymF32::Zero) => true,
        (PfSymF32::Acc(x), PfSymF32::Acc(y)) => x == y,
        _ => false,
    }
}

pub proof fn lemma_pf_agrees_r(
    st: &PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    reg: Reg32,
)
    requires
        st.agrees(ac, th, iv),
        (reg.id as int) < st.r@.len(),
        pf_eval_u32(&ac.l, ac.place, ac.ctx, ac.ec, st.r@[reg.id as int]) is Some,
    ensures
        ({
            let v = pf_eval_u32(&ac.l, ac.place, ac.ctx, ac.ec, st.r@[reg.id as int])->Some_0;
            0 <= v < 4294967296 && spec_current_r(th, reg) == Ok(v)
        }),
{
    reveal(PfSymFile::agrees);
    assert(st.r@[reg.id as int] == st.r@[reg.id as int]);
}

pub proof fn lemma_pf_agrees_rd(
    st: &PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    reg: Reg64,
)
    requires
        st.agrees(ac, th, iv),
        (reg.id as int) < st.rd@.len(),
        pf_eval_u64(&ac.l, ac.place, ac.ctx, ac.ec, st.rd@[reg.id as int]) is Some,
    ensures
        ({
            let v = pf_eval_u64(&ac.l, ac.place, ac.ctx, ac.ec, st.rd@[reg.id as int])->Some_0;
            0 <= v < 18446744073709551616 && spec_current_rd(th, reg) == Ok(v)
        }),
{
    reveal(PfSymFile::agrees);
    assert(st.rd@[reg.id as int] == st.rd@[reg.id as int]);
}

pub proof fn lemma_pf_agrees_p(
    st: &PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    pred: Pred,
)
    requires
        st.agrees(ac, th, iv),
        (pred.id as int) < st.p@.len(),
        pf_eval_pred(ac.ctx, ac.ec, st.p@[pred.id as int]) is Some,
    ensures
        spec_current_p(th, pred) == Ok(pf_eval_pred(ac.ctx, ac.ec, st.p@[pred.id as int])->Some_0),
{
    reveal(PfSymFile::agrees);
    assert(st.p@[pred.id as int] == st.p@[pred.id as int]);
}

pub proof fn lemma_pf_agrees_f(
    st: &PfSymFile,
    ac: PfAgreeCtx,
    th: ThreadState,
    iv: IdealValues,
    reg: RegF32,
)
    requires
        st.agrees(ac, th, iv),
        (reg.id as int) < st.f@.len(),
        pf_eval_f32(ac.ec, st.f@[reg.id as int]) is Some,
    ensures
        ({
            let (bits, cut) = pf_eval_f32(ac.ec, st.f@[reg.id as int])->Some_0;
            0 <= bits < 4294967296 && Storage::F32.finite(bits) && spec_current_f(th, reg) == Ok(
                bits,
            ) && ideal_reg(th, iv, reg) == Some(cut)
        }),
{
    reveal(PfSymFile::agrees);
    assert(st.f@[reg.id as int] == st.f@[reg.id as int]);
}

} // verus!
