//! Symbolic register lattice combinators, `Mbarrier` operand checkers, and
//! compute/epilogue region extractors for `PipelinePlan`.
use super::plan::*;
use super::ring_layout::*;
use super::sym_step::*;
use super::sym_val::*;
use crate::tiled::contraction_eval::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, SwizzleKind};
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

pub fn find_label_exec(lines: &Vec<FlatPtxLine>, id: u32) -> (out: Option<usize>)
    ensures
        out is Some ==> {
            let idx = out->Some_0;
            &&& (idx as int) < lines@.len()
            &&& lines@[idx as int] == (FlatPtxLine::Label { id })
            &&& spec_find_label(lines@, id) == Some(idx as nat)
        },
{
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            0 <= i <= lines@.len(),
            forall|k: int| 0 <= k < i ==> lines@[k] != (FlatPtxLine::Label { id }),
        decreases lines@.len() - i,
    {
        if let FlatPtxLine::Label { id: lid } = lines[i] {
            if lid == id {
                proof {
                    lemma_find_label_first(lines@, id, i as int);
                }
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

proof fn lemma_find_label_first(lines: Seq<FlatPtxLine>, id: u32, idx: int)
    requires
        0 <= idx < lines.len(),
        lines[idx] == (FlatPtxLine::Label { id }),
        forall|k: int| 0 <= k < idx ==> lines[k] != (FlatPtxLine::Label { id }),
    ensures
        spec_find_label(lines, id) == Some(idx as nat),
{
    lemma_find_label_from(lines, id, 0, idx);
}

proof fn lemma_find_label_from(lines: Seq<FlatPtxLine>, id: u32, start: nat, idx: int)
    requires
        0 <= start as int <= idx < lines.len(),
        lines[idx] == (FlatPtxLine::Label { id }),
        forall|k: int| start as int <= k < idx ==> lines[k] != (FlatPtxLine::Label { id }),
    ensures
        spec_find_label_from(lines, id, start) == Some(idx as nat),
    decreases idx - start,
{
    if (start as int) < idx {
        lemma_find_label_from(lines, id, start + 1, idx);
    }
}

fn eq_swizzle(a: SwizzleKind, b: SwizzleKind) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!(
        (a, b),
        (SwizzleKind::Linear, SwizzleKind::Linear)
            | (SwizzleKind::Xor32B, SwizzleKind::Xor32B)
            | (SwizzleKind::Xor64B, SwizzleKind::Xor64B)
            | (SwizzleKind::Xor128B, SwizzleKind::Xor128B)
            | (SwizzleKind::Pad16B, SwizzleKind::Pad16B)
    )
}

fn eq_local_mat_row(a: LocalMatRow, b: LocalMatRow) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!(
        (a, b),
        (LocalMatRow::Lane16, LocalMatRow::Lane16) | (LocalMatRow::Lane8, LocalMatRow::Lane8)
    )
}

fn eq_thread_row(a: ThreadRowSpec, b: ThreadRowSpec) -> (ok: bool)
    ensures
        ok == (a == b),
{
    eq_axis(a.axis, b.axis) && a.tile == b.tile && a.warp_mul == b.warp_mul && a.use_quad
        == b.use_quad && a.extra_row == b.extra_row
}

fn eq_thread_col(a: ThreadColSpec, b: ThreadColSpec) -> (ok: bool)
    ensures
        ok == (a == b),
{
    eq_axis(a.axis, b.axis) && a.tile == b.tile && a.use_pair == b.use_pair && a.extra_col
        == b.extra_col
}

fn eq_opt_axis(a: Option<GridAxis>, b: Option<GridAxis>) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => eq_axis(x, y),
        _ => false,
    }
}

fn eq_flat_out(a: FlatOutSpec, b: FlatOutSpec) -> (ok: bool)
    ensures
        ok == (a == b),
{
    eq_opt_axis(a.batch_axis, b.batch_axis) && eq_dim_source(a.m_dim, b.m_dim) && eq_dim_source(
        a.n_dim,
        b.n_dim,
    ) && eq_thread_row(a.row, b.row) && eq_thread_col(a.col, b.col)
}

pub fn eq_sym_u32(a: SymU32, b: SymU32) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (SymU32::Unknown, SymU32::Unknown)
        | (SymU32::TidX, SymU32::TidX)
        | (SymU32::LaneId, SymU32::LaneId)
        | (SymU32::WarpId, SymU32::WarpId)
        | (SymU32::QuadId, SymU32::QuadId)
        | (SymU32::LaneMod4, SymU32::LaneMod4)
        | (SymU32::PairCol, SymU32::PairCol)
        | (SymU32::LaneMod16, SymU32::LaneMod16)
        | (SymU32::LaneMod8, SymU32::LaneMod8)
        | (SymU32::LoopK, SymU32::LoopK)
        | (SymU32::LoopKNext, SymU32::LoopKNext)
        | (SymU32::RingSlot, SymU32::RingSlot)
        | (SymU32::RingSlotOff8, SymU32::RingSlotOff8)
        | (SymU32::RingSlotPlus1, SymU32::RingSlotPlus1)
        | (SymU32::RingSlotAdv, SymU32::RingSlotAdv)
        | (SymU32::RingParity, SymU32::RingParity)
        | (SymU32::RingParityFlip, SymU32::RingParityFlip)
        | (SymU32::RingParityAdv, SymU32::RingParityAdv)
        | (SymU32::RingEmptyParityAdv, SymU32::RingEmptyParityAdv) => true,
        (SymU32::Const(x), SymU32::Const(y))
        | (SymU32::LaneBit4Plus(x), SymU32::LaneBit4Plus(y))
        | (SymU32::Dim(x), SymU32::Dim(y)) => x == y,
        (SymU32::Cta(x), SymU32::Cta(y)) => eq_axis(x, y),
        (SymU32::TileBase { axis: a1, tile: t1 }, SymU32::TileBase { axis: a2, tile: t2 }) => {
            eq_axis(a1, a2) && t1 == t2
        },
        (
            SymU32::LocalRow { warp_mul: w1, use_quad: q1, extra: e1 },
            SymU32::LocalRow { warp_mul: w2, use_quad: q2, extra: e2 },
        ) => w1 == w2 && q1 == q2 && e1 == e2,
        (SymU32::GlobalRow(x), SymU32::GlobalRow(y)) => eq_thread_row(x, y),
        (SymU32::GlobalCol(x), SymU32::GlobalCol(y)) => eq_thread_col(x, y),
        (
            SymU32::BatchRow { batch: b1, m_dim: m1, row: r1 },
            SymU32::BatchRow { batch: b2, m_dim: m2, row: r2 },
        ) => eq_axis(b1, b2) && eq_dim_source(m1, m2) && eq_thread_row(r1, r2),
        (
            SymU32::RowStride { batch_axis: b1, m_dim: m1, n_dim: n1, row: r1 },
            SymU32::RowStride { batch_axis: b2, m_dim: m2, n_dim: n2, row: r2 },
        ) => eq_opt_axis(b1, b2) && eq_dim_source(m1, m2) && eq_dim_source(n1, n2) && eq_thread_row(
            r1,
            r2,
        ),
        (SymU32::FlatOut(x), SymU32::FlatOut(y)) => eq_flat_out(x, y),
        (SymU32::RingSlotScaled { stride: s1 }, SymU32::RingSlotScaled { stride: s2 }) => s1 == s2,
        (
            SymU32::SmemAddr { region: r1, slot_stride: s1, const_off: c1 },
            SymU32::SmemAddr { region: r2, slot_stride: s2, const_off: c2 },
        )
        | (
            SymU32::GmmaShr4 { region: r1, slot_stride: s1, const_off: c1 },
            SymU32::GmmaShr4 { region: r2, slot_stride: s2, const_off: c2 },
        )
        | (
            SymU32::GmmaLo14 { region: r1, slot_stride: s1, const_off: c1 },
            SymU32::GmmaLo14 { region: r2, slot_stride: s2, const_off: c2 },
        ) => r1 == r2 && s1 == s2 && c1 == c2,
        (
            SymU32::SmemLinOff { row_kind: k1, row_bytes: b1, col_off: c1 },
            SymU32::SmemLinOff { row_kind: k2, row_bytes: b2, col_off: c2 },
        )
        | (
            SymU32::SmemSwzShr7 { row_kind: k1, row_bytes: b1, col_off: c1 },
            SymU32::SmemSwzShr7 { row_kind: k2, row_bytes: b2, col_off: c2 },
        ) => eq_local_mat_row(k1, k2) && b1 == b2 && c1 == c2,
        (
            SymU32::SmemSwzMask { row_kind: k1, row_bytes: b1, col_off: c1, mask: m1 },
            SymU32::SmemSwzMask { row_kind: k2, row_bytes: b2, col_off: c2, mask: m2 },
        ) => eq_local_mat_row(k1, k2) && b1 == b2 && c1 == c2 && m1 == m2,
        (
            SymU32::SmemSwzShift { row_kind: k1, row_bytes: b1, col_off: c1, swizzle: s1 },
            SymU32::SmemSwzShift { row_kind: k2, row_bytes: b2, col_off: c2, swizzle: s2 },
        )
        | (
            SymU32::SmemSwzOff { row_kind: k1, row_bytes: b1, col_off: c1, swizzle: s1 },
            SymU32::SmemSwzOff { row_kind: k2, row_bytes: b2, col_off: c2, swizzle: s2 },
        ) => eq_local_mat_row(k1, k2) && b1 == b2 && c1 == c2 && eq_swizzle(s1, s2),
        (
            SymU32::SmemSwzAddr {
                region: r1,
                slot_stride: ss1,
                tile_off: t1,
                row_kind: k1,
                row_bytes: b1,
                col_off: c1,
                swizzle: s1,
            },
            SymU32::SmemSwzAddr {
                region: r2,
                slot_stride: ss2,
                tile_off: t2,
                row_kind: k2,
                row_bytes: b2,
                col_off: c2,
                swizzle: s2,
            },
        ) => r1 == r2 && ss1 == ss2 && t1 == t2 && eq_local_mat_row(k1, k2) && b1 == b2 && c1 == c2
            && eq_swizzle(s1, s2),
        _ => false,
    }
}

pub fn eq_sym_u64(a: SymU64, b: SymU64) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (SymU64::Unknown, SymU64::Unknown) => true,
        (SymU64::PtrBuf(x), SymU64::PtrBuf(y)) => x == y,
        (
            SymU64::TmaDesc { param_id: p1, map_id: m1 },
            SymU64::TmaDesc { param_id: p2, map_id: m2 },
        ) => p1 == p2 && m1 == m2,
        (
            SymU64::WideBytes { elem: e1, elem_bytes: b1 },
            SymU64::WideBytes { elem: e2, elem_bytes: b2 },
        ) => eq_flat_out(e1, e2) && b1 == b2,
        (
            SymU64::GlobalOutAddr { buf_id: b1, elem: e1, elem_bytes: eb1, extra_bytes: ex1 },
            SymU64::GlobalOutAddr { buf_id: b2, elem: e2, elem_bytes: eb2, extra_bytes: ex2 },
        ) => b1 == b2 && eq_flat_out(e1, e2) && eb1 == eb2 && ex1 == ex2,
        (
            SymU64::GmmaWideLo14 { region: r1, slot_stride: s1, tile_off: t1 },
            SymU64::GmmaWideLo14 { region: r2, slot_stride: s2, tile_off: t2 },
        ) => r1 == r2 && s1 == s2 && t1 == t2,
        (
            SymU64::GmmaDesc {
                region: r1,
                slot_stride: s1,
                tile_off: t1,
                sub_off: u1,
                swizzle: w1,
            },
            SymU64::GmmaDesc {
                region: r2,
                slot_stride: s2,
                tile_off: t2,
                sub_off: u2,
                swizzle: w2,
            },
        ) => r1 == r2 && s1 == s2 && t1 == t2 && u1 == u2 && eq_swizzle(w1, w2),
        _ => false,
    }
}

pub fn eq_sym_pred(a: SymPred, b: SymPred) -> (ok: bool)
    ensures
        ok == (a == b),
{
    matches!(
        (a, b),
        (SymPred::Unknown, SymPred::Unknown)
            | (SymPred::TidIsZero, SymPred::TidIsZero)
            | (SymPred::LoopCond, SymPred::LoopCond)
            | (SymPred::RingWrap, SymPred::RingWrap)
    )
}

pub fn eq_sym_f32(a: SymF32, b: SymF32) -> (ok: bool)
    ensures
        ok == (a == b),
{
    match (a, b) {
        (SymF32::Unknown, SymF32::Unknown) | (SymF32::Zero, SymF32::Zero) => true,
        (SymF32::Acc(x), SymF32::Acc(y)) => x == y,
        (
            SymF32::ScaledAcc { idx: i1, factor_bits: f1 },
            SymF32::ScaledAcc { idx: i2, factor_bits: f2 },
        ) => i1 == i2 && f1 == f2,
        _ => false,
    }
}

/// Pointwise intersection of two symbolic register files (join of `if/else` arms).
pub(super) fn sym_intersect(a: &SymRegFile, b: &SymRegFile) -> (out: SymRegFile)
    requires
        a.r@.len() == b.r@.len(),
        a.rd@.len() == b.rd@.len(),
        a.p@.len() == b.p@.len(),
        a.f@.len() == b.f@.len(),
    ensures
        out.r@.len() == a.r@.len(),
        out.rd@.len() == a.rd@.len(),
        out.p@.len() == a.p@.len(),
        out.f@.len() == a.f@.len(),
        sym_subsumes(*a, out),
        sym_subsumes(*b, out),
{
    let mut r: Vec<SymU32> = Vec::with_capacity(a.r.len());
    let mut i: usize = 0;
    while i < a.r.len()
        invariant
            0 <= i <= a.r@.len() && a.r@.len() == b.r@.len(),
            r@.len() == i,
            forall|k: int|
                0 <= k < i && !(#[trigger] r@[k] is Unknown) ==> a.r@[k] == r@[k] && b.r@[k]
                    == r@[k],
        decreases a.r@.len() - i,
    {
        if eq_sym_u32(a.r[i], b.r[i]) {
            r.push(a.r[i]);
        } else {
            r.push(SymU32::Unknown);
        }
        i += 1;
    }
    let mut rd: Vec<SymU64> = Vec::with_capacity(a.rd.len());
    let mut i: usize = 0;
    while i < a.rd.len()
        invariant
            0 <= i <= a.rd@.len() && a.rd@.len() == b.rd@.len(),
            rd@.len() == i,
            forall|k: int|
                0 <= k < i && !(#[trigger] rd@[k] is Unknown) ==> a.rd@[k] == rd@[k] && b.rd@[k]
                    == rd@[k],
        decreases a.rd@.len() - i,
    {
        if eq_sym_u64(a.rd[i], b.rd[i]) {
            rd.push(a.rd[i]);
        } else {
            rd.push(SymU64::Unknown);
        }
        i += 1;
    }
    let mut p: Vec<SymPred> = Vec::with_capacity(a.p.len());
    let mut i: usize = 0;
    while i < a.p.len()
        invariant
            0 <= i <= a.p@.len() && a.p@.len() == b.p@.len(),
            p@.len() == i,
            forall|k: int|
                0 <= k < i && !(#[trigger] p@[k] is Unknown) ==> a.p@[k] == p@[k] && b.p@[k]
                    == p@[k],
        decreases a.p@.len() - i,
    {
        if eq_sym_pred(a.p[i], b.p[i]) {
            p.push(a.p[i]);
        } else {
            p.push(SymPred::Unknown);
        }
        i += 1;
    }
    let mut f: Vec<SymF32> = Vec::with_capacity(a.f.len());
    let mut i: usize = 0;
    while i < a.f.len()
        invariant
            0 <= i <= a.f@.len() && a.f@.len() == b.f@.len(),
            f@.len() == i,
            forall|k: int|
                0 <= k < i && !(#[trigger] f@[k] is Unknown) ==> a.f@[k] == f@[k] && b.f@[k]
                    == f@[k],
        decreases a.f@.len() - i,
    {
        if eq_sym_f32(a.f[i], b.f[i]) {
            f.push(a.f[i]);
        } else {
            f.push(SymF32::Unknown);
        }
        i += 1;
    }
    let out = SymRegFile { r, rd, p, f };
    proof {
        reveal(sym_subsumes);
    }
    out
}

pub fn sym_u32_iter_indep_exec(v: SymU32) -> (ok: bool)
    ensures
        ok == sym_u32_iter_indep(v),
{
    match v {
        SymU32::LoopK
        | SymU32::LoopKNext
        | SymU32::RingSlot
        | SymU32::RingSlotOff8
        | SymU32::RingSlotScaled { .. }
        | SymU32::RingSlotPlus1
        | SymU32::RingSlotAdv
        | SymU32::RingParity
        | SymU32::RingParityFlip
        | SymU32::RingParityAdv
        | SymU32::RingEmptyParityAdv => false,
        SymU32::SmemAddr { slot_stride, .. }
        | SymU32::SmemSwzAddr { slot_stride, .. }
        | SymU32::GmmaShr4 { slot_stride, .. }
        | SymU32::GmmaLo14 { slot_stride, .. } => slot_stride == 0,
        _ => true,
    }
}

pub fn sym_u64_iter_indep_exec(v: SymU64) -> (ok: bool)
    ensures
        ok == sym_u64_iter_indep(v),
{
    match v {
        SymU64::GmmaWideLo14 { slot_stride, .. } | SymU64::GmmaDesc { slot_stride, .. } => {
            slot_stride == 0
        },
        _ => true,
    }
}

pub fn sym_pred_iter_indep_exec(v: SymPred) -> (ok: bool)
    ensures
        ok == sym_pred_iter_indep(v),
{
    !matches!(v, SymPred::LoopCond | SymPred::RingWrap)
}

pub fn check_sym_subsumes(strong: &SymRegFile, weak: &SymRegFile) -> (ok: bool)
    ensures
        ok == sym_subsumes(*strong, *weak),
{
    proof {
        reveal(sym_subsumes);
    }
    if strong.r.len() != weak.r.len() || strong.rd.len() != weak.rd.len() || strong.p.len()
        != weak.p.len() || strong.f.len() != weak.f.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < weak.r.len()
        invariant
            0 <= i <= weak.r@.len() && strong.r@.len() == weak.r@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] weak.r@[k] is Unknown) ==> strong.r@[k] == weak.r@[k],
        decreases weak.r@.len() - i,
    {
        if !matches!(weak.r[i], SymU32::Unknown) && !eq_sym_u32(strong.r[i], weak.r[i]) {
            proof {
                reveal(sym_subsumes);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < weak.rd.len()
        invariant
            0 <= i <= weak.rd@.len() && strong.rd@.len() == weak.rd@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] weak.rd@[k] is Unknown) ==> strong.rd@[k] == weak.rd@[k],
        decreases weak.rd@.len() - i,
    {
        if !matches!(weak.rd[i], SymU64::Unknown) && !eq_sym_u64(strong.rd[i], weak.rd[i]) {
            proof {
                reveal(sym_subsumes);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < weak.p.len()
        invariant
            0 <= i <= weak.p@.len() && strong.p@.len() == weak.p@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] weak.p@[k] is Unknown) ==> strong.p@[k] == weak.p@[k],
        decreases weak.p@.len() - i,
    {
        if !matches!(weak.p[i], SymPred::Unknown) && !eq_sym_pred(strong.p[i], weak.p[i]) {
            proof {
                reveal(sym_subsumes);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < weak.f.len()
        invariant
            0 <= i <= weak.f@.len() && strong.f@.len() == weak.f@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] weak.f@[k] is Unknown) ==> strong.f@[k] == weak.f@[k],
        decreases weak.f@.len() - i,
    {
        if !matches!(weak.f[i], SymF32::Unknown) && !eq_sym_f32(strong.f[i], weak.f[i]) {
            proof {
                reveal(sym_subsumes);
            }
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_sym_entry_compat(pre: &SymRegFile, hdr: &SymRegFile) -> (ok: bool)
    ensures
        ok == sym_entry_compat(*pre, *hdr),
{
    proof {
        reveal(sym_entry_compat);
    }
    if pre.r.len() != hdr.r.len() || pre.rd.len() != hdr.rd.len() || pre.p.len() != hdr.p.len()
        || pre.f.len() != hdr.f.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < hdr.r.len()
        invariant
            0 <= i <= hdr.r@.len() && pre.r@.len() == hdr.r@.len(),
            forall|k: int|
                0 <= k < i ==> match #[trigger] hdr.r@[k] {
                    SymU32::Unknown => true,
                    SymU32::LoopK | SymU32::RingSlot | SymU32::RingParity => pre.r@[k]
                        == SymU32::Const(0) || pre.r@[k] == hdr.r@[k],
                    SymU32::RingParityFlip => pre.r@[k] == SymU32::Const(1) || pre.r@[k]
                        == hdr.r@[k],
                    v => pre.r@[k] == v,
                },
        decreases hdr.r@.len() - i,
    {
        let ok_r = match hdr.r[i] {
            SymU32::Unknown => true,
            SymU32::LoopK | SymU32::RingSlot | SymU32::RingParity => eq_sym_u32(
                pre.r[i],
                SymU32::Const(0),
            ) || eq_sym_u32(pre.r[i], hdr.r[i]),
            SymU32::RingParityFlip => eq_sym_u32(pre.r[i], SymU32::Const(1)) || eq_sym_u32(
                pre.r[i],
                hdr.r[i],
            ),
            v => eq_sym_u32(pre.r[i], v),
        };
        if !ok_r {
            proof {
                reveal(sym_entry_compat);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < hdr.rd.len()
        invariant
            0 <= i <= hdr.rd@.len() && pre.rd@.len() == hdr.rd@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] hdr.rd@[k] is Unknown) ==> pre.rd@[k] == hdr.rd@[k],
        decreases hdr.rd@.len() - i,
    {
        if !matches!(hdr.rd[i], SymU64::Unknown) && !eq_sym_u64(pre.rd[i], hdr.rd[i]) {
            proof {
                reveal(sym_entry_compat);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < hdr.p.len()
        invariant
            0 <= i <= hdr.p@.len() && pre.p@.len() == hdr.p@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] hdr.p@[k] is Unknown) ==> pre.p@[k] == hdr.p@[k],
        decreases hdr.p@.len() - i,
    {
        if !matches!(hdr.p[i], SymPred::Unknown) && !eq_sym_pred(pre.p[i], hdr.p[i]) {
            proof {
                reveal(sym_entry_compat);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < hdr.f.len()
        invariant
            0 <= i <= hdr.f@.len() && pre.f@.len() == hdr.f@.len(),
            forall|k: int|
                0 <= k < i ==> match #[trigger] hdr.f@[k] {
                    SymF32::Unknown => true,
                    SymF32::Acc(_) => pre.f@[k] is Zero || pre.f@[k] == hdr.f@[k],
                    v => pre.f@[k] == v,
                },
        decreases hdr.f@.len() - i,
    {
        let ok_f = match hdr.f[i] {
            SymF32::Unknown => true,
            SymF32::Acc(_) => matches!(pre.f[i], SymF32::Zero) || eq_sym_f32(pre.f[i], hdr.f[i]),
            v => eq_sym_f32(pre.f[i], v),
        };
        if !ok_f {
            proof {
                reveal(sym_entry_compat);
            }
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_sym_backedge_compat(back: &SymRegFile, hdr: &SymRegFile) -> (ok: bool)
    ensures
        ok == sym_backedge_compat(*back, *hdr),
{
    proof {
        reveal(sym_backedge_compat);
    }
    if back.r.len() != hdr.r.len() || back.rd.len() != hdr.rd.len() || back.p.len() != hdr.p.len()
        || back.f.len() != hdr.f.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < hdr.r.len()
        invariant
            0 <= i <= hdr.r@.len() && back.r@.len() == hdr.r@.len(),
            forall|k: int|
                0 <= k < i ==> match #[trigger] hdr.r@[k] {
                    SymU32::Unknown => true,
                    SymU32::LoopK => back.r@[k] is LoopKNext,
                    SymU32::RingSlot => back.r@[k] is RingSlotAdv,
                    SymU32::RingParity => back.r@[k] is RingParityAdv,
                    SymU32::RingParityFlip => back.r@[k] is RingEmptyParityAdv,
                    v => back.r@[k] == v && sym_u32_iter_indep(v),
                },
        decreases hdr.r@.len() - i,
    {
        let ok_r = match hdr.r[i] {
            SymU32::Unknown => true,
            SymU32::LoopK => matches!(back.r[i], SymU32::LoopKNext),
            SymU32::RingSlot => matches!(back.r[i], SymU32::RingSlotAdv),
            SymU32::RingParity => matches!(back.r[i], SymU32::RingParityAdv),
            SymU32::RingParityFlip => matches!(back.r[i], SymU32::RingEmptyParityAdv),
            v => eq_sym_u32(back.r[i], v) && sym_u32_iter_indep_exec(v),
        };
        if !ok_r {
            proof {
                reveal(sym_backedge_compat);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < hdr.rd.len()
        invariant
            0 <= i <= hdr.rd@.len() && back.rd@.len() == hdr.rd@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] hdr.rd@[k] is Unknown) ==> back.rd@[k] == hdr.rd@[k]
                    && sym_u64_iter_indep(hdr.rd@[k]),
        decreases hdr.rd@.len() - i,
    {
        if !matches!(hdr.rd[i], SymU64::Unknown) && !(eq_sym_u64(back.rd[i], hdr.rd[i])
            && sym_u64_iter_indep_exec(hdr.rd[i])) {
            proof {
                reveal(sym_backedge_compat);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < hdr.p.len()
        invariant
            0 <= i <= hdr.p@.len() && back.p@.len() == hdr.p@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] hdr.p@[k] is Unknown) ==> back.p@[k] == hdr.p@[k]
                    && sym_pred_iter_indep(hdr.p@[k]),
        decreases hdr.p@.len() - i,
    {
        if !matches!(hdr.p[i], SymPred::Unknown) && !(eq_sym_pred(back.p[i], hdr.p[i])
            && sym_pred_iter_indep_exec(hdr.p[i])) {
            proof {
                reveal(sym_backedge_compat);
            }
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < hdr.f.len()
        invariant
            0 <= i <= hdr.f@.len() && back.f@.len() == hdr.f@.len(),
            forall|k: int|
                0 <= k < i && !(#[trigger] hdr.f@[k] is Unknown) ==> back.f@[k] == hdr.f@[k],
        decreases hdr.f@.len() - i,
    {
        if !matches!(hdr.f[i], SymF32::Unknown) && !eq_sym_f32(back.f[i], hdr.f[i]) {
            proof {
                reveal(sym_backedge_compat);
            }
            return false;
        }
        i += 1;
    }
    true
}

pub fn check_mbar_target_exec(
    sym: &SymRegFile,
    target: MbarTarget,
    region: u32,
    slot_stride: u32,
    const_off: u32,
) -> (ok: bool)
    ensures
        ok == mbar_target_matches(*sym, target, region, slot_stride, const_off),
{
    match target {
        MbarTarget::AddrReg { addr } => (addr.id as usize) < sym.r.len() && eq_sym_u32(
            sym.r[addr.id as usize],
            SymU32::SmemAddr { region, slot_stride, const_off },
        ),
        MbarTarget::StaticRegion { region_id } => slot_stride == 0 && const_off == 0 && region_id
            == region,
    }
}

pub fn check_parity_exec(sym: &SymRegFile, par: ParityOperand, want: SymU32) -> (ok: bool)
    ensures
        ok == parity_matches(*sym, par, want),
{
    match par {
        ParityOperand::Reg { reg } => (reg.id as usize) < sym.r.len() && eq_sym_u32(
            sym.r[reg.id as usize],
            want,
        ),
        ParityOperand::Imm { .. } => false,
    }
}

pub fn line_writes_r_exec(line: &FlatPtxLine, id: u32) -> (ok: bool)
    ensures
        ok == line_writes_r(*line, id),
{
    match line {
        FlatPtxLine::Inst { inst } => match inst {
            KernelInst::LoadParamU32 { dst_r, .. }
            | KernelInst::ReadSpecial { dst_r, .. }
            | KernelInst::MovU32 { dst_r, .. }
            | KernelInst::SmemBase { dst_r, .. }
            | KernelInst::AddU32 { dst_r, .. }
            | KernelInst::SubU32 { dst_r, .. }
            | KernelInst::MulLoU32 { dst_r, .. }
            | KernelInst::MadLoU32 { dst_r, .. }
            | KernelInst::MinU32 { dst_r, .. }
            | KernelInst::AndB32 { dst_r, .. }
            | KernelInst::XorB32 { dst_r, .. }
            | KernelInst::ShlB32 { dst_r, .. }
            | KernelInst::ShrU32 { dst_r, .. }
            | KernelInst::SelpU32 { dst_r, .. }
            | KernelInst::LdGlobalU32 { dst_r, .. }
            | KernelInst::LdAcquireSysGlobalU32 { dst_r, .. }
            | KernelInst::CvtRnBf16x2F32 { dst_r, .. } => dst_r.id == id,
            KernelInst::LdMatrixX4B16 { dst_r4, .. } => dst_r4[0].id == id || dst_r4[1].id == id
                || dst_r4[2].id == id || dst_r4[3].id == id,
            _ => false,
        },
        _ => false,
    }
}

/// Check that no line in `(lo .. hi)` writes `%r` register `id`.
pub(super) fn check_r_unwritten(lines: &Vec<FlatPtxLine>, lo: usize, hi: usize, id: u32) -> (ok:
    bool)
    requires
        lo < hi <= lines@.len(),
    ensures
        ok == forall|pc2: int| lo < pc2 < hi ==> !line_writes_r(#[trigger] lines@[pc2], id),
{
    let mut pc = lo + 1;
    while pc < hi
        invariant
            lo < pc <= hi <= lines@.len(),
            forall|pc2: int| lo < pc2 < pc ==> !line_writes_r(#[trigger] lines@[pc2], id),
        decreases hi - pc,
    {
        if line_writes_r_exec(&lines[pc], id) {
            return false;
        }
        pc += 1;
    }
    true
}

/// Check `flat_out_in_bounds_spec(env, fo)` in executable code.
pub(super) fn check_flat_out_in_bounds(env: &SymEnv, fo: FlatOutSpec) -> (ok: bool)
    requires
        32 <= env.num_threads <= 128 && env.num_threads % 32 == 0,
    ensures
        ok == flat_out_in_bounds_spec(*env, fo),
{
    if !eq_dim_source(fo.m_dim, env.m_dim) || !eq_dim_source(fo.n_dim, env.n_dim) {
        return false;
    }
    let batch_ok = match (fo.batch_axis, env.batch_dim) {
        (None, None) => true,
        (Some(ba), Some((eba, _))) => eq_axis(ba, eba),
        _ => false,
    };
    if !batch_ok || !eq_axis(fo.row.axis, env.m_axis) || fo.row.tile != env.tile_m || !eq_axis(
        fo.col.axis,
        env.n_axis,
    ) || fo.col.tile != env.tile_n {
        return false;
    }
    let max_warp: u64 = (env.num_threads / 32 - 1) as u64;
    assert(max_warp <= 3);
    assert((max_warp as int) * (fo.row.warp_mul as int) <= 3 * (u32::MAX as int))
        by (nonlinear_arith)
        requires
            0 <= max_warp <= 3,
            0 <= (fo.row.warp_mul as int) <= u32::MAX as int,
    ;
    let r_hi: u64 = max_warp * (fo.row.warp_mul as u64) + (if fo.row.use_quad {
        7u64
    } else {
        0u64
    }) + (fo.row.extra_row as u64);
    let c_hi: u64 = (if fo.col.use_pair {
        6u64
    } else {
        0u64
    }) + (fo.col.extra_col as u64);
    r_hi < env.tile_m as u64 && c_hi < env.tile_n as u64
}

pub(super) fn acc_offset_exec(kind: PipelineKind, i: u32) -> (out: (u32, u32))
    requires
        (i as nat) < kind.num_acc(),
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => n_dim <= 64,
            PipelineKind::MmaSync { m_panels, n_panels, .. } => 1 <= m_panels <= 2 && 1 <= n_panels
                <= 4,
        },
    ensures
        (out.0 as int, out.1 as int) == kind.acc_offset(i as nat),
{
    match kind {
        PipelineKind::WgmmaSs { .. } => {
            let r_off = 8 * ((i % 4) / 2);
            let c_off = 8 * (i / 4) + (i % 2);
            (r_off, c_off)
        },
        PipelineKind::MmaSync { m_panels, n_panels, .. } => {
            assert(4 * (m_panels as int) * (n_panels as int) <= 32) by (nonlinear_arith)
                requires
                    1 <= m_panels <= 2 && 1 <= n_panels <= 4,
            ;
            assert((i as int) < 32);
            let panel = i / 4;
            let j = i % 4;
            assert(panel < 8);
            let mp = panel / n_panels;
            let np = panel % n_panels;
            assert(mp <= 8 && np < 4);
            (16 * mp + 8 * (j / 2), 8 * np + (j % 2))
        },
    }
}

/// Check that a global store site matches accumulator `acc_idx` and its exact `(row, col)` offset.
pub(super) fn check_store_site_exec(
    env: &SymEnv,
    cs: &ContractionSpec,
    kind: PipelineKind,
    sym: &SymRegFile,
    line: &FlatPtxLine,
    acc_idx: u32,
    reg_h_count: u32,
) -> (out: Option<(Reg64, RegF32)>)
    requires
        32 <= env.num_threads <= 128 && env.num_threads % 32 == 0,
        (acc_idx as nat) < kind.num_acc(),
        match kind {
            PipelineKind::WgmmaSs { n_dim, .. } => n_dim <= 64,
            PipelineKind::MmaSync { m_panels, n_panels, .. } => 1 <= m_panels <= 2 && 1 <= n_panels
                <= 4,
        },
    ensures
        out is Some ==> {
            let (addr_rd, val_f) = out->Some_0;
            let (want_r, want_c) = kind.acc_offset(acc_idx as nat);
            let expected_f = match env.scale_bits {
                None => SymF32::Acc(acc_idx),
                Some(sb) => SymF32::ScaledAcc { idx: acc_idx, factor_bits: sb },
            };
            let want_warp_mul: u32 = match kind {
                PipelineKind::WgmmaSs { .. } => 16u32,
                PipelineKind::MmaSync { .. } => 0u32,
            };
            &&& (addr_rd.id as int) < sym.rd@.len()
            &&& (val_f.id as int) < sym.f@.len()
            &&& sym.f@[val_f.id as int] == expected_f
            &&& match cs.out_dtype {
                Storage::F32 => *line == (FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32 { addr_rd, val_f },
                }),
                Storage::Bf16 => match *line {
                    FlatPtxLine::Inst {
                        inst: KernelInst::StGlobalF32AsBf16 { addr_rd: a2, val_f: v2, tmp_h },
                    } => a2 == addr_rd && v2 == val_f && (tmp_h.id as int) < reg_h_count as int,
                    _ => false,
                },
                _ => false,
            }
            &&& match sym.rd@[addr_rd.id as int] {
                SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
                    let eb = env.out_elem_bytes as int;
                    let dr = want_r - (elem.row.extra_row as int);
                    let dc = want_c - (elem.col.extra_col as int);
                    &&& buf_id == env.out_buf && elem_bytes == env.out_elem_bytes
                    &&& flat_out_in_bounds_spec(*env, elem)
                    &&& elem.row.warp_mul == want_warp_mul && elem.row.use_quad
                    &&& elem.col.use_pair
                    &&& dr >= 0 && dc >= 0
                    &&& if dr == 0 {
                        extra_bytes as int == dc * eb
                    } else {
                        match cs.n_dim {
                            DimSource::Const(nv) => extra_bytes as int == (dr * (nv as int) + dc)
                                * eb,
                            _ => false,
                        }
                    }
                },
                _ => false,
            }
        },
{
    let (addr_rd, val_f) = match (cs.out_dtype, line) {
        (Storage::F32, FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, val_f } }) => {
            (*addr_rd, *val_f)
        },
        (
            Storage::Bf16,
            FlatPtxLine::Inst { inst: KernelInst::StGlobalF32AsBf16 { addr_rd, val_f, tmp_h } },
        ) => {
            if tmp_h.id >= reg_h_count {
                return None;
            }
            (*addr_rd, *val_f)
        },
        _ => return None,
    };
    if (addr_rd.id as usize) >= sym.rd.len() || (val_f.id as usize) >= sym.f.len() {
        return None;
    }
    let expected_f = match env.scale_bits {
        None => SymF32::Acc(acc_idx),
        Some(sb) => SymF32::ScaledAcc { idx: acc_idx, factor_bits: sb },
    };
    if !eq_sym_f32(sym.f[val_f.id as usize], expected_f) {
        return None;
    }
    let (want_r, want_c) = acc_offset_exec(kind, acc_idx);
    let want_warp_mul: u32 = match kind {
        PipelineKind::WgmmaSs { .. } => 16u32,
        PipelineKind::MmaSync { .. } => 0u32,
    };
    match sym.rd[addr_rd.id as usize] {
        SymU64::GlobalOutAddr { buf_id, elem, elem_bytes, extra_bytes } => {
            if buf_id != env.out_buf || elem_bytes != env.out_elem_bytes
                || !check_flat_out_in_bounds(env, elem) || elem.row.warp_mul != want_warp_mul
                || !elem.row.use_quad || !elem.col.use_pair {
                return None;
            }
            if want_r < elem.row.extra_row || want_c < elem.col.extra_col {
                return None;
            }
            let dr = (want_r - elem.row.extra_row) as u64;
            let dc = (want_c - elem.col.extra_col) as u64;
            let eb = env.out_elem_bytes as u64;
            let ok_extra = if dr == 0 {
                match dc.checked_mul(eb) {
                    Some(v) => extra_bytes == v,
                    None => false,
                }
            } else {
                match cs.n_dim {
                    DimSource::Const(nv) => match dr.checked_mul(nv) {
                        Some(p1) => match p1.checked_add(dc) {
                            Some(p2) => match p2.checked_mul(eb) {
                                Some(v) => extra_bytes == v,
                                None => false,
                            },
                            None => false,
                        },
                        None => false,
                    },
                    _ => false,
                }
            };
            if ok_extra {
                Some((addr_rd, val_f))
            } else {
                None
            }
        },
        _ => None,
    }
}

/// Opaque pure-line stepper wrapping `step_sym_inst` so walker loops never unfold `pure_step_valid`.
pub fn step_pure_line_exec(
    cur: &SymRegFile,
    line: &FlatPtxLine,
    l: &CoreLaunch,
    env: &SymEnv,
    allow_mul: bool,
) -> (out: Option<SymRegFile>)
    ensures
        out is Some ==> {
            let next = out->Some_0;
            &&& next.r@.len() == cur.r@.len()
            &&& next.rd@.len() == cur.rd@.len()
            &&& next.p@.len() == cur.p@.len()
            &&& next.f@.len() == cur.f@.len()
            &&& pure_line_at(l, *env, *line, *cur, next, allow_mul)
        },
{
    let inst = match line {
        FlatPtxLine::Inst { inst } => inst,
        _ => return None,
    };
    if !allow_mul && matches!(inst, KernelInst::MulRnF32 { .. }) {
        return None;
    }
    let next = step_sym_inst(cur, inst, l, env)?;
    proof {
        lemma_pure_line_at_intro(l, *env, *line, *cur, next, allow_mul);
    }
    Some(next)
}

/// Compact line classifiers avoiding 40-arm `KernelInst` path splits inside walker loops.
pub fn match_mbar_init_line(line: &FlatPtxLine) -> (out: Option<(MbarTarget, u32)>)
    ensures
        match out {
            Some((target, expected_arrivals)) => *line == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierInit { target, expected_arrivals },
            }),
            None => !matches!(*line, FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { .. } }),
        },
{
    match line {
        FlatPtxLine::Inst { inst: KernelInst::MbarrierInit { target, expected_arrivals } } => {
            Some((*target, *expected_arrivals))
        },
        _ => None,
    }
}

pub enum WgmmaLineKind {
    Fence,
    Mma {
        d_regs: Vec<RegF32>,
        desc_a: Reg64,
        desc_b: Reg64,
        n_dim: u32,
        scale_d: bool,
        trans_a: bool,
        trans_b: bool,
    },
    Commit,
    Wait0,
}

/// Check `f_slots_exact_acc(sym, acc_regs)` in `O(acc_regs.len() + sym.f.len())`.
pub fn check_f_slots_exact_acc(sym: &SymRegFile, acc_regs: &Vec<RegF32>) -> (ok: bool)
    ensures
        ok ==> f_slots_exact_acc(*sym, acc_regs@),
{
    let mut i: usize = 0;
    while i < acc_regs.len()
        invariant
            0 <= i <= acc_regs@.len(),
            forall|k: int|
                0 <= k < i ==> ((#[trigger] acc_regs@[k]).id as int) < sym.f@.len()
                    && sym.f@[acc_regs@[k].id as int] == SymF32::Acc(k as u32),
        decreases acc_regs@.len() - i,
    {
        let rid = acc_regs[i].id as usize;
        if rid >= sym.f.len() {
            return false;
        }
        if !eq_sym_f32(sym.f[rid], SymF32::Acc(i as u32)) {
            return false;
        }
        i += 1;
    }
    let mut r: usize = 0;
    while r < sym.f.len()
        invariant
            0 <= r <= sym.f@.len(),
            forall|k: int|
                0 <= k < r ==> match #[trigger] sym.f@[k] {
                    SymF32::Unknown => true,
                    SymF32::Acc(idx) => (idx as int) < acc_regs@.len()
                        && acc_regs@[idx as int].id as int == k,
                    _ => false,
                },
        decreases sym.f@.len() - r,
    {
        match sym.f[r] {
            SymF32::Unknown => {},
            SymF32::Acc(idx) => {
                if (idx as usize) >= acc_regs.len() || (acc_regs[idx as usize].id as usize) != r {
                    return false;
                }
            },
            _ => {
                return false;
            },
        }
        r += 1;
    }
    true
}

pub fn match_wgmma_line(line: &FlatPtxLine) -> (out: Option<WgmmaLineKind>)
    ensures
        match out {
            Some(WgmmaLineKind::Fence) => *line == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaFence,
            }),
            Some(WgmmaLineKind::Commit) => *line == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaCommitGroup,
            }),
            Some(WgmmaLineKind::Wait0) => *line == (FlatPtxLine::Inst {
                inst: KernelInst::WgmmaWaitGroup { max_pending: 0 },
            }),
            Some(
                WgmmaLineKind::Mma { d_regs, desc_a, desc_b, n_dim, scale_d, trans_a, trans_b },
            ) => match *line {
                FlatPtxLine::Inst {
                    inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                        d_regs: d2,
                        desc_a: a2,
                        desc_b: b2,
                        n_dim: n2,
                        scale_d: s2,
                        trans_a: ta2,
                        trans_b: tb2,
                    },
                } => d_regs@ == d2@ && desc_a == a2 && desc_b == b2 && n_dim == n2 && scale_d == s2
                    && trans_a == ta2 && trans_b == tb2,
                _ => false,
            },
            None => true,
        },
{
    match line {
        FlatPtxLine::Inst { inst: KernelInst::WgmmaFence } => Some(WgmmaLineKind::Fence),
        FlatPtxLine::Inst { inst: KernelInst::WgmmaCommitGroup } => Some(WgmmaLineKind::Commit),
        FlatPtxLine::Inst { inst: KernelInst::WgmmaWaitGroup { max_pending: 0 } } => {
            Some(WgmmaLineKind::Wait0)
        },
        FlatPtxLine::Inst {
            inst: KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a,
                desc_b,
                n_dim,
                scale_d,
                trans_a,
                trans_b,
            },
        } => {
            let mut dc: Vec<RegF32> = Vec::with_capacity(d_regs.len());
            let mut i: usize = 0;
            while i < d_regs.len()
                invariant
                    0 <= i <= d_regs@.len() && dc@.len() == i,
                    forall|k: int| 0 <= k < i ==> dc@[k] == d_regs@[k],
                decreases d_regs@.len() - i,
            {
                dc.push(d_regs[i]);
                i += 1;
            }
            proof {
                assert(dc@ =~= d_regs@);
            }
            Some(
                WgmmaLineKind::Mma {
                    d_regs: dc,
                    desc_a: *desc_a,
                    desc_b: *desc_b,
                    n_dim: *n_dim,
                    scale_d: *scale_d,
                    trans_a: *trans_a,
                    trans_b: *trans_b,
                },
            )
        },
        _ => None,
    }
}

pub enum MmaLineKind {
    Load { dst_r4: [Reg32; 4], addr_r: Reg32, trans: bool },
    Sync { d_f4: [RegF32; 4], a_r4: [Reg32; 4], b_r2: [Reg32; 2], c_f4: [RegF32; 4] },
}

pub fn match_mma_line(line: &FlatPtxLine) -> (out: Option<MmaLineKind>)
    ensures
        match out {
            Some(MmaLineKind::Load { dst_r4, addr_r, trans }) => *line == (FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans },
            }),
            Some(MmaLineKind::Sync { d_f4, a_r4, b_r2, c_f4 }) => *line == (FlatPtxLine::Inst {
                inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 },
            }),
            None => true,
        },
{
    match line {
        FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { dst_r4, addr_r, trans } } => {
            Some(MmaLineKind::Load { dst_r4: *dst_r4, addr_r: *addr_r, trans: *trans })
        },
        FlatPtxLine::Inst {
            inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 },
        } => Some(MmaLineKind::Sync { d_f4: *d_f4, a_r4: *a_r4, b_r2: *b_r2, c_f4: *c_f4 }),
        _ => None,
    }
}

} // verus!
