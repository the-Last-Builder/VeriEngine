//! Register routing for one typed SS or RS instruction, not execution. `decode`
//! checks the selected CTA-local group and borrows the ordered operands once.
//! `cell(thread, slot)` gives D and the optional old accumulator; for each
//! k in 0..16, `a_source(cell.row, k)` selects the RS word and half. Shared
//! addresses, uniformity, participation, state binding and completion are separate.
use crate::profile::target_supports_wgmma;
use verikernel_format::emit;
use verikernel_model::fragments::warpgroup as layout;
use verikernel_model::ir::*;
use verikernel_model::launch::{CoreLaunch, TargetArch};
use verikernel_model::{hardware, machine};
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// `tid` is CTA-linear, while `thread` in the coordinate maps is group-local.
#[derive(PartialEq, Eq, Debug)]
pub struct Cell {
    pub tid: usize,
    pub row: usize,
    pub col: usize,
    pub d: RegF32,
    pub c: Option<RegF32>,
}

#[derive(PartialEq, Eq, Debug)]
pub struct Source {
    pub tid: usize,
    pub thread: usize,
    pub slot: usize,
    pub half: usize,
    pub reg: Reg32,
}

pub struct Fragments<'a> {
    first: u16,
    d: &'a [RegF32],
    a: Option<&'a [Reg32; 4]>,
    scale_d: bool,
}

/// Shape is the PTX encoding domain, not a claim that a whole-program
/// checker supports every emittable width. In particular N=24 is legal here.
pub open spec fn valid(p: &KernelProgram, l: &CoreLaunch, group: u32, inst: &KernelInst) -> bool {
    &&& l.target_arch == TargetArch::Sm90a
    &&& layout::group_fits(l, group as int)
    &&& machine::spec_inst_regs_and_arch_ok(*inst, p, hardware::spec_hw_profile(l.target_arch))
    &&& emit::spec_inst_emittable(*l, *inst)
    &&& match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. }
        | KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, .. } => d_regs@.no_duplicates(),
        _ => false,
    }
}

// Widen before multiplying, including for malformed launches. Even three
// maximal u32 dimensions fit in u128, and the accepted CTA has at most 1024 threads.
fn group_base(l: &CoreLaunch, group: u32) -> (out: Option<u16>)
    ensures
        out is Some <==> l.target_arch == TargetArch::Sm90a && layout::group_fits(l, group as int),
        out is Some ==> out->Some_0 == 128 * group,
{
    if !target_supports_wgmma(l.target_arch) {
        return None;
    }
    let x = l.block[0] as u128;
    let y = l.block[1] as u128;
    let z = l.block[2] as u128;
    proof {
        lemma_mul_inequality(x as int, u32::MAX as int, y as int);
        lemma_mul_inequality(x * y, u64::MAX as int, z as int);
    }
    let threads = x * y * z;
    let base = 128 * group as u128;
    if threads > 1024 || base + 128 > threads {
        return None;
    }
    Some(base as u16)
}

// At most 128 IDs, irrespective of the declared virtual bank size. Check
// distinctness once without allocating storage proportional to an untrusted ID.
fn destinations(p: &KernelProgram, n: u32, d: &[RegF32]) -> (ok: bool)
    ensures
        ok == (spec_wgmma_bf16_shape(n, d@.len()) && machine::spec_f_slice_ok(d@, p)
            && d@.no_duplicates()),
{
    if !emit::wgmma_bf16_shape(n, d.len()) {
        return false;
    }
    let mut i = 0usize;
    while i < d.len()
        invariant
            i <= d.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] d[j]).id < p.reg_f_count,
            forall|j: int, k: int| 0 <= j < k < i ==> d[j] != d[k],
        decreases d.len() - i,
    {
        if d[i].id >= p.reg_f_count {
            return false;
        }
        let mut j = 0usize;
        while j < i
            invariant
                j <= i < d.len(),
                forall|k: int| 0 <= k < j ==> #[trigger] d[k] != d[i as int],
            decreases i - j,
        {
            if d[j].id == d[i].id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

pub fn decode<'a>(p: &KernelProgram, l: &CoreLaunch, group: u32, inst: &'a KernelInst) -> (out:
    Option<Fragments<'a>>)
    ensures
        out is Some <==> valid(p, l, group, inst),
        out is Some ==> {
            let f = out->Some_0;
            &&& forall|t: int|
                0 <= t < 128 ==> {
                    let tid = #[trigger] f.tid(t);
                    &&& tid == 128 * group + t
                    &&& tid < l.block[0] as int * l.block[1] as int * l.block[2] as int
                    &&& tid / 128 == group && tid % 128 == t
                    &&& tid / 32 == 4 * group + t / 32 && tid % 32 == t % 32
                }
            &&& spec_wgmma_bf16_width(f.width())
            &&& f.destinations().no_duplicates() && machine::spec_f_slice_ok(f.destinations(), p)
            &&& f.sources() is Some ==> machine::spec_r_slice_ok(f.sources()->Some_0, p)
            &&& match inst {
                KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, n_dim, scale_d, .. } => {
                    &&& f.width() == *n_dim
                    &&& f.destinations() == d_regs@ && f.sources() is None
                    &&& f.accumulates() == *scale_d
                },
                KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, n_dim, scale_d, .. } => {
                    &&& f.width() == *n_dim
                    &&& f.destinations() == d_regs@ && f.sources() == Some(a_r4@)
                    &&& f.accumulates() == *scale_d
                },
                _ => false,
            }
        },
{
    let first = group_base(l, group)?;
    let (d, a, n, scale_d) = match inst {
        KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, desc_a, desc_b, n_dim, scale_d, .. } => {
            if desc_a.id >= p.reg_rd_count || desc_b.id >= p.reg_rd_count {
                return None;
            }
            (d_regs.as_slice(), None, *n_dim, *scale_d)
        },
        KernelInst::WgmmaMmaAsyncRsBf16 { d_regs, a_r4, desc_b, n_dim, scale_d, .. } => {
            if desc_b.id >= p.reg_rd_count || a_r4[0].id >= p.reg_r_count || a_r4[1].id
                >= p.reg_r_count || a_r4[2].id >= p.reg_r_count || a_r4[3].id >= p.reg_r_count {
                return None;
            }
            (d_regs.as_slice(), Some(a_r4), *n_dim, *scale_d)
        },
        _ => return None,
    };
    if !destinations(p, n, d) {
        return None;
    }
    let f = Fragments { first, d, a, scale_d };
    assert forall|t: int| 0 <= t < 128 implies {
        let tid = #[trigger] f.tid(t);
        &&& tid == 128 * group + t
        &&& tid < l.block[0] as int * l.block[1] as int * l.block[2] as int
        &&& tid / 128 == group && tid % 128 == t
        &&& tid / 32 == 4 * group + t / 32 && tid % 32 == t % 32
    } by {
        crate::model_proofs::fragments::warpgroup::lemma_group_thread(l, group as int, t);
    }
    Some(f)
}

// Restrict the full inverse pair to a narrower tile, without unfolding
// the lane arithmetic again to compare the two boundaries.
proof fn lemma_d_width(n: int, row: int, col: int)
    requires
        0 <= row < 64,
        0 <= col < 256,
    ensures
        ({
            let (thread, slot) = layout::d_slot(row, col);
            &&& 0 <= thread < 128 && 0 <= slot < 128
            &&& layout::d_coord(thread, slot) == (row, col)
            &&& spec_wgmma_bf16_width(n) ==> (col < n <==> slot < n / 2)
        }),
{
    hide(layout::d_coord);
    hide(layout::d_slot);
    crate::model_proofs::fragments::warpgroup::lemma_d_slot(256, row, col);
    let (thread, slot) = layout::d_slot(row, col);
    if spec_wgmma_bf16_width(n) {
        if col < n {
            crate::model_proofs::fragments::warpgroup::lemma_d_slot(n, row, col);
        } else if slot < n / 2 {
            crate::model_proofs::fragments::warpgroup::lemma_d_coord(n, thread, slot);
        }
    }
}

impl<'a> Fragments<'a> {
    pub closed spec fn tid(&self, thread: int) -> int {
        self.first as int + thread
    }

    pub closed spec fn destinations(&self) -> Seq<RegF32> {
        self.d@
    }

    pub open spec fn width(&self) -> int {
        2 * self.destinations().len() as int
    }

    pub closed spec fn sources(&self) -> Option<Seq<Reg32>> {
        match self.a {
            Some(a) => Some(a@),
            None => None,
        }
    }

    pub closed spec fn accumulates(&self) -> bool {
        self.scale_d
    }

    /// Borrow the original operand order for staged register writeback.
    pub(in crate::scalar) fn d_regs(&self) -> (out: &'a [RegF32])
        ensures
            out@ == self.destinations(),
    {
        self.d
    }

    /// D slots per thread and whether A comes from registers.
    pub(in crate::scalar) fn layout(&self) -> (out: (usize, bool))
        ensures
            out.0 == self.destinations().len(),
            out.1 == (self.sources() is Some),
            out.1 ==> self.sources()->Some_0.len() == 4,
    {
        (self.d.len(), self.a.is_some())
    }

    pub fn cell(&self, thread: usize, slot: usize) -> (out: Option<Cell>)
        ensures
            out is Some <==> thread < 128 && slot < 128 && slot < self.destinations().len(),
            out is Some ==> {
                let c = out->Some_0;
                &&& c.tid == self.tid(thread as int)
                &&& c.row < 64 && c.col < 256
                &&& spec_wgmma_bf16_width(self.width()) ==> c.col < self.width()
                &&& (c.row as int, c.col as int) == layout::d_coord(thread as int, slot as int)
                &&& layout::d_slot(c.row as int, c.col as int) == (thread as int, slot as int)
                &&& c.d == self.destinations()[slot as int]
                &&& c.c == (if self.accumulates() {
                    Some(c.d)
                } else {
                    None
                })
            },
    {
        if thread >= 128 || slot >= 128 || slot >= self.d.len() {
            return None;
        }
        proof {
            crate::model_proofs::fragments::warpgroup::lemma_d_coord(
                256,
                thread as int,
                slot as int,
            );
            if spec_wgmma_bf16_width(self.width()) {
                crate::model_proofs::fragments::warpgroup::lemma_d_coord(
                    self.width(),
                    thread as int,
                    slot as int,
                );
            }
        }
        let row = 16 * (thread / 32) + (thread % 32) / 4 + 8 * ((slot % 4) / 2);
        let col = 8 * (slot / 4) + 2 * (thread % 4) + slot % 2;
        let d = self.d[slot];
        let c = if self.scale_d {
            Some(d)
        } else {
            None
        };
        Some(Cell { tid: self.first as usize + thread, row, col, d, c })
    }

    /// Inverse of `cell`: (group-local thread, ordered D position).
    pub fn d_slot(&self, row: usize, col: usize) -> (out: Option<(usize, usize)>)
        ensures
            spec_wgmma_bf16_width(self.width()) ==> (out is Some <==> row < 64 && col
                < self.width()),
            out is Some ==> {
                let (thread, slot) = out->Some_0;
                &&& thread < 128 && slot < self.destinations().len()
                &&& (thread as int, slot as int) == layout::d_slot(row as int, col as int)
                &&& layout::d_coord(thread as int, slot as int) == (row as int, col as int)
            },
    {
        if row >= 64 || col >= 256 {
            return None;
        }
        let thread = 32 * (row / 16) + 4 * (row % 8) + (col % 8) / 2;
        let slot = 4 * (col / 8) + 2 * ((row % 16) / 8) + col % 2;
        proof {
            assert((thread as int, slot as int) == layout::d_slot(row as int, col as int));
            lemma_d_width(self.width(), row as int, col as int);
        }
        if slot >= self.d.len() {
            return None;
        }
        Some((thread, slot))
    }

    /// SS has no A register. For RS the source can be a different lane from D.
    pub fn a_source(&self, row: usize, k: usize) -> (out: Option<Source>)
        ensures
            out is Some <==> self.sources() is Some && row < 64 && k < 16,
            out is Some ==> {
                let a = out->Some_0;
                &&& a.thread < 128 && a.slot < 4 && a.half == k % 2
                &&& a.tid == self.tid(a.thread as int)
                &&& (a.thread as int, a.slot as int, a.half as int) == layout::a_slot(
                    row as int,
                    k as int,
                )
                &&& layout::a_coord(a.thread as int, a.slot as int, a.half as int) == (
                    row as int,
                    k as int,
                )
                &&& a.reg == self.sources()->Some_0[a.slot as int]
            },
    {
        let a = self.a?;
        if row >= 64 || k >= 16 {
            return None;
        }
        proof {
            crate::model_proofs::fragments::warpgroup::lemma_a_slot(row as int, k as int);
        }
        let thread = 32 * (row / 16) + 4 * (row % 8) + (k % 8) / 2;
        let slot = (row % 16) / 8 + 2 * (k / 8);
        Some(Source { tid: self.first as usize + thread, thread, slot, half: k % 2, reg: a[slot] })
    }
}

/// Inverse RS layout, independent of the selected register IDs.
pub fn a_coord(thread: usize, slot: usize, half: usize) -> (out: Option<(usize, usize)>)
    ensures
        out is Some <==> thread < 128 && slot < 4 && half < 2,
        out is Some ==> {
            let (row, k) = out->Some_0;
            &&& row < 64 && k < 16 && k % 2 == half
            &&& (row as int, k as int) == layout::a_coord(thread as int, slot as int, half as int)
            &&& layout::a_slot(row as int, k as int) == (thread as int, slot as int, half as int)
        },
{
    if thread >= 128 || slot >= 4 || half >= 2 {
        return None;
    }
    proof {
        crate::model_proofs::fragments::warpgroup::lemma_a_coord(
            thread as int,
            slot as int,
            half as int,
        );
    }
    let row = 16 * (thread / 32) + (thread % 32) / 4 + 8 * (slot % 2);
    let k = 2 * (thread % 4) + half + 8 * (slot / 2);
    Some((row, k))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::launch::DimExpr;

    fn launch() -> CoreLaunch {
        CoreLaunch {
            entry_name: b"tile".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [32, 4, 4],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }

    fn program() -> KernelProgram {
        KernelProgram {
            reg_p_count: 0,
            reg_h_count: 0,
            reg_r_count: 16,
            reg_rd_count: 2,
            reg_f_count: 144,
            body: vec![],
        }
    }

    fn mma(n_dim: u32, count: u32, rs: bool) -> KernelInst {
        let d_regs = (0..count)
            .map(|i| RegF32 {
                id: 9 + (i + 1) % count,
            })
            .collect::<Vec<_>>()
            .into();
        let desc_b = Reg64 { id: 1 };
        if rs {
            KernelInst::WgmmaMmaAsyncRsBf16 {
                n_dim,
                d_regs,
                a_r4: [13, 9, 3, 15].map(|id| Reg32 { id }),
                desc_b,
                scale_d: true,
                trans_b: false,
            }
        } else {
            KernelInst::WgmmaMmaAsyncSsBf16 {
                n_dim,
                d_regs,
                desc_a: Reg64 { id: 0 },
                desc_b,
                scale_d: false,
                trans_a: true,
                trans_b: false,
            }
        }
    }

    #[test]
    fn all_widths_follow_operand_order_and_in_place_accumulation() {
        let (p, l) = (program(), launch());
        for n in (8..=256).step_by(8) {
            for rs in [false, true] {
                let inst = mma(n, n / 2, rs);
                let f = decode(&p, &l, 3, &inst).unwrap();
                let slots = n as usize / 2;
                for thread in 0..128 {
                    for slot in 0..slots {
                        let c = f.cell(thread, slot).unwrap();
                        let row = 16 * (thread / 32) + thread / 4 % 8 + (slot & 2) * 4;
                        let col = 8 * (slot / 4) + (thread & 3) * 2 + (slot & 1);
                        assert_eq!((c.tid, c.row, c.col), (384 + thread, row, col));
                        assert_eq!(c.d.id, 9 + ((slot + 1) % slots) as u32);
                        assert_eq!(c.c, rs.then_some(c.d));
                        assert_eq!(f.d_slot(row, col), Some((thread, slot)));
                    }
                }
                assert_eq!(f.d_slot(63, n as usize - 1), Some((127, slots - 1)));
                assert_eq!(f.d_slot(0, n as usize), None);
                assert_eq!(f.cell(0, slots), None);
                assert_eq!(f.cell(128, 0), None);
                if !rs {
                    assert_eq!(f.a_source(0, 0), None);
                }
            }
        }
    }

    #[test]
    fn rs_sources_cross_lanes_and_packed_boundaries_in_each_warp() {
        let (p, l) = (program(), launch());
        for n in [8, 24, 64, 256] {
            let inst = mma(n, n / 2, true);
            for group in 0..4 {
                let f = decode(&p, &l, group, &inst).unwrap();
                for warp in 0..4 {
                    let lane0 = 32 * warp;
                    let top = f.cell(lane0, 0).unwrap();
                    let end = f.cell(lane0 + 31, n as usize / 2 - 1).unwrap();
                    assert_eq!((top.row, top.col, top.d.id), (16 * warp, 0, 10));
                    assert_eq!(
                        (end.row, end.col, end.d.id),
                        (16 * warp + 15, n as usize - 1, 9)
                    );
                    for (row, k, lane, slot, half, id) in [
                        (top.row, 7, 3, 0, 1, 13),
                        (top.row, 8, 0, 2, 0, 3),
                        (end.row, 7, 31, 1, 1, 9),
                        (end.row, 8, 28, 3, 0, 15),
                        (end.row, 15, 31, 3, 1, 15),
                    ] {
                        let a = f.a_source(row, k).unwrap();
                        assert_eq!(a.tid, 128 * group as usize + lane0 + lane);
                        assert_eq!(
                            (a.thread, a.slot, a.half, a.reg.id),
                            (lane0 + lane, slot, half, id)
                        );
                        assert_eq!(a_coord(a.thread, a.slot, a.half), Some((row, k)));
                    }
                }
                assert_eq!(f.a_source(64, 0), None);
                assert_eq!(f.a_source(0, 16), None);
            }
        }
        assert_eq!(a_coord(128, 0, 0), None);
        assert_eq!(a_coord(0, 4, 0), None);
        assert_eq!(a_coord(0, 0, 2), None);
    }

    #[test]
    fn rejects_wrong_target_incomplete_groups_and_invalid_shapes() {
        let (p, mut l) = (program(), launch());
        for rs in [false, true] {
            for (n, count) in [(0, 0), (7, 3), (12, 6), (264, 132), (8, 3), (8, 5)] {
                assert!(decode(&p, &l, 0, &mma(n, count, rs)).is_none());
            }
        }
        assert!(decode(&p, &l, 0, &KernelInst::WgmmaFence).is_none());
        let inst = mma(8, 4, true);
        assert!(decode(&p, &l, 4, &inst).is_none());
        assert!(decode(&p, &l, u32::MAX, &inst).is_none());
        for arch in [TargetArch::Sm90, TargetArch::Sm120, TargetArch::Sm120a] {
            l.target_arch = arch;
            assert!(decode(&p, &l, 0, &inst).is_none());
        }
        l.target_arch = TargetArch::Sm90a;
        l.block = [255, 1, 1];
        assert!(decode(&p, &l, 0, &inst).is_some());
        assert!(decode(&p, &l, 1, &inst).is_none());
        for block in [[127, 1, 1], [128, 0, 1], [1025, 1, 1], [u32::MAX; 3]] {
            l.block = block;
            assert!(decode(&p, &l, 0, &inst).is_none());
        }
    }

    #[test]
    fn checks_all_banks_and_rejects_only_destination_aliases() {
        let (p, l) = (program(), launch());
        let mut rs = mma(256, 128, true);
        if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = &mut rs {
            a_r4[3] = a_r4[0];
        }
        assert_eq!(
            decode(&p, &l, 0, &rs)
                .unwrap()
                .a_source(63, 15)
                .unwrap()
                .reg
                .id,
            13
        );
        if let KernelInst::WgmmaMmaAsyncRsBf16 { a_r4, .. } = &mut rs {
            a_r4[3].id = p.reg_r_count;
        }
        assert!(decode(&p, &l, 0, &rs).is_none());
        let mut ss = mma(256, 128, false);
        if let KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. } = &mut ss {
            std::sync::Arc::make_mut(d_regs)[127] = d_regs[0];
        }
        assert!(decode(&p, &l, 0, &ss).is_none());
        if let KernelInst::WgmmaMmaAsyncSsBf16 { d_regs, .. } = &mut ss {
            std::sync::Arc::make_mut(d_regs)[127].id = p.reg_f_count;
        }
        assert!(decode(&p, &l, 0, &ss).is_none());
        for rs in [false, true] {
            let mut p = program();
            p.reg_rd_count = 1;
            assert!(decode(&p, &l, 0, &mma(8, 4, rs)).is_none());
        }
    }
}
