use super::{Def, Kernel, Reg, SharedB8};
use crate::{CmpOp, Error, Reg32, RegF32, Result};

pub(super) fn is_valid_shared_align(align_bytes: u32) -> bool {
    (16..=1024).contains(&align_bytes) && align_bytes.is_power_of_two()
}

/// An aligned byte range inside one lifetime-branded `.extern .shared` arena.
///
/// ```compile_fail
/// use verikernel::{Kernel, SharedSlice};
/// fn foreign<'a, 'b>(k: &mut Kernel<'a>, slice: SharedSlice<'b>) -> verikernel::Result<()> {
///     let r = k.r()?;
///     slice.addr(k, r)?;
///     Ok(())
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SharedSlice<'k> {
    region: SharedB8<'k>,
    offset: u32,
    bytes: u32,
}

impl<'k> SharedSlice<'k> {
    /// Backing `.extern .shared` region owning this slice.
    pub fn region(self) -> SharedB8<'k> {
        self.region
    }

    /// Byte offset of this slice from the start of its backing arena.
    pub fn offset(self) -> u32 {
        self.offset
    }

    /// Size of this slice in bytes.
    pub fn bytes(self) -> u32 {
        self.bytes
    }

    /// Materialize the CTA shared address of this slice in `dst`.
    pub fn addr(self, k: &mut Kernel<'k>, dst: Reg<'k, Reg32>) -> Result<Def<'k, Reg32>> {
        let base = k.smem_base(dst, self.region)?;
        if self.offset == 0 {
            Ok(base)
        } else {
            k.add_u32(dst, base, self.offset)
        }
    }
}

/// Monotonic bump allocator over one lifetime-branded `.extern .shared` arena.
///
/// ```compile_fail
/// use verikernel::{Kernel, SharedArena};
/// fn foreign<'a, 'b>(k: &mut Kernel<'a>, mut arena: SharedArena<'b>) -> verikernel::Result<()> {
///     let slice = arena.alloc(128, 128)?;
///     let r = k.r()?;
///     slice.addr(k, r)?;
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// use verikernel::SharedArena;
/// fn cannot_copy<'a>(arena: SharedArena<'a>) -> (SharedArena<'a>, SharedArena<'a>) {
///     (arena, arena)
/// }
/// ```
#[derive(Debug)]
pub struct SharedArena<'k> {
    region: SharedB8<'k>,
    capacity: u32,
    align: u32,
    cursor: u32,
}

impl<'k> SharedArena<'k> {
    pub(super) fn new(region: SharedB8<'k>, capacity: u32, align: u32) -> Self {
        Self {
            region,
            capacity,
            align,
            cursor: 0,
        }
    }

    /// Underlying `.extern .shared` region handle.
    pub fn region(&self) -> SharedB8<'k> {
        self.region
    }

    /// Total dynamic arena capacity in bytes.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Number of bytes allocated so far from the arena.
    pub fn used(&self) -> u32 {
        self.cursor
    }

    /// Base alignment of the arena in bytes.
    pub fn align(&self) -> u32 {
        self.align
    }

    /// Reserve a disjoint aligned slice inside the dynamic shared arena.
    pub fn alloc(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedSlice<'k>> {
        if bytes == 0 {
            return Err(Error::EmptySharedRegion);
        }
        if !is_valid_shared_align(align_bytes) || align_bytes > self.align {
            return Err(Error::InvalidSharedAlignment(align_bytes));
        }
        let start = self
            .cursor
            .checked_next_multiple_of(align_bytes)
            .ok_or(Error::Capacity)?;
        let end = start
            .checked_add(bytes)
            .filter(|&end| end <= self.capacity)
            .ok_or(Error::Capacity)?;
        self.cursor = end;
        Ok(SharedSlice {
            region: self.region,
            offset: start,
            bytes,
        })
    }
}

/// Multi-slot (`stages >= 2`) producer/consumer `mbarrier` ring with paired
/// `full` and `empty` 8-byte shared arrays and phase parity alternation.
///
/// ```compile_fail
/// use verikernel::{Kernel, MbarrierRing};
/// fn foreign<'a, 'b>(k: &mut Kernel<'a>, ring: MbarrierRing<'b>) -> verikernel::Result<()> {
///     ring.init(k, 1, 128)
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct MbarrierRing<'k> {
    stages: u32,
    full: SharedB8<'k>,
    empty: SharedB8<'k>,
}

impl<'k> MbarrierRing<'k> {
    /// Declare paired `full` and `empty` static `.shared` barrier arrays at
    /// kernel scope for `stages >= 2` pipeline slots.
    pub fn declare(k: &mut Kernel<'k>, stages: u32) -> Result<Self> {
        if stages < 2 {
            return Err(Error::InvalidRingStages(stages));
        }
        let bytes = stages.checked_mul(8).ok_or(Error::Capacity)?;
        k.check_static_shared_pair(bytes, 16)?;
        let full = k.shared_b8(bytes)?;
        let empty = k.shared_b8(bytes)?;
        Ok(Self {
            stages,
            full,
            empty,
        })
    }

    /// Number of pipeline stages in this barrier ring.
    pub fn stages(self) -> u32 {
        self.stages
    }

    /// Static shared array backing the `full` stage barriers.
    pub fn full_region(self) -> SharedB8<'k> {
        self.full
    }

    /// Static shared array backing the `empty` stage barriers.
    pub fn empty_region(self) -> SharedB8<'k> {
        self.empty
    }

    /// Initialize every `full[s]` with `full_arrivals` and `empty[s]` with
    /// `empty_arrivals`, followed by `fence.mbarrier_init.release.cluster`.
    /// Call on an elected leader thread before a CTA `bar_sync`.
    pub fn init(self, k: &mut Kernel<'k>, full_arrivals: u32, empty_arrivals: u32) -> Result<()> {
        if !(1..1 << 20).contains(&full_arrivals) {
            return Err(Error::InvalidArrivalCount(full_arrivals));
        }
        if !(1..1 << 20).contains(&empty_arrivals) {
            return Err(Error::InvalidArrivalCount(empty_arrivals));
        }
        let (full_r, empty_r, addr_r) = (k.r()?, k.r()?, k.r()?);
        let full_base = k.smem_base(full_r, self.full)?;
        let empty_base = k.smem_base(empty_r, self.empty)?;
        for s in 0..self.stages {
            let offset = s * 8;
            if offset == 0 {
                k.mbarrier_init(full_base, full_arrivals)?;
                k.mbarrier_init(empty_base, empty_arrivals)?;
            } else {
                let full_slot = k.add_u32(addr_r, full_base, offset)?;
                k.mbarrier_init(full_slot, full_arrivals)?;
                let empty_slot = k.add_u32(addr_r, empty_base, offset)?;
                k.mbarrier_init(empty_slot, empty_arrivals)?;
            }
        }
        k.fence_mbarrier_init_release_cluster()
    }

    /// Compute `(full[slot], empty[slot])` shared addresses from materialized bases.
    pub fn slot_barriers(
        self,
        k: &mut Kernel<'k>,
        full_base: Def<'k, Reg32>,
        empty_base: Def<'k, Reg32>,
        slot: Def<'k, Reg32>,
    ) -> Result<(Def<'k, Reg32>, Def<'k, Reg32>)> {
        k.word_reg(full_base)?;
        k.word_reg(empty_base)?;
        k.word_reg(slot)?;
        let (f_reg, e_reg) = (k.r()?, k.r()?);
        let off = k.shl_b32(f_reg, slot, 3)?;
        let empty = k.add_u32(e_reg, empty_base, off)?;
        let full = k.add_u32(f_reg, full_base, off)?;
        Ok((full, empty))
    }

    /// Advance `(slot, parity)` in place: increment `slot`, wrapping to `0` and
    /// toggling `parity ^= 1` when `slot + 1 == stages`.
    pub fn advance_slot(
        self,
        k: &mut Kernel<'k>,
        slot: Def<'k, Reg32>,
        parity: Def<'k, Reg32>,
    ) -> Result<(Def<'k, Reg32>, Def<'k, Reg32>)> {
        if slot.reg().id == parity.reg().id {
            return Err(Error::DuplicateDestination);
        }
        k.word_reg(slot)?;
        k.word_reg(parity)?;
        k.check_r_writable(slot.reg())?;
        k.check_r_writable(parity.reg())?;
        let (next_r, flip_r, wrap_p) = (k.r()?, k.r()?, k.pred()?);
        let next = k.add_u32(next_r, slot, 1)?;
        let wrap = k.setp_u32(wrap_p, CmpOp::Eq, next, self.stages)?;
        let flipped = k.xor_b32(flip_r, parity, 1)?;
        let next_parity = k.selp_u32(parity.reg(), flipped, parity, wrap)?;
        let next_slot = k.selp_u32(slot.reg(), 0, next, wrap)?;
        Ok((next_slot, next_parity))
    }

    /// Author a counted producer loop over `[iv, limit)` with increment `step`.
    /// Starts with `(slot = 0, parity = 1)`, waits on `empty[slot]` with the
    /// current parity before invoking `body(k, iv, slot, full[slot], floats)`,
    /// and advances `(slot, parity)` on each backedge.
    pub fn producer_loop<const F: usize>(
        self,
        k: &mut Kernel<'k>,
        iv: Def<'k, Reg32>,
        limit: Def<'k, Reg32>,
        step: u32,
        floats: [Def<'k, RegF32>; F],
        body: impl FnOnce(
            &mut Kernel<'k>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            [Def<'k, RegF32>; F],
        ) -> Result<[Def<'k, RegF32>; F]>,
    ) -> Result<(Def<'k, Reg32>, [Def<'k, RegF32>; F])> {
        self.ring_loop(k, (iv, limit), step, true, floats, body)
    }

    /// Author a counted consumer loop over `[iv, limit)` with increment `step`.
    /// Starts with `(slot = 0, parity = 0)`, waits on `full[slot]` with the
    /// current parity before invoking `body(k, iv, slot, empty[slot], floats)`,
    /// and advances `(slot, parity)` on each backedge. The callback chooses
    /// when to signal `k.mbarrier_arrive(empty_slot)` after its final read.
    pub fn consumer_loop<const F: usize>(
        self,
        k: &mut Kernel<'k>,
        iv: Def<'k, Reg32>,
        limit: Def<'k, Reg32>,
        step: u32,
        floats: [Def<'k, RegF32>; F],
        body: impl FnOnce(
            &mut Kernel<'k>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            [Def<'k, RegF32>; F],
        ) -> Result<[Def<'k, RegF32>; F]>,
    ) -> Result<(Def<'k, Reg32>, [Def<'k, RegF32>; F])> {
        self.ring_loop(k, (iv, limit), step, false, floats, body)
    }

    fn ring_loop<const F: usize>(
        self,
        k: &mut Kernel<'k>,
        (iv, limit): (Def<'k, Reg32>, Def<'k, Reg32>),
        step: u32,
        producer: bool,
        floats: [Def<'k, RegF32>; F],
        body: impl FnOnce(
            &mut Kernel<'k>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            Def<'k, Reg32>,
            [Def<'k, RegF32>; F],
        ) -> Result<[Def<'k, RegF32>; F]>,
    ) -> Result<(Def<'k, Reg32>, [Def<'k, RegF32>; F])> {
        if step == 0 {
            return Err(Error::ZeroStep);
        }
        k.word_reg(iv)?;
        k.word_reg(limit)?;
        if iv.reg().id == limit.reg().id {
            return Err(Error::InvalidLoopState);
        }
        let (full_r, empty_r, slot_r, parity_r) = (k.r()?, k.r()?, k.r()?, k.r()?);
        let full_base = k.smem_base(full_r, self.full)?;
        let empty_base = k.smem_base(empty_r, self.empty)?;
        let slot0 = k.mov_u32(slot_r, 0)?;
        let parity0 = k.mov_u32(parity_r, u32::from(producer))?;
        let (exit_iv, ([_, _], exit_floats)) = k.while_lt_u32(
            iv,
            limit,
            step,
            ([slot0, parity0], floats),
            |k, iv, ([slot, parity], floats)| {
                let (full_addr, empty_addr) = self.slot_barriers(k, full_base, empty_base, slot)?;
                let wait_p = k.pred()?;
                let (wait_target, signal_target) = if producer {
                    (empty_addr, full_addr)
                } else {
                    (full_addr, empty_addr)
                };
                k.mbarrier_wait_parity(wait_p, wait_target, parity)?;
                let floats = body(k, iv, slot, signal_target, floats)?;
                let (slot, parity) = self.advance_slot(k, slot, parity)?;
                Ok(([slot, parity], floats))
            },
        )?;
        Ok((exit_iv, exit_floats))
    }
}
