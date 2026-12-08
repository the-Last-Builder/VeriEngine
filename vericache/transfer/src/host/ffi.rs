//! Synchronous CPU memory operations. The verified caller establishes the
//! allocation lifetime and checks access permissions before each call.
#[cfg(verus_only)]
use super::is_power_of_two_usize;
use super::{CompletedAccess, DmaAllocation, HostAddr, HostBuffer, HostError, HostSlice};
use crate::context::DmaKeepAlive;
#[cfg(verus_only)]
use crate::domain::{
    copy_access, copy_effect, havoc_effect, read_access, read_bytes_effect, reclaim_slab_access,
    splice_bytes, write_access,
};
use crate::memory::HostDmaSlice;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::any::Any;
use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use vstd::prelude::*;

struct RawHostMemory {
    ptr: *mut u8,
    len: usize,
    align: usize,
    owned: bool,
    keep_alive: Option<Arc<dyn Any + Send + Sync>>,
}

// SAFETY: `RawHostMemory` owns an exclusive heap allocation (`owned == true`) or
// retains an `Arc<dyn Any + Send + Sync>` owner for an external slab. Moving the
// handle across threads does not dereference the underlying memory, and all byte
// accesses remain gated by linear slot capabilities.
unsafe impl Send for RawHostMemory {}

// SAFETY: Sharing `&RawHostMemory` across threads only exposes immutable range
// metadata and `Arc` reference counts; concurrent mutation is prevented by linear
// slot permissions.
unsafe impl Sync for RawHostMemory {}

impl Drop for RawHostMemory {
    fn drop(&mut self) {
        if self.owned && self.len > 0 && !self.ptr.is_null() {
            if let Ok(layout) = Layout::from_size_align(self.len, self.align) {
                // SAFETY: `self.ptr` was allocated with `alloc_zeroed(layout)` when
                // `self.owned` is true and has not been deallocated elsewhere.
                unsafe {
                    dealloc(self.ptr, layout);
                }
            }
        }
        self.ptr = ptr::null_mut();
        self.len = 0;
        // `self.keep_alive` drops after any deallocation completes.
    }
}

impl fmt::Debug for ExternalHostSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalHostSlab")
            .field("base_ptr", &self.base_ptr)
            .field("byte_len", &self.byte_len)
            .field("alignment", &self.alignment)
            .finish()
    }
}

verus! {

#[verifier::external_body]
pub(super) struct RawHostGuard(Arc<RawHostMemory>);

/// Soundly adopted external Host DRAM slab (e.g., NUMA `mbind`, `MAP_HUGETLB`, POSIX SHM, CXL).
#[verifier::external_body]
pub struct ExternalHostSlab {
    base_ptr: HostAddr,
    byte_len: usize,
    alignment: usize,
    keep_alive: Arc<dyn Any + Send + Sync>,
}

impl ExternalHostSlab {
    pub uninterp spec fn base_addr_spec(&self) -> usize;

    pub uninterp spec fn byte_len_spec(&self) -> usize;

    pub uninterp spec fn alignment_spec(&self) -> usize;

    pub closed spec fn well_formed(&self) -> bool {
        &&& self.base_addr_spec() != 0
        &&& self.byte_len_spec() > 0
        &&& is_power_of_two_usize(self.alignment_spec())
        &&& self.base_addr_spec() % self.alignment_spec() == 0
        &&& self.byte_len_spec() % self.alignment_spec() == 0
        &&& self.base_addr_spec() + self.byte_len_spec() <= usize::MAX
    }

    #[verifier::external_body]
    pub fn base_ptr(&self) -> (r: HostAddr)
        ensures
            r.addr_spec() == self.base_addr_spec(),
            self.well_formed() ==> r.addr_spec() != 0,
    {
        self.base_ptr
    }

    #[verifier::external_body]
    pub fn byte_len(&self) -> (r: usize)
        ensures
            r == self.byte_len_spec(),
    {
        self.byte_len
    }

    #[verifier::external_body]
    pub fn alignment(&self) -> (r: usize)
        ensures
            r == self.alignment_spec(),
    {
        self.alignment
    }
}

/// Coverage: success yields a distinct live block, with every byte initialized.
/// An empty allocation has a non-null sentinel and needs no deallocation.
#[verifier::external_body]
pub(super) fn raw_alloc_aligned(len: usize, align: usize) -> (result: Option<
    (DmaAllocation, RawHostGuard),
>)
    requires
        is_power_of_two_usize(align),
    ensures
        result matches Some((a, _)) ==> a.well_formed() && a.total_len() == len && a.address()
            % align == 0 && a.device_spec().is_none(),
{
    let ptr = if len == 0 {
        align as *mut u8
    } else {
        let layout = Layout::from_size_align(len, align).ok()?;
        NonNull::new(unsafe { alloc_zeroed(layout) })?.as_ptr()
    };
    let mem = Arc::new(RawHostMemory { ptr, len, align, owned: true, keep_alive: None });
    let keep_alive = DmaKeepAlive::from_arc(Arc::clone(&mem) as Arc<dyn Any + Send + Sync>);
    let alloc = unsafe {
        DmaAllocation::from_live_allocation_with_keep_alive(ptr, len, None, Some(keep_alive))
    };
    Some((alloc, RawHostGuard(mem)))
}

/// Adopt an external host slab covering `total_len <= slab.byte_len()` bytes.
#[verifier::external_body]
pub(super) fn raw_adopt_external(slab: ExternalHostSlab, total_len: usize) -> (result: Result<
    (DmaAllocation, RawHostGuard),
    HostError,
>)
    requires
        slab.well_formed(),
        total_len > 0,
        total_len <= slab.byte_len_spec(),
    ensures
        result matches Ok((a, _)) ==> a.well_formed() && a.total_len() == total_len && a.address()
            == slab.base_addr_spec() && a.address() % slab.alignment_spec() == 0
            && a.device_spec().is_none(),
{
    let addr = slab.base_ptr.get();
    if total_len == 0 || total_len > slab.byte_len || addr.checked_add(total_len).is_none() {
        return Err(HostError::INVALID_VALUE);
    }
    let ptr = ptr::without_provenance_mut::<u8>(addr);
    let mem = Arc::new(
        RawHostMemory {
            ptr,
            len: total_len,
            align: slab.alignment,
            owned: false,
            keep_alive: Some(slab.keep_alive),
        },
    );
    let keep_alive = DmaKeepAlive::from_arc(Arc::clone(&mem) as Arc<dyn Any + Send + Sync>);
    let alloc = unsafe {
        DmaAllocation::from_live_allocation_with_keep_alive(ptr, total_len, None, Some(keep_alive))
    };
    Ok((alloc, RawHostGuard(mem)))
}

/// Extend a `HostSlice` lifetime to `'static` when backed by an `Arc<RawHostMemory>`.
#[verifier::external_body]
pub(super) fn raw_slice_static<'a>(slice: HostSlice<'a>) -> (r: HostSlice<'static>)
    requires
        slice.well_formed(),
    ensures
        r.well_formed(),
        r.slot_ref() == slice.slot_ref(),
        r.address() == slice.address(),
        r.instance_id() == slice.instance_id(),
{
    // SAFETY: `HostBuffer` always stores `Arc<RawHostMemory>` inside `slice`'s
    // `RawDmaHandle::keep_alive`, so the backing allocation remains live for `'static`.
    unsafe { std::mem::transmute::<HostSlice<'a>, HostSlice<'static>>(slice) }
}

/// Coverage and observation: reclaim the caller's handle to the allocation.
/// Owned allocations free once the last `Arc<RawHostMemory>` drops; external
/// allocations never call `dealloc` and release `keep_alive` on last drop.
#[verifier::external_body]
pub(super) fn raw_free(buf: HostBuffer) -> (result: Tracked<CompletedAccess>)
    requires
        buf.well_formed(),
    ensures
        result@.access() == reclaim_slab_access(buf.node(), buf.space(), buf.num_slots() as nat),
        result@.effect() == havoc_effect(),
{
    let ghost node = buf.node();
    let ghost space = buf.space();
    let ghost count = buf.num_slots() as nat;
    drop(buf);
    unsafe {
        CompletedAccess::from_completed_access(
            Ghost(reclaim_slab_access(node, space, count)),
            Ghost(havoc_effect()),
        )
    }
}

/// Coverage, behavior, observation: move exactly `len` bytes, synchronously.
/// memmove semantics also handle copies between overlapping subregions.
#[verifier::external_body]
pub(super) fn raw_copy(dst: &HostSlice, src: &HostSlice) -> (result: Tracked<CompletedAccess>)
    requires
        src.well_formed(),
        dst.well_formed(),
        src.slot_ref().sub_len == dst.slot_ref().sub_len,
    ensures
        result@.access() == copy_access(src.slot_ref(), dst.slot_ref()),
        result@.effect() == copy_effect(src.slot_ref(), dst.slot_ref()),
{
    let (src_ptr, len) = src.dma_raw_parts();
    let (dst_ptr, _) = dst.dma_raw_parts();
    unsafe {
        ptr::copy(src_ptr, dst_ptr, len);
    }
    unsafe {
        CompletedAccess::from_completed_access(
            Ghost(copy_access(src.slot_ref(), dst.slot_ref())),
            Ghost(copy_effect(src.slot_ref(), dst.slot_ref())),
        )
    }
}

/// On return the destination range contains the concrete input bytes.
#[verifier::external_body]
pub(super) fn raw_write(dst: &HostSlice, data: &[u8]) -> (result: Tracked<CompletedAccess>)
    requires
        dst.well_formed(),
        data@.len() == dst.slot_ref().sub_len,
    ensures
        result@.access() == write_access(dst.slot_ref()),
        result@.effect() == splice_bytes(dst.slot_ref(), data@),
{
    let (ptr, len) = dst.dma_raw_parts();
    unsafe {
        ptr::copy_nonoverlapping(data.as_ptr(), ptr, len);
    }
    unsafe {
        CompletedAccess::from_completed_access(
            Ghost(write_access(dst.slot_ref())),
            Ghost(splice_bytes(dst.slot_ref(), data@)),
        )
    }
}

/// Observe the bytes of a completed external write while the caller owns the
/// destination exclusively. The caller drains DMA before this observation.
#[inline]
#[verifier::external_body]
pub(super) fn raw_observe_write(dst: &HostSlice) -> (result: (
    Tracked<CompletedAccess>,
    Ghost<Seq<u8>>,
))
    requires
        dst.well_formed(),
        dst.slot_ref().loc.space is HostAlloc,
    ensures
        result.0@.access() == write_access(dst.slot_ref()),
        result.0@.effect() == splice_bytes(dst.slot_ref(), result.1@),
        result.1@.len() == dst.slot_ref().sub_len,
{
    // A temporary slice view supplies the observed bytes in the erased proof.
    let (ptr, len) = dst.dma_raw_parts();
    let _bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    (
        unsafe {
            CompletedAccess::from_completed_access(
                Ghost(write_access(dst.slot_ref())),
                Ghost(splice_bytes(dst.slot_ref(), _bytes@)),
            )
        },
        Ghost(_bytes@),
    )
}

/// On return the output contains the bytes present in the source range.
#[verifier::external_body]
pub(super) fn raw_read(src: &HostSlice, out: &mut [u8]) -> (result: Tracked<CompletedAccess>)
    requires
        src.well_formed(),
        old(out)@.len() == src.slot_ref().sub_len,
    ensures
        final(out)@.len() == old(out)@.len(),
        result@.access() == read_access(src.slot_ref()),
        result@.effect() == read_bytes_effect(src.slot_ref(), final(out)@),
{
    let (ptr, len) = src.dma_raw_parts();
    unsafe {
        ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len);
    }
    unsafe {
        CompletedAccess::from_completed_access(
            Ghost(read_access(src.slot_ref())),
            Ghost(read_bytes_effect(src.slot_ref(), out@)),
        )
    }
}

} // verus!
impl Clone for ExternalHostSlab {
    fn clone(&self) -> Self {
        Self {
            base_ptr: self.base_ptr,
            byte_len: self.byte_len,
            alignment: self.alignment,
            keep_alive: Arc::clone(&self.keep_alive),
        }
    }
}

impl ExternalHostSlab {
    /// Construct an external host slab from raw pointer parts and an `Arc` keep-alive owner.
    ///
    /// # Safety
    /// `[base_ptr, base_ptr + byte_len)` must be valid, uniquely owned for CPU reads and
    /// writes, aligned to `alignment` (power of two), and remain mapped until `keep_alive` drops.
    pub unsafe fn from_raw_parts(
        base_ptr: HostAddr,
        byte_len: usize,
        alignment: usize,
        keep_alive: Arc<dyn Any + Send + Sync>,
    ) -> Result<Self, HostError> {
        let addr = base_ptr.get();
        if addr == 0 || byte_len == 0 || !alignment.is_power_of_two() {
            return Err(HostError::INVALID_VALUE);
        }
        if addr % alignment != 0 || byte_len % alignment != 0 {
            return Err(HostError::INVALID_VALUE);
        }
        if addr.checked_add(byte_len).is_none() {
            return Err(HostError::INVALID_VALUE);
        }
        Ok(Self {
            base_ptr,
            byte_len,
            alignment,
            keep_alive,
        })
    }

    pub fn keep_alive(&self) -> &Arc<dyn Any + Send + Sync> {
        &self.keep_alive
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DropCounter {
        _backing: Vec<u8>,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn aligned_backing(
        len: usize,
        align: usize,
        drops: Arc<AtomicUsize>,
    ) -> (HostAddr, Arc<DropCounter>) {
        let mut backing = vec![0u8; len + align];
        let base = backing.as_mut_ptr().addr();
        let aligned = (base + align - 1) & !(align - 1);
        let addr = HostAddr::new(aligned).unwrap();
        (
            addr,
            Arc::new(DropCounter {
                _backing: backing,
                drops,
            }),
        )
    }

    #[test]
    fn external_host_slab_validates_inputs() {
        let drops = Arc::new(AtomicUsize::new(0));
        let (addr, ka) = aligned_backing(8192, 4096, drops);
        let ka_any: Arc<dyn Any + Send + Sync> = ka;

        assert_eq!(
            unsafe { ExternalHostSlab::from_raw_parts(addr, 0, 4096, Arc::clone(&ka_any)) }.err(),
            Some(HostError::INVALID_VALUE)
        );
        assert_eq!(
            unsafe { ExternalHostSlab::from_raw_parts(addr, 4096, 0, Arc::clone(&ka_any)) }.err(),
            Some(HostError::INVALID_VALUE)
        );
        assert_eq!(
            unsafe { ExternalHostSlab::from_raw_parts(addr, 4096, 3, Arc::clone(&ka_any)) }.err(),
            Some(HostError::INVALID_VALUE)
        );

        let misaligned = addr.checked_add(1).unwrap();
        assert_eq!(
            unsafe {
                ExternalHostSlab::from_raw_parts(misaligned, 4096, 4096, Arc::clone(&ka_any))
            }
            .err(),
            Some(HostError::INVALID_VALUE)
        );

        let near_max = HostAddr::new(usize::MAX - 4095).unwrap();
        assert_eq!(
            unsafe { ExternalHostSlab::from_raw_parts(near_max, 8192, 1, Arc::clone(&ka_any)) }
                .err(),
            Some(HostError::INVALID_VALUE)
        );

        let slab = unsafe { ExternalHostSlab::from_raw_parts(addr, 8192, 4096, ka_any) }.unwrap();
        assert_eq!(slab.base_ptr(), addr);
        assert_eq!(slab.byte_len(), 8192);
        assert_eq!(slab.alignment(), 4096);
    }

    #[test]
    fn external_host_slab_retains_keep_alive_and_sends_across_threads() {
        fn assert_static_send_sync<T: 'static + Send + Sync>() {}
        assert_static_send_sync::<HostBuffer>();
        assert_static_send_sync::<ExternalHostSlab>();

        let drops = Arc::new(AtomicUsize::new(0));
        let (addr, ka) = aligned_backing(8192, 4096, Arc::clone(&drops));
        let slab = unsafe { ExternalHostSlab::from_raw_parts(addr, 8192, 4096, ka) }.unwrap();

        let mut ctx = HostContext::new(Tracked::assume_new());
        let (buf, _) = HostBuffer::from_external(
            &ctx,
            Tracked::assume_new(),
            Tracked::assume_new(),
            slab,
            2,
            4096,
        )
        .unwrap();

        assert!(!buf.is_owned_val());
        assert_eq!(buf.host_addr(), Some(addr));
        assert_eq!(buf.slot_host_addr(1), addr.checked_add(4096));
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let dma_keep_alive = buf.slot_dma_handle(0);
        let owned_slice: HostSlice<'static> = buf.slot_slice_owned(0);
        assert_eq!(owned_slice.len(), 4096);
        drop(owned_slice);

        // Moving `HostBuffer` across threads frees nothing via `dealloc` and keeps `keep_alive`
        // alive until both `HostBuffer` and cloned `RawDmaHandle` drop.
        let handle = std::thread::spawn(move || {
            let s = buf.slot_slice(0);
            assert_eq!(s.len(), 4096);
            drop(buf);
        });
        handle.join().unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(dma_keep_alive);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let (owned_buf, _) = HostBuffer::alloc_owned_slab(
            &ctx,
            Tracked::assume_new(),
            Tracked::assume_new(),
            2,
            4096,
            4096,
        )
        .unwrap();
        assert!(owned_buf.is_owned_val());
        assert!(owned_buf.host_addr().is_some());
        assert_eq!(owned_buf.slot_slice_owned(1).len(), 4096);
        drop(owned_buf);
        let _ = &mut ctx;
    }
}
