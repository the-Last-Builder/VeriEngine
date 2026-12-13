//! Page-aligned host DRAM slabs, external host memory adoption, and row-gather copies.
use super::bootstrap_ffi::DmaKeepAlive;
use super::DriverError;
use std::any::Any;
use std::ffi::c_void;
use std::fmt;
use std::num::NonZeroUsize;
use std::ptr;
use std::sync::Arc;
use vstd::prelude::*;

struct RawHostSlab {
    ptr: *mut u8,
    byte_len: usize,
    alignment: usize,
    owned: bool,
    read_only: bool,
    keep_alive: Option<DmaKeepAlive>,
}

// SAFETY: `RawHostSlab` owns a `posix_memalign` allocation or retains a `DmaKeepAlive` owner;
// moving handles across threads never dereferences backing bytes without capability checks.
unsafe impl Send for RawHostSlab {}
// SAFETY: `&RawHostSlab` exposes immutable metadata and `Arc` ref-counts; access is caller-synchronized.
unsafe impl Sync for RawHostSlab {}

impl Drop for RawHostSlab {
    fn drop(&mut self) {
        if self.owned && !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `posix_memalign` and is freed once on final `Arc` drop.
            unsafe { libc::free(self.ptr.cast::<c_void>()) };
        }
        self.ptr = ptr::null_mut();
        self.byte_len = 0;
    }
}

impl Clone for HostSlab {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Clone for ExternalHostSlab {
    fn clone(&self) -> Self {
        Self {
            base_ptr: self.base_ptr,
            byte_len: self.byte_len,
            alignment: self.alignment,
            read_only: self.read_only,
            keep_alive: self.keep_alive.clone(),
        }
    }
}

impl fmt::Debug for ExternalHostSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalHostSlab")
            .field("base_ptr", &self.base_ptr)
            .field("byte_len", &self.byte_len)
            .field("alignment", &self.alignment)
            .field("read_only", &self.read_only)
            .finish()
    }
}

impl fmt::Debug for HostSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostSlab")
            .field("base_addr", &self.inner.ptr.addr())
            .field("byte_len", &self.inner.byte_len)
            .field("alignment", &self.inner.alignment)
            .field("owned", &self.inner.owned)
            .field("read_only", &self.inner.read_only)
            .finish()
    }
}

impl ExternalHostSlab {
    /// Adopt an externally managed host buffer while pinning its lifetime via `keep_alive`.
    ///
    /// # Safety
    /// `[base_ptr, base_ptr + byte_len)` must remain mapped and valid for CPU reads (and writes
    /// when `read_only == false`) until `keep_alive` drops, and be aligned to `alignment`.
    pub unsafe fn from_raw_parts(
        base_ptr: HostAddr,
        byte_len: usize,
        alignment: usize,
        read_only: bool,
        keep_alive: DmaKeepAlive,
    ) -> Result<Self, DriverError> {
        let addr = base_ptr.get();
        if byte_len == 0
            || !alignment.is_power_of_two()
            || !addr.is_multiple_of(alignment)
            || !byte_len.is_multiple_of(alignment)
            || addr.checked_add(byte_len).is_none()
        {
            return Err(DriverError::InvalidArgument);
        }
        Ok(Self {
            base_ptr,
            byte_len,
            alignment,
            read_only,
            keep_alive,
        })
    }

    pub fn keep_alive(&self) -> &DmaKeepAlive {
        &self.keep_alive
    }
}

/// Copy `len` bytes between possibly overlapping host memory ranges.
///
/// # Safety
/// `[src, src + len)` must be valid for reads and `[dst, dst + len)` valid for writes.
pub unsafe fn memcpy_host(dst: *mut u8, src: *const u8, len: usize) -> Result<(), DriverError> {
    if len == 0 {
        return Ok(());
    }
    if dst.is_null()
        || src.is_null()
        || dst.addr().checked_add(len).is_none()
        || src.addr().checked_add(len).is_none()
    {
        return Err(DriverError::InvalidArgument);
    }
    // SAFETY: Caller guarantees both live ranges cover `len` bytes; `ptr::copy` supports overlap.
    unsafe { ptr::copy(src, dst, len) };
    Ok(())
}

/// Gather scattered fixed-size rows from `src_base` into contiguous packed rows at `dst_base`.
///
/// Coalesces consecutive row runs into single `memcpy` calls. Returns total bytes written.
///
/// # Safety
/// - `[src_base, src_base + num_rows * row_bytes)` must be readable for the call duration.
/// - `[dst_base, dst_base + row_ids.len() * row_bytes)` must be writable and disjoint from `src_base`.
pub unsafe fn gather_rows_host(
    src_base: *const u8,
    row_bytes: usize,
    num_rows: usize,
    row_ids: &[u32],
    dst_base: *mut u8,
) -> Result<usize, DriverError> {
    if row_bytes == 0 || num_rows == 0 {
        return Err(DriverError::InvalidArgument);
    }
    let src_total = num_rows
        .checked_mul(row_bytes)
        .ok_or(DriverError::InvalidArgument)?;
    let dst_total = row_ids
        .len()
        .checked_mul(row_bytes)
        .ok_or(DriverError::InvalidArgument)?;
    if row_ids.is_empty() {
        return Ok(0);
    }
    if src_base.is_null()
        || dst_base.is_null()
        || src_base.addr().checked_add(src_total).is_none()
        || dst_base.addr().checked_add(dst_total).is_none()
    {
        return Err(DriverError::InvalidArgument);
    }
    for &id in row_ids {
        if (id as usize) >= num_rows {
            return Err(DriverError::InvalidArgument);
        }
    }
    let mut i = 0usize;
    while i < row_ids.len() {
        let start_row = row_ids[i] as usize;
        let mut run = 1usize;
        while i + run < row_ids.len() && (row_ids[i + run] as usize) == start_row + run {
            run += 1;
        }
        // SAFETY: All `row_ids < num_rows`, total ranges checked above, and `src`/`dst` are disjoint.
        unsafe {
            ptr::copy_nonoverlapping(
                src_base.add(start_row * row_bytes),
                dst_base.add(i * row_bytes),
                run * row_bytes,
            );
        }
        i += run;
    }
    Ok(dst_total)
}

verus! {

/// Standard 4 KiB page alignment required for direct I/O and DMA slabs.
pub const HOST_PAGE_ALIGN: usize = 4096;

/// Guaranteed non-zero host virtual address for DMA-capable buffers.
#[verifier::external_body]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostAddr(NonZeroUsize);

impl HostAddr {
    pub uninterp spec fn addr_spec(self) -> usize;

    #[verifier::external_body]
    pub const fn new(raw: usize) -> (r: Option<Self>)
        ensures
            raw == 0 <==> r is None,
            r matches Some(a) ==> a.addr_spec() == raw && a.addr_spec() != 0,
    {
        match NonZeroUsize::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[verifier::external_body]
    pub const fn from_non_zero(raw: NonZeroUsize) -> (r: Self)
        ensures
            r.addr_spec() == raw.get() && r.addr_spec() != 0,
    {
        Self(raw)
    }

    #[verifier::external_body]
    pub const fn get(self) -> (r: usize)
        ensures
            r == self.addr_spec() && r != 0,
    {
        self.0.get()
    }

    #[verifier::external_body]
    pub const fn checked_add(self, bytes: usize) -> (r: Option<Self>)
        ensures
            r matches Some(a) ==> a.addr_spec() == self.addr_spec() + bytes && a.addr_spec() != 0,
            r is None <==> self.addr_spec() + bytes > usize::MAX,
    {
        match self.0.get().checked_add(bytes) {
            Some(v) => Self::new(v),
            None => None,
        }
    }
}

/// Externally owned host DRAM slab (e.g., NUMA `mbind`, `mmap`, hugepages, or read-only tables).
#[verifier::external_body]
pub struct ExternalHostSlab {
    base_ptr: HostAddr,
    byte_len: usize,
    alignment: usize,
    read_only: bool,
    keep_alive: DmaKeepAlive,
}

impl ExternalHostSlab {
    pub uninterp spec fn base_addr_spec(&self) -> usize;

    pub uninterp spec fn byte_len_spec(&self) -> usize;

    pub uninterp spec fn alignment_spec(&self) -> usize;

    pub uninterp spec fn read_only_spec(&self) -> bool;

    #[verifier::external_body]
    pub fn base_ptr(&self) -> (r: HostAddr)
        ensures
            r.addr_spec() == self.base_addr_spec(),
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

    #[verifier::external_body]
    pub fn is_read_only(&self) -> (r: bool)
        ensures
            r == self.read_only_spec(),
    {
        self.read_only
    }
}

/// Page-aligned owned or adopted host DRAM slab with reference-counted DMA keep-alive.
#[verifier::external_body]
pub struct HostSlab {
    inner: Arc<RawHostSlab>,
}

impl HostSlab {
    pub uninterp spec fn base_addr_spec(&self) -> usize;

    pub uninterp spec fn byte_len_spec(&self) -> usize;

    pub uninterp spec fn alignment_spec(&self) -> usize;

    pub uninterp spec fn read_only_spec(&self) -> bool;

    /// Allocate a zero-initialized 4 KiB-aligned writable host slab via `posix_memalign`.
    #[verifier::external_body]
    pub fn alloc(byte_len: usize) -> (r: Result<Self, DriverError>)
        ensures
            r matches Ok(s) ==> s.byte_len_spec() == byte_len && s.alignment_spec()
                == HOST_PAGE_ALIGN && !s.read_only_spec(),
    {
        Self::alloc_aligned(byte_len, HOST_PAGE_ALIGN)
    }

    /// Allocate a zero-initialized writable host slab aligned to `alignment` via `posix_memalign`.
    #[verifier::external_body]
    pub fn alloc_aligned(byte_len: usize, alignment: usize) -> (r: Result<Self, DriverError>)
        ensures
            r matches Ok(s) ==> s.byte_len_spec() == byte_len && s.alignment_spec() == alignment
                && !s.read_only_spec(),
    {
        if byte_len == 0 || !alignment.is_power_of_two() || alignment < std::mem::size_of::<
            *mut c_void,
        >() {
            return Err(DriverError::InvalidArgument);
        }
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `alignment` is a power of two >= `sizeof(void*)` and `raw` is a valid out-pointer.
        let rc = unsafe { libc::posix_memalign(&mut raw, alignment, byte_len) };
        if rc != 0 || raw.is_null() {
            return Err(
                DriverError::from_errno(
                    if rc != 0 {
                        rc
                    } else {
                        libc::ENOMEM
                    },
                ),
            );
        }
        let ptr = raw.cast::<u8>();
        // SAFETY: `ptr` points to `byte_len` newly allocated writable bytes.
        unsafe { ptr::write_bytes(ptr, 0, byte_len) };
        Ok(
            Self {
                inner: Arc::new(
                    RawHostSlab {
                        ptr,
                        byte_len,
                        alignment,
                        owned: true,
                        read_only: false,
                        keep_alive: None,
                    },
                ),
            },
        )
    }

    /// Wrap an adopted external host slab without taking deallocation ownership.
    #[verifier::external_body]
    pub fn from_external(slab: ExternalHostSlab) -> (r: Self)
        ensures
            r.base_addr_spec() == slab.base_addr_spec(),
            r.byte_len_spec() == slab.byte_len_spec(),
            r.alignment_spec() == slab.alignment_spec(),
            r.read_only_spec() == slab.read_only_spec(),
    {
        let ptr = ptr::without_provenance_mut::<u8>(slab.base_ptr.get());
        Self {
            inner: Arc::new(
                RawHostSlab {
                    ptr,
                    byte_len: slab.byte_len,
                    alignment: slab.alignment,
                    owned: false,
                    read_only: slab.read_only,
                    keep_alive: Some(slab.keep_alive),
                },
            ),
        }
    }

    #[verifier::external_body]
    pub fn base_addr(&self) -> (r: HostAddr)
        ensures
            r.addr_spec() == self.base_addr_spec(),
    {
        HostAddr::from_non_zero(
            NonZeroUsize::new(self.inner.ptr.addr()).unwrap_or(NonZeroUsize::MIN),
        )
    }

    /// Compute a bounds-checked host address at `[offset, offset + len)` within this slab.
    #[verifier::external_body]
    pub fn offset_addr(&self, offset: usize, len: usize) -> Result<u64, DriverError> {
        let end = offset.checked_add(len).ok_or(DriverError::InvalidArgument)?;
        if end > self.inner.byte_len {
            return Err(DriverError::InvalidArgument);
        }
        let addr = self.inner.ptr.addr().checked_add(offset).ok_or(DriverError::InvalidArgument)?;
        Ok(addr as u64)
    }

    #[verifier::external_body]
    pub fn as_ptr(&self) -> *const u8 {
        self.inner.ptr.cast_const()
    }

    #[verifier::external_body]
    pub fn as_mut_ptr(&self) -> Result<*mut u8, DriverError> {
        if self.inner.read_only {
            Err(DriverError::InvalidArgument)
        } else {
            Ok(self.inner.ptr)
        }
    }

    #[verifier::external_body]
    pub fn byte_len(&self) -> (r: usize)
        ensures
            r == self.byte_len_spec(),
    {
        self.inner.byte_len
    }

    #[verifier::external_body]
    pub fn alignment(&self) -> (r: usize)
        ensures
            r == self.alignment_spec(),
    {
        self.inner.alignment
    }

    #[verifier::external_body]
    pub fn is_owned(&self) -> bool {
        self.inner.owned
    }

    #[verifier::external_body]
    pub fn is_read_only(&self) -> (r: bool)
        ensures
            r == self.read_only_spec(),
    {
        self.inner.read_only
    }

    #[verifier::external_body]
    pub fn keep_alive(&self) -> DmaKeepAlive {
        DmaKeepAlive::from_arc(Arc::clone(&self.inner) as Arc<dyn Any + Send + Sync>)
    }

    #[verifier::external_body]
    pub fn write_slice(&self, offset: usize, src: &[u8]) -> Result<(), DriverError> {
        if self.inner.read_only {
            return Err(DriverError::InvalidArgument);
        }
        let end = offset.checked_add(src.len()).ok_or(DriverError::InvalidArgument)?;
        if end > self.inner.byte_len {
            return Err(DriverError::InvalidArgument);
        }
        if !src.is_empty() {
            // SAFETY: Bounds checked against live writable slab; disjoint from `src`.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), self.inner.ptr.add(offset), src.len())
            };
        }
        Ok(())
    }

    #[verifier::external_body]
    pub fn read_slice(&self, offset: usize, dst: &mut [u8]) -> Result<(), DriverError> {
        let end = offset.checked_add(dst.len()).ok_or(DriverError::InvalidArgument)?;
        if end > self.inner.byte_len {
            return Err(DriverError::InvalidArgument);
        }
        if !dst.is_empty() {
            // SAFETY: Bounds checked against live slab; `dst` is exclusively borrowed.
            unsafe {
                ptr::copy_nonoverlapping(self.inner.ptr.add(offset), dst.as_mut_ptr(), dst.len())
            };
        }
        Ok(())
    }

    #[verifier::external_body]
    pub fn copy_slot_from(
        &self,
        dst_offset: usize,
        src: &HostSlab,
        src_offset: usize,
        len: usize,
    ) -> Result<(), DriverError> {
        if self.inner.read_only {
            return Err(DriverError::InvalidArgument);
        }
        let dst_end = dst_offset.checked_add(len).ok_or(DriverError::InvalidArgument)?;
        let src_end = src_offset.checked_add(len).ok_or(DriverError::InvalidArgument)?;
        if dst_end > self.inner.byte_len || src_end > src.inner.byte_len {
            return Err(DriverError::InvalidArgument);
        }
        if len > 0 {
            // SAFETY: Both ranges are within live slabs; `ptr::copy` handles self-overlap.
            unsafe { ptr::copy(src.inner.ptr.add(src_offset), self.inner.ptr.add(dst_offset), len)
            };
        }
        Ok(())
    }

    #[verifier::external_body]
    pub fn gather_rows_into(
        &self,
        row_bytes: usize,
        num_rows: usize,
        row_ids: &[u32],
        dst: &HostSlab,
        dst_offset: usize,
    ) -> Result<usize, DriverError> {
        if dst.inner.read_only || Arc::ptr_eq(&self.inner, &dst.inner) {
            return Err(DriverError::InvalidArgument);
        }
        let table_bytes = num_rows.checked_mul(row_bytes).ok_or(DriverError::InvalidArgument)?;
        let out_bytes = row_ids.len().checked_mul(row_bytes).ok_or(DriverError::InvalidArgument)?;
        let dst_end = dst_offset.checked_add(out_bytes).ok_or(DriverError::InvalidArgument)?;
        if table_bytes > self.inner.byte_len || dst_end > dst.inner.byte_len {
            return Err(DriverError::InvalidArgument);
        }
        // SAFETY: Slabs are distinct, live, and bounds-checked above; `dst` is writable.

        unsafe {
            gather_rows_host(
                self.inner.ptr.cast_const(),
                row_bytes,
                num_rows,
                row_ids,
                dst.inner.ptr.add(dst_offset),
            )
        }
    }
}

} // verus!
