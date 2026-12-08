//! Cluster provisioning supplies the local partition of one shared history.
use super::*;
use crate::memory::{DeviceAddr, DmaAllocation, HostAddr};
use foundation::space::{Access, Effect};
use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

static STARTED: AtomicBool = AtomicBool::new(false);

verus! {

/// Type-erased owning keep-alive handle retained alongside a `RawDmaHandle`.
#[verifier::external_body]
#[repr(transparent)]
pub struct DmaKeepAlive(Arc<dyn Any + Send + Sync>);

/// Encapsulated DMA memory range and optional keep-alive owner across host and device spaces.
#[verifier::external_body]
pub struct RawDmaHandle {
    ptr: *mut u8,
    len: usize,
    device: Option<DeviceId>,
    keep_alive: Option<Arc<dyn Any + Send + Sync>>,
}

impl RawDmaHandle {
    /// Empty sentinel handle for adapters without a backing allocation.
    #[verifier::external_body]
    pub exec const UNAVAILABLE: Self
        ensures
            Self::UNAVAILABLE.address() == 0,
            Self::UNAVAILABLE.total_len() == 0,
            Self::UNAVAILABLE.device_spec() is None,
            !Self::UNAVAILABLE.well_formed(),
    {
        Self { ptr: core::ptr::null_mut(), len: 0, device: None, keep_alive: None }
    }

    pub uninterp spec fn address(&self) -> usize;

    pub uninterp spec fn total_len(&self) -> usize;

    pub uninterp spec fn device_spec(&self) -> Option<DeviceId>;

    pub open spec fn well_formed(&self) -> bool {
        self.address() != 0 && self.address() + self.total_len() <= usize::MAX
    }

    /// Construct a handle for a live allocation range, optionally retaining an `Arc` owner.
    ///
    /// # Safety
    /// `[ptr, ptr + len)` must cover live memory in the indicated host or device address space
    /// for the entire lifetime of this handle (or until `keep_alive` drops).
    #[verifier::external_body]
    pub unsafe fn from_raw_parts(
        ptr: *mut u8,
        len: usize,
        device: Option<DeviceId>,
        keep_alive: Option<DmaKeepAlive>,
    ) -> (h: Self)
        requires
            ptr.addr() != 0,
            ptr.addr() + len <= usize::MAX,
        ensures
            h.well_formed(),
            h.address() == ptr.addr(),
            h.total_len() == len,
            h.device_spec() == device,
    {
        Self { ptr, len, device, keep_alive: keep_alive.map(DmaKeepAlive::into_arc) }
    }

    #[verifier::external_body]
    pub fn raw_parts(&self) -> (r: (*mut u8, usize))
        ensures
            r.0.addr() == self.address(),
            r.1 == self.total_len(),
    {
        (self.ptr, self.len)
    }

    #[verifier::external_body]
    pub fn addr(&self) -> (r: usize)
        ensures
            r == self.address(),
    {
        self.ptr as usize
    }

    #[verifier::external_body]
    pub fn len(&self) -> (r: usize)
        ensures
            r == self.total_len(),
    {
        self.len
    }

    #[verifier::external_body]
    pub fn device(&self) -> (r: Option<DeviceId>)
        ensures
            r == self.device_spec(),
    {
        self.device
    }

    #[verifier::external_body]
    pub fn sub_range(&self, offset: usize, len: usize) -> (r: Self)
        requires
            self.well_formed(),
            offset + len <= self.total_len(),
        ensures
            r.well_formed(),
            r.address() == self.address() + offset,
            r.total_len() == len,
            r.device_spec() == self.device_spec(),
    {
        let ptr = self.ptr.with_addr(self.ptr.addr() + offset);
        Self { ptr, len, device: self.device, keep_alive: self.keep_alive.clone() }
    }

    #[verifier::external_body]
    pub fn clone_keep_alive(&self) -> Option<DmaKeepAlive> {
        self.keep_alive.as_ref().map(|arc| DmaKeepAlive::from_arc(Arc::clone(arc)))
    }

    #[verifier::external_body]
    pub fn has_keep_alive(&self) -> bool {
        self.keep_alive.is_some()
    }

    #[verifier::external_body]
    pub fn host_addr(&self) -> (r: Option<HostAddr>)
        ensures
            self.well_formed() && self.device_spec().is_none() ==> (r matches Some(a)
                && a.addr_spec() == self.address()),
            r matches Some(a) ==> a.addr_spec() == self.address() && a.addr_spec() != 0,
    {
        if self.device.is_none() {
            HostAddr::new(self.ptr as usize)
        } else {
            None
        }
    }

    #[verifier::external_body]
    pub fn device_addr(&self) -> (r: Option<DeviceAddr>)
        ensures
            r matches Some(a) ==> a.addr_spec() == self.address() as u64 && a.addr_spec() != 0,
    {
        if self.device.is_some() {
            DeviceAddr::new(self.ptr as u64)
        } else {
            None
        }
    }
}

impl DmaAllocation {
    /// Record the range returned by the allocation shim. The driver owns the
    /// allocation and must keep it live for the lifetime of any borrow.
    ///
    /// # Safety
    /// `ptr` must cover `len` live bytes in the indicated CPU or device address
    /// space. Only the owner may create this record, and reclaim must consume it.
    pub unsafe fn from_live_allocation(ptr: *mut u8, len: usize, device: Option<DeviceId>) -> (a:
        Self)
        requires
            ptr.addr() != 0,
            ptr.addr() + len <= usize::MAX,
        ensures
            a.well_formed(),
            a.address() == ptr.addr(),
            a.total_len() == len,
            a.device_spec() == device,
    {
        let raw = unsafe { RawDmaHandle::from_raw_parts(ptr, len, device, None) };
        Self::from_raw_handle(raw)
    }

    /// Record a live allocation range together with an `Arc` keep-alive owner.
    ///
    /// # Safety
    /// `ptr` must cover `len` live bytes in the indicated CPU or device address
    /// space for as long as the allocation (or `keep_alive`) remains live.
    pub unsafe fn from_live_allocation_with_keep_alive(
        ptr: *mut u8,
        len: usize,
        device: Option<DeviceId>,
        keep_alive: Option<DmaKeepAlive>,
    ) -> (a: Self)
        requires
            ptr.addr() != 0,
            ptr.addr() + len <= usize::MAX,
        ensures
            a.well_formed(),
            a.address() == ptr.addr(),
            a.total_len() == len,
            a.device_spec() == device,
    {
        let raw = unsafe { RawDmaHandle::from_raw_parts(ptr, len, device, keep_alive) };
        Self::from_raw_handle(raw)
    }
}

impl CompletedAccess {
    /// # Safety
    /// The operation in `access` must have finished with the stated effect.
    pub unsafe fn from_completed_access(
        access: Ghost<Access<TransferDomain>>,
        effect: Ghost<Effect<TransferDomain>>,
    ) -> (r: Tracked<Self>)
        ensures
            r@.access() == access@,
            r@.effect() == effect@,
    {
        Self::new(access, effect)
    }
}

impl ObservedEvents {
    /// # Safety
    /// The driver must have observed completion of every event in `completed`
    /// and confirmed success of every event in `successful`.
    pub unsafe fn from_completion(
        id: Ghost<InstanceId>,
        observer: Ghost<NodeId>,
        completed: Ghost<ISet<TransferEvent>>,
        successful: Ghost<ISet<TransferEvent>>,
    ) -> (r: Tracked<Self>)
        ensures
            r@.observed(id@, observer@, completed@),
            forall|e: TransferEvent| #[trigger] r@.succeeded(id@, e) == successful@.contains(e),
    {
        Self::new(id, observer, completed, successful)
    }
}

impl CompletedFence {
    /// # Safety
    /// The window backing this read share must be fenced and deallocated.
    pub unsafe fn from_fence(
        id: Ghost<InstanceId>,
        loc: Ghost<SlotLoc>,
        share: Ghost<TransferShare>,
    ) -> (r: Tracked<Self>)
        ensures
            r@.matches(id@, loc@, share@),
    {
        Self::new(id, loc, share)
    }
}

impl NodeContext {
    /// Non-panicking variant of `bootstrap`: returns `None` if this process has
    /// already been bootstrapped.
    #[verifier::external_body]
    pub fn try_bootstrap(node: NodeId) -> (r: Option<Self>)
        ensures
            r matches Some(context) ==> context.node == node && context.initial_partition(),
    {
        if STARTED.swap(true, Ordering::Relaxed) {
            return None;
        }
        Some(
            Self {
                node,
                instance: Tracked(arbitrary()),
                unused: Tracked(arbitrary()),
                unused_shares: Tracked(arbitrary()),
                local_regions: Tracked(arbitrary()),
                next_alloc_id: Ghost(0nat),
                next_source_id: Ghost(0nat),
                version_instance: Tracked(arbitrary()),
                unused_versions: Tracked(arbitrary()),
            },
        )
    }

    /// The deployment must assign this process a cluster-unique node identifier.
    /// The process-wide guard enforces one bootstrap across all caller threads.
    #[verifier::external_body]
    pub fn bootstrap(node: NodeId) -> (context: Self)
        ensures
            context.node == node,
            context.initial_partition(),
    {
        assert!(!STARTED.swap(true, Ordering::Relaxed), "node already bootstrapped");
        Self {
            node,
            instance: Tracked(arbitrary()),
            unused: Tracked(arbitrary()),
            unused_shares: Tracked(arbitrary()),
            local_regions: Tracked(arbitrary()),
            next_alloc_id: Ghost(0nat),
            next_source_id: Ghost(0nat),
            version_instance: Tracked(arbitrary()),
            unused_versions: Tracked(arbitrary()),
        }
    }
}

} // verus!
// SAFETY: `RawDmaHandle` encapsulates an exclusive or `Arc`-retained DMA allocation
// range; moving it across threads does not dereference the underlying address, and
// any memory access remains gated by linear slot capabilities.
unsafe impl Send for RawDmaHandle {}

// SAFETY: Sharing `&RawDmaHandle` across threads only exposes immutable range
// metadata and `Arc` reference-count increments on `keep_alive`.
unsafe impl Sync for RawDmaHandle {}

impl Clone for DmaKeepAlive {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl DmaKeepAlive {
    /// Wrap an `Arc<dyn Any + Send + Sync>` owner as a `DmaKeepAlive` handle.
    pub fn from_arc(arc: Arc<dyn Any + Send + Sync>) -> Self {
        Self(arc)
    }

    /// Borrow the underlying `Arc<dyn Any + Send + Sync>` owner.
    pub fn as_arc(&self) -> &Arc<dyn Any + Send + Sync> {
        &self.0
    }

    /// Unwrap into the underlying `Arc<dyn Any + Send + Sync>` owner.
    pub fn into_arc(self) -> Arc<dyn Any + Send + Sync> {
        self.0
    }

    /// Clone the underlying `Arc<dyn Any + Send + Sync>` owner.
    pub fn to_arc(&self) -> Arc<dyn Any + Send + Sync> {
        Arc::clone(&self.0)
    }
}

impl From<Arc<dyn Any + Send + Sync>> for DmaKeepAlive {
    fn from(arc: Arc<dyn Any + Send + Sync>) -> Self {
        Self(arc)
    }
}

impl RawDmaHandle {
    /// Borrow the internal `Arc<dyn Any + Send + Sync>` keep-alive owner, if any.
    pub fn keep_alive_arc(&self) -> Option<&Arc<dyn Any + Send + Sync>> {
        self.keep_alive.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_dma_handle_retains_keep_alive_across_sub_ranges_and_threads() {
        let mut backing = vec![0xabu8; 128];
        let ptr = backing.as_mut_ptr();
        let owner: Arc<dyn Any + Send + Sync> = Arc::new(backing);
        let weak = Arc::downgrade(&owner);

        // SAFETY: `ptr` points into `owner`'s heap buffer for `128` bytes and
        // remains valid until `owner` (retained by `DmaKeepAlive`) drops.
        let alloc = unsafe {
            DmaAllocation::from_live_allocation_with_keep_alive(
                ptr,
                128,
                None,
                Some(DmaKeepAlive::from_arc(Arc::clone(&owner))),
            )
        };
        drop(owner);
        assert!(weak.upgrade().is_some());

        let sub = alloc.handle().sub_range(32, 64);
        assert_eq!(sub.addr(), ptr as usize + 32);
        assert_eq!(sub.len(), 64);
        assert_eq!(sub.host_addr().unwrap().get(), ptr as usize + 32);
        assert_eq!(sub.device_addr(), None);
        assert!(sub.has_keep_alive());

        let expected_addr = ptr as usize + 32;
        let joined = std::thread::spawn(move || {
            let sub_ptr = sub.raw_parts().0;
            assert_eq!(sub_ptr as usize, expected_addr);
            sub
        })
        .join()
        .expect("thread join");

        drop(alloc);
        assert!(weak.upgrade().is_some());
        drop(joined);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn raw_dma_handle_device_metadata_preserved() {
        let ptr = std::ptr::without_provenance_mut::<u8>(0x4000);
        // SAFETY: Test-only sentinel address never dereferenced.
        let handle = unsafe { RawDmaHandle::from_raw_parts(ptr, 4096, Some(2), None) };
        assert_eq!(handle.device(), Some(2));
        assert_eq!(handle.host_addr(), None);
        assert_eq!(handle.device_addr().unwrap().get(), 0x4000);
        assert!(!handle.has_keep_alive());
        assert!(handle.keep_alive_arc().is_none());
    }
}
