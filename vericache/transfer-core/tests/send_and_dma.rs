#![forbid(unsafe_code)]

use std::any::Any;
use std::sync::Arc;
use transfer_core::context::{
    AllocSource, CompletedAccess, CompletedFence, Completion, DmaKeepAlive, EventSourceAllocator,
    EventSourceToken, HostContext, NodeContext, ObservedEvents, RawDmaHandle, ShardAllocator,
    ShardSources, ShareCap, ShareSource, SlotToken, SubmittedMap, SyncContext, TransferInstance,
    VersionBinding, VersionInstance, VersionSource, VersionUnused,
};
use transfer_core::memory::{DeviceAddr, DmaAllocation, HostAddr, HostSlice};
use transfer_core::transport::{
    ByteTransport, Channel, EndpointOrFrame, QueuePairEndpoint, Received, ReceivedFrame,
    RemoteCapability, Statement,
};
use vstd::prelude::Tracked;

struct DummyTransport;

impl ByteTransport for DummyTransport {
    type Error = std::io::Error;

    fn send_frame(&mut self, _frame: &[u8]) -> Result<(), Self::Error> {
        Ok(())
    }

    fn recv_frame(&mut self) -> Result<Vec<u8>, Self::Error> {
        Ok(Vec::new())
    }
}

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}
fn assert_static<T: 'static>() {}

fn assert_send_sync_static<T: Send + Sync + 'static>() {
    assert_send::<T>();
    assert_sync::<T>();
    assert_static::<T>();
}

#[test]
fn core_types_are_send_sync_static() {
    assert_send_sync_static::<DeviceAddr>();
    assert_send_sync_static::<HostAddr>();
    assert_send_sync_static::<RawDmaHandle>();
    assert_send_sync_static::<DmaKeepAlive>();
    assert_send_sync_static::<DmaAllocation>();
    assert_send_sync_static::<HostSlice<'static>>();

    assert_send_sync_static::<NodeContext>();
    assert_send_sync_static::<ShardAllocator>();
    assert_send_sync_static::<ShardSources>();
    assert_send_sync_static::<SyncContext>();
    assert_send_sync_static::<HostContext>();

    assert_send_sync_static::<TransferInstance>();
    assert_send_sync_static::<AllocSource>();
    assert_send_sync_static::<EventSourceToken>();
    assert_send_sync_static::<EventSourceAllocator>();
    assert_send_sync_static::<ShareSource>();
    assert_send_sync_static::<SlotToken>();
    assert_send_sync_static::<ShareCap>();
    assert_send_sync_static::<SubmittedMap>();
    assert_send_sync_static::<VersionInstance>();
    assert_send_sync_static::<VersionSource>();
    assert_send_sync_static::<VersionBinding>();
    assert_send_sync_static::<VersionUnused>();
    assert_send_sync_static::<Completion>();
    assert_send_sync_static::<CompletedAccess>();
    assert_send_sync_static::<ObservedEvents>();
    assert_send_sync_static::<CompletedFence>();

    assert_send_sync_static::<RemoteCapability>();
    assert_send_sync_static::<QueuePairEndpoint>();
    assert_send_sync_static::<Statement>();
    assert_send_sync_static::<Received<()>>();
    assert_send_sync_static::<ReceivedFrame<()>>();
    assert_send_sync_static::<EndpointOrFrame<()>>();
    assert_send_sync_static::<Channel<DummyTransport, ()>>();
}

#[test]
fn device_and_host_addr_checked_ops() {
    assert_eq!(DeviceAddr::new(0), None);
    let d = DeviceAddr::new(0x1000).expect("non-zero device address");
    assert_eq!(d.get(), 0x1000);
    assert_eq!(d.checked_add(0x200).map(|a| a.get()), Some(0x1200));
    assert_eq!(DeviceAddr::new(u64::MAX).unwrap().checked_add(1), None);

    assert_eq!(HostAddr::new(0), None);
    let h = HostAddr::new(0x2000).expect("non-zero host address");
    assert_eq!(h.get(), 0x2000);
    assert_eq!(h.checked_add(0x400).map(|a| a.get()), Some(0x2400));
    assert_eq!(HostAddr::new(usize::MAX).unwrap().checked_add(1), None);
}

#[test]
fn unavailable_allocation_and_keep_alive_wrapper() {
    let alloc = DmaAllocation::UNAVAILABLE;
    assert_eq!(alloc.raw_parts(), (std::ptr::null_mut(), 0));
    assert_eq!(alloc.device(), None);
    assert_eq!(alloc.host_addr(), None);
    assert_eq!(alloc.device_addr(), None);
    assert!(alloc.clone_keep_alive().is_none());

    let backing: Arc<dyn Any + Send + Sync> = Arc::new(vec![1u8, 2, 3, 4]);
    let keep = DmaKeepAlive::from_arc(Arc::clone(&backing));
    assert_eq!(Arc::strong_count(&backing), 2);
    let cloned = keep.clone();
    assert_eq!(Arc::strong_count(&backing), 3);
    drop(cloned);
    let unwrapped = keep.into_arc();
    assert_eq!(Arc::strong_count(&backing), 2);
    drop(unwrapped);
    assert_eq!(Arc::strong_count(&backing), 1);
}

#[test]
fn node_context_and_channel_move_across_threads() {
    if let Some(ctx) = NodeContext::try_bootstrap(7) {
        let mut alloc = ShardAllocator::from_node_context(ctx);
        let shard = alloc.split_shard(64).expect("non-empty shard");
        let ch = Channel::new(DummyTransport, 7, 8, Tracked::assume_new());
        let handle = std::thread::spawn(move || {
            assert_eq!(shard.node, 7);
            assert_eq!(ch.local_node(), 7);
            assert_eq!(ch.peer_node(), 8);
            (alloc, shard, ch)
        });
        let (_alloc, _shard, _ch) = handle.join().expect("worker thread completed");
    }
}
