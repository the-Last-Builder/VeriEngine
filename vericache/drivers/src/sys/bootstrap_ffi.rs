//! Process-unique node bootstrap, DMA keep-alive ownership, and ghost token shard minting.
use super::DriverError;
use std::any::Any;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use vericache_tokens::storage_domain::{
    NodeId, SlotLoc, TransferDomain, TransferEvent, TransferShare,
};
use vericache_tokens::tracked::HistoryTokens;
#[cfg(verus_only)]
use vericache_tokens::tracked::{untouched, Slot};
use vericache_tokens::write_once::{WriteOnceTokens, WriteOnceTransitions};
use vstd::prelude::*;
use vstd::tokens::InstanceId;

static PROCESS_BOOTSTRAPPED: AtomicBool = AtomicBool::new(false);
static CLAIMED_NODES: OnceLock<Mutex<BTreeSet<u64>>> = OnceLock::new();

fn claimed_nodes() -> &'static Mutex<BTreeSet<u64>> {
    CLAIMED_NODES.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn claim_node_id_once(node: NodeId) -> Result<(), DriverError> {
    let mut set = claimed_nodes().lock().unwrap_or_else(|e| e.into_inner());
    if set.insert(node) {
        Ok(())
    } else {
        Err(DriverError::Busy)
    }
}

impl Clone for DmaKeepAlive {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl fmt::Debug for DmaKeepAlive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DmaKeepAlive")
            .field("strong_count", &Arc::strong_count(&self.0))
            .finish()
    }
}

impl From<Arc<dyn Any + Send + Sync>> for DmaKeepAlive {
    fn from(arc: Arc<dyn Any + Send + Sync>) -> Self {
        Self(arc)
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

    /// Consume the guard and return the inner `Arc<dyn Any + Send + Sync>`.
    pub fn into_arc(self) -> Arc<dyn Any + Send + Sync> {
        self.0
    }

    /// Clone the underlying `Arc<dyn Any + Send + Sync>` owner.
    pub fn to_arc(&self) -> Arc<dyn Any + Send + Sync> {
        Arc::clone(&self.0)
    }
}

const DEFAULT_MIRROR_CAPACITY: usize = 65_536;

fn alloc_atomic_u8_slice(cap: usize) -> Arc<[AtomicU8]> {
    let mut v = Vec::with_capacity(cap);
    for _ in 0..cap {
        v.push(AtomicU8::new(0));
    }
    Arc::from(v.into_boxed_slice())
}

impl Clone for SlotStateView {
    fn clone(&self) -> Self {
        Self {
            states: Arc::clone(&self.states),
        }
    }
}

impl fmt::Debug for SlotStateView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlotStateView")
            .field("capacity", &self.states.len())
            .finish()
    }
}

impl SlotStateView {
    /// Borrow the underlying lock-free `Arc<[AtomicU8]>` slot-state array.
    pub fn as_arc(&self) -> &Arc<[AtomicU8]> {
        &self.states
    }

    /// Consume the view and return the underlying `Arc<[AtomicU8]>`.
    pub fn into_arc(self) -> Arc<[AtomicU8]> {
        self.states
    }
}

verus! {

/// Key for persistent write-once version bindings partitioned by owning node.
pub type VersionKey = (NodeId, u64);

/// Root `HistoryTokens` instance for the shared slot-level storage domain.
pub type HistoryInstance = HistoryTokens::Instance<TransferDomain>;

/// Root `WriteOnceTokens` instance binding `(node, version_seq)` to immutable byte snapshots.
pub type VersionInstance = WriteOnceTokens::Instance<VersionKey, Seq<u8>>;

/// Type-erased owning keep-alive handle pinning backing memory across DMA operations.
#[verifier::external_body]
#[repr(transparent)]
pub struct DmaKeepAlive(Arc<dyn Any + Send + Sync>);

/// Lock-free O(1) read-only view over the flat `Arc<[AtomicU8]>` slot-state mirror.
#[verifier::external_body]
pub struct SlotStateView {
    states: Arc<[AtomicU8]>,
}

impl SlotStateView {
    #[verifier::external_body]
    pub fn capacity(&self) -> usize {
        self.states.len()
    }

    /// O(1) lock-free atomic read of a slot's state code (`Empty=0..Draining=4`).
    #[verifier::external_body]
    pub fn load(&self, slot_index: usize) -> Option<u8> {
        self.states.get(slot_index).map(|a| a.load(Ordering::Acquire))
    }
}

/// Owner of the flat lock-free `Arc<[AtomicU8]>` slot-state mirror updated on every transition.
#[verifier::external_body]
pub struct SlotStateMirror {
    current: Arc<[AtomicU8]>,
    logical_len: usize,
    retired_views: Vec<Arc<[AtomicU8]>>,
}

impl SlotStateMirror {
    #[verifier::external_body]
    pub fn new(initial_len: usize) -> Self {
        let cap = initial_len.max(DEFAULT_MIRROR_CAPACITY);
        Self {
            current: alloc_atomic_u8_slice(cap),
            logical_len: initial_len,
            retired_views: Vec::new(),
        }
    }

    #[verifier::external_body]
    pub fn ensure_len(&mut self, new_len: usize) {
        if new_len <= self.logical_len {
            return;
        }
        if new_len > self.current.len() {
            let mut next_cap = self.current.len().max(DEFAULT_MIRROR_CAPACITY);
            while next_cap < new_len {
                next_cap = next_cap.saturating_mul(2).max(new_len);
            }
            let next = alloc_atomic_u8_slice(next_cap);
            for i in 0..self.logical_len {
                let v = self.current[i].load(Ordering::Acquire);
                next[i].store(v, Ordering::Relaxed);
            }
            let prev = std::mem::replace(&mut self.current, next);
            if Arc::strong_count(&prev) > 1 {
                self.retired_views.push(prev);
            }
            self.retired_views.retain(|a| Arc::strong_count(a) > 1);
        }
        for i in self.logical_len..new_len {
            self.current[i].store(0, Ordering::Release);
        }
        self.logical_len = new_len;
    }

    #[verifier::external_body]
    pub fn set(&mut self, slot_index: usize, state: u8) {
        if slot_index < self.current.len() {
            self.current[slot_index].store(state, Ordering::Release);
        }
        if !self.retired_views.is_empty() {
            for view in &self.retired_views {
                if slot_index < view.len() {
                    view[slot_index].store(state, Ordering::Release);
                }
            }
            self.retired_views.retain(|a| Arc::strong_count(a) > 1);
        }
    }

    #[verifier::external_body]
    pub fn get(&self, slot_index: usize) -> Option<u8> {
        if slot_index >= self.logical_len {
            return None;
        }
        self.current.get(slot_index).map(|a| a.load(Ordering::Acquire))
    }

    #[verifier::external_body]
    pub fn view(&self) -> SlotStateView {
        SlotStateView { states: Arc::clone(&self.current) }
    }
}

/// Cluster-wide shared history instance identity provisioned by deployment bootstrap.
pub uninterp spec fn cluster_history_instance_id() -> InstanceId;

/// Cluster-wide shared write-once version map identity provisioned by deployment bootstrap.
pub uninterp spec fn cluster_version_instance_id() -> InstanceId;

/// Exclusive initial ghost token partition minted once per unique `NodeId` in this process.
pub struct NodeBootstrap {
    pub node: NodeId,
    pub history_instance: Tracked<HistoryInstance>,
    pub unused_events: Tracked<HistoryTokens::unused_set<TransferDomain>>,
    pub unused_shares: Tracked<HistoryTokens::unused_shares_set<TransferDomain>>,
    pub local_regions: Tracked<HistoryTokens::region_map<TransferDomain>>,
    pub version_instance: Tracked<VersionInstance>,
    pub unused_versions: Tracked<WriteOnceTokens::unused_set<VersionKey, Seq<u8>>>,
}

impl NodeBootstrap {
    pub open spec fn initial_partition(&self) -> bool {
        &&& self.history_instance@.id() == cluster_history_instance_id()
        &&& self.unused_events@.instance_id() == self.history_instance@.id()
        &&& self.unused_events@.set() == ISet::new(|e: TransferEvent| e.observer == self.node)
        &&& self.unused_shares@.instance_id() == self.history_instance@.id()
        &&& self.unused_shares@.set() == ISet::new(|s: TransferShare| s.owner == self.node)
        &&& self.local_regions@.instance_id() == self.history_instance@.id()
        &&& self.local_regions@.map() == IMap::new(
            |l: SlotLoc| l.node == self.node,
            |_l| Slot::Owned(untouched()),
        )
        &&& self.version_instance@.id() == cluster_version_instance_id()
        &&& self.unused_versions@.instance_id() == self.version_instance@.id()
        &&& self.unused_versions@.set() == ISet::new(|k: VersionKey| k.0 == self.node)
    }
}

/// Check whether `node` has already been registered in this process.
#[verifier::external_body]
pub fn is_node_registered(node: NodeId) -> bool {
    let set = claimed_nodes().lock().unwrap_or_else(|e| e.into_inner());
    set.contains(&node)
}

/// Claim a process-unique `NodeId` and mint its disjoint `HistoryTokens` + `WriteOnceTokens`
/// partition. Returns `Err(DriverError::Busy)` if `node` was already claimed in this process.
#[verifier::external_body]
pub fn try_bootstrap_node(node: NodeId) -> (r: Result<NodeBootstrap, DriverError>)
    ensures
        r matches Ok(b) ==> b.node == node && b.initial_partition(),
{
    claim_node_id_once(node)?;
    Ok(
        NodeBootstrap {
            node,
            history_instance: Tracked(arbitrary()),
            unused_events: Tracked(arbitrary()),
            unused_shares: Tracked(arbitrary()),
            local_regions: Tracked(arbitrary()),
            version_instance: Tracked(arbitrary()),
            unused_versions: Tracked(arbitrary()),
        },
    )
}

/// Claim strict single-node process bootstrap (`AtomicBool` + `NodeId` uniqueness set).
/// Returns `Err(DriverError::Busy)` if this process or `node` was already bootstrapped.
#[verifier::external_body]
pub fn try_bootstrap_process(node: NodeId) -> (r: Result<NodeBootstrap, DriverError>)
    ensures
        r matches Ok(b) ==> b.node == node && b.initial_partition(),
{
    if PROCESS_BOOTSTRAPPED.compare_exchange(
        false,
        true,
        Ordering::AcqRel,
        Ordering::Acquire,
    ).is_err() {
        return Err(DriverError::Busy);
    }
    if let Err(err) = claim_node_id_once(node) {
        PROCESS_BOOTSTRAPPED.store(false, Ordering::Release);
        return Err(err);
    }
    Ok(
        NodeBootstrap {
            node,
            history_instance: Tracked(arbitrary()),
            unused_events: Tracked(arbitrary()),
            unused_shares: Tracked(arbitrary()),
            local_regions: Tracked(arbitrary()),
            version_instance: Tracked(arbitrary()),
            unused_versions: Tracked(arbitrary()),
        },
    )
}

/// Pure verified proof helper minting a fresh standalone `WriteOnceTokens` root shard.
pub proof fn mint_write_once_root<K, V>() -> (tracked result: (
    Tracked<WriteOnceTokens::Instance<K, V>>,
    Tracked<WriteOnceTokens::unused_set<K, V>>,
))
    ensures
        result.1@.instance_id() == result.0@.id(),
        result.1@.set() == ISet::<K>::full(),
{
    WriteOnceTokens::Instance::<K, V>::initialize()
}

} // verus!
