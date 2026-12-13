//! Process-unique node bootstrap, DMA keep-alive ownership, and ghost token shard minting.
use super::DriverError;
use std::any::Any;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use vericache_tokens::storage_domain::{NodeId, SlotLoc, TransferDomain, TransferEvent, TransferShare};
#[cfg(verus_only)]
use vericache_tokens::tracked::{untouched, Slot};
use vericache_tokens::tracked::HistoryTokens;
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
    if PROCESS_BOOTSTRAPPED.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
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
