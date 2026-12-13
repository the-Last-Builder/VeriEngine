//! Non-blocking deterministic Sans-IO multi-hop `StageDag` (zero spinning, zero blocking).

use std::collections::BTreeMap;

use vericache_kernel::rdma::wire_cap::GrantCapFrame;

use crate::handles::{BlockRef, PullHandle, StageHandle};
use crate::types::{
    ArenaId, BlockState, CacheError, ObjectKey, StageOrigin, StageStatus, TenantId, TierKind,
    TransferOpts,
};

#[derive(Clone, Debug)]
pub(crate) struct StageSpec {
    pub(crate) tenant: TenantId,
    pub(crate) arena: ArenaId,
    pub(crate) key: ObjectKey,
    pub(crate) target_tier: TierKind,
    pub(crate) opts: TransferOpts,
    pub(crate) remote_grant: Option<GrantCapFrame>,
}

pub(crate) enum StagePhase {
    Queued,
    Hop1InFlight {
        hop1_block: BlockRef,
        transient_dram: bool,
        origin: StageOrigin,
        pull_handle: Option<PullHandle>,
    },
    Hop1ReadyWaitingTarget {
        hop1_block: BlockRef,
        transient_dram: bool,
        origin: StageOrigin,
    },
    Ready {
        block: BlockRef,
        origin: StageOrigin,
    },
    Failed(CacheError),
}

pub(crate) struct StageTask {
    pub(crate) spec: StageSpec,
    pub(crate) phase: StagePhase,
}

/// Pure-CPU deterministic DAG driving 0-hop, 1-hop (`Dram->Gpu`, `Nvme->Dram`, GDR `Peer->Gpu`),
/// and 2-hop (`Nvme->Dram->Gpu`, `Peer->Dram->Gpu`) promotions without ever spinning.
pub(crate) struct StageDag {
    next_id: u64,
    tasks: BTreeMap<u64, StageTask>,
}

impl StageDag {
    pub(crate) fn new() -> Self {
        Self {
            next_id: 1,
            tasks: BTreeMap::new(),
        }
    }

    pub(crate) fn insert(&mut self, spec: StageSpec, phase: StagePhase) -> StageHandle {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.tasks.insert(id, StageTask { spec, phase });
        StageHandle(id)
    }

    pub(crate) fn ids(&self) -> Vec<u64> {
        self.tasks.keys().copied().collect()
    }

    pub(crate) fn take_task(&mut self, id: u64) -> Option<StageTask> {
        self.tasks.remove(&id)
    }

    pub(crate) fn put_task(&mut self, id: u64, task: StageTask) {
        self.tasks.insert(id, task);
    }

    pub(crate) fn poll_status(&mut self, handle: StageHandle) -> StageStatus {
        let is_terminal = matches!(
            self.tasks.get(&handle.0).map(|t| &t.phase),
            Some(StagePhase::Ready { .. } | StagePhase::Failed(_))
        );
        if is_terminal && let Some(task) = self.tasks.remove(&handle.0) {
            match task.phase {
                StagePhase::Ready { block, origin } => {
                    return StageStatus::Ready { block, origin };
                }
                StagePhase::Failed(err) => return StageStatus::Failed(err),
                _ => {}
            }
        }
        if self.tasks.contains_key(&handle.0) {
            StageStatus::Pending
        } else {
            StageStatus::Failed(CacheError::NotFound {
                detail: format!("unknown or already consumed stage handle {}", handle.0),
            })
        }
    }

    /// Cancels an in-flight stage and returns any transient `(tenant, arena, key)` DRAM replica
    /// that should be unlinked once its `BlockRef` drops.
    pub(crate) fn cancel(&mut self, handle: StageHandle) -> Option<(TenantId, ArenaId, ObjectKey)> {
        let task = self.tasks.remove(&handle.0)?;
        match task.phase {
            StagePhase::Hop1InFlight {
                hop1_block,
                transient_dram,
                ..
            }
            | StagePhase::Hop1ReadyWaitingTarget {
                hop1_block,
                transient_dram,
                ..
            } => {
                drop(hop1_block);
                if transient_dram {
                    Some((task.spec.tenant, task.spec.arena, task.spec.key))
                } else {
                    None
                }
            }
            StagePhase::Queued | StagePhase::Ready { .. } | StagePhase::Failed(_) => None,
        }
    }

    pub(crate) fn has_transient_dram_in_flight(&self, arena: ArenaId) -> bool {
        self.tasks.values().any(|t| {
            t.spec.arena == arena
                && matches!(
                    t.phase,
                    StagePhase::Hop1InFlight {
                        transient_dram: true,
                        ..
                    } | StagePhase::Hop1ReadyWaitingTarget {
                        transient_dram: true,
                        ..
                    }
                )
        })
    }

    pub(crate) fn clear_all(&mut self) {
        self.tasks.clear();
    }

    pub(crate) fn is_hop1_failed(block: &BlockRef) -> bool {
        matches!(block.state(), BlockState::Draining | BlockState::Empty)
    }
}
