//! Multi-GPU distributed topology descriptors (`DistributedTopology`, `RankStageSpec`) and
//! `StepGraph` distributed state-key projection.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use makos_contract::ServingBindings;
use makos_pool::{DistributedKeyContext, StateShard};
use makos_step::{Diagnostic, StateShardDecl, StepGraph, graph_ir};
use makos_weights::{RankAssignment, WeightBindings};

const DEFAULT_STEP_TIMEOUT_MS: u64 = 1500;

/// Per-rank stage override for heterogeneous pipeline parallelism (PP).
///
/// Upstream stages may omit `OutputRole::Logits` (ending in `LaunchAction::Send`), while
/// downstream stages receiving activations via `LaunchAction::Recv` may omit `InputRole::TokenIds`.
#[derive(Clone, Debug)]
pub struct RankStageSpec {
    /// Stage-specific `StepGraph` executed by this rank.
    pub graph: StepGraph,
    /// Stage-specific safetensors weight bindings loaded by this rank.
    pub weight_bindings: WeightBindings,
    /// Stage-specific serving role bindings projected for this rank.
    pub serving_bindings: ServingBindings,
}

impl RankStageSpec {
    /// Creates a heterogeneous pipeline stage specification for one worker rank.
    #[must_use]
    pub fn new(
        graph: StepGraph,
        weight_bindings: WeightBindings,
        serving_bindings: ServingBindings,
    ) -> Self {
        Self {
            graph,
            weight_bindings,
            serving_bindings,
        }
    }
}

/// Multi-GPU 1-GPU-per-process topology configuration attached to [`ModelRuntimeBundle`].
///
/// Supports both homogeneous SPMD deployments (TP / EP / CP) where all workers load the same
/// `StepGraph` with distinct [`RankAssignment`]s, and heterogeneous pipeline deployments (PP)
/// where each rank loads an explicit [`RankStageSpec`] and `logits_rank` emits model outputs.
#[must_use]
#[derive(Clone, Debug)]
pub struct DistributedTopology {
    devices: Vec<i32>,
    rank_assignments: Vec<RankAssignment>,
    logits_rank: u32,
    step_timeout: Duration,
    rank_stages: Option<Vec<RankStageSpec>>,
    worker_executable: Option<PathBuf>,
    socket_dir: Option<PathBuf>,
    rdma_devices: Vec<Option<String>>,
}

impl DistributedTopology {
    /// Creates a validated homogeneous SPMD multi-GPU topology mapping worker `r` to
    /// `(devices[r], rank_assignments[r])`.
    pub fn spmd(
        devices: Vec<i32>,
        rank_assignments: Vec<RankAssignment>,
    ) -> Result<Self, Diagnostic> {
        if devices.is_empty() {
            return Err(Diagnostic::caller_api(
                "DistributedTopology::spmd",
                "at least 1 CUDA device ordinal",
                "empty devices list",
                "distributed topology requires at least one device",
            ));
        }
        if devices.len() != rank_assignments.len() {
            return Err(Diagnostic::caller_api(
                "DistributedTopology::spmd",
                format!("{} rank_assignments matching devices.len()", devices.len()),
                rank_assignments.len().to_string(),
                "devices and rank_assignments must have identical length",
            ));
        }
        let mut seen = BTreeSet::new();
        for &dev in &devices {
            if dev < 0 {
                return Err(Diagnostic::caller_api(
                    "DistributedTopology::spmd",
                    "non-negative CUDA device ordinal",
                    dev.to_string(),
                    "CUDA device ordinal must be >= 0",
                ));
            }
            if !seen.insert(dev) {
                return Err(Diagnostic::caller_api(
                    "DistributedTopology::spmd",
                    "distinct CUDA device ordinals per worker",
                    format!("duplicate device {dev}"),
                    "each distributed worker process must own a unique GPU ordinal",
                ));
            }
        }
        let world = devices.len();
        Ok(Self {
            devices,
            rank_assignments,
            logits_rank: 0,
            step_timeout: Duration::from_millis(DEFAULT_STEP_TIMEOUT_MS),
            rank_stages: None,
            worker_executable: None,
            socket_dir: None,
            rdma_devices: vec![None; world],
        })
    }

    /// Sets the worker rank responsible for producing and returning output logits / sampled tokens
    /// (default `0`; typically `world_size - 1` for heterogeneous pipeline stages).
    pub fn with_logits_rank(mut self, rank: u32) -> Result<Self, Diagnostic> {
        if (rank as usize) >= self.devices.len() {
            return Err(Diagnostic::caller_api(
                "DistributedTopology::with_logits_rank",
                format!("rank in 0..{}", self.devices.len()),
                rank.to_string(),
                "logits_rank out of topology world_size bounds",
            ));
        }
        self.logits_rank = rank;
        Ok(self)
    }

    /// Sets the whole-group per-step fault watchdog timeout (default `1500 ms`, must be non-zero).
    pub fn with_step_timeout(mut self, timeout: Duration) -> Result<Self, Diagnostic> {
        if timeout.is_zero() {
            return Err(Diagnostic::caller_api(
                "DistributedTopology::with_step_timeout",
                "duration > 0",
                "0ms",
                "distributed step_timeout must be positive",
            ));
        }
        self.step_timeout = timeout;
        Ok(self)
    }

    /// Configures per-rank heterogeneous pipeline stages (length must equal `world_size`).
    pub fn with_rank_stages(mut self, stages: Vec<RankStageSpec>) -> Result<Self, Diagnostic> {
        if stages.len() != self.devices.len() {
            return Err(Diagnostic::caller_api(
                "DistributedTopology::with_rank_stages",
                format!("{} stages matching world_size", self.devices.len()),
                stages.len().to_string(),
                "rank_stages length must match topology world_size",
            ));
        }
        self.rank_stages = Some(stages);
        Ok(self)
    }

    /// Overrides the worker binary path spawned by the pure-CPU parent supervisor.
    pub fn with_worker_executable(mut self, executable: impl Into<PathBuf>) -> Self {
        self.worker_executable = Some(executable.into());
        self
    }

    /// Overrides the temporary directory used for Unix domain bootstrap and control sockets.
    pub fn with_socket_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.socket_dir = Some(dir.into());
        self
    }

    /// Sets optional per-rank RDMA HCA overrides (length must equal `world_size`; `None` entries
    /// auto-select the active HCA local to each worker GPU's NUMA node).
    pub fn with_rdma_devices(mut self, devices: Vec<Option<String>>) -> Result<Self, Diagnostic> {
        if devices.len() != self.devices.len() {
            return Err(Diagnostic::caller_api(
                "DistributedTopology::with_rdma_devices",
                format!("{} RDMA entries matching world_size", self.devices.len()),
                devices.len().to_string(),
                "rdma_devices length must match topology world_size",
            ));
        }
        self.rdma_devices = devices;
        Ok(self)
    }

    /// Number of 1-GPU worker OS processes in this topology.
    #[must_use]
    pub fn world_size(&self) -> usize {
        self.devices.len()
    }

    /// Target CUDA device ordinal per worker rank.
    #[must_use]
    pub fn devices(&self) -> &[i32] {
        &self.devices
    }

    /// Per-worker topology group rank assignments.
    #[must_use]
    pub fn rank_assignments(&self) -> &[RankAssignment] {
        &self.rank_assignments
    }

    /// Worker rank owning `OutputRole::Logits` / `OutputRole::SampledTokens`.
    #[must_use]
    pub const fn logits_rank(&self) -> u32 {
        self.logits_rank
    }

    /// Per-step watchdog timeout before the supervisor kills all workers and fails closed.
    #[must_use]
    pub const fn step_timeout(&self) -> Duration {
        self.step_timeout
    }

    /// Optional per-rank heterogeneous pipeline stage overrides.
    #[must_use]
    pub fn rank_stages(&self) -> Option<&[RankStageSpec]> {
        self.rank_stages.as_deref()
    }

    /// Optional explicit worker executable path.
    #[must_use]
    pub fn worker_executable(&self) -> Option<&Path> {
        self.worker_executable.as_deref()
    }

    /// Optional explicit socket directory override.
    #[must_use]
    pub fn socket_dir(&self) -> Option<&Path> {
        self.socket_dir.as_deref()
    }

    /// Optional per-rank RDMA HCA name overrides.
    #[must_use]
    pub fn rdma_devices(&self) -> &[Option<String>] {
        &self.rdma_devices
    }
}

/// Projects `StepGraph`'s declared topology groups, rank assignment, and per-state sharding into
/// a deterministic `DistributedKeyContext` so distinct parallel ranks derive disjoint cache keys.
#[must_use]
pub(crate) fn distributed_key_context_from_graph(
    graph: &StepGraph,
    ranks: &RankAssignment,
) -> DistributedKeyContext {
    let ir = graph_ir(graph);
    let mut topology_groups = BTreeMap::new();
    let mut rank_assignment = BTreeMap::new();
    for g in &ir.groups {
        topology_groups.insert(g.name.clone(), g.size);
        if let Ok((r, _)) = ranks.resolve(&g.name) {
            rank_assignment.insert(g.name.clone(), r);
        }
    }
    let mut state_shards = BTreeMap::new();
    for st in &ir.states {
        if let Some(shard) = st.shard {
            match shard {
                StateShardDecl::ByPosition { group } => {
                    if let Some(g) = ir.group(group) {
                        state_shards.insert(
                            st.name.clone(),
                            StateShard::ByPosition { world_size: g.size },
                        );
                    }
                }
                StateShardDecl::ByHeads { group, segments } => {
                    if let Some(g) = ir.group(group) {
                        state_shards.insert(
                            st.name.clone(),
                            StateShard::ByHeads {
                                world_size: g.size,
                                segments,
                            },
                        );
                    }
                }
            }
        }
    }
    DistributedKeyContext {
        topology_groups,
        rank_assignment,
        state_shards,
    }
}
