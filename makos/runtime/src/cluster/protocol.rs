//! Length-prefixed Unix-socket wire protocol between the pure-CPU parent coordinator
//! (`ClusterRunner`) and each 1-GPU worker OS process (`worker.rs`).

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;

use makos_contract::{BatchRole, InputRole, OutputRole, ServingBindings};
use makos_pool::{Denied, PdRankManifest, PoolError, StateSpec, TierKind};
use makos_step::{Diagnostic, ErrorCategory, StepGraph};
use makos_weights::{RankAssignment, WeightBindings};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

pub(crate) const WORKER_CONTROL_SOCK_ENV: &str = "MAKOS_WORKER_CONTROL_SOCK";
pub(crate) const WORKER_LIFELINE_SOCK_ENV: &str = "MAKOS_WORKER_LIFELINE_SOCK";

const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;

mod wire_serving_bindings {
    use super::*;
    use serde::{Deserializer, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Repr {
        inputs: Vec<(InputRole, String)>,
        outputs: Vec<(OutputRole, String)>,
        program_batches: BTreeMap<String, BatchRole>,
    }

    pub(crate) fn serialize<S: Serializer>(
        sb: &ServingBindings,
        ser: S,
    ) -> Result<S::Ok, S::Error> {
        let repr = Repr {
            inputs: sb
                .inputs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            outputs: sb
                .outputs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            program_batches: sb.program_batches.clone(),
        };
        repr.serialize(ser)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<ServingBindings, D::Error> {
        let repr = Repr::deserialize(de)?;
        Ok(ServingBindings {
            inputs: repr.inputs.into_iter().collect(),
            outputs: repr.outputs.into_iter().collect(),
            program_batches: repr.program_batches,
        })
    }
}

/// Pure-data worker initialization payload sent by the parent coordinator immediately after spawn.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WorkerInitSpec {
    pub(crate) rank: u32,
    pub(crate) world_size: u32,
    pub(crate) device_ordinal: i32,
    pub(crate) is_logits_rank: bool,
    pub(crate) require_token_ids: bool,
    pub(crate) graph: StepGraph,
    pub(crate) weight_bindings: WeightBindings,
    #[serde(with = "wire_serving_bindings")]
    pub(crate) serving_bindings: ServingBindings,
    pub(crate) ranks: RankAssignment,
    pub(crate) weights_path: PathBuf,
    pub(crate) artifact_roots: Vec<PathBuf>,
    pub(crate) layout_tag: String,
    pub(crate) max_context_tokens: usize,
    pub(crate) max_batch_tokens: usize,
    pub(crate) max_batch_seqs: usize,
    pub(crate) kv_pool_pages: u32,
    pub(crate) per_seq_slots: u32,
    pub(crate) vocab_size: usize,
    pub(crate) eager_mode: bool,
    pub(crate) vericache_dram_frames: u32,
    pub(crate) vericache_per_seq_dram_frames: Option<u32>,
    pub(crate) vericache_nvme_dir: Option<PathBuf>,
    pub(crate) vericache_nvme_frames: u32,
    pub(crate) vericache_per_seq_nvme_frames: Option<u32>,
    pub(crate) vericache_tenant_id: String,
    pub(crate) single_token_batch_buckets: Vec<usize>,
    pub(crate) bootstrap_socket_dir: PathBuf,
    pub(crate) bootstrap_timeout_ms: u64,
    pub(crate) pd_node_id: Option<u64>,
    pub(crate) pd_bind_ip: Option<std::net::IpAddr>,
    pub(crate) pd_rdma_device: Option<String>,
    pub(crate) pd_rdma_port: u8,
    pub(crate) pd_rdma_gid_index: u32,
}

/// Startup confirmation returned by each 1-GPU worker once NUMA affinity, `Engine`, `CacheSession`,
/// and optional P/D rank TCP listener are initialized.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WorkerReadyInfo {
    pub(crate) rank: u32,
    pub(crate) numa_node: Option<u32>,
    pub(crate) cpu_count: usize,
    pub(crate) preferred_rdma_device: Option<String>,
    pub(crate) supports_in_graph_sampled_tokens: bool,
    pub(crate) primary_tpp: Option<usize>,
    pub(crate) has_per_seq: bool,
    pub(crate) max_pages_per_seq: usize,
    pub(crate) state_specs: Vec<StateSpec>,
    pub(crate) pad_page_table: Vec<u32>,
    pub(crate) pad_slot_id: Option<u32>,
    pub(crate) pd_rank_addr: Option<SocketAddr>,
}

/// Compact per-worker physical state mapping mirrored to the pure-CPU parent for `plan_step`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WorkerLeaseMeta {
    pub(crate) lease_id: u64,
    pub(crate) page_table: Vec<u32>,
    pub(crate) slot_id: Option<u32>,
    pub(crate) filled_len: usize,
    pub(crate) shared_pages: usize,
    pub(crate) capacity_pages: usize,
    pub(crate) tokens_per_page: u32,
    pub(crate) unpaged: bool,
}

/// Compact per-worker pool capacity counters.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct WorkerPoolStats {
    pub(crate) total_pages: usize,
    pub(crate) free_pages: usize,
    pub(crate) cached_pages: usize,
    pub(crate) total_slots: usize,
    pub(crate) free_slots: usize,
    pub(crate) quarantined_slots: usize,
}

/// Serializable `TierKind` mirror for wire framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) enum WireTier {
    Gpu,
    Dram,
    Nvme,
}

impl From<TierKind> for WireTier {
    fn from(t: TierKind) -> Self {
        match t {
            TierKind::Gpu => Self::Gpu,
            TierKind::Dram => Self::Dram,
            TierKind::Nvme => Self::Nvme,
        }
    }
}

/// Serializable mirror of `PoolError` for lockstep rollback and backpressure reporting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum WirePoolError {
    Denied(Denied),
    Other(String),
}

impl From<PoolError> for WirePoolError {
    fn from(err: PoolError) -> Self {
        match err {
            PoolError::Denied(d) => Self::Denied(d),
            other => Self::Other(other.to_string()),
        }
    }
}

impl From<WirePoolError> for PoolError {
    fn from(err: WirePoolError) -> Self {
        match err {
            WirePoolError::Denied(d) => PoolError::Denied(d),
            WirePoolError::Other(detail) => PoolError::CacheBridge { detail },
        }
    }
}

/// Serializable diagnostic returned when a worker encounters a fatal initialization or GPU error.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct WireDiagnostic {
    pub(crate) category: ErrorCategory,
    pub(crate) subject: String,
    pub(crate) expected: String,
    pub(crate) actual: String,
    pub(crate) message: String,
}

impl From<Diagnostic> for WireDiagnostic {
    fn from(d: Diagnostic) -> Self {
        Self {
            category: d.category,
            subject: d.subject,
            expected: d.expected,
            actual: d.actual,
            message: d.message,
        }
    }
}

impl From<WireDiagnostic> for Diagnostic {
    fn from(d: WireDiagnostic) -> Self {
        Diagnostic {
            category: d.category,
            subject: d.subject,
            expected: d.expected,
            actual: d.actual,
            message: d.message,
        }
    }
}

/// Lockstep command broadcast by the pure-CPU parent coordinator to workers `0..world_size`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum WorkerCommand {
    PoolStats {
        active_lease_ids: Vec<u64>,
    },
    ProbeBoundaries {
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
    },
    PollCache,
    EvictCold {
        target_pages: usize,
        target_slots: usize,
    },
    LeaseCold {
        lease_id: u64,
        capacity_tokens: usize,
    },
    HydratePrefix {
        lease_id: u64,
        prompt_tokens: Vec<u32>,
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    },
    GrowLease {
        lease_id: u64,
        new_capacity_tokens: usize,
    },
    RollbackGrow {
        lease_id: u64,
        target_capacity_pages: usize,
    },
    ForkLease {
        src_lease_id: u64,
        dst_lease_id: u64,
        prefix_tokens: usize,
        new_capacity_tokens: usize,
    },
    SealFullPages {
        lease_id: u64,
    },
    CheckpointLease {
        lease_id: u64,
        token_len: usize,
    },
    AdvanceTokens {
        lease_id: u64,
        tokens: Vec<u32>,
    },
    ReleaseLease {
        lease_id: u64,
        seal_before_release: bool,
    },
    AbortLease {
        lease_id: u64,
    },
    ExecuteStep {
        program_name: String,
        buffers: BTreeMap<String, Vec<u8>>,
        vars: BTreeMap<String, u64>,
        seq_count: usize,
        actual_seq_count: usize,
        total_tokens: usize,
        query_lens: Vec<u32>,
        read_sampled_tokens: bool,
    },
    PdConnectPeer {
        peer_rank_addr: SocketAddr,
    },
    PdExportLease {
        lease_id: u64,
        req_id: u64,
        peer_node_id: u64,
        timeout_ms: u64,
    },
    PdImportHydrate {
        lease_id: u64,
        manifest: PdRankManifest,
        prompt_tokens: Vec<u32>,
        capacity_tokens: usize,
        timeout_ms: u64,
    },
    PdRevokeExport {
        req_id: u64,
        timeout_ms: u64,
    },
    Shutdown,
}

/// Reply returned by each worker process in response to one [`WorkerCommand`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum WorkerAck {
    Ok,
    PoolStats(WorkerPoolStats),
    Boundaries(Vec<(usize, Vec<WireTier>)>),
    Count(usize),
    Lease {
        meta: WorkerLeaseMeta,
        hydrated_tokens: usize,
    },
    Checkpoint {
        token_len: usize,
        full_pages: usize,
        total_pages: usize,
        is_published: bool,
        has_slot: bool,
    },
    StepDone {
        step_us: u64,
        /// Populated strictly on `logits_rank` when `read_sampled_tokens == false`.
        logits_f32: Option<Vec<f32>>,
        /// Populated strictly on `logits_rank` when `read_sampled_tokens == true`.
        sampled_tokens: Option<Vec<u32>>,
    },
    PdConnected {
        peer_node_id: u64,
    },
    PdExported {
        manifest: PdRankManifest,
    },
    PoolErr(WirePoolError),
    Fatal(WireDiagnostic),
}

pub(crate) fn write_frame<T: Serialize>(
    stream: &mut UnixStream,
    msg: &T,
    subject: &str,
) -> Result<(), Diagnostic> {
    let payload = serde_json::to_vec(msg).map_err(|err| {
        Diagnostic::caller_api(
            subject,
            "serializable cluster IPC message",
            err.to_string(),
            "failed to serialize cluster worker frame",
        )
    })?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(Diagnostic::caller_api(
            subject,
            format!("<= {MAX_FRAME_BYTES} bytes"),
            format!("{} bytes", payload.len()),
            "cluster IPC frame exceeds maximum payload size",
        ));
    }
    let len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    stream.write_all(&len.to_le_bytes()).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "writable cluster UnixStream",
            err.to_string(),
            "failed writing cluster frame length (worker disconnected or timed out)",
        )
    })?;
    stream.write_all(&payload).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "writable cluster UnixStream",
            err.to_string(),
            "failed writing cluster frame body (worker disconnected or timed out)",
        )
    })
}

pub(crate) fn read_frame<T: DeserializeOwned>(
    stream: &mut UnixStream,
    subject: &str,
) -> Result<T, Diagnostic> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "readable cluster UnixStream frame length",
            err.to_string(),
            "failed reading cluster frame length (worker exited, crashed, or timed out)",
        )
    })?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("frame length in 1..={MAX_FRAME_BYTES}"),
            len.to_string(),
            "received invalid cluster IPC frame length",
        ));
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "readable cluster UnixStream frame body",
            err.to_string(),
            "failed reading cluster frame body (worker exited, crashed, or timed out)",
        )
    })?;
    serde_json::from_slice(&payload).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "valid cluster IPC JSON frame",
            err.to_string(),
            "failed parsing cluster IPC frame",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serving_bindings_with_struct_variant_roles_json_roundtrips() {
        #[derive(Serialize, Deserialize)]
        struct Wrapper {
            #[serde(with = "wire_serving_bindings")]
            sb: ServingBindings,
        }
        let sb = ServingBindings::new()
            .input(InputRole::TokenIds, "in_tok")
            .input(
                InputRole::PageTable {
                    state: "kv".to_owned(),
                },
                "in_kv_pt",
            )
            .input(
                InputRole::SlotIds {
                    state: "rec".to_owned(),
                },
                "in_rec_slot",
            )
            .output(OutputRole::Logits, "out_logits")
            .program_batch("fwd", BatchRole::tokens_and_seqs("t", "s"));
        let bytes = serde_json::to_vec(&Wrapper { sb: sb.clone() }).expect("serialize");
        let parsed: Wrapper = serde_json::from_slice(&bytes).expect("deserialize");
        assert_eq!(parsed.sb, sb);
    }
}
