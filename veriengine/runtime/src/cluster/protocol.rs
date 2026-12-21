//! Length-prefixed Unix-socket wire protocol between the pure-CPU parent coordinator
//! (`ClusterRunner`) and each 1-GPU worker OS process (`worker.rs`).

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use veriengine_contract::{BatchRole, DraftLayout, InputRole, OutputRole, ServingBindings};
use veriengine_pool::{Denied, MediaSpan, PdRankManifest, PoolError, StateSpec, TierKind};
use veriengine_step::{Diagnostic, ErrorCategory, StepGraph};
use veriengine_weights::{RankAssignment, WeightBindings};

pub(crate) const WORKER_CONTROL_SOCK_ENV: &str = "VERIENGINE_WORKER_CONTROL_SOCK";
pub(crate) const WORKER_LIFELINE_SOCK_ENV: &str = "VERIENGINE_WORKER_LIFELINE_SOCK";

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
    pub(crate) batch_invariant: bool,
    pub(crate) vericache_dram_frames: u32,
    pub(crate) vericache_per_seq_dram_frames: Option<u32>,
    pub(crate) vericache_nvme_dir: Option<PathBuf>,
    pub(crate) vericache_nvme_frames: u32,
    pub(crate) vericache_per_seq_nvme_frames: Option<u32>,
    pub(crate) vericache_tenant_id: String,
    pub(crate) single_token_batch_buckets: Vec<usize>,
    pub(crate) pad_capacity_tokens: usize,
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
    pub(crate) max_speculative_tokens: usize,
    pub(crate) primary_tpp: Option<usize>,
    pub(crate) has_per_seq: bool,
    pub(crate) max_pages_per_seq: usize,
    pub(crate) usable_pages: usize,
    pub(crate) state_specs: Vec<StateSpec>,
    pub(crate) pad_page_table: Vec<u32>,
    pub(crate) pad_slot_id: Option<u32>,
    pub(crate) pad_capacity_tokens: usize,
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

/// Per-worker CUDA-thread VRAM, host RSS, epoch/generation, and cold-tier cache occupancy snapshot.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct WorkerMemorySnapshot {
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_total_bytes: u64,
    pub(crate) rss_bytes: u64,
    pub(crate) dram_cached_blocks: usize,
    pub(crate) nvme_cached_blocks: usize,
    pub(crate) weight_epoch: u64,
    pub(crate) graph_generation: u64,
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
        media_spans: Vec<MediaSpan>,
        max_tokens: usize,
    },
    PollCache,
    ResetCache {
        new_epoch: u64,
    },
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
        media_spans: Vec<MediaSpan>,
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    },
    SetMediaSpans {
        lease_id: u64,
        media_spans: Vec<MediaSpan>,
    },
    BeginSpeculativeStep {
        lease_id: u64,
    },
    CommitSpeculativeStep {
        lease_id: u64,
    },
    RollbackSpeculativeStep {
        lease_id: u64,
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
        /// Transferred as raw trailing binary blobs in [`write_command_frame`] (bypassing JSON).
        #[serde(skip)]
        buffers: BTreeMap<String, Vec<u8>>,
        vars: BTreeMap<String, u64>,
        seq_count: usize,
        actual_seq_count: usize,
        total_tokens: usize,
        query_lens: Vec<u32>,
        tail_counts: Vec<usize>,
        read_sampled_tokens: bool,
        read_draft_logits: bool,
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
        media_spans: Vec<MediaSpan>,
        capacity_tokens: usize,
        timeout_ms: u64,
    },
    PdRevokeExport {
        req_id: u64,
        timeout_ms: u64,
    },
    SampleMemoryStatus,
    BeginPrepareWeights {
        weights_dir: PathBuf,
    },
    BeginPrepareGraphSwap {
        graph: StepGraph,
        extra_artifact_roots: Vec<PathBuf>,
    },
    PollPrepare,
    AbortPrepared,
    CommitPreparedWeights {
        new_epoch: u64,
    },
    CommitPreparedGraphSwap,
    Shutdown,
}

/// Reply returned by each worker process in response to one [`WorkerCommand`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum WorkerAck {
    Ok,
    PoolStats(WorkerPoolStats),
    Boundaries(Vec<(usize, Vec<WireTier>)>),
    Count(usize),
    Sealed {
        count: usize,
        meta: WorkerLeaseMeta,
    },
    Forked {
        src_meta: WorkerLeaseMeta,
        dst_meta: WorkerLeaseMeta,
        hydrated_tokens: usize,
    },
    Lease {
        meta: WorkerLeaseMeta,
        hydrated_tokens: usize,
    },
    Checkpoint {
        meta: WorkerLeaseMeta,
        token_len: usize,
        full_pages: usize,
        total_pages: usize,
        is_published: bool,
        has_slot: bool,
    },
    StepDone {
        step_us: u64,
        /// Populated strictly on `logits_rank` when `sampled_tokens` is `None`.
        logits_f32: Option<Vec<f32>>,
        /// Populated strictly on `logits_rank` when in-graph `SampledTokens` shortcut ran.
        sampled_tokens: Option<Vec<u32>>,
        /// Populated strictly on `logits_rank` when the dispatched program writes `DraftTokens`.
        draft_tokens_out: Option<(DraftLayout, Vec<u32>)>,
        /// Populated strictly on `logits_rank` when `read_draft_logits` and `DraftLogits` is written.
        draft_logits_out: Option<(DraftLayout, usize, Vec<f32>)>,
    },
    PdConnected {
        peer_node_id: u64,
    },
    PdExported {
        manifest: PdRankManifest,
    },
    MemoryStatus(WorkerMemorySnapshot),
    PreparePending,
    PrepareReady,
    /// Non-fatal preparation failure (never triggers whole-group worker SIGKILL).
    PrepareErr(WireDiagnostic),
    AdminCommitted(WorkerMemorySnapshot),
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

/// Encodes a [`WorkerCommand`] into a hybrid `[u32 json_len][json][u32 blob_count][blobs...]`
/// body so `ExecuteStep.buffers` (including multi-MB multimodal payloads) transfer as raw binary
/// without JSON integer-array serialization overhead.
pub(crate) fn encode_command_body(
    cmd: &WorkerCommand,
    subject: &str,
) -> Result<Vec<u8>, Diagnostic> {
    let json = serde_json::to_vec(cmd).map_err(|err| {
        Diagnostic::caller_api(
            subject,
            "serializable WorkerCommand header",
            err.to_string(),
            "failed serializing WorkerCommand JSON header",
        )
    })?;
    let blobs: Option<&BTreeMap<String, Vec<u8>>> = match cmd {
        WorkerCommand::ExecuteStep { buffers, .. } => Some(buffers),
        _ => None,
    };
    let blob_count = blobs.map_or(0, BTreeMap::len);
    let mut total_bytes = 4usize.saturating_add(json.len()).saturating_add(4usize);
    if let Some(map) = blobs {
        for (name, data) in map {
            total_bytes = total_bytes
                .saturating_add(4)
                .saturating_add(name.len())
                .saturating_add(8)
                .saturating_add(data.len());
        }
    }
    if total_bytes > MAX_FRAME_BYTES {
        return Err(Diagnostic::caller_api(
            subject,
            format!("<= {MAX_FRAME_BYTES} bytes"),
            format!("{total_bytes} bytes"),
            "cluster command frame exceeds maximum payload size",
        ));
    }

    let mut body = Vec::with_capacity(total_bytes);
    let json_len_u32 = u32::try_from(json.len()).unwrap_or(u32::MAX);
    let blob_count_u32 = u32::try_from(blob_count).unwrap_or(u32::MAX);
    body.extend_from_slice(&json_len_u32.to_le_bytes());
    body.extend_from_slice(&json);
    body.extend_from_slice(&blob_count_u32.to_le_bytes());
    if let Some(map) = blobs {
        for (name, data) in map {
            let name_len = u32::try_from(name.len()).unwrap_or(u32::MAX);
            let data_len = u64::try_from(data.len()).unwrap_or(u64::MAX);
            body.extend_from_slice(&name_len.to_le_bytes());
            body.extend_from_slice(name.as_bytes());
            body.extend_from_slice(&data_len.to_le_bytes());
            body.extend_from_slice(data);
        }
    }
    Ok(body)
}

/// Decodes a hybrid command body emitted by [`encode_command_body`].
pub(crate) fn decode_command_body(body: &[u8], subject: &str) -> Result<WorkerCommand, Diagnostic> {
    if body.len() < 8 {
        return Err(Diagnostic::cuda_driver(
            subject,
            "at least 8 bytes for binary command header",
            body.len().to_string(),
            "truncated cluster command frame",
        ));
    }
    let json_len = usize::try_from(u32::from_le_bytes([body[0], body[1], body[2], body[3]]))
        .unwrap_or(usize::MAX);
    let json_end = 4usize.saturating_add(json_len);
    let count_end = json_end.saturating_add(4);
    if count_end > body.len() {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("body length >= {count_end}"),
            body.len().to_string(),
            "cluster command JSON header length out of bounds",
        ));
    }
    let mut cmd: WorkerCommand = serde_json::from_slice(&body[4..json_end]).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "valid WorkerCommand JSON header",
            err.to_string(),
            "failed parsing WorkerCommand JSON header",
        )
    })?;
    let blob_count = usize::try_from(u32::from_le_bytes([
        body[json_end],
        body[json_end + 1],
        body[json_end + 2],
        body[json_end + 3],
    ]))
    .unwrap_or(usize::MAX);
    let mut cursor = count_end;
    let mut decoded_blobs = BTreeMap::new();
    for _ in 0..blob_count {
        if cursor.saturating_add(4) > body.len() {
            return Err(Diagnostic::cuda_driver(
                subject,
                "4-byte blob name length",
                "truncated frame",
                "truncated binary blob name length in cluster command",
            ));
        }
        let name_len = usize::try_from(u32::from_le_bytes([
            body[cursor],
            body[cursor + 1],
            body[cursor + 2],
            body[cursor + 3],
        ]))
        .unwrap_or(usize::MAX);
        cursor = cursor.saturating_add(4);
        let name_end = cursor.saturating_add(name_len);
        if name_end.saturating_add(8) > body.len() {
            return Err(Diagnostic::cuda_driver(
                subject,
                "valid binary blob name and length",
                "truncated frame",
                "truncated binary blob header in cluster command",
            ));
        }
        let name = std::str::from_utf8(&body[cursor..name_end])
            .map_err(|err| {
                Diagnostic::cuda_driver(
                    subject,
                    "UTF-8 buffer name",
                    err.to_string(),
                    "non-UTF-8 buffer name in binary cluster command",
                )
            })?
            .to_owned();
        cursor = name_end;
        let data_len = usize::try_from(u64::from_le_bytes([
            body[cursor],
            body[cursor + 1],
            body[cursor + 2],
            body[cursor + 3],
            body[cursor + 4],
            body[cursor + 5],
            body[cursor + 6],
            body[cursor + 7],
        ]))
        .unwrap_or(usize::MAX);
        cursor = cursor.saturating_add(8);
        let data_end = cursor.saturating_add(data_len);
        if data_end > body.len() {
            return Err(Diagnostic::cuda_driver(
                subject,
                format!("blob payload length {data_len} within frame"),
                format!("remaining {}", body.len().saturating_sub(cursor)),
                "truncated binary blob payload in cluster command",
            ));
        }
        decoded_blobs.insert(name, body[cursor..data_end].to_vec());
        cursor = data_end;
    }
    if cursor != body.len() {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("exact frame consumption ({} bytes)", body.len()),
            format!("consumed {cursor} bytes"),
            "unexpected trailing bytes in cluster command frame",
        ));
    }
    if !decoded_blobs.is_empty() {
        match &mut cmd {
            WorkerCommand::ExecuteStep { buffers, .. } => *buffers = decoded_blobs,
            _ => {
                return Err(Diagnostic::cuda_driver(
                    subject,
                    "ExecuteStep command when binary blobs are present",
                    "non-ExecuteStep command",
                    "unexpected trailing binary blobs on non-ExecuteStep command",
                ));
            }
        }
    }
    Ok(cmd)
}

pub(crate) fn write_command_frame(
    stream: &mut UnixStream,
    cmd: &WorkerCommand,
    subject: &str,
) -> Result<(), Diagnostic> {
    let body = encode_command_body(cmd, subject)?;
    let len = u32::try_from(body.len()).unwrap_or(u32::MAX);
    stream.write_all(&len.to_le_bytes()).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "writable cluster UnixStream",
            err.to_string(),
            "failed writing cluster command length (worker disconnected or timed out)",
        )
    })?;
    stream.write_all(&body).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "writable cluster UnixStream",
            err.to_string(),
            "failed writing cluster command body (worker disconnected or timed out)",
        )
    })
}

pub(crate) fn read_command_frame(
    stream: &mut UnixStream,
    subject: &str,
) -> Result<WorkerCommand, Diagnostic> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "readable cluster UnixStream command length",
            err.to_string(),
            "failed reading cluster command length (worker exited, crashed, or timed out)",
        )
    })?;
    let len = usize::try_from(u32::from_le_bytes(len_buf)).unwrap_or(usize::MAX);
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("command length in 1..={MAX_FRAME_BYTES}"),
            len.to_string(),
            "received invalid cluster command length",
        ));
    }
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "readable cluster UnixStream command body",
            err.to_string(),
            "failed reading cluster command body (worker exited, crashed, or timed out)",
        )
    })?;
    decode_command_body(&body, subject)
}

#[derive(Serialize, Deserialize)]
struct StepDoneBinaryHeader {
    step_us: u64,
    logits_len: Option<usize>,
    sampled_len: Option<usize>,
    draft_tokens_meta: Option<(DraftLayout, usize)>,
    draft_logits_meta: Option<(DraftLayout, usize, usize)>,
}

const ACK_TAG_JSON: u8 = 0;
const ACK_TAG_STEP_DONE_BINARY: u8 = 1;

fn append_u32_le_slice(dst: &mut Vec<u8>, src: &[u32]) {
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn append_f32_le_slice(dst: &mut Vec<u8>, src: &[f32]) {
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_u32_le_vec(
    body: &[u8],
    cursor: &mut usize,
    count: usize,
    subject: &str,
) -> Result<Vec<u32>, Diagnostic> {
    let bytes = count.saturating_mul(4);
    let end = cursor.saturating_add(bytes);
    if end > body.len() {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("{bytes} bytes of u32 binary ack payload"),
            format!("{} bytes remaining", body.len().saturating_sub(*cursor)),
            "truncated u32 binary payload in cluster ack",
        ));
    }
    let slice = &body[*cursor..end];
    let mut out = Vec::with_capacity(count);
    for chunk in slice.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    *cursor = end;
    Ok(out)
}

fn read_f32_le_vec(
    body: &[u8],
    cursor: &mut usize,
    count: usize,
    subject: &str,
) -> Result<Vec<f32>, Diagnostic> {
    let bytes = count.saturating_mul(4);
    let end = cursor.saturating_add(bytes);
    if end > body.len() {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("{bytes} bytes of f32 binary ack payload"),
            format!("{} bytes remaining", body.len().saturating_sub(*cursor)),
            "truncated f32 binary payload in cluster ack",
        ));
    }
    let slice = &body[*cursor..end];
    let mut out = Vec::with_capacity(count);
    for chunk in slice.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    *cursor = end;
    Ok(out)
}

/// Encodes a [`WorkerAck`] using raw IEEE-754 / LE binary sections for [`WorkerAck::StepDone`]
/// numeric payloads (avoiding JSON float-array blowup on large vocabularies).
pub(crate) fn encode_ack_body(ack: &WorkerAck, subject: &str) -> Result<Vec<u8>, Diagnostic> {
    match ack {
        WorkerAck::StepDone {
            step_us,
            logits_f32,
            sampled_tokens,
            draft_tokens_out,
            draft_logits_out,
        } => {
            let header = StepDoneBinaryHeader {
                step_us: *step_us,
                logits_len: logits_f32.as_ref().map(Vec::len),
                sampled_len: sampled_tokens.as_ref().map(Vec::len),
                draft_tokens_meta: draft_tokens_out
                    .as_ref()
                    .map(|(layout, vals)| (*layout, vals.len())),
                draft_logits_meta: draft_logits_out
                    .as_ref()
                    .map(|(layout, vocab, vals)| (*layout, *vocab, vals.len())),
            };
            let hdr_json = serde_json::to_vec(&header).map_err(|err| {
                Diagnostic::caller_api(
                    subject,
                    "serializable StepDoneBinaryHeader",
                    err.to_string(),
                    "failed serializing StepDone binary header",
                )
            })?;
            let num_words = logits_f32
                .as_ref()
                .map_or(0, Vec::len)
                .saturating_add(sampled_tokens.as_ref().map_or(0, Vec::len))
                .saturating_add(draft_tokens_out.as_ref().map_or(0, |(_, v)| v.len()))
                .saturating_add(draft_logits_out.as_ref().map_or(0, |(_, _, v)| v.len()));
            let total_bytes = 5usize
                .saturating_add(hdr_json.len())
                .saturating_add(num_words.saturating_mul(4));
            if total_bytes > MAX_FRAME_BYTES {
                return Err(Diagnostic::caller_api(
                    subject,
                    format!("<= {MAX_FRAME_BYTES} bytes"),
                    format!("{total_bytes} bytes"),
                    "cluster StepDone binary ack exceeds maximum frame size",
                ));
            }
            let mut body = Vec::with_capacity(total_bytes);
            body.push(ACK_TAG_STEP_DONE_BINARY);
            let hdr_len = u32::try_from(hdr_json.len()).unwrap_or(u32::MAX);
            body.extend_from_slice(&hdr_len.to_le_bytes());
            body.extend_from_slice(&hdr_json);
            if let Some(vals) = logits_f32 {
                append_f32_le_slice(&mut body, vals);
            }
            if let Some(vals) = sampled_tokens {
                append_u32_le_slice(&mut body, vals);
            }
            if let Some((_, vals)) = draft_tokens_out {
                append_u32_le_slice(&mut body, vals);
            }
            if let Some((_, _, vals)) = draft_logits_out {
                append_f32_le_slice(&mut body, vals);
            }
            Ok(body)
        }
        other => {
            let json = serde_json::to_vec(other).map_err(|err| {
                Diagnostic::caller_api(
                    subject,
                    "serializable WorkerAck",
                    err.to_string(),
                    "failed serializing WorkerAck JSON frame",
                )
            })?;
            let total = 1usize.saturating_add(json.len());
            if total > MAX_FRAME_BYTES {
                return Err(Diagnostic::caller_api(
                    subject,
                    format!("<= {MAX_FRAME_BYTES} bytes"),
                    format!("{total} bytes"),
                    "cluster ack frame exceeds maximum payload size",
                ));
            }
            let mut body = Vec::with_capacity(total);
            body.push(ACK_TAG_JSON);
            body.extend_from_slice(&json);
            Ok(body)
        }
    }
}

/// Decodes a [`WorkerAck`] body produced by [`encode_ack_body`].
pub(crate) fn decode_ack_body(body: &[u8], subject: &str) -> Result<WorkerAck, Diagnostic> {
    let Some(&tag) = body.first() else {
        return Err(Diagnostic::cuda_driver(
            subject,
            "non-empty cluster ack body",
            "0 bytes",
            "received empty cluster ack frame",
        ));
    };
    if tag == ACK_TAG_JSON {
        return serde_json::from_slice(&body[1..]).map_err(|err| {
            Diagnostic::cuda_driver(
                subject,
                "valid WorkerAck JSON frame",
                err.to_string(),
                "failed parsing WorkerAck JSON frame",
            )
        });
    }
    if tag != ACK_TAG_STEP_DONE_BINARY {
        return Err(Diagnostic::cuda_driver(
            subject,
            "ack tag 0 (JSON) or 1 (StepDone binary)",
            tag.to_string(),
            "unknown cluster ack frame tag",
        ));
    }
    if body.len() < 5 {
        return Err(Diagnostic::cuda_driver(
            subject,
            "at least 5 bytes for StepDone binary header",
            body.len().to_string(),
            "truncated StepDone binary ack frame",
        ));
    }
    let hdr_len = usize::try_from(u32::from_le_bytes([body[1], body[2], body[3], body[4]]))
        .unwrap_or(usize::MAX);
    let hdr_end = 5usize.saturating_add(hdr_len);
    if hdr_end > body.len() {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("ack body length >= {hdr_end}"),
            body.len().to_string(),
            "StepDone binary header length out of bounds",
        ));
    }
    let header: StepDoneBinaryHeader =
        serde_json::from_slice(&body[5..hdr_end]).map_err(|err| {
            Diagnostic::cuda_driver(
                subject,
                "valid StepDoneBinaryHeader JSON",
                err.to_string(),
                "failed parsing StepDone binary header",
            )
        })?;
    let mut cursor = hdr_end;
    let logits_f32 = match header.logits_len {
        Some(n) => Some(read_f32_le_vec(body, &mut cursor, n, subject)?),
        None => None,
    };
    let sampled_tokens = match header.sampled_len {
        Some(n) => Some(read_u32_le_vec(body, &mut cursor, n, subject)?),
        None => None,
    };
    let draft_tokens_out = match header.draft_tokens_meta {
        Some((layout, n)) => Some((layout, read_u32_le_vec(body, &mut cursor, n, subject)?)),
        None => None,
    };
    let draft_logits_out = match header.draft_logits_meta {
        Some((layout, vocab, n)) => Some((
            layout,
            vocab,
            read_f32_le_vec(body, &mut cursor, n, subject)?,
        )),
        None => None,
    };
    if cursor != body.len() {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("exact ack consumption ({} bytes)", body.len()),
            format!("consumed {cursor} bytes"),
            "unexpected trailing bytes in StepDone binary ack frame",
        ));
    }
    Ok(WorkerAck::StepDone {
        step_us: header.step_us,
        logits_f32,
        sampled_tokens,
        draft_tokens_out,
        draft_logits_out,
    })
}

pub(crate) fn write_ack_frame(
    stream: &mut UnixStream,
    ack: &WorkerAck,
    subject: &str,
) -> Result<(), Diagnostic> {
    let body = encode_ack_body(ack, subject)?;
    let len = u32::try_from(body.len()).unwrap_or(u32::MAX);
    stream.write_all(&len.to_le_bytes()).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "writable cluster UnixStream",
            err.to_string(),
            "failed writing cluster ack length (worker disconnected or timed out)",
        )
    })?;
    stream.write_all(&body).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "writable cluster UnixStream",
            err.to_string(),
            "failed writing cluster ack body (worker disconnected or timed out)",
        )
    })
}

pub(crate) fn read_ack_frame(
    stream: &mut UnixStream,
    subject: &str,
) -> Result<WorkerAck, Diagnostic> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "readable cluster UnixStream ack length",
            err.to_string(),
            "failed reading cluster ack length (worker exited, crashed, or timed out)",
        )
    })?;
    let len = usize::try_from(u32::from_le_bytes(len_buf)).unwrap_or(usize::MAX);
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(Diagnostic::cuda_driver(
            subject,
            format!("ack length in 1..={MAX_FRAME_BYTES}"),
            len.to_string(),
            "received invalid cluster ack length",
        ));
    }
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).map_err(|err| {
        Diagnostic::cuda_driver(
            subject,
            "readable cluster UnixStream ack body",
            err.to_string(),
            "failed reading cluster ack body (worker exited, crashed, or timed out)",
        )
    })?;
    decode_ack_body(&body, subject)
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

    #[test]
    fn binary_command_frame_roundtrips_multi_megabyte_buffers_without_json_bloat() {
        let mut buffers = BTreeMap::new();
        let big_payload: Vec<u8> = (0..(2 * 1024 * 1024))
            .map(|i| u8::try_from(i % 251).unwrap_or(0))
            .collect();
        buffers.insert("vision_pixels".to_owned(), big_payload.clone());
        buffers.insert("tokens".to_owned(), vec![1, 0, 0, 0, 2, 0, 0, 0]);
        let mut vars = BTreeMap::new();
        vars.insert("tokens".to_owned(), 2);

        let cmd = WorkerCommand::ExecuteStep {
            program_name: "step_mm".to_owned(),
            buffers,
            vars: vars.clone(),
            seq_count: 1,
            actual_seq_count: 1,
            total_tokens: 2,
            query_lens: vec![2],
            tail_counts: vec![1],
            read_sampled_tokens: false,
            read_draft_logits: false,
        };
        let encoded = encode_command_body(&cmd, "test.encode").expect("encode");
        // Verify raw binary overhead stays tiny (< 512 bytes over the 2 MiB payload).
        assert!(encoded.len() < big_payload.len() + 512);
        let decoded = decode_command_body(&encoded, "test.parse").expect("parse command");
        match decoded {
            WorkerCommand::ExecuteStep {
                program_name,
                buffers: out_bufs,
                vars: out_vars,
                tail_counts,
                ..
            } => {
                assert_eq!(program_name, "step_mm");
                assert_eq!(out_vars, vars);
                assert_eq!(tail_counts, vec![1]);
                assert_eq!(out_bufs.get("vision_pixels"), Some(&big_payload));
                assert_eq!(out_bufs.get("tokens"), Some(&vec![1, 0, 0, 0, 2, 0, 0, 0]));
            }
            other => panic!("unexpected decoded command: {other:?}"),
        }

        // Non-ExecuteStep commands also roundtrip with 0 blobs.
        let body = encode_command_body(&WorkerCommand::PollCache, "test.poll").expect("encode");
        assert!(matches!(
            decode_command_body(&body, "test.poll_parse").expect("parse command"),
            WorkerCommand::PollCache
        ));
    }

    #[test]
    fn binary_ack_frame_roundtrips_large_step_done_without_json_float_bloat() {
        let logits: Vec<f32> = (0..152_064).map(|i| (i as f32) * 0.001 - 75.0).collect();
        let draft_toks = vec![11u32, 22, 33];
        let draft_logits: Vec<f32> = (0..(3 * 152_064))
            .map(|i| (i as f32) * 0.0005 - 10.0)
            .collect();
        let raw_bytes = (logits.len() + draft_toks.len() + draft_logits.len()) * 4;
        let ack = WorkerAck::StepDone {
            step_us: 4321,
            logits_f32: Some(logits.clone()),
            sampled_tokens: None,
            draft_tokens_out: Some((DraftLayout::PerToken { k: 3 }, draft_toks.clone())),
            draft_logits_out: Some((
                DraftLayout::PerToken { k: 3 },
                152_064,
                draft_logits.clone(),
            )),
        };
        let encoded = encode_ack_body(&ack, "test.ack_encode").expect("encode ack");
        assert!(
            encoded.len() < raw_bytes + 256,
            "expected compact binary StepDone ack, got {} vs raw {}",
            encoded.len(),
            raw_bytes
        );
        let decoded = decode_ack_body(&encoded, "test.ack_parse").expect("parse ack");
        match decoded {
            WorkerAck::StepDone {
                step_us,
                logits_f32,
                sampled_tokens,
                draft_tokens_out,
                draft_logits_out,
            } => {
                assert_eq!(step_us, 4321);
                assert_eq!(logits_f32, Some(logits));
                assert_eq!(sampled_tokens, None);
                assert_eq!(
                    draft_tokens_out,
                    Some((DraftLayout::PerToken { k: 3 }, draft_toks))
                );
                assert_eq!(
                    draft_logits_out,
                    Some((DraftLayout::PerToken { k: 3 }, 152_064, draft_logits))
                );
            }
            other => panic!("unexpected decoded ack: {other:?}"),
        }

        // JSON-tagged acks (e.g. Sealed with updated WorkerLeaseMeta) also roundtrip cleanly.
        let sealed_meta = WorkerLeaseMeta {
            lease_id: 7,
            page_table: vec![42, 43],
            slot_id: Some(3),
            filled_len: 8,
            shared_pages: 2,
            capacity_pages: 4,
            tokens_per_page: 4,
            unpaged: false,
        };
        let sealed_enc = encode_ack_body(
            &WorkerAck::Sealed {
                count: 2,
                meta: sealed_meta.clone(),
            },
            "test.sealed_encode",
        )
        .expect("encode sealed");
        match decode_ack_body(&sealed_enc, "test.sealed_parse").expect("parse sealed") {
            WorkerAck::Sealed { count, meta } => {
                assert_eq!(count, 2);
                assert_eq!(meta.page_table, sealed_meta.page_table);
                assert_eq!(meta.slot_id, sealed_meta.slot_id);
            }
            other => panic!("unexpected sealed ack: {other:?}"),
        }
    }
}
