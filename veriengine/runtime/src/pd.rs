//! Transport-opaque disaggregated Prefill/Decode (P/D) endpoint configuration, handoff tokens,
//! and lock-free controller bridging continuous-batching schedulers with single-channel RDMA.

use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use veriengine_contract::{History, RequestId, TokenOutput};
use veriengine_cuda::CacheSession;
use veriengine_pool::{
    MediaSpan, PdExportStep, PdExportTicket, PdImportStep, PdPeerHandshakeFrame, PdRankManifest,
    Pool, PrefixHasher, begin_pd_export, begin_pd_import_with_media, cancel_pd_import,
    connect_pd_peer_qp, has_pending_pd_revokes, poll_pd_export, poll_pd_import,
    register_pd_peer_channel, revoke_pd_export,
};
use veriengine_step::Diagnostic;

const DEFAULT_RDMA_PORT: u8 = 1;
const DEFAULT_RDMA_GID_INDEX: u32 = 3;
const PD_MAGIC: [u8; 4] = *b"MKPD";
const PD_CONN_QUERY_RANKS: u8 = 0x00;
const PD_CONN_DATA_CHANNEL: u8 = 0x01;
const PD_CONN_QP_HANDSHAKE: u8 = 0x02;
const PD_TCP_TIMEOUT: Duration = Duration::from_secs(10);

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Transport-opaque RDMA P/D endpoint configuration attached to a scheduler backend.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdEndpointConfig {
    /// Logical cluster node identifier (must be distinct across communicating P/D peers).
    pub node_id: u64,
    /// Local TCP address for peer handshakes (use port `0` for an OS-assigned ephemeral port).
    pub bind_addr: SocketAddr,
    /// Optional explicit InfiniBand/RoCE HCA name (`None` auto-selects the NUMA-local active HCA).
    pub rdma_device: Option<String>,
    /// InfiniBand/RoCE HCA physical port (1-based, default `1`).
    pub rdma_port: u8,
    /// RoCE v2 GID table index (default `3`, or `VERICACHE_RDMA_GID_INDEX` when configured).
    pub rdma_gid_index: u32,
}

impl PdEndpointConfig {
    /// Creates an RDMA P/D endpoint configuration with NUMA-local HCA auto-selection.
    pub fn new(node_id: u64, bind_addr: SocketAddr) -> Self {
        let gid = std::env::var("VERICACHE_RDMA_GID_INDEX")
            .ok()
            .and_then(|raw| raw.parse::<u32>().ok())
            .unwrap_or(DEFAULT_RDMA_GID_INDEX);
        Self {
            node_id,
            bind_addr,
            rdma_device: None,
            rdma_port: DEFAULT_RDMA_PORT,
            rdma_gid_index: gid,
        }
    }

    /// Sets an explicit InfiniBand/RoCE HCA device name (for example, `"mlx5_1"`).
    pub fn with_rdma_device(mut self, device: impl Into<String>) -> Self {
        self.rdma_device = Some(device.into());
        self
    }

    /// Overrides the 1-based InfiniBand/RoCE HCA port number.
    pub const fn with_rdma_port(mut self, port: u8) -> Self {
        self.rdma_port = port;
        self
    }

    /// Overrides the RoCE v2 GID table index.
    pub const fn with_rdma_gid_index(mut self, gid_index: u32) -> Self {
        self.rdma_gid_index = gid_index;
        self
    }
}

/// Transport-opaque serializable handoff token transferring persistent KV and recurrent state
/// ownership from a producing cluster to a consuming cluster over a single verified RDMA channel.
#[must_use]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdHandoffToken {
    source_node_id: u64,
    prompt_tokens: Vec<u32>,
    #[serde(default)]
    media_spans: Vec<MediaSpan>,
    first_token: TokenOutput,
    pub(crate) rank_manifests: Vec<PdRankManifest>,
}

impl PdHandoffToken {
    pub(crate) fn new_with_media(
        source_node_id: u64,
        prompt_tokens: Vec<u32>,
        media_spans: Vec<MediaSpan>,
        first_token: TokenOutput,
        rank_manifests: Vec<PdRankManifest>,
    ) -> Self {
        Self {
            source_node_id,
            prompt_tokens,
            media_spans,
            first_token,
            rank_manifests,
        }
    }

    #[cfg(test)]
    pub(crate) fn new(
        source_node_id: u64,
        prompt_tokens: Vec<u32>,
        first_token: TokenOutput,
        rank_manifests: Vec<PdRankManifest>,
    ) -> Self {
        Self::new_with_media(
            source_node_id,
            prompt_tokens,
            Vec::new(),
            first_token,
            rank_manifests,
        )
    }

    /// Logical node identifier of the producing cluster.
    #[must_use]
    pub const fn source_node_id(&self) -> u64 {
        self.source_node_id
    }

    /// Exact prompt token slice captured by the transferred state.
    #[must_use]
    pub fn prompt_tokens(&self) -> &[u32] {
        &self.prompt_tokens
    }

    /// Multimodal [`MediaSpan`] descriptors folded into the transferred state's cache key.
    #[must_use]
    pub fn media_spans(&self) -> &[MediaSpan] {
        &self.media_spans
    }

    /// First token sampled at the end of prompt processing on the producer cluster.
    #[must_use]
    pub const fn first_token(&self) -> TokenOutput {
        self.first_token
    }

    /// Number of parallel worker ranks represented in this handoff token.
    #[must_use]
    pub fn rank_count(&self) -> usize {
        self.rank_manifests.len()
    }

    /// Builds the extended prompt `[prompt_tokens..., first_token]` (`len = P + 1`) expected by a
    /// standard continuous-batching scheduler on the consumer cluster.
    #[must_use]
    pub fn consumer_prompt_tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.prompt_tokens.len().saturating_add(1));
        out.extend_from_slice(&self.prompt_tokens);
        out.push(self.first_token.token_id);
        out
    }

    /// Builds the conversation [`History`] alignment required on the consumer cluster (`Boundary`
    /// at `prompt_tokens.len()` when `has_per_seq` is true, `Flat` otherwise).
    #[must_use]
    pub fn consumer_history(&self, has_per_seq: bool) -> History {
        if has_per_seq {
            History::Boundary {
                turn_end_tokens: vec![self.prompt_tokens.len()],
            }
        } else {
            History::Flat
        }
    }

    /// Serializes this handoff token to compact JSON for transmission between serving nodes.
    pub fn to_json(&self) -> Result<String, Diagnostic> {
        serde_json::to_string(self).map_err(|err| {
            Diagnostic::caller_api(
                "PdHandoffToken::to_json",
                "serializable PdHandoffToken",
                err.to_string(),
                "failed to serialize P/D handoff token",
            )
        })
    }

    /// Deserializes a handoff token from JSON emitted by [`Self::to_json`].
    pub fn from_json(raw: &str) -> Result<Self, Diagnostic> {
        serde_json::from_str(raw).map_err(|err| {
            Diagnostic::caller_api(
                "PdHandoffToken::from_json",
                "valid PdHandoffToken JSON",
                err.to_string(),
                "failed to deserialize P/D handoff token",
            )
        })
    }
}

pub(crate) enum PdBackendCmd {
    ConnectPeer {
        peer_addr: SocketAddr,
        reply: mpsc::SyncSender<Result<u64, Diagnostic>>,
    },
    RevokeExport {
        req_id: RequestId,
        reply: mpsc::SyncSender<Result<(), Diagnostic>>,
    },
}

struct PdControllerState {
    bound_addr: Option<SocketAddr>,
    node_id: Option<u64>,
    world_size: usize,
    weight_epoch: u64,
    pending_exports: BTreeMap<RequestId, u64>,
    completed_exports: BTreeMap<RequestId, PdHandoffToken>,
    pending_imports: BTreeMap<[u8; 32], VecDeque<(Option<RequestId>, PdHandoffToken)>>,
    cmd_tx: Option<Sender<PdBackendCmd>>,
    waker: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Thread-safe (`Clone + Send + Sync`) control handle coordinating RDMA peer links,
/// producer handoff exports, unilateral revocations, and consumer handoff imports alongside
/// any continuous-batching scheduler.
#[must_use]
#[derive(Clone)]
pub struct PdController {
    inner: Arc<Mutex<PdControllerState>>,
}

impl std::fmt::Debug for PdController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = lock_unpoisoned(&self.inner);
        f.debug_struct("PdController")
            .field("node_id", &guard.node_id)
            .field("world_size", &guard.world_size)
            .field("bound_addr", &guard.bound_addr)
            .finish()
    }
}

impl Default for PdController {
    fn default() -> Self {
        Self::new()
    }
}

impl PdController {
    /// Creates an unbound P/D controller ready to attach to a scheduler configuration.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(PdControllerState {
                bound_addr: None,
                node_id: None,
                world_size: 1,
                weight_epoch: 0,
                pending_exports: BTreeMap::new(),
                completed_exports: BTreeMap::new(),
                pending_imports: BTreeMap::new(),
                cmd_tx: None,
                waker: None,
            })),
        }
    }

    /// Returns the actual bound TCP discovery address once the backend has initialized.
    #[must_use]
    pub fn bound_addr(&self) -> Option<SocketAddr> {
        lock_unpoisoned(&self.inner).bound_addr
    }

    /// Returns this node's configured logical P/D node ID once initialized.
    #[must_use]
    pub fn node_id(&self) -> Option<u64> {
        lock_unpoisoned(&self.inner).node_id
    }

    /// Connects every local worker rank (`0..world_size`) to the remote peer listening at
    /// `peer_addr`, completing the 2-sided RC QP handshake (`INIT -> RTR -> RTS`) internally and
    /// returning the remote peer's logical `node_id`.
    pub fn connect_peer(&self, peer_addr: SocketAddr) -> Result<u64, Diagnostic> {
        let (tx, waker) = {
            let guard = lock_unpoisoned(&self.inner);
            (guard.cmd_tx.clone(), guard.waker.clone())
        };
        let Some(tx) = tx else {
            return Err(Diagnostic::caller_api(
                "PdController::connect_peer",
                "running scheduler backend bound to this PdController",
                "unbound controller",
                "PdController is not bound to an active scheduler",
            ));
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(PdBackendCmd::ConnectPeer {
            peer_addr,
            reply: reply_tx,
        })
        .map_err(|_| {
            Diagnostic::caller_api(
                "PdController::connect_peer",
                "live backend command channel",
                "disconnected",
                "backend exited before completing RDMA peer connection",
            )
        })?;
        if let Some(wake) = waker {
            wake();
        }
        reply_rx.recv_timeout(PD_TCP_TIMEOUT).map_err(|err| {
            Diagnostic::cuda_driver(
                "PdController::connect_peer",
                "peer RDMA QP handshake completion",
                err.to_string(),
                "timed out waiting for peer RDMA connection handshake",
            )
        })?
    }

    /// Marks `req_id` on a producer cluster so its published state is exported to `peer_node_id`
    /// upon completion of prompt processing.
    pub fn register_export(&self, req_id: RequestId, peer_node_id: u64) {
        lock_unpoisoned(&self.inner)
            .pending_exports
            .insert(req_id, peer_node_id);
    }

    /// Retrieves and removes the exported [`PdHandoffToken`] produced for `req_id`, if ready.
    #[must_use]
    pub fn take_exported_handoff(&self, req_id: RequestId) -> Option<PdHandoffToken> {
        lock_unpoisoned(&self.inner)
            .completed_exports
            .remove(&req_id)
    }

    /// Initiates unilateral hardware `LOCAL_INV` revocation on the producer cluster for all
    /// memory window grants associated with `req_id`, waiting until hardware CQEs retire.
    pub fn revoke_export(&self, req_id: RequestId) -> Result<(), Diagnostic> {
        let (tx, waker) = {
            let guard = lock_unpoisoned(&self.inner);
            (guard.cmd_tx.clone(), guard.waker.clone())
        };
        let Some(tx) = tx else {
            return Err(Diagnostic::caller_api(
                "PdController::revoke_export",
                "running scheduler backend bound to this PdController",
                "unbound controller",
                "PdController is not bound to an active scheduler",
            ));
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(PdBackendCmd::RevokeExport {
            req_id,
            reply: reply_tx,
        })
        .map_err(|_| {
            Diagnostic::caller_api(
                "PdController::revoke_export",
                "live backend command channel",
                "disconnected",
                "backend exited before revoking P/D export",
            )
        })?;
        if let Some(wake) = waker {
            wake();
        }
        reply_rx.recv_timeout(PD_TCP_TIMEOUT).map_err(|err| {
            Diagnostic::cuda_driver(
                "PdController::revoke_export",
                "RDMA LOCAL_INV revocation",
                err.to_string(),
                "timed out waiting for P/D export revocation",
            )
        })?
    }

    /// Registers `token` on a consumer cluster so the matching request submitted to the scheduler
    /// hydrates its remote persistent state through the verified RDMA channel, returning the
    /// extended `[prompt_tokens..., first_token]` slice for submission.
    pub fn register_import(&self, token: PdHandoffToken) -> Vec<u32> {
        self.register_import_inner(None, token)
    }

    /// Registers `token` tagged with `req_id` on a consumer cluster so queued cancellations via
    /// [`Self::cancel_pending_import`] can remove unconsumed imports deterministically without leaks.
    pub fn register_import_for_request(
        &self,
        req_id: RequestId,
        token: PdHandoffToken,
    ) -> Vec<u32> {
        self.register_import_inner(Some(req_id), token)
    }

    fn register_import_inner(&self, req_id: Option<RequestId>, token: PdHandoffToken) -> Vec<u32> {
        let extended = token.consumer_prompt_tokens();
        let digest = PrefixHasher::digest_of_with_media(&token.prompt_tokens, &token.media_spans);
        lock_unpoisoned(&self.inner)
            .pending_imports
            .entry(digest)
            .or_default()
            .push_back((req_id, token));
        extended
    }

    /// Removes any unconsumed pending import tagged with `req_id`, returning `true` if removed.
    pub fn cancel_pending_import(&self, req_id: RequestId) -> bool {
        let mut guard = lock_unpoisoned(&self.inner);
        let mut removed = false;
        guard.pending_imports.retain(|_, queue| {
            let before = queue.len();
            queue.retain(|(tagged, _)| *tagged != Some(req_id));
            if queue.len() != before {
                removed = true;
            }
            !queue.is_empty()
        });
        removed
    }

    /// Removes any pending or completed export state for `req_id`, returning the completed
    /// [`PdHandoffToken`] if export had already finished before cancellation.
    #[must_use]
    pub fn cancel_pending_export(&self, req_id: RequestId) -> Option<PdHandoffToken> {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.pending_exports.remove(&req_id);
        guard.completed_exports.remove(&req_id)
    }

    pub(crate) fn attach_backend(
        &self,
        node_id: u64,
        world_size: usize,
        bound_addr: SocketAddr,
        cmd_tx: Sender<PdBackendCmd>,
        waker: Arc<dyn Fn() + Send + Sync>,
    ) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.node_id = Some(node_id);
        guard.world_size = world_size;
        guard.bound_addr = Some(bound_addr);
        guard.cmd_tx = Some(cmd_tx);
        guard.waker = Some(waker);
    }

    pub(crate) fn detach_backend(&self) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.cmd_tx = None;
        guard.waker = None;
    }

    pub(crate) fn has_pending_export(&self, req_id: RequestId) -> bool {
        lock_unpoisoned(&self.inner)
            .pending_exports
            .contains_key(&req_id)
    }

    pub(crate) fn take_pending_export_peer(&self, req_id: RequestId) -> Option<u64> {
        lock_unpoisoned(&self.inner).pending_exports.remove(&req_id)
    }

    pub(crate) fn store_completed_export(&self, req_id: RequestId, token: PdHandoffToken) {
        lock_unpoisoned(&self.inner)
            .completed_exports
            .insert(req_id, token);
    }

    pub(crate) fn set_weight_epoch(&self, new_epoch: u64) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.weight_epoch = new_epoch;
        guard.pending_imports.retain(|_, queue| {
            queue.retain(|(_, t)| {
                !t.rank_manifests.is_empty()
                    && t.rank_manifests.iter().all(|m| m.weight_epoch == new_epoch)
            });
            !queue.is_empty()
        });
    }

    pub(crate) fn peek_import_for_prefix(
        &self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> Option<usize> {
        let eff = max_tokens.min(prompt_tokens.len());
        if eff == 0 {
            return None;
        }
        let guard = lock_unpoisoned(&self.inner);
        if guard.pending_imports.is_empty() {
            return None;
        }
        let current_epoch = guard.weight_epoch;
        let prefix = &prompt_tokens[..eff];
        let digest = PrefixHasher::digest_of_with_media(prefix, media_spans);
        guard
            .pending_imports
            .get(&digest)
            .and_then(|q| {
                q.iter().find(|(_, t)| {
                    t.prompt_tokens == prefix
                        && media_spans_equal_within(&t.media_spans, media_spans, eff)
                        && !t.rank_manifests.is_empty()
                        && t.rank_manifests
                            .iter()
                            .all(|m| m.weight_epoch == current_epoch)
                })
            })
            .map(|(_, t)| t.prompt_tokens.len())
    }

    pub(crate) fn take_import_for_prefix(
        &self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> Option<PdHandoffToken> {
        let eff = max_tokens.min(prompt_tokens.len());
        if eff == 0 {
            return None;
        }
        let mut guard = lock_unpoisoned(&self.inner);
        if guard.pending_imports.is_empty() {
            return None;
        }
        let current_epoch = guard.weight_epoch;
        let prefix = &prompt_tokens[..eff];
        let digest = PrefixHasher::digest_of_with_media(prefix, media_spans);
        let mut remove_key = false;
        let mut found = None;
        if let Some(queue) = guard.pending_imports.get_mut(&digest) {
            if let Some(pos) = queue.iter().position(|(_, t)| {
                t.prompt_tokens == prefix
                    && media_spans_equal_within(&t.media_spans, media_spans, eff)
                    && !t.rank_manifests.is_empty()
                    && t.rank_manifests
                        .iter()
                        .all(|m| m.weight_epoch == current_epoch)
            }) {
                found = queue.remove(pos).map(|(_, t)| t);
            }
            remove_key = queue.is_empty();
        }
        if remove_key {
            guard.pending_imports.remove(&digest);
        }
        found
    }
}

fn media_spans_equal_within(a: &[MediaSpan], b: &[MediaSpan], prefix_len: usize) -> bool {
    let mut ai = a
        .iter()
        .filter(|s| s.start_pos < prefix_len && s.end_pos() <= prefix_len);
    let mut bi = b
        .iter()
        .filter(|s| s.start_pos < prefix_len && s.end_pos() <= prefix_len);
    loop {
        match (ai.next(), bi.next()) {
            (Some(x), Some(y)) if x == y => {}
            (None, None) => return true,
            _ => return false,
        }
    }
}

/// Top-level cluster discovery TCP listener advertising `(node_id, rank_addrs)` so remote peers
/// connect each rank `r` directly to worker `r`'s RDMA handshake listener with zero FD passing.
pub(crate) struct PdDiscoveryServer {
    bound_addr: SocketAddr,
    stop: Arc<std::sync::atomic::AtomicBool>,
    join: Option<JoinHandle<()>>,
}

#[derive(Serialize, Deserialize)]
struct RankDiscoveryReply {
    node_id: u64,
    rank_addrs: Vec<SocketAddr>,
}

impl PdDiscoveryServer {
    pub(crate) fn start(
        bind_addr: SocketAddr,
        node_id: u64,
        rank_addrs: Vec<SocketAddr>,
    ) -> Result<Self, Diagnostic> {
        let listener = TcpListener::bind(bind_addr).map_err(|err| {
            Diagnostic::caller_api(
                format!("PdEndpointConfig.bind_addr({bind_addr})"),
                "bindable TCP discovery address",
                err.to_string(),
                "failed to bind P/D discovery TCP listener",
            )
        })?;
        let bound_addr = listener.local_addr().map_err(|err| {
            Diagnostic::caller_api(
                "PdDiscoveryServer::local_addr",
                "bound TCP socket address",
                err.to_string(),
                "failed reading bound P/D discovery address",
            )
        })?;
        let _ = listener.set_nonblocking(true);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let reply_bytes = serde_json::to_vec(&RankDiscoveryReply {
            node_id,
            rank_addrs,
        })
        .map_err(|err| {
            Diagnostic::caller_api(
                "PdDiscoveryServer::start",
                "serializable RankDiscoveryReply",
                err.to_string(),
                "failed serializing P/D discovery metadata",
            )
        })?;

        let join = thread::Builder::new()
            .name("veriengine-pd-discover".to_owned())
            .spawn(move || {
                while !stop_bg.load(std::sync::atomic::Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(PD_TCP_TIMEOUT));
                            let _ = stream.set_write_timeout(Some(PD_TCP_TIMEOUT));
                            let mut hdr = [0u8; 5];
                            if stream.read_exact(&mut hdr).is_ok()
                                && hdr[..4] == PD_MAGIC
                                && hdr[4] == PD_CONN_QUERY_RANKS
                            {
                                let len = u32::try_from(reply_bytes.len()).unwrap_or(u32::MAX);
                                let _ = stream.write_all(&len.to_le_bytes());
                                let _ = stream.write_all(&reply_bytes);
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|err| {
                Diagnostic::caller_api(
                    "PdDiscoveryServer::start",
                    "spawned discovery thread",
                    err.to_string(),
                    "failed spawning P/D discovery thread",
                )
            })?;

        Ok(Self {
            bound_addr,
            stop,
            join: Some(join),
        })
    }

    pub(crate) fn bound_addr(&self) -> SocketAddr {
        self.bound_addr
    }
}

impl Drop for PdDiscoveryServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        let _ = TcpStream::connect_timeout(&self.bound_addr, Duration::from_millis(50));
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Queries a remote peer's [`PdDiscoveryServer`] for its `(node_id, rank_addrs)`.
pub(crate) fn query_peer_rank_addrs(
    peer_addr: SocketAddr,
) -> Result<(u64, Vec<SocketAddr>), Diagnostic> {
    let mut stream = TcpStream::connect_timeout(&peer_addr, PD_TCP_TIMEOUT).map_err(|err| {
        Diagnostic::cuda_driver(
            format!("query_peer_rank_addrs({peer_addr})"),
            "reachable P/D peer discovery listener",
            err.to_string(),
            "failed connecting to P/D peer discovery endpoint",
        )
    })?;
    let _ = stream.set_read_timeout(Some(PD_TCP_TIMEOUT));
    let _ = stream.set_write_timeout(Some(PD_TCP_TIMEOUT));
    let mut req = [0u8; 5];
    req[..4].copy_from_slice(&PD_MAGIC);
    req[4] = PD_CONN_QUERY_RANKS;
    stream.write_all(&req).map_err(|err| {
        Diagnostic::cuda_driver(
            "query_peer_rank_addrs.write",
            "written discovery query",
            err.to_string(),
            "failed writing P/D discovery request",
        )
    })?;
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|err| {
        Diagnostic::cuda_driver(
            "query_peer_rank_addrs.read_len",
            "discovery reply length",
            err.to_string(),
            "failed reading P/D discovery reply length",
        )
    })?;
    let len = u32::from_le_bytes(len_buf) as usize;
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).map_err(|err| {
        Diagnostic::cuda_driver(
            "query_peer_rank_addrs.read_body",
            "discovery reply JSON",
            err.to_string(),
            "failed reading P/D discovery reply body",
        )
    })?;
    let reply: RankDiscoveryReply = serde_json::from_slice(&body).map_err(|err| {
        Diagnostic::cuda_driver(
            "query_peer_rank_addrs.parse",
            "valid RankDiscoveryReply JSON",
            err.to_string(),
            "corrupted P/D discovery reply",
        )
    })?;
    Ok((reply.node_id, reply.rank_addrs))
}

pub(crate) enum RankInboundConn {
    DataChannel {
        peer_node_id: u64,
        stream: TcpStream,
    },
    QpHandshake {
        peer_node_id: u64,
        remote_ep: PdPeerHandshakeFrame,
        reply_stream: TcpStream,
    },
}

/// Bundled arguments for [`PdRankRuntime::import_manifest_sync`].
pub(crate) struct PdImportSyncParams<'a> {
    pub(crate) manifest: &'a PdRankManifest,
    pub(crate) prompt_tokens: &'a [u32],
    pub(crate) media_spans: &'a [MediaSpan],
    pub(crate) capacity_tokens: usize,
    pub(crate) stream: Option<veriengine_pool::StreamId>,
    pub(crate) timeout: Duration,
}

/// Per-rank RDMA TCP acceptor running in each GPU worker (or single-GPU backend), forwarding
/// accepted `VeriCache` `TcpChannel` sockets and QP endpoint exchanges strictly to the owning
/// `CacheSession` thread.
pub(crate) struct PdRankRuntime {
    local_node_id: u64,
    bound_addr: SocketAddr,
    inbound_rx: Receiver<RankInboundConn>,
    local_eps: BTreeMap<u64, PdPeerHandshakeFrame>,
    active_exports: BTreeMap<RequestId, PdExportTicket>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl PdRankRuntime {
    pub(crate) fn start(
        bind_ip: std::net::IpAddr,
        local_node_id: u64,
        waker: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Self, Diagnostic> {
        let listener = TcpListener::bind(SocketAddr::new(bind_ip, 0)).map_err(|err| {
            Diagnostic::caller_api(
                "PdRankRuntime::start",
                "bindable per-rank TCP listener",
                err.to_string(),
                "failed binding per-rank P/D RDMA TCP listener",
            )
        })?;
        let bound_addr = listener.local_addr().map_err(|err| {
            Diagnostic::caller_api(
                "PdRankRuntime::local_addr",
                "bound socket address",
                err.to_string(),
                "failed querying per-rank P/D TCP address",
            )
        })?;
        let _ = listener.set_nonblocking(true);
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let join = thread::Builder::new()
            .name("veriengine-pd-rank-accept".to_owned())
            .spawn(move || {
                while !stop_bg.load(std::sync::atomic::Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_nodelay(true);
                            let _ = stream.set_read_timeout(Some(PD_TCP_TIMEOUT));
                            let _ = stream.set_write_timeout(Some(PD_TCP_TIMEOUT));
                            if let Ok(conn) = parse_rank_inbound(stream, local_node_id) {
                                if tx.send(conn).is_err() {
                                    break;
                                }
                                if let Some(ref wake) = waker {
                                    wake();
                                }
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|err| {
                Diagnostic::caller_api(
                    "PdRankRuntime::start",
                    "spawned rank accept thread",
                    err.to_string(),
                    "failed spawning per-rank P/D accept thread",
                )
            })?;

        Ok(Self {
            local_node_id,
            bound_addr,
            inbound_rx: rx,
            local_eps: BTreeMap::new(),
            active_exports: BTreeMap::new(),
            stop,
            join: Some(join),
        })
    }

    pub(crate) fn bound_addr(&self) -> SocketAddr {
        self.bound_addr
    }

    /// Drains all accepted peer channels and QP handshakes strictly on the owning `CacheSession` thread.
    pub(crate) fn poll_inbound(&mut self, session: &mut CacheSession) -> Result<(), Diagnostic> {
        while let Ok(conn) = self.inbound_rx.try_recv() {
            match conn {
                RankInboundConn::DataChannel {
                    peer_node_id,
                    stream,
                } => {
                    let local_ep =
                        register_pd_peer_channel(session.cache_mut(), peer_node_id, stream)
                            .map_err(crate::runner::map_pool_err)?;
                    self.local_eps.insert(peer_node_id, local_ep);
                }
                RankInboundConn::QpHandshake {
                    peer_node_id,
                    remote_ep,
                    mut reply_stream,
                } => {
                    let local_ep = self.local_eps.get(&peer_node_id).copied().ok_or_else(|| {
                        Diagnostic::caller_api(
                            "PdRankRuntime::poll_inbound",
                            format!("registered data channel for peer {peer_node_id}"),
                            "missing local_ep",
                            "received QP handshake before data channel registration",
                        )
                    })?;
                    connect_pd_peer_qp(session.cache_mut(), peer_node_id, remote_ep)
                        .map_err(crate::runner::map_pool_err)?;
                    let payload = serde_json::to_vec(&local_ep).map_err(|err| {
                        Diagnostic::caller_api(
                            "PdRankRuntime::qp_reply",
                            "serializable PdPeerHandshakeFrame",
                            err.to_string(),
                            "failed serializing local QP endpoint",
                        )
                    })?;
                    let len_u32 = u32::try_from(payload.len()).unwrap_or(u32::MAX);
                    let mut hdr = [0u8; 12];
                    hdr[..8].copy_from_slice(&self.local_node_id.to_le_bytes());
                    hdr[8..12].copy_from_slice(&len_u32.to_le_bytes());
                    reply_stream.write_all(&hdr).map_err(|err| {
                        Diagnostic::cuda_driver(
                            "PdRankRuntime::qp_reply.hdr",
                            "written reply header",
                            err.to_string(),
                            "failed writing QP reply header",
                        )
                    })?;
                    reply_stream.write_all(&payload).map_err(|err| {
                        Diagnostic::cuda_driver(
                            "PdRankRuntime::qp_reply.body",
                            "written reply body",
                            err.to_string(),
                            "failed writing QP reply body",
                        )
                    })?;
                }
            }
        }
        Ok(())
    }

    /// Connects this rank to a remote rank's `PdRankRuntime` TCP address (`peer_rank_addr`).
    pub(crate) fn connect_to_peer_rank(
        &mut self,
        session: &mut CacheSession,
        peer_rank_addr: SocketAddr,
    ) -> Result<u64, Diagnostic> {
        let (peer_node_id, stream) = dial_rank_data_channel(peer_rank_addr, self.local_node_id)?;
        let local_ep = register_pd_peer_channel(session.cache_mut(), peer_node_id, stream)
            .map_err(crate::runner::map_pool_err)?;
        self.local_eps.insert(peer_node_id, local_ep);
        let (confirmed_node, remote_ep) =
            exchange_rank_qp_handshake(peer_rank_addr, self.local_node_id, local_ep)?;
        if confirmed_node != peer_node_id {
            return Err(Diagnostic::cuda_driver(
                "PdRankRuntime::connect_to_peer_rank",
                format!("peer node_id {peer_node_id}"),
                confirmed_node.to_string(),
                "peer node_id mismatch between data channel and QP handshake",
            ));
        }
        connect_pd_peer_qp(session.cache_mut(), peer_node_id, remote_ep)
            .map_err(crate::runner::map_pool_err)?;
        Ok(peer_node_id)
    }

    /// Exports a published checkpoint to `peer_node_id`, waiting strictly until hardware Type-2B
    /// MW bind CQEs complete before returning [`PdRankManifest`] and storing its `PdExportTicket`.
    pub(crate) fn export_checkpoint_sync(
        &mut self,
        pool: &Pool,
        session: &mut CacheSession,
        req_id: RequestId,
        ckpt: &veriengine_pool::Checkpoint,
        peer_node_id: u64,
        timeout: Duration,
    ) -> Result<PdRankManifest, Diagnostic> {
        let deadline = Instant::now() + timeout;
        while !ckpt.is_published() {
            if Instant::now() >= deadline {
                return Err(Diagnostic::cuda_driver(
                    "PdRankRuntime::export_checkpoint_sync",
                    "Published checkpoint within timeout",
                    "Sealing",
                    "timed out waiting for checkpoint to reach Published before P/D export",
                ));
            }
            self.poll_inbound(session)?;
            let _ = pool
                .poll(session.cache_mut())
                .map_err(crate::runner::map_pool_err)?;
            thread::sleep(Duration::from_micros(200));
        }
        let mut job = begin_pd_export(
            pool,
            session.cache_mut(),
            ckpt,
            self.local_node_id,
            peer_node_id,
        )
        .map_err(crate::runner::map_pool_err)?;
        loop {
            self.poll_inbound(session)?;
            match poll_pd_export(pool, session.cache_mut(), job)
                .map_err(crate::runner::map_pool_err)?
            {
                PdExportStep::Ready { manifest, ticket } => {
                    self.active_exports.insert(req_id, ticket);
                    return Ok(manifest);
                }
                PdExportStep::Pending(next) => {
                    job = next;
                    if Instant::now() >= deadline {
                        return Err(Diagnostic::cuda_driver(
                            "PdRankRuntime::export_checkpoint_sync",
                            "completed RDMA Type-2B MW bind CQEs",
                            "pending",
                            "timed out waiting for P/D RDMA MW bind completion",
                        ));
                    }
                    thread::sleep(Duration::from_micros(200));
                }
            }
        }
    }

    /// Imports remote pages + optional `PerSeq` slot described by `manifest` via `VeriCache::StageDag`.
    pub(crate) fn import_manifest_sync(
        &mut self,
        pool: &Pool,
        session: &mut CacheSession,
        params: PdImportSyncParams<'_>,
    ) -> Result<veriengine_pool::HydrateResult, Diagnostic> {
        let deadline = Instant::now() + params.timeout;
        let mut job = begin_pd_import_with_media(
            pool,
            session.cache_mut(),
            params.manifest,
            params.prompt_tokens,
            params.media_spans,
            params.capacity_tokens,
            params.stream,
        )
        .map_err(crate::runner::map_pool_err)?;
        loop {
            self.poll_inbound(session)?;
            match poll_pd_import(pool, session.cache_mut(), job) {
                Ok(PdImportStep::Ready(res)) => return Ok(*res),
                Ok(PdImportStep::Pending(next)) => {
                    job = next;
                    if Instant::now() >= deadline {
                        cancel_pd_import(pool, session.cache_mut(), job);
                        return Err(Diagnostic::cuda_driver(
                            "PdRankRuntime::import_manifest_sync",
                            "completed P/D RDMA StageDag hydration",
                            "pending",
                            "timed out waiting for P/D RDMA import completion",
                        ));
                    }
                    thread::sleep(Duration::from_micros(200));
                }
                Err(err) => return Err(crate::runner::map_pool_err(err)),
            }
        }
    }

    /// Revokes all Type-2B MW grants held for `req_id` and waits until `LOCAL_INV` CQEs retire.
    pub(crate) fn revoke_export_sync(
        &mut self,
        pool: &Pool,
        session: &mut CacheSession,
        req_id: RequestId,
        timeout: Duration,
    ) -> Result<(), Diagnostic> {
        if let Some(ticket) = self.active_exports.remove(&req_id) {
            let _ = revoke_pd_export(pool, session.cache_mut(), ticket)
                .map_err(crate::runner::map_pool_err)?;
        }
        let deadline = Instant::now() + timeout;
        while has_pending_pd_revokes(pool) {
            if Instant::now() >= deadline {
                return Err(Diagnostic::cuda_driver(
                    "PdRankRuntime::revoke_export_sync",
                    "completed IBTA LOCAL_INV revocation CQEs",
                    "pending",
                    "timed out waiting for RDMA LOCAL_INV revocation retirement",
                ));
            }
            self.poll_inbound(session)?;
            let _ = pool
                .poll(session.cache_mut())
                .map_err(crate::runner::map_pool_err)?;
            thread::sleep(Duration::from_micros(200));
        }
        Ok(())
    }
}

impl Drop for PdRankRuntime {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        let _ = TcpStream::connect_timeout(&self.bound_addr, Duration::from_millis(50));
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn parse_rank_inbound(
    mut stream: TcpStream,
    local_node_id: u64,
) -> Result<RankInboundConn, std::io::Error> {
    let mut hdr = [0u8; 13];
    stream.read_exact(&mut hdr)?;
    if hdr[..4] != PD_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid P/D rank TCP magic",
        ));
    }
    let kind = hdr[4];
    let peer_node_id = u64::from_le_bytes([
        hdr[5], hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11], hdr[12],
    ]);
    match kind {
        PD_CONN_DATA_CHANNEL => {
            // Reply with our node_id before either side wraps the socket in VeriCache TcpChannel.
            stream.write_all(&local_node_id.to_le_bytes())?;
            Ok(RankInboundConn::DataChannel {
                peer_node_id,
                stream,
            })
        }
        PD_CONN_QP_HANDSHAKE => {
            let mut len_buf = [0u8; 4];
            stream.read_exact(&mut len_buf)?;
            let len = u32::from_le_bytes(len_buf) as usize;
            if len == 0 || len > 16 * 1024 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid QP handshake frame length",
                ));
            }
            let mut body = vec![0u8; len];
            stream.read_exact(&mut body)?;
            let remote_ep: PdPeerHandshakeFrame = serde_json::from_slice(&body)
                .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
            Ok(RankInboundConn::QpHandshake {
                peer_node_id,
                remote_ep,
                reply_stream: stream,
            })
        }
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "unknown P/D rank connection kind",
        )),
    }
}

fn dial_rank_data_channel(
    peer_rank_addr: SocketAddr,
    local_node_id: u64,
) -> Result<(u64, TcpStream), Diagnostic> {
    let mut stream =
        TcpStream::connect_timeout(&peer_rank_addr, PD_TCP_TIMEOUT).map_err(|err| {
            Diagnostic::cuda_driver(
                format!("dial_rank_data_channel({peer_rank_addr})"),
                "reachable remote rank P/D listener",
                err.to_string(),
                "failed connecting data channel to remote rank",
            )
        })?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(PD_TCP_TIMEOUT));
    let _ = stream.set_write_timeout(Some(PD_TCP_TIMEOUT));
    let mut hdr = [0u8; 13];
    hdr[..4].copy_from_slice(&PD_MAGIC);
    hdr[4] = PD_CONN_DATA_CHANNEL;
    hdr[5..13].copy_from_slice(&local_node_id.to_le_bytes());
    stream.write_all(&hdr).map_err(|err| {
        Diagnostic::cuda_driver(
            "dial_rank_data_channel.write",
            "written 13-byte header",
            err.to_string(),
            "failed writing rank data-channel header",
        )
    })?;
    let mut peer_buf = [0u8; 8];
    stream.read_exact(&mut peer_buf).map_err(|err| {
        Diagnostic::cuda_driver(
            "dial_rank_data_channel.read_node_id",
            "8-byte remote node_id",
            err.to_string(),
            "failed reading remote rank node_id",
        )
    })?;
    Ok((u64::from_le_bytes(peer_buf), stream))
}

fn exchange_rank_qp_handshake(
    peer_rank_addr: SocketAddr,
    local_node_id: u64,
    local_ep: PdPeerHandshakeFrame,
) -> Result<(u64, PdPeerHandshakeFrame), Diagnostic> {
    let mut stream =
        TcpStream::connect_timeout(&peer_rank_addr, PD_TCP_TIMEOUT).map_err(|err| {
            Diagnostic::cuda_driver(
                format!("exchange_rank_qp_handshake({peer_rank_addr})"),
                "reachable remote rank P/D listener",
                err.to_string(),
                "failed connecting for rank QP handshake",
            )
        })?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(PD_TCP_TIMEOUT));
    let _ = stream.set_write_timeout(Some(PD_TCP_TIMEOUT));
    let payload = serde_json::to_vec(&local_ep).map_err(|err| {
        Diagnostic::caller_api(
            "exchange_rank_qp_handshake",
            "serializable PdPeerHandshakeFrame",
            err.to_string(),
            "failed serializing local QP frame",
        )
    })?;
    let mut hdr = [0u8; 13];
    hdr[..4].copy_from_slice(&PD_MAGIC);
    hdr[4] = PD_CONN_QP_HANDSHAKE;
    hdr[5..13].copy_from_slice(&local_node_id.to_le_bytes());
    stream.write_all(&hdr).map_err(|err| {
        Diagnostic::cuda_driver(
            "exchange_rank_qp_handshake.hdr",
            "written handshake header",
            err.to_string(),
            "failed writing rank QP handshake header",
        )
    })?;
    let len_u32 = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    stream.write_all(&len_u32.to_le_bytes()).map_err(|err| {
        Diagnostic::cuda_driver(
            "exchange_rank_qp_handshake.len",
            "written payload length",
            err.to_string(),
            "failed writing rank QP payload length",
        )
    })?;
    stream.write_all(&payload).map_err(|err| {
        Diagnostic::cuda_driver(
            "exchange_rank_qp_handshake.body",
            "written QP payload",
            err.to_string(),
            "failed writing rank QP payload",
        )
    })?;
    let mut reply_hdr = [0u8; 12];
    stream.read_exact(&mut reply_hdr).map_err(|err| {
        Diagnostic::cuda_driver(
            "exchange_rank_qp_handshake.read_hdr",
            "12-byte QP reply header",
            err.to_string(),
            "failed reading remote QP reply header",
        )
    })?;
    let remote_node_id = u64::from_le_bytes([
        reply_hdr[0],
        reply_hdr[1],
        reply_hdr[2],
        reply_hdr[3],
        reply_hdr[4],
        reply_hdr[5],
        reply_hdr[6],
        reply_hdr[7],
    ]);
    let reply_len =
        u32::from_le_bytes([reply_hdr[8], reply_hdr[9], reply_hdr[10], reply_hdr[11]]) as usize;
    let mut reply_buf = vec![0u8; reply_len];
    stream.read_exact(&mut reply_buf).map_err(|err| {
        Diagnostic::cuda_driver(
            "exchange_rank_qp_handshake.read_body",
            "remote PdPeerHandshakeFrame JSON",
            err.to_string(),
            "failed reading remote QP frame body",
        )
    })?;
    let remote_ep: PdPeerHandshakeFrame = serde_json::from_slice(&reply_buf).map_err(|err| {
        Diagnostic::cuda_driver(
            "exchange_rank_qp_handshake.parse",
            "valid PdPeerHandshakeFrame JSON",
            err.to_string(),
            "corrupted remote QP frame",
        )
    })?;
    Ok((remote_node_id, remote_ep))
}

/// Receiver paired with [`PdController`] inside a backend loop.
pub(crate) type PdCmdRx = Receiver<PdBackendCmd>;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_handoff(prompt: Vec<u32>, first_id: u32) -> PdHandoffToken {
        PdHandoffToken::new(
            7,
            prompt.clone(),
            TokenOutput {
                token_id: first_id,
                logprob: None,
            },
            vec![PdRankManifest {
                source_node_id: 7,
                layout_fingerprint: [1u8; 32],
                weight_epoch: 0,
                tokens_per_page: 4,
                token_len: prompt.len(),
                page_grants: Vec::new(),
                per_seq_grant: None,
            }],
        )
    }

    #[test]
    fn pd_controller_queues_duplicate_concurrent_prompts_fifo() {
        let ctrl = PdController::new();
        let prompt = vec![11u32, 22, 33, 44, 55];
        let ext1 = ctrl.register_import(sample_handoff(prompt.clone(), 101));
        let ext2 = ctrl.register_import(sample_handoff(prompt.clone(), 202));
        assert_eq!(ext1, vec![11, 22, 33, 44, 55, 101]);
        assert_eq!(ext2, vec![11, 22, 33, 44, 55, 202]);

        assert_eq!(ctrl.peek_import_for_prefix(&ext1, &[], 5), Some(5));
        let t1 = ctrl
            .take_import_for_prefix(&ext1, &[], 5)
            .expect("first FIFO");
        assert_eq!(t1.first_token().token_id, 101);
        assert_eq!(ctrl.peek_import_for_prefix(&ext2, &[], 5), Some(5));
        let t2 = ctrl
            .take_import_for_prefix(&ext2, &[], 5)
            .expect("second FIFO");
        assert_eq!(t2.first_token().token_id, 202);
        assert_eq!(ctrl.peek_import_for_prefix(&ext2, &[], 5), None);
    }
}
