//! Verified RDMA Type-2B memory window, RC QP peer, GDR flush, and non-blocking TCP control gate.
use crate::sys::bootstrap_ffi::SlotStateMirror;
use crate::sys::cuda_ffi::{self, CudaDeviceSlab, GdrWritesOrdering};
use crate::sys::host_ffi::HostSlab;
use crate::sys::rdma_ffi::{
    self, QpEndpointFrame, RdmaCompletion, RdmaCq, RdmaDevice, RdmaDeviceCaps, RdmaMr, RdmaMw,
    RdmaPd, RdmaPortInfo, RdmaQp, TcpChannel, WrKind, IBV_WC_SUCCESS,
};
use crate::sys::DriverError;
#[cfg(verus_only)]
use crate::types::{
    lemma_pin_monotone_after_rollback, lemma_pin_monotone_refl, lemma_pin_monotone_trans,
};
use crate::types::{map_monitor_err, DriverPollReport};
use vericache_kernel::monitor::SlotMonitor;
#[cfg(verus_only)]
use vericache_kernel::provenance::KnowledgeLedger;
use vericache_kernel::provenance::ShareLease;
use vericache_kernel::rdma::wire_cap::{
    decode_frame, encode_frame, CapWireFrame, GrantCapFrame, ReleaseCapFrame,
};
use vericache_kernel::rdma::MwId;
#[cfg(verus_only)]
use vericache_kernel::rdma::MwState;
use vericache_kernel::slot::{MutTicket, PinTicket};
#[cfg(verus_only)]
use vericache_kernel::timeline::timelines_monotone;
use vericache_kernel::timeline::TimelineKind;
use vericache_kernel::types::{
    ScopedKey, SlotId, SubRange, Ticket, TierId, STATE_PUBLISHED, STATE_SEALING,
};
use vericache_tokens::storage_domain::NodeId;
use vstd::prelude::*;

verus! {

const DEFAULT_CQ_DEPTH: i32 = 512;

const DEFAULT_QP_WR: u32 = 256;

const DEFAULT_QP_SGE: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalMwPhase {
    Binding,
    Bound,
    Revoking,
}

struct RdmaDeviceCtx {
    device: RdmaDevice,
    pd: RdmaPd,
    cq: RdmaCq,
    port: u8,
    gid_index: u32,
    local_gid: [u8; 16],
    port_info: RdmaPortInfo,
    caps: RdmaDeviceCaps,
}

struct RdmaPeer {
    peer_node: NodeId,
    channel: TcpChannel,
    qp: Option<RdmaQp>,
    timeline: u16,
    remote_ep: Option<QpEndpointFrame>,
}

struct ActiveMw {
    mw_id: MwId,
    grant_tag: u64,
    peer_node: NodeId,
    slot: SlotId,
    mw: RdmaMw,
    bind_cookie: u64,
    revoke_cookie: u64,
    grant_frame: GrantCapFrame,
    lease: Tracked<Option<ShareLease>>,
    phase: LocalMwPhase,
}

struct PendingPull {
    cookie_id: u64,
    peer_node: NodeId,
    grant_tag: u64,
    dst_slot: SlotId,
    dst_is_gpu: bool,
    dst_device: u32,
    ticket: Ticket,
}

/// Verified RDMA backend coordinator owned by `DriverGate`.
pub struct RdmaGate {
    device_ctx: Option<RdmaDeviceCtx>,
    tier_mrs: Vec<Option<RdmaMr>>,
    peers: Vec<RdmaPeer>,
    active_mws: Vec<ActiveMw>,
    pending_pulls: Vec<PendingPull>,
    next_cookie: u64,
}

impl RdmaGate {
    pub closed spec fn well_formed(&self, monitor: &SlotMonitor) -> bool {
        &&& self.tier_mrs@.len() == monitor.tier_count_spec()
        &&& forall|i: int|
            0 <= i < self.peers@.len() ==> {
                let p = #[trigger] self.peers@[i];
                (p.timeline as usize) < monitor.timelines_spec().count_spec()
                    && monitor.timelines_spec().kind_spec(p.timeline) == (TimelineKind::RdmaQp {
                    peer_node: p.peer_node,
                })
            }
        &&& forall|i: int|
            0 <= i < self.active_mws@.len() ==> {
                let amw = #[trigger] self.active_mws@[i];
                monitor.mws_spec().valid_mw_id(amw.mw_id) && monitor.mws_spec().entry_spec(
                    amw.mw_id,
                ).state != MwState::Free && ((amw.phase != LocalMwPhase::Revoking)
                    <==> amw.lease@ is Some) && (amw.lease@ matches Some(l)
                    ==> monitor.valid_mw_lease(amw.mw_id, &l))
            }
        &&& forall|i: int, j: int|
            0 <= i < j < self.active_mws@.len() ==> (#[trigger] self.active_mws@[i]).mw_id != (
            #[trigger] self.active_mws@[j]).mw_id
    }

    pub closed spec fn peer_count_spec(&self) -> nat {
        self.peers@.len()
    }

    pub proof fn lemma_preserve_monotone(&self, before: &SlotMonitor, after: &SlotMonitor)
        requires
            before.well_formed(),
            self.well_formed(before),
            after.identity_preserved(before),
            after.tier_count_spec() == before.tier_count_spec(),
            after.mws_spec() == before.mws_spec(),
            after.slots_spec().len_spec() >= before.slots_spec().len_spec(),
            forall|s: SlotId|
                before.slots_spec().valid_slot_id(s)
                    ==> #[trigger] after.slots_spec().slot_loc_spec(s)
                    == before.slots_spec().slot_loc_spec(s),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
        ensures
            self.well_formed(after),
    {
        assert forall|i: int| 0 <= i < self.peers@.len() implies {
            let p = #[trigger] self.peers@[i];
            (p.timeline as usize) < after.timelines_spec().count_spec()
                && after.timelines_spec().kind_spec(p.timeline) == (TimelineKind::RdmaQp {
                peer_node: p.peer_node,
            })
        } by {
            let p = self.peers@[i];
            assert((p.timeline as usize) < before.timelines_spec().count_spec());
        }
        assert forall|i: int| 0 <= i < self.active_mws@.len() implies {
            let amw = #[trigger] self.active_mws@[i];
            after.mws_spec().valid_mw_id(amw.mw_id) && after.mws_spec().entry_spec(amw.mw_id).state
                != MwState::Free && (amw.lease@ matches Some(l) ==> after.valid_mw_lease(
                amw.mw_id,
                &l,
            ))
        } by {
            let amw = self.active_mws@[i];
            if let Some(l) = amw.lease@ {
                after.lemma_mws_unchanged_preserves_lease(before, amw.mw_id, &l);
            }
        }
    }

    proof fn lemma_preserve_mw_except(
        &self,
        before: &SlotMonitor,
        after: &SlotMonitor,
        changed: MwId,
        skip_idx: int,
    )
        requires
            before.well_formed(),
            self.well_formed(before),
            after.identity_preserved(before),
            after.tier_count_spec() == before.tier_count_spec(),
            after.mws_spec().unchanged_except(&before.mws_spec(), changed),
            after.slots_spec().len_spec() >= before.slots_spec().len_spec(),
            forall|s: SlotId|
                before.slots_spec().valid_slot_id(s)
                    ==> #[trigger] after.slots_spec().slot_loc_spec(s)
                    == before.slots_spec().slot_loc_spec(s),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
            forall|i: int|
                0 <= i < self.active_mws@.len() && i != skip_idx ==> (
                #[trigger] self.active_mws@[i]).mw_id != changed,
        ensures
            forall|i: int|
                0 <= i < self.active_mws@.len() && i != skip_idx ==> {
                    let amw = #[trigger] self.active_mws@[i];
                    after.mws_spec().valid_mw_id(amw.mw_id) && after.mws_spec().entry_spec(
                        amw.mw_id,
                    ).state != MwState::Free && (amw.lease@ matches Some(l)
                        ==> after.valid_mw_lease(amw.mw_id, &l))
                },
    {
        assert forall|i: int| 0 <= i < self.active_mws@.len() && i != skip_idx implies {
            let amw = #[trigger] self.active_mws@[i];
            after.mws_spec().valid_mw_id(amw.mw_id) && after.mws_spec().entry_spec(amw.mw_id).state
                != MwState::Free && (amw.lease@ matches Some(l) ==> after.valid_mw_lease(
                amw.mw_id,
                &l,
            ))
        } by {
            let amw = self.active_mws@[i];
            assert(after.mws_spec().entry_spec(amw.mw_id) == before.mws_spec().entry_spec(
                amw.mw_id,
            ));
            if let Some(l) = amw.lease@ {
                after.lemma_mws_unchanged_except_preserves_lease(before, changed, amw.mw_id, &l);
            }
        }
    }

    pub(crate) fn new() -> (r: Self)
        ensures
            forall|m: &SlotMonitor| m.tier_count_spec() == 0 ==> #[trigger] r.well_formed(m),
    {
        Self {
            device_ctx: None,
            tier_mrs: Vec::new(),
            peers: Vec::new(),
            active_mws: Vec::new(),
            pending_pulls: Vec::new(),
            next_cookie: 1,
        }
    }

    pub fn on_tier_registered(
        &mut self,
        mr_opt: Option<RdmaMr>,
        Ghost(before): Ghost<&SlotMonitor>,
        Ghost(after): Ghost<&SlotMonitor>,
    )
        requires
            before.well_formed(),
            old(self).well_formed(before),
            after.identity_preserved(before),
            after.tier_count_spec() == before.tier_count_spec() + 1,
            after.mws_spec() == before.mws_spec(),
            after.slots_spec().len_spec() >= before.slots_spec().len_spec(),
            forall|s: SlotId|
                before.slots_spec().valid_slot_id(s)
                    ==> #[trigger] after.slots_spec().slot_loc_spec(s)
                    == before.slots_spec().slot_loc_spec(s),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
        ensures
            final(self).well_formed(after),
    {
        self.tier_mrs.push(mr_opt);
        proof {
            assert forall|i: int| 0 <= i < self.peers@.len() implies {
                let p = #[trigger] self.peers@[i];
                (p.timeline as usize) < after.timelines_spec().count_spec()
                    && after.timelines_spec().kind_spec(p.timeline) == (TimelineKind::RdmaQp {
                    peer_node: p.peer_node,
                })
            } by {
                let p = self.peers@[i];
                assert((p.timeline as usize) < before.timelines_spec().count_spec());
            }
            assert forall|i: int| 0 <= i < self.active_mws@.len() implies {
                let amw = #[trigger] self.active_mws@[i];
                after.mws_spec().valid_mw_id(amw.mw_id) && after.mws_spec().entry_spec(
                    amw.mw_id,
                ).state != MwState::Free && (amw.lease@ matches Some(l) ==> after.valid_mw_lease(
                    amw.mw_id,
                    &l,
                ))
            } by {
                let amw = self.active_mws@[i];
                if let Some(l) = amw.lease@ {
                    after.lemma_mws_unchanged_preserves_lease(before, amw.mw_id, &l);
                }
            }
        }
    }

    pub fn try_reg_host_mr(&self, slab: &HostSlab) -> Option<RdmaMr> {
        let ctx = match &self.device_ctx {
            Some(c) => c,
            None => return None,
        };
        match rdma_ffi::reg_host_mr(&ctx.pd, slab, !slab.is_read_only(), true) {
            Ok(mr) => Some(mr),
            Err(_) => None,
        }
    }

    pub fn try_reg_device_mr(&self, slab: &CudaDeviceSlab) -> Option<RdmaMr> {
        let ctx = match &self.device_ctx {
            Some(c) => c,
            None => return None,
        };
        match rdma_ffi::reg_device_mr(&ctx.pd, slab, true, true) {
            Ok(mr) => Some(mr),
            Err(_) => None,
        }
    }

    pub closed spec fn tier_mr_count_spec(&self) -> nat {
        self.tier_mrs@.len()
    }

    pub proof fn lemma_well_formed_mr_count(&self, monitor: &SlotMonitor)
        requires
            self.well_formed(monitor),
        ensures
            self.tier_mr_count_spec() == monitor.tier_count_spec(),
    {
    }

    /// Initialize the RDMA HCA (`PD`, `CQ`, Type-2B MW capability check, RoCEv2 GID).
    pub fn init_rdma_device(
        &mut self,
        node_id: NodeId,
        device_name: Option<&str>,
        port: u8,
        gid_index: u32,
        host_slabs: &[Option<HostSlab>],
        device_slabs: &[Option<CudaDeviceSlab>],
    ) -> (r: Result<QpEndpointFrame, DriverError>)
        requires
            host_slabs@.len() == old(self).tier_mr_count_spec(),
            device_slabs@.len() == old(self).tier_mr_count_spec(),
        ensures
            forall|m: &SlotMonitor|
                old(self).well_formed(m) ==> #[trigger] final(self).well_formed(m),
    {
        if self.device_ctx.is_some() {
            return Err(DriverError::Busy);
        }
        let device = match rdma_ffi::open_device(device_name) {
            Ok(d) => d,
            Err(e) => return Err(e),
        };
        let caps = match rdma_ffi::query_device_caps(&device) {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        if !caps.supports_type2b {
            return Err(DriverError::NotSupported);
        }
        let port_info = match rdma_ffi::query_port(&device, port) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let local_gid = match rdma_ffi::query_roce_v2_gid(&device, port, gid_index) {
            Ok(g) => g,
            Err(e) => return Err(e),
        };
        let pd = match rdma_ffi::alloc_pd(&device) {
            Ok(p) => p,
            Err(e) => return Err(e),
        };
        let cq = match rdma_ffi::create_cq(&device, DEFAULT_CQ_DEPTH) {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        let len = self.tier_mrs.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.tier_mrs@.len(),
                len == host_slabs@.len(),
                len == device_slabs@.len(),
                self.peers@ == old(self).peers@,
                self.active_mws@ == old(self).active_mws@,
            decreases len - i,
        {
            if let Some(h) = &host_slabs[i] {
                if let Ok(mr) = rdma_ffi::reg_host_mr(&pd, h, !h.is_read_only(), true) {
                    self.tier_mrs.set(i, Some(mr));
                }
            } else if let Some(d) = &device_slabs[i] {
                if let Ok(mr) = rdma_ffi::reg_device_mr(&pd, d, true, true) {
                    self.tier_mrs.set(i, Some(mr));
                }
            }
            i += 1;
        }
        let ep = QpEndpointFrame {
            node_id,
            qpn: 0,
            psn: 0,
            lid: port_info.lid,
            mtu: port_info.active_mtu,
            max_rd_atomic: caps.max_qp_rd_atom,
            is_global: port_info.is_ethernet,
            gid: local_gid,
        };
        self.device_ctx = Some(
            RdmaDeviceCtx { device, pd, cq, port, gid_index, local_gid, port_info, caps },
        );
        Ok(ep)
    }

    fn find_peer_index(&self, peer_node: NodeId) -> (r: Option<usize>)
        ensures
            r matches Some(idx) ==> idx < self.peers@.len() && self.peers@[idx as int].peer_node
                == peer_node,
    {
        let len = self.peers.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.peers@.len(),
            decreases len - i,
        {
            if self.peers[i].peer_node == peer_node {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_active_mw_by_tag(&self, grant_tag: u64) -> (r: Option<usize>)
        ensures
            r matches Some(idx) ==> idx < self.active_mws@.len()
                && self.active_mws@[idx as int].grant_tag == grant_tag,
    {
        let len = self.active_mws.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.active_mws@.len(),
            decreases len - i,
        {
            if self.active_mws[i].grant_tag == grant_tag {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Add a peer TCP control channel and (when RDMA device + remote endpoint exist) RC QP.
    pub fn add_rdma_peer(
        &mut self,
        monitor: &mut SlotMonitor,
        peer_id: NodeId,
        tcp_channel: TcpChannel,
        remote_ep: Option<QpEndpointFrame>,
    ) -> (r: Result<Option<QpEndpointFrame>, DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_spec() == old(monitor).slots_spec(),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).mws_spec() == old(monitor).mws_spec(),
            final(monitor).fences_spec() == old(monitor).fences_spec(),
            final(monitor).pulls_spec() == old(monitor).pulls_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        if self.find_peer_index(peer_id).is_some() {
            return Err(DriverError::Busy);
        }
        let mut qp_opt: Option<RdmaQp> = None;
        let mut local_ep_opt: Option<QpEndpointFrame> = None;
        if let Some(ctx) = &self.device_ctx {
            let max_wr = if ctx.caps.max_qp_wr < DEFAULT_QP_WR && ctx.caps.max_qp_wr > 0 {
                ctx.caps.max_qp_wr
            } else {
                DEFAULT_QP_WR
            };
            let max_sge = if ctx.caps.max_sge < DEFAULT_QP_SGE && ctx.caps.max_sge > 0 {
                ctx.caps.max_sge
            } else {
                DEFAULT_QP_SGE
            };
            let qp = match rdma_ffi::create_rc_qp(&ctx.pd, &ctx.cq, max_wr, max_sge) {
                Ok(q) => q,
                Err(e) => return Err(e),
            };
            if let Err(e) = rdma_ffi::modify_qp_init(&qp, ctx.port) {
                return Err(e);
            }
            let local_ep = QpEndpointFrame {
                node_id: monitor.node_id(),
                qpn: qp.qpn(),
                psn: 0,
                lid: ctx.port_info.lid,
                mtu: ctx.port_info.active_mtu,
                max_rd_atomic: ctx.caps.max_qp_rd_atom,
                is_global: ctx.port_info.is_ethernet,
                gid: ctx.local_gid,
            };
            if let Some(rep) = remote_ep {
                let sgid_u8 = if ctx.gid_index <= u8::MAX as u32 {
                    ctx.gid_index as u8
                } else {
                    return Err(DriverError::InvalidArgument);
                };
                let max_rd = if rep.max_rd_atomic < ctx.caps.max_qp_rd_atom {
                    rep.max_rd_atomic
                } else {
                    ctx.caps.max_qp_rd_atom
                };
                let path_mtu = if rep.mtu < ctx.port_info.active_mtu {
                    rep.mtu
                } else {
                    ctx.port_info.active_mtu
                };
                if let Err(e) = rdma_ffi::modify_qp_rtr(
                    &qp,
                    ctx.port,
                    rep.qpn,
                    rep.psn,
                    rep.lid,
                    path_mtu,
                    ctx.port_info.is_ethernet || rep.is_global,
                    sgid_u8,
                    rep.gid,
                    max_rd,
                ) {
                    return Err(e);
                }
                if let Err(e) = rdma_ffi::modify_qp_rts(&qp, 0, max_rd) {
                    return Err(e);
                }
            }
            qp_opt = Some(qp);
            local_ep_opt = Some(local_ep);
        }
        let tl = match monitor.register_timeline(TimelineKind::RdmaQp { peer_node: peer_id }) {
            Ok(t) => t,
            Err(e) => return Err(map_monitor_err(e)),
        };
        self.peers.push(
            RdmaPeer {
                peer_node: peer_id,
                channel: tcp_channel,
                qp: qp_opt,
                timeline: tl,
                remote_ep,
            },
        );
        proof {
            assert forall|i: int| 0 <= i < self.peers@.len() implies {
                let p = #[trigger] self.peers@[i];
                (p.timeline as usize) < monitor.timelines_spec().count_spec()
                    && monitor.timelines_spec().kind_spec(p.timeline) == (TimelineKind::RdmaQp {
                    peer_node: p.peer_node,
                })
            } by {
                if i < old(self).peers@.len() {
                    let p = old(self).peers@[i];
                    assert((p.timeline as usize) < old(monitor).timelines_spec().count_spec());
                }
            }
            assert forall|i: int| 0 <= i < self.active_mws@.len() implies {
                let amw = #[trigger] self.active_mws@[i];
                monitor.mws_spec().valid_mw_id(amw.mw_id) && (amw.lease@ matches Some(l)
                    ==> monitor.valid_mw_lease(amw.mw_id, &l))
            } by {
                let amw = self.active_mws@[i];
                if let Some(l) = amw.lease@ {
                    monitor.lemma_mws_unchanged_preserves_lease(old(monitor), amw.mw_id, &l);
                }
            }
        }
        Ok(local_ep_opt)
    }

    /// Complete the 2-sided RC QP handshake (`INIT -> RTR -> RTS`) for an existing peer.
    pub fn connect_rdma_peer(&mut self, peer_id: NodeId, remote_ep: QpEndpointFrame) -> (r: Result<
        (),
        DriverError,
    >)
        ensures
            forall|m: SlotMonitor|
                old(self).well_formed(&m) ==> #[trigger] final(self).well_formed(&m),
    {
        let p_idx = match self.find_peer_index(peer_id) {
            Some(idx) => idx,
            None => return Err(DriverError::NotFound),
        };
        if self.peers[p_idx].remote_ep.is_some() {
            return Err(DriverError::Busy);
        }
        let ctx = match &self.device_ctx {
            Some(c) => c,
            None => return Err(DriverError::DriverUnavailable),
        };
        let qp = match &self.peers[p_idx].qp {
            Some(q) => q,
            None => return Err(DriverError::DriverUnavailable),
        };
        let sgid_u8 = if ctx.gid_index <= u8::MAX as u32 {
            ctx.gid_index as u8
        } else {
            return Err(DriverError::InvalidArgument);
        };
        let max_rd = if remote_ep.max_rd_atomic < ctx.caps.max_qp_rd_atom {
            remote_ep.max_rd_atomic
        } else {
            ctx.caps.max_qp_rd_atom
        };
        let path_mtu = if remote_ep.mtu < ctx.port_info.active_mtu {
            remote_ep.mtu
        } else {
            ctx.port_info.active_mtu
        };
        if let Err(e) = rdma_ffi::modify_qp_rtr(
            qp,
            ctx.port,
            remote_ep.qpn,
            remote_ep.psn,
            remote_ep.lid,
            path_mtu,
            ctx.port_info.is_ethernet || remote_ep.is_global,
            sgid_u8,
            remote_ep.gid,
            max_rd,
        ) {
            return Err(e);
        }
        if let Err(e) = rdma_ffi::modify_qp_rts(qp, 0, max_rd) {
            return Err(e);
        }
        let mut peer = self.peers.remove(p_idx);
        peer.remote_ep = Some(remote_ep);
        self.peers.insert(p_idx, peer);
        Ok(())
    }

    /// Encode and enqueue a verified `wire_cap` control frame on a peer's TCP channel.
    pub fn send_control_frame(&mut self, peer_id: NodeId, frame: &CapWireFrame) -> (r: Result<
        bool,
        DriverError,
    >)
        ensures
            forall|m: SlotMonitor|
                old(self).well_formed(&m) ==> #[trigger] final(self).well_formed(&m),
    {
        let p_idx = match self.find_peer_index(peer_id) {
            Some(idx) => idx,
            None => return Err(DriverError::NotFound),
        };
        let encoded = encode_frame(frame);
        let mut peer = self.peers.remove(p_idx);
        let res = peer.channel.enqueue_frame(encoded.as_slice());
        self.peers.insert(p_idx, peer);
        res
    }

    /// Allocate and bind a Type-2B MW covering `sub_range` of a pinned slot; sends
    /// `GrantCapFrame` once the bind CQE completes in `poll`.
    pub fn grant_remote_read(
        &mut self,
        monitor: &mut SlotMonitor,
        peer_id: NodeId,
        src_pin: &PinTicket,
        src_base_addr: u64,
        tier_id: TierId,
        sub_range: SubRange,
    ) -> (r: Result<u64, DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let p_idx = match self.find_peer_index(peer_id) {
            Some(idx) => idx,
            None => return Err(DriverError::NotFound),
        };
        let t_idx = tier_id.0 as usize;
        if t_idx >= self.tier_mrs.len() || self.tier_mrs[t_idx].is_none() {
            return Err(DriverError::DriverUnavailable);
        }
        let ctx = match &self.device_ctx {
            Some(c) => c,
            None => return Err(DriverError::DriverUnavailable),
        };
        let qp = match &self.peers[p_idx].qp {
            Some(q) => q,
            None => return Err(DriverError::DriverUnavailable),
        };
        let tl = self.peers[p_idx].timeline;
        let cookie = self.next_cookie;
        if cookie == u64::MAX {
            return Err(DriverError::Busy);
        }
        let mw = match rdma_ffi::alloc_mw_type2(&ctx.pd) {
            Ok(w) => w,
            Err(e) => return Err(e),
        };
        let rkey = mw.rkey();
        let bind_ticket = match monitor.issue_sync_ticket(tl) {
            Ok(tk) => tk,
            Err(e) => {
                let _ = rdma_ffi::dealloc_mw(mw);
                proof {
                    self.lemma_preserve_monotone(old(monitor), monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        let ghost m_after_tk = *monitor;
        proof {
            self.lemma_preserve_monotone(old(monitor), monitor);
        }
        let (mw_id, frame, Tracked(lease)) = match monitor.rdma_bind_grant(
            src_pin.slot(),
            sub_range,
            peer_id,
            rkey,
            src_base_addr,
            bind_ticket,
        ) {
            Ok(res) => res,
            Err(e) => {
                let _ = rdma_ffi::dealloc_mw(mw);
                proof {
                    self.lemma_preserve_monotone(&m_after_tk, monitor);
                    lemma_pin_monotone_trans(old(monitor), &m_after_tk, monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        let ghost m_after_bind = *monitor;
        let mr = match &self.tier_mrs[t_idx] {
            Some(m) => m,
            None => {
                let _ = monitor.complete_rdma_release(
                    mw_id,
                    ReleaseCapFrame { grant_tag: frame.grant_tag, peer_node: peer_id },
                    Tracked(lease),
                );
                let _ = rdma_ffi::dealloc_mw(mw);
                proof {
                    assert forall|i: int| 0 <= i < self.active_mws@.len() implies (
                    #[trigger] self.active_mws@[i]).mw_id != mw_id by {
                        let amw = self.active_mws@[i];
                        assert(m_after_tk.mws_spec().entry_spec(amw.mw_id).state != MwState::Free);
                    }
                    assert(monitor.mws_spec().unchanged_except(&m_after_tk.mws_spec(), mw_id));
                    self.lemma_preserve_monotone_after_mw_change(&m_after_tk, monitor, mw_id);
                    lemma_pin_monotone_trans(old(monitor), &m_after_bind, monitor);
                }
                return Err(DriverError::DriverUnavailable);
            },
        };
        if let Err(e) = rdma_ffi::post_bind_mw(
            qp,
            &mw,
            mr,
            src_base_addr,
            sub_range.byte_len,
            rkey,
            false,
            cookie,
        ) {
            let _ = monitor.complete_rdma_release(
                mw_id,
                ReleaseCapFrame { grant_tag: frame.grant_tag, peer_node: peer_id },
                Tracked(lease),
            );
            let _ = rdma_ffi::dealloc_mw(mw);
            proof {
                assert forall|i: int| 0 <= i < self.active_mws@.len() implies (
                #[trigger] self.active_mws@[i]).mw_id != mw_id by {
                    let amw = self.active_mws@[i];
                    assert(m_after_tk.mws_spec().entry_spec(amw.mw_id).state != MwState::Free);
                }
                assert(monitor.mws_spec().unchanged_except(&m_after_tk.mws_spec(), mw_id));
                self.lemma_preserve_monotone_after_mw_change(&m_after_tk, monitor, mw_id);
                lemma_pin_monotone_trans(old(monitor), &m_after_bind, monitor);
            }
            return Err(e);
        }
        self.next_cookie = cookie + 1;
        let tag = frame.grant_tag;
        self.active_mws.push(
            ActiveMw {
                mw_id,
                grant_tag: tag,
                peer_node: peer_id,
                slot: src_pin.slot(),
                mw,
                bind_cookie: cookie,
                revoke_cookie: 0,
                grant_frame: frame,
                lease: Tracked(Some(lease)),
                phase: LocalMwPhase::Binding,
            },
        );
        proof {
            assert forall|i: int| 0 <= i < old(self).active_mws@.len() implies {
                let amw = #[trigger] self.active_mws@[i];
                amw.mw_id != mw_id && monitor.mws_spec().valid_mw_id(amw.mw_id)
                    && monitor.mws_spec().entry_spec(amw.mw_id).state != MwState::Free && (
                amw.lease@ matches Some(l) ==> monitor.valid_mw_lease(amw.mw_id, &l))
            } by {
                let amw = old(self).active_mws@[i];
                assert(m_after_tk.mws_spec().entry_spec(amw.mw_id).state != MwState::Free);
                assert(amw.mw_id != mw_id);
                assert(monitor.mws_spec().entry_spec(amw.mw_id) == m_after_tk.mws_spec().entry_spec(
                    amw.mw_id,
                ));
                if let Some(l) = amw.lease@ {
                    monitor.lemma_mws_unchanged_except_preserves_lease(
                        &m_after_tk,
                        mw_id,
                        amw.mw_id,
                        &l,
                    );
                }
            }
            lemma_pin_monotone_trans(old(monitor), &m_after_tk, monitor);
        }
        Ok(tag)
    }

    proof fn lemma_preserve_monotone_after_mw_change(
        &self,
        before: &SlotMonitor,
        after: &SlotMonitor,
        changed: MwId,
    )
        requires
            before.well_formed(),
            self.well_formed(before),
            after.identity_preserved(before),
            after.tier_count_spec() == before.tier_count_spec(),
            after.mws_spec().unchanged_except(&before.mws_spec(), changed),
            after.slots_spec().len_spec() >= before.slots_spec().len_spec(),
            forall|s: SlotId|
                before.slots_spec().valid_slot_id(s)
                    ==> #[trigger] after.slots_spec().slot_loc_spec(s)
                    == before.slots_spec().slot_loc_spec(s),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
            forall|i: int|
                0 <= i < self.active_mws@.len() ==> (#[trigger] self.active_mws@[i]).mw_id
                    != changed,
        ensures
            self.well_formed(after),
    {
        assert forall|i: int| 0 <= i < self.peers@.len() implies {
            let p = #[trigger] self.peers@[i];
            (p.timeline as usize) < after.timelines_spec().count_spec()
                && after.timelines_spec().kind_spec(p.timeline) == (TimelineKind::RdmaQp {
                peer_node: p.peer_node,
            })
        } by {
            let p = self.peers@[i];
            assert((p.timeline as usize) < before.timelines_spec().count_spec());
        }
        self.lemma_preserve_mw_except(before, after, changed, self.active_mws@.len() as int);
    }

    fn enqueue_peer_frame_at(&mut self, p_idx: usize, wire: &[u8])
        requires
            (p_idx as int) < old(self).peers@.len(),
        ensures
            final(self).tier_mrs == old(self).tier_mrs,
            final(self).active_mws == old(self).active_mws,
            final(self).pending_pulls == old(self).pending_pulls,
            final(self).peers@.len() == old(self).peers@.len(),
            forall|j: int|
                0 <= j < old(self).peers@.len() ==> (#[trigger] final(self).peers@[j]).timeline
                    == old(self).peers@[j].timeline && final(self).peers@[j].peer_node == old(
                    self,
                ).peers@[j].peer_node,
    {
        let mut peer = self.peers.remove(p_idx);
        let _ = peer.channel.enqueue_frame(wire);
        self.peers.insert(p_idx, peer);
    }

    fn mark_mw_revoking(&mut self, idx: usize, cookie: u64)
        requires
            (idx as int) < old(self).active_mws@.len(),
        ensures
            final(self).tier_mrs == old(self).tier_mrs,
            final(self).peers == old(self).peers,
            final(self).pending_pulls == old(self).pending_pulls,
            final(self).active_mws@.len() == old(self).active_mws@.len(),
            final(self).active_mws@[idx as int].mw_id == old(self).active_mws@[idx as int].mw_id,
            final(self).active_mws@[idx as int].phase == LocalMwPhase::Revoking,
            final(self).active_mws@[idx as int].lease@ is None,
            forall|j: int|
                0 <= j < old(self).active_mws@.len() && j != idx as int
                    ==> #[trigger] final(self).active_mws@[j] == old(self).active_mws@[j],
    {
        let mut amw = self.active_mws.remove(idx);
        amw.phase = LocalMwPhase::Revoking;
        amw.revoke_cookie = cookie;
        amw.lease = Tracked(None);
        self.active_mws.insert(idx, amw);
    }

    fn mark_mw_bound(&mut self, idx: usize)
        requires
            (idx as int) < old(self).active_mws@.len(),
        ensures
            final(self).tier_mrs == old(self).tier_mrs,
            final(self).peers == old(self).peers,
            final(self).pending_pulls == old(self).pending_pulls,
            final(self).active_mws@.len() == old(self).active_mws@.len(),
            final(self).active_mws@[idx as int].mw_id == old(self).active_mws@[idx as int].mw_id,
            final(self).active_mws@[idx as int].phase == LocalMwPhase::Bound,
            final(self).active_mws@[idx as int].lease@ == old(self).active_mws@[idx as int].lease@,
            forall|j: int|
                0 <= j < old(self).active_mws@.len() && j != idx as int
                    ==> #[trigger] final(self).active_mws@[j] == old(self).active_mws@[j],
    {
        let mut amw = self.active_mws.remove(idx);
        amw.phase = LocalMwPhase::Bound;
        self.active_mws.insert(idx, amw);
    }

    /// Unilateral IBTA Option-A fenced revocation: posts `IBV_WR_LOCAL_INV` with
    /// `IBV_SEND_FENCE`, notifies peer, and finalizes `RevokedToken` + `dealloc_mw` on CQE.
    pub fn revoke_remote_grant_unilateral(
        &mut self,
        monitor: &mut SlotMonitor,
        grant_tag: u64,
    ) -> (r: Result<(), DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let m_idx = match self.find_active_mw_by_tag(grant_tag) {
            Some(idx) => idx,
            None => return Err(DriverError::NotFound),
        };
        if !matches!(self.active_mws[m_idx].phase, LocalMwPhase::Bound) {
            return Err(DriverError::Busy);
        }
        let peer_id = self.active_mws[m_idx].peer_node;
        let mw_id = self.active_mws[m_idx].mw_id;
        let rkey = self.active_mws[m_idx].mw.rkey();
        let p_idx = match self.find_peer_index(peer_id) {
            Some(idx) => idx,
            None => return Err(DriverError::NotFound),
        };
        let tl = self.peers[p_idx].timeline;
        let cookie = self.next_cookie;
        if cookie == u64::MAX {
            return Err(DriverError::Busy);
        }
        let qp = match &self.peers[p_idx].qp {
            Some(q) => q,
            None => return Err(DriverError::DriverUnavailable),
        };
        let revoke_tk = match monitor.issue_sync_ticket(tl) {
            Ok(tk) => tk,
            Err(e) => {
                proof {
                    self.lemma_preserve_monotone(old(monitor), monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        let ghost m_after_tk = *monitor;
        proof {
            self.lemma_preserve_monotone(old(monitor), monitor);
        }
        let rev_frame = match monitor.rdma_revoke_grant(mw_id, revoke_tk) {
            Ok(f) => f,
            Err(e) => return Err(map_monitor_err(e)),
        };
        if let Err(e) = rdma_ffi::post_local_inv_fenced(qp, rkey, cookie) {
            proof {
                self.lemma_preserve_after_revoke_start(&m_after_tk, monitor, m_idx as int, mw_id);
            }
            return Err(e);
        }
        self.next_cookie = cookie + 1;
        self.mark_mw_revoking(m_idx, cookie);
        let wire = encode_frame(&CapWireFrame::RevokeFence(rev_frame));
        self.enqueue_peer_frame_at(p_idx, wire.as_slice());
        proof {
            self.lemma_preserve_after_revoke_start(&m_after_tk, monitor, m_idx as int, mw_id);
        }
        Ok(())
    }

    proof fn lemma_preserve_after_revoke_start(
        &self,
        before: &SlotMonitor,
        after: &SlotMonitor,
        m_idx: int,
        mw_id: MwId,
    )
        requires
            before.well_formed(),
            0 <= m_idx < self.active_mws@.len(),
            self.active_mws@[m_idx].mw_id == mw_id,
            after.mws_spec().valid_mw_id(mw_id),
            after.mws_spec().entry_spec(mw_id).state != MwState::Free,
            self.active_mws@[m_idx].lease@ is None || (after.mws_spec().entry_spec(mw_id).slot
                == before.mws_spec().entry_spec(mw_id).slot && after.mws_spec().ghost_spec(mw_id)
                == before.mws_spec().ghost_spec(mw_id) && before.valid_mw_lease(
                mw_id,
                &self.active_mws@[m_idx].lease@.unwrap(),
            )),
            after.identity_preserved(before),
            after.tier_count_spec() == before.tier_count_spec(),
            after.mws_spec().unchanged_except(&before.mws_spec(), mw_id),
            after.slots_spec() == before.slots_spec(),
            timelines_monotone(&before.timelines_spec(), &after.timelines_spec()),
            self.tier_mrs@.len() == before.tier_count_spec(),
            forall|i: int|
                0 <= i < self.peers@.len() ==> {
                    let p = #[trigger] self.peers@[i];
                    (p.timeline as usize) < before.timelines_spec().count_spec()
                        && before.timelines_spec().kind_spec(p.timeline) == (TimelineKind::RdmaQp {
                        peer_node: p.peer_node,
                    })
                },
            forall|i: int|
                0 <= i < self.active_mws@.len() && i != m_idx ==> {
                    let amw = #[trigger] self.active_mws@[i];
                    amw.mw_id != mw_id && before.mws_spec().valid_mw_id(amw.mw_id)
                        && before.mws_spec().entry_spec(amw.mw_id).state != MwState::Free && ((
                    amw.phase != LocalMwPhase::Revoking) <==> amw.lease@ is Some) && (
                    amw.lease@ matches Some(l) ==> before.valid_mw_lease(amw.mw_id, &l))
                },
            (self.active_mws@[m_idx].phase != LocalMwPhase::Revoking)
                <==> self.active_mws@[m_idx].lease@ is Some,
            forall|i: int, j: int|
                0 <= i < j < self.active_mws@.len() ==> (#[trigger] self.active_mws@[i]).mw_id != (
                #[trigger] self.active_mws@[j]).mw_id,
        ensures
            self.well_formed(after),
    {
        assert forall|i: int| 0 <= i < self.peers@.len() implies {
            let p = #[trigger] self.peers@[i];
            (p.timeline as usize) < after.timelines_spec().count_spec()
                && after.timelines_spec().kind_spec(p.timeline) == (TimelineKind::RdmaQp {
                peer_node: p.peer_node,
            })
        } by {
            let p = self.peers@[i];
            assert((p.timeline as usize) < before.timelines_spec().count_spec());
        }
        assert forall|i: int| 0 <= i < self.active_mws@.len() implies {
            let amw = #[trigger] self.active_mws@[i];
            after.mws_spec().valid_mw_id(amw.mw_id) && after.mws_spec().entry_spec(amw.mw_id).state
                != MwState::Free && (amw.lease@ matches Some(l) ==> after.valid_mw_lease(
                amw.mw_id,
                &l,
            ))
        } by {
            let amw = self.active_mws@[i];
            if i != m_idx {
                assert(after.mws_spec().entry_spec(amw.mw_id) == before.mws_spec().entry_spec(
                    amw.mw_id,
                ));
                if let Some(l) = amw.lease@ {
                    after.lemma_mws_unchanged_except_preserves_lease(before, mw_id, amw.mw_id, &l);
                }
            }
        }
    }

    /// Post an asynchronous RDMA READ from a peer's `GrantCapFrame` into a `Mutable` slot.
    #[allow(clippy::too_many_arguments)]
    pub fn pull_remote_slice_async(
        &mut self,
        monitor: &mut SlotMonitor,
        mirror: &mut SlotStateMirror,
        peer_id: NodeId,
        grant_frame: GrantCapFrame,
        dst_mut: MutTicket,
        dst_key: ScopedKey,
        dst_offset: u64,
        dst_local_addr: u64,
        dst_tier: TierId,
        dst_is_gpu: bool,
        dst_device: u32,
    ) -> (r: Result<(u64, PinTicket), DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
            r matches Ok((_, pin)) ==> final(monitor).valid_pin(&pin),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        if grant_frame.range.byte_len == 0 || grant_frame.range.byte_len > u32::MAX as u64 {
            return Err(DriverError::InvalidArgument);
        }
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let p_idx = match self.find_peer_index(peer_id) {
            Some(idx) => idx,
            None => return Err(DriverError::NotFound),
        };
        let t_idx = dst_tier.0 as usize;
        if t_idx >= self.tier_mrs.len() || self.tier_mrs[t_idx].is_none() {
            return Err(DriverError::DriverUnavailable);
        }
        let qp = match &self.peers[p_idx].qp {
            Some(q) => q,
            None => return Err(DriverError::DriverUnavailable),
        };
        let tl = self.peers[p_idx].timeline;
        let cookie = self.next_cookie;
        if cookie == u64::MAX {
            return Err(DriverError::Busy);
        }
        let slot_bytes = match monitor.arena_slot_bytes(dst_key.arena) {
            Ok(b) => b,
            Err(e) => return Err(map_monitor_err(e)),
        };
        let end = match dst_offset.checked_add(grant_frame.range.byte_len) {
            Some(e) if e <= slot_bytes => e,
            _ => return Err(DriverError::InvalidArgument),
        };
        let _ = end;
        let local_target = match dst_local_addr.checked_add(dst_offset) {
            Some(a) => a,
            None => return Err(DriverError::InvalidArgument),
        };
        let dst_slot = dst_mut.slot();
        let ghost bytes_len: nat = if monitor.slots_spec().valid_slot_id(dst_slot) {
            monitor.slots_spec().slot_ref_spec(dst_slot).slot_len as nat
        } else {
            0
        };
        let (pin, wt) = match monitor.seal_mut_with_write(
            dst_mut,
            dst_key,
            Some(tl),
            Ghost(Seq::new(bytes_len, |_i: int| 0u8)),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                proof {
                    self.lemma_preserve_monotone(old(monitor), monitor);
                }
                return Err(map_monitor_err(e));
            },
        };
        let ghost m_after_seal = *monitor;
        mirror.set(dst_slot.0 as usize, STATE_SEALING);
        proof {
            self.lemma_preserve_monotone(old(monitor), monitor);
        }
        let lkey = match &self.tier_mrs[t_idx] {
            Some(m) => m.lkey(),
            None => {
                let _ = monitor.release_pin(pin);
                proof {
                    self.lemma_preserve_monotone(&m_after_seal, monitor);
                    lemma_pin_monotone_after_rollback(
                        old(monitor),
                        &m_after_seal,
                        monitor,
                        dst_slot,
                    );
                }
                return Err(DriverError::DriverUnavailable);
            },
        };
        if let Err(e) = rdma_ffi::post_rdma_read_single(
            qp,
            local_target,
            grant_frame.range.byte_len as u32,
            lkey,
            grant_frame.remote_addr,
            grant_frame.rkey,
            cookie,
            false,
        ) {
            let _ = monitor.release_pin(pin);
            proof {
                self.lemma_preserve_monotone(&m_after_seal, monitor);
                lemma_pin_monotone_after_rollback(old(monitor), &m_after_seal, monitor, dst_slot);
            }
            return Err(e);
        }
        self.next_cookie = cookie + 1;
        self.pending_pulls.push(
            PendingPull {
                cookie_id: cookie,
                peer_node: peer_id,
                grant_tag: grant_frame.grant_tag,
                dst_slot,
                dst_is_gpu,
                dst_device,
                ticket: wt,
            },
        );
        Ok((cookie, pin))
    }

    fn handle_bind_cqe_ok(
        &mut self,
        monitor: &mut SlotMonitor,
        idx: usize,
        mw_id: MwId,
        peer_id: NodeId,
        frame: GrantCapFrame,
        report: &mut DriverPollReport,
    )
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
            (idx as int) < old(self).active_mws@.len(),
            old(self).active_mws@[idx as int].mw_id == mw_id,
            old(self).active_mws@[idx as int].phase == LocalMwPhase::Binding,
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        if let Ok(entry) = monitor.mw_entry(mw_id) {
            let _ = monitor.advance_timeline_observed(
                entry.bind_ticket.timeline,
                entry.bind_ticket.seq,
            );
        }
        let ghost m_after_adv = *monitor;
        proof {
            self.lemma_preserve_monotone(old(monitor), monitor);
        }
        if monitor.complete_rdma_bind(mw_id).is_ok() {
            self.mark_mw_bound(idx);
            if let Some(p_idx) = self.find_peer_index(peer_id) {
                let wire = encode_frame(&CapWireFrame::Grant(frame));
                self.enqueue_peer_frame_at(p_idx, wire.as_slice());
            }
            report.completed_rdma_binds.push(frame.grant_tag);
            proof {
                self.lemma_preserve_after_revoke_start(&m_after_adv, monitor, idx as int, mw_id);
            }
        }
    }

    fn handle_bind_cqe_err(
        &mut self,
        monitor: &mut SlotMonitor,
        idx: usize,
        mw_id: MwId,
        peer_id: NodeId,
        frame: GrantCapFrame,
    )
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
            (idx as int) < old(self).active_mws@.len(),
            old(self).active_mws@[idx as int].mw_id == mw_id,
            old(self).active_mws@[idx as int].phase == LocalMwPhase::Binding,
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            assert(self.active_mws@[idx as int].lease@ is Some);
        }
        let amw = self.active_mws.remove(idx);
        let tracked lease = amw.lease.get().tracked_unwrap();
        let _ = monitor.complete_rdma_release(
            mw_id,
            ReleaseCapFrame { grant_tag: frame.grant_tag, peer_node: peer_id },
            Tracked(lease),
        );
        let _ = rdma_ffi::dealloc_mw(amw.mw);
        proof {
            assert forall|k: int| 0 <= k < self.active_mws@.len() implies {
                let other = #[trigger] self.active_mws@[k];
                other.mw_id != mw_id && monitor.mws_spec().valid_mw_id(other.mw_id)
                    && monitor.mws_spec().entry_spec(other.mw_id).state != MwState::Free && (
                other.lease@ matches Some(l) ==> monitor.valid_mw_lease(other.mw_id, &l))
            } by {
                let orig_idx = if k < idx as int {
                    k
                } else {
                    k + 1
                };
                assert(self.active_mws@[k] == old(self).active_mws@[orig_idx]);
                assert(old(self).active_mws@[orig_idx].mw_id != mw_id);
                assert(monitor.mws_spec().entry_spec(self.active_mws@[k].mw_id) == old(
                    monitor,
                ).mws_spec().entry_spec(self.active_mws@[k].mw_id));
                if let Some(l) = self.active_mws@[k].lease@ {
                    monitor.lemma_mws_unchanged_except_preserves_lease(
                        old(monitor),
                        mw_id,
                        self.active_mws@[k].mw_id,
                        &l,
                    );
                }
            }
        }
    }

    fn handle_bind_cqe(
        &mut self,
        monitor: &mut SlotMonitor,
        comp: RdmaCompletion,
        report: &mut DriverPollReport,
    )
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let len = self.active_mws.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.active_mws@.len(),
                *monitor == *old(monitor),
                *self == *old(self),
                monitor.well_formed(),
                self.well_formed(monitor),
            decreases len - i,
        {
            if matches!(self.active_mws[i].phase, LocalMwPhase::Binding)
                && self.active_mws[i].bind_cookie == comp.cookie_id {
                let mw_id = self.active_mws[i].mw_id;
                let peer_id = self.active_mws[i].peer_node;
                let frame = self.active_mws[i].grant_frame;
                if comp.status == IBV_WC_SUCCESS {
                    self.handle_bind_cqe_ok(monitor, i, mw_id, peer_id, frame, report);
                } else {
                    self.handle_bind_cqe_err(monitor, i, mw_id, peer_id, frame);
                }
                return;
            }
            i += 1;
        }
    }

    fn handle_revoke_cqe(
        &mut self,
        monitor: &mut SlotMonitor,
        comp: RdmaCompletion,
        report: &mut DriverPollReport,
    )
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let len = self.active_mws.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.active_mws@.len(),
                *monitor == *old(monitor),
                *self == *old(self),
                monitor.well_formed(),
                self.well_formed(monitor),
            decreases len - i,
        {
            if matches!(self.active_mws[i].phase, LocalMwPhase::Revoking)
                && self.active_mws[i].revoke_cookie == comp.cookie_id {
                let amw = self.active_mws.remove(i);
                let mw_id = amw.mw_id;
                let tag = amw.grant_tag;
                if let Ok(entry) = monitor.mw_entry(mw_id) {
                    let _ = monitor.advance_timeline_observed(
                        entry.revoke_ticket.timeline,
                        entry.revoke_ticket.seq,
                    );
                }
                let ghost m_after_adv = *monitor;
                let _ = rdma_ffi::dealloc_mw(amw.mw);
                if monitor.complete_rdma_revoke(mw_id).is_ok() {
                    report.completed_rdma_revokes.push(tag);
                }
                proof {
                    KnowledgeLedger::lemma_extends_trans(
                        old(monitor).ledger_spec(),
                        m_after_adv.ledger_spec(),
                        monitor.ledger_spec(),
                    );
                    assert forall|k: int| 0 <= k < self.active_mws@.len() implies {
                        let other = #[trigger] self.active_mws@[k];
                        other.mw_id != mw_id && monitor.mws_spec().valid_mw_id(other.mw_id)
                            && monitor.mws_spec().entry_spec(other.mw_id).state != MwState::Free
                            && (other.lease@ matches Some(l) ==> monitor.valid_mw_lease(
                            other.mw_id,
                            &l,
                        ))
                    } by {
                        let orig_idx = if k < i as int {
                            k
                        } else {
                            k + 1
                        };
                        assert(self.active_mws@[k] == old(self).active_mws@[orig_idx]);
                        assert(old(self).active_mws@[orig_idx].mw_id != mw_id);
                        assert(monitor.mws_spec().entry_spec(self.active_mws@[k].mw_id)
                            == m_after_adv.mws_spec().entry_spec(self.active_mws@[k].mw_id));
                        if let Some(l) = self.active_mws@[k].lease@ {
                            m_after_adv.lemma_mws_unchanged_preserves_lease(
                                old(monitor),
                                self.active_mws@[k].mw_id,
                                &l,
                            );
                            monitor.lemma_mws_unchanged_except_preserves_lease(
                                &m_after_adv,
                                mw_id,
                                self.active_mws@[k].mw_id,
                                &l,
                            );
                        }
                    }
                    assert forall|k: int| 0 <= k < self.peers@.len() implies {
                        let p = #[trigger] self.peers@[k];
                        (p.timeline as usize) < monitor.timelines_spec().count_spec()
                            && monitor.timelines_spec().kind_spec(p.timeline) == (
                        TimelineKind::RdmaQp { peer_node: p.peer_node })
                    } by {
                        let p = self.peers@[k];
                        assert((p.timeline as usize) < old(monitor).timelines_spec().count_spec());
                    }
                }
                return;
            }
            i += 1;
        }
    }

    fn handle_pull_cqe(
        &mut self,
        monitor: &mut SlotMonitor,
        mirror: &mut SlotStateMirror,
        comp: RdmaCompletion,
        report: &mut DriverPollReport,
    )
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let len = self.pending_pulls.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == self.pending_pulls@.len(),
                *monitor == *old(monitor),
                *self == *old(self),
                monitor.well_formed(),
                self.well_formed(monitor),
            decreases len - i,
        {
            if self.pending_pulls[i].cookie_id == comp.cookie_id {
                let pull = self.pending_pulls.swap_remove(i);
                let mut ok = comp.status == IBV_WC_SUCCESS;
                if ok && pull.dst_is_gpu {
                    if let Err(e) = cuda_ffi::flush_gdr_writes(pull.dst_device) {
                        let ordered =
                            matches!(
                            cuda_ffi::gdr_writes_ordering(pull.dst_device),
                            Ok(GdrWritesOrdering::Owner) | Ok(GdrWritesOrdering::AllDevices)
                        );
                        if !ordered || e != DriverError::NotSupported {
                            ok = false;
                        }
                    }
                }
                let _ = monitor.complete_timeline_seq_observed(
                    pull.ticket.timeline,
                    pull.ticket.seq,
                    ok,
                    Some(pull.dst_slot),
                );
                let ghost m_after_seq = *monitor;
                if ok {
                    if let Ok(ver) = monitor.publish_slot(pull.dst_slot) {
                        mirror.set(pull.dst_slot.0 as usize, STATE_PUBLISHED);
                        report.completed_rdma_pulls.push(
                            (pull.cookie_id, Ok((pull.dst_slot, ver))),
                        );
                        report.published_slots.push((pull.dst_slot, ver));
                    } else {
                        report.failed_slots.push(pull.dst_slot);
                        report.completed_rdma_pulls.push((pull.cookie_id, Err(DriverError::Busy)));
                    }
                    if let Some(p_idx) = self.find_peer_index(pull.peer_node) {
                        let rel = CapWireFrame::Release(
                            ReleaseCapFrame {
                                grant_tag: pull.grant_tag,
                                peer_node: monitor.node_id(),
                            },
                        );
                        let wire = encode_frame(&rel);
                        let mut peer = self.peers.remove(p_idx);
                        let _ = peer.channel.enqueue_frame(wire.as_slice());
                        self.peers.insert(p_idx, peer);
                    }
                } else {
                    report.failed_slots.push(pull.dst_slot);
                    let code = if comp.status <= i32::MAX as u32 {
                        comp.status as i32
                    } else {
                        i32::MAX
                    };
                    report.completed_rdma_pulls.push(
                        (pull.cookie_id, Err(DriverError::Rdma(code))),
                    );
                }
                proof {
                    self.lemma_preserve_monotone(old(monitor), &m_after_seq);
                    self.lemma_preserve_monotone(&m_after_seq, monitor);
                }
                return;
            }
            i += 1;
        }
    }

    fn handle_release_frame(&mut self, monitor: &mut SlotMonitor, rel: ReleaseCapFrame)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).timelines_spec() == old(monitor).timelines_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            final(self).peer_count_spec() == old(self).peer_count_spec(),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let idx = match self.find_active_mw_by_tag(rel.grant_tag) {
            Some(k) => k,
            None => return,
        };
        if !matches!(self.active_mws[idx].phase, LocalMwPhase::Bound) {
            return;
        }
        proof {
            assert(self.active_mws@[idx as int].lease@ is Some);
        }
        let amw = self.active_mws.remove(idx);
        let mw_id = amw.mw_id;
        let tracked lease = amw.lease.get().tracked_unwrap();
        let _ = monitor.complete_rdma_release(mw_id, rel, Tracked(lease));
        let _ = rdma_ffi::dealloc_mw(amw.mw);
        proof {
            assert forall|k: int| 0 <= k < self.active_mws@.len() implies {
                let other = #[trigger] self.active_mws@[k];
                other.mw_id != mw_id && monitor.mws_spec().valid_mw_id(other.mw_id)
                    && monitor.mws_spec().entry_spec(other.mw_id).state != MwState::Free && (
                other.lease@ matches Some(l) ==> monitor.valid_mw_lease(other.mw_id, &l))
            } by {
                let orig_idx = if k < idx as int {
                    k
                } else {
                    k + 1
                };
                assert(self.active_mws@[k] == old(self).active_mws@[orig_idx]);
                assert(old(self).active_mws@[orig_idx].mw_id != mw_id);
                assert(monitor.mws_spec().entry_spec(self.active_mws@[k].mw_id) == old(
                    monitor,
                ).mws_spec().entry_spec(self.active_mws@[k].mw_id));
                if let Some(l) = self.active_mws@[k].lease@ {
                    monitor.lemma_mws_unchanged_except_preserves_lease(
                        old(monitor),
                        mw_id,
                        self.active_mws@[k].mw_id,
                        &l,
                    );
                }
            }
        }
    }

    fn poll_tcp_peers(&mut self, monitor: &mut SlotMonitor, report: &mut DriverPollReport)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).timelines_spec() == old(monitor).timelines_spec(),
            final(monitor).ledger_spec() == old(monitor).ledger_spec(),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let num_peers = self.peers.len();
        let mut p_idx: usize = 0;
        while p_idx < num_peers
            invariant
                p_idx <= num_peers,
                num_peers == self.peers@.len(),
                monitor.well_formed(),
                monitor.identity_preserved(old(monitor)),
                monitor.slots_locs_unchanged(old(monitor)),
                monitor.pin_shares_monotone(old(monitor)),
                monitor.ro_slabs_unchanged(old(monitor)),
                monitor.tier_count_spec() == old(monitor).tier_count_spec(),
                monitor.arena_count_spec() == old(monitor).arena_count_spec(),
                monitor.timelines_spec() == old(monitor).timelines_spec(),
                monitor.ledger_spec() == old(monitor).ledger_spec(),
                self.well_formed(monitor),
            decreases num_peers - p_idx,
        {
            let mut frames: Vec<Vec<u8>> = Vec::new();
            let mut peer = self.peers.remove(p_idx);
            let _ = peer.channel.flush_tx();
            let mut budget: usize = 0;
            while budget < 16
                invariant
                    budget <= 16,
                decreases 16 - budget,
            {
                match peer.channel.try_recv_frame() {
                    Ok(Some(raw)) => {
                        frames.push(raw);
                    },
                    _ => {
                        break;
                    },
                }
                budget += 1;
            }
            self.peers.insert(p_idx, peer);
            let flen = frames.len();
            let mut fi: usize = 0;
            while fi < flen
                invariant
                    fi <= flen,
                    flen == frames@.len(),
                    num_peers == self.peers@.len(),
                    monitor.well_formed(),
                    monitor.identity_preserved(old(monitor)),
                    monitor.slots_locs_unchanged(old(monitor)),
                    monitor.pin_shares_monotone(old(monitor)),
                    monitor.ro_slabs_unchanged(old(monitor)),
                    monitor.tier_count_spec() == old(monitor).tier_count_spec(),
                    monitor.arena_count_spec() == old(monitor).arena_count_spec(),
                    monitor.timelines_spec() == old(monitor).timelines_spec(),
                    monitor.ledger_spec() == old(monitor).ledger_spec(),
                    self.well_formed(monitor),
                decreases flen - fi,
            {
                let ghost m_prev = *monitor;
                if let Ok(decoded) = decode_frame(frames[fi].as_slice()) {
                    match decoded {
                        CapWireFrame::Grant(g) => {
                            report.inbound_grants.push(g);
                        },
                        CapWireFrame::Release(rel) => {
                            self.handle_release_frame(monitor, rel);
                        },
                        CapWireFrame::RevokeFence(rev) => {
                            report.inbound_revokes.push(rev);
                        },
                    }
                }
                proof {
                    lemma_pin_monotone_trans(old(monitor), &m_prev, monitor);
                }
                fi += 1;
            }
            p_idx += 1;
        }
    }

    /// Non-blocking poll of RDMA CQEs and peer TCP control channels.
    pub fn poll(
        &mut self,
        monitor: &mut SlotMonitor,
        mirror: &mut SlotStateMirror,
        report: &mut DriverPollReport,
    ) -> (r: Result<(), DriverError>)
        requires
            old(monitor).well_formed(),
            old(self).well_formed(old(monitor)),
        ensures
            final(monitor).well_formed(),
            final(monitor).identity_preserved(old(monitor)),
            final(monitor).slots_locs_unchanged(old(monitor)),
            final(monitor).pin_shares_monotone(old(monitor)),
            final(monitor).ro_slabs_unchanged(old(monitor)),
            final(monitor).tier_count_spec() == old(monitor).tier_count_spec(),
            final(monitor).arena_count_spec() == old(monitor).arena_count_spec(),
            final(monitor).ledger_spec().extends(old(monitor).ledger_spec()),
            timelines_monotone(&old(monitor).timelines_spec(), &final(monitor).timelines_spec()),
            final(self).well_formed(final(monitor)),
    {
        proof {
            lemma_pin_monotone_refl(monitor);
        }
        let comps = match &self.device_ctx {
            Some(ctx) => match rdma_ffi::poll_cq_vec(&ctx.cq, 64) {
                Ok(v) => v,
                Err(e) => return Err(e),
            },
            None => Vec::new(),
        };
        let len = comps.len();
        let mut i: usize = 0;
        while i < len
            invariant
                i <= len,
                len == comps@.len(),
                monitor.well_formed(),
                monitor.identity_preserved(old(monitor)),
                monitor.slots_locs_unchanged(old(monitor)),
                monitor.pin_shares_monotone(old(monitor)),
                monitor.ro_slabs_unchanged(old(monitor)),
                monitor.tier_count_spec() == old(monitor).tier_count_spec(),
                monitor.arena_count_spec() == old(monitor).arena_count_spec(),
                monitor.ledger_spec().extends(old(monitor).ledger_spec()),
                timelines_monotone(&old(monitor).timelines_spec(), &monitor.timelines_spec()),
                self.well_formed(monitor),
            decreases len - i,
        {
            let ghost m_prev = *monitor;
            let comp = comps[i];
            match comp.kind {
                WrKind::BindMw => self.handle_bind_cqe(monitor, comp, report),
                WrKind::LocalInv => self.handle_revoke_cqe(monitor, comp, report),
                WrKind::Data => self.handle_pull_cqe(monitor, mirror, comp, report),
            }
            proof {
                KnowledgeLedger::lemma_extends_trans(
                    old(monitor).ledger_spec(),
                    m_prev.ledger_spec(),
                    monitor.ledger_spec(),
                );
                lemma_pin_monotone_trans(old(monitor), &m_prev, monitor);
            }
            i += 1;
        }
        let ghost m_before_tcp = *monitor;
        self.poll_tcp_peers(monitor, report);
        proof {
            lemma_pin_monotone_trans(old(monitor), &m_before_tcp, monitor);
        }
        Ok(())
    }

    /// Explicit deterministic teardown: QPs -> MWs -> MRs -> CQ -> PD -> device.
    pub fn shutdown(mut self) {
        self.pending_pulls.clear();
        while self.peers.len() > 0
            decreases self.peers.len(),
        {
            if let Some(peer) = self.peers.pop() {
                if let Some(qp) = peer.qp {
                    let _ = rdma_ffi::destroy_qp(qp);
                }
            }
        }
        while self.active_mws.len() > 0
            decreases self.active_mws.len(),
        {
            if let Some(amw) = self.active_mws.pop() {
                let _ = rdma_ffi::dealloc_mw(amw.mw);
            }
        }
        while self.tier_mrs.len() > 0
            decreases self.tier_mrs.len(),
        {
            if let Some(Some(mr)) = self.tier_mrs.pop() {
                let _ = rdma_ffi::dereg_mr(mr);
            }
        }
        if let Some(ctx) = self.device_ctx.take() {
            let _ = rdma_ffi::destroy_cq(ctx.cq);
            let _ = rdma_ffi::dealloc_pd(ctx.pd);
            let _ = ctx.device;
        }
    }
}

} // verus!
