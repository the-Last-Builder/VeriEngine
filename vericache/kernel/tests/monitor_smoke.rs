#![forbid(unsafe_code)]

use vericache_kernel::monitor::SlotMonitor;
use vericache_kernel::rdma::wire_cap::{
    decode_frame, encode_frame, CapWireFrame, GrantCapFrame, ReleaseCapFrame, RevokeFenceFrame,
};
use vericache_kernel::timeline::{FenceId, TimelineKind};
use vericache_kernel::types::{
    ArenaId, MonitorError, ObjectKey, ScopedKey, SlotState, SubRange, TenantId, Ticket, TierKind,
    VersionId,
};
use vstd::prelude::{Ghost, Tracked};

fn make_key(tag: u8) -> ObjectKey {
    let mut bytes = [0u8; 32];
    bytes[0] = tag;
    bytes[31] = tag.wrapping_mul(37);
    ObjectKey(bytes)
}

fn new_monitor() -> SlotMonitor {
    SlotMonitor::new(
        1,
        16,
        1024,
        Tracked::assume_new(),
        Tracked::assume_new(),
        Tracked::assume_new(),
        Tracked::assume_new(),
        Tracked::assume_new(),
    )
}

#[test]
fn slot_lifecycle_overflow_and_ordered_handoff() {
    let mut mon = new_monitor();
    let arena = mon.register_arena(4096).expect("register_arena");
    let (tier, first) = mon
        .register_tier(
            arena,
            TierKind::Dram,
            0,
            2,
            Ghost::assume_new(),
            Tracked::assume_new(),
        )
        .expect("register_tier");
    assert_eq!(mon.slot_state(first), Ok(SlotState::Empty));
    assert_eq!(mon.slot_frame_index(first), Ok(0));

    let tl0 = mon
        .register_timeline(TimelineKind::CudaStream { device: 0 })
        .expect("tl0");
    let mut extra_tls = Vec::new();
    for _ in 0..5 {
        extra_tls.push(mon.register_timeline(TimelineKind::HostVirtual).expect("tl"));
    }

    let t_a = TenantId(7);
    let key_a = ScopedKey {
        tenant: t_a,
        arena,
        key: make_key(1),
    };

    let mut_tk = mon.alloc_mut(t_a, tier).expect("alloc_mut");
    let slot = mut_tk.slot();
    assert_eq!(mon.slot_state(slot), Ok(SlotState::Mutable));

    let (pin_seal, w_tk) = mon
        .seal_mut_with_write(mut_tk, key_a, Some(tl0), Ghost::assume_new())
        .expect("seal_mut_with_write");
    assert_eq!(mon.slot_state(slot), Ok(SlotState::Sealing));

    // Publishing before write ticket retires must fail with WouldConflict.
    assert_eq!(mon.publish_slot(slot), Err(MonitorError::WouldConflict));

    mon.advance_timeline_observed(tl0, w_tk.seq)
        .expect("advance");
    let ver = mon.publish_slot(slot).expect("publish_slot");
    assert_eq!(ver, VersionId(1));
    assert_eq!(mon.slot_state(slot), Ok(SlotState::Published));
    assert_eq!(mon.tenant_usage(t_a, arena, tier), 1);

    // Record 5 distinct read timelines to exercise lossless inline -> overflow promotion.
    let mut last_read_tickets = Vec::new();
    for &tl in &extra_tls {
        let rk = mon.issue_sync_ticket(tl).expect("read ticket");
        mon.record_read(&pin_seal, rk).expect("record_read");
        last_read_tickets.push(rk);
    }

    // Evict with unlink_if_pinned=false must reject while pinned.
    assert_eq!(mon.evict(key_a, tier, false), Err(MonitorError::SlotInUse));
    let evicted = mon.evict(key_a, tier, true).expect("evict");
    assert_eq!(evicted, slot);
    assert_eq!(mon.slot_state(slot), Ok(SlotState::Draining));
    assert_eq!(mon.tenant_usage(t_a, arena, tier), 0);

    // Cannot reclaim while pinned or while overflow read tickets are unretired.
    assert!(!mon.is_slot_reclaimable(slot));
    assert_eq!(
        mon.reclaim_slot(slot),
        Err(MonitorError::SlotNotReclaimable)
    );
    mon.release_pin(pin_seal).expect("release_pin");
    assert_eq!(
        mon.reclaim_slot(slot),
        Err(MonitorError::SlotNotReclaimable)
    );

    for rk in last_read_tickets {
        mon.advance_timeline_observed(rk.timeline, rk.seq)
            .expect("advance read");
    }
    assert!(mon.is_slot_reclaimable(slot));
    mon.reclaim_slot(slot).expect("reclaim_slot");
    assert_eq!(mon.slot_state(slot), Ok(SlotState::Empty));

    // Same-FIFO-stream ordered handoff without waiting for host observation.
    let m2 = mon.alloc_mut(t_a, tier).expect("alloc m2");
    let s2 = m2.slot();
    let _w2 = mon.free_mut(m2, Some(tl0)).expect("free_mut");
    assert_eq!(mon.slot_state(s2), Ok(SlotState::Draining));
    // Reclaim fails because w2 has not retired, yet ordered handoff on tl0 succeeds.
    assert_eq!(mon.reclaim_slot(s2), Err(MonitorError::SlotNotReclaimable));
    let m3 = mon
        .alloc_mut_ordered_handoff(t_a, tier, tl0)
        .expect("ordered handoff");
    assert_eq!(mon.slot_state(m3.slot()), Ok(SlotState::Mutable));
    mon.free_mut(m3, None).expect("free m3");
}

#[test]
fn cross_tenant_isolation_copy_and_fallible_timeline() {
    let mut mon = new_monitor();
    let arena = mon.register_arena(1024).expect("arena");
    let (tier, _) = mon
        .register_tier(
            arena,
            TierKind::Gpu,
            0,
            4,
            Ghost::assume_new(),
            Tracked::assume_new(),
        )
        .expect("tier");
    let tl = mon.register_timeline(TimelineKind::IoUring).expect("tl");

    let shared_obj = make_key(42);
    let key_a = ScopedKey {
        tenant: TenantId(1),
        arena,
        key: shared_obj,
    };
    let key_b = ScopedKey {
        tenant: TenantId(2),
        arena,
        key: shared_obj,
    };

    let t1 = mon.issue_sync_ticket(tl).expect("t1");
    let t2 = mon.issue_sync_ticket(tl).expect("t2");
    let t3 = mon.issue_sync_ticket(tl).expect("t3");

    // Out-of-order completions: seq 3, seq 2, then seq 1 advances confirmed by 3.
    assert_eq!(
        mon.complete_timeline_seq_observed(tl, t3.seq, true, None),
        Ok(0)
    );
    assert_eq!(
        mon.complete_timeline_seq_observed(tl, t2.seq, true, None),
        Ok(0)
    );
    assert_eq!(
        mon.complete_timeline_seq_observed(tl, t1.seq, true, None),
        Ok(3)
    );

    // Failed fallible completion (mark_succeeded = false) must NEVER publish.
    let m_fail = mon.alloc_mut(TenantId(1), tier).expect("m_fail");
    let s_fail = m_fail.slot();
    let (p_fail, wf) = mon
        .seal_mut_with_write(m_fail, key_a, Some(tl), Ghost::assume_new())
        .expect("seal fail");
    assert_eq!(
        mon.complete_timeline_seq_observed(tl, wf.seq, false, Some(s_fail)),
        Ok(1)
    );
    assert_eq!(mon.publish_slot(s_fail), Err(MonitorError::WouldConflict));
    mon.release_pin(p_fail).expect("release fail pin");

    // Successful fallible completion publishes cleanly.
    let ma = mon.alloc_mut(TenantId(1), tier).expect("ma");
    let sa = ma.slot();
    let (pa, wa) = mon
        .seal_mut_with_write(ma, key_a, Some(tl), Ghost::assume_new())
        .expect("seal a");
    assert_eq!(
        mon.complete_timeline_seq_observed(tl, wa.seq, true, Some(sa)),
        Ok(1)
    );
    mon.publish_slot(sa).expect("pub a");

    // Verified copy from Published slot to Mutable slot and seal synchronously.
    let key_copy = ScopedKey {
        tenant: TenantId(1),
        arena,
        key: make_key(43),
    };
    let dst_copy = mon.alloc_mut(TenantId(1), tier).expect("dst_copy");
    let dst_slot = dst_copy.slot();
    let full_range = SubRange {
        byte_offset: 0,
        byte_len: 1024,
    };
    let (p_copy, wt_copy) = mon
        .copy_slot_and_seal(
            &pa,
            dst_copy,
            key_copy,
            full_range,
            full_range,
            None,
            Ghost::assume_new(),
        )
        .expect("copy_slot_and_seal");
    assert_eq!(wt_copy, Ticket::NONE);
    mon.publish_slot(dst_slot).expect("pub copy");
    mon.release_pin(p_copy).expect("unpin copy");
    mon.release_pin(pa).expect("unpin a");

    // Tenant 2 cannot observe Tenant 1's key.
    assert!(mon.locate(key_b).is_empty());
    assert_eq!(mon.locate(key_a), vec![(tier, sa)]);
    assert_eq!(mon.tenant_usage(TenantId(1), arena, tier), 2);
    assert_eq!(mon.tenant_usage(TenantId(2), arena, tier), 0);
}

#[test]
fn event_fences_and_ro_slab_gather() {
    let mut mon = new_monitor();
    let tl = mon
        .register_timeline(TimelineKind::HostVirtual)
        .expect("tl");
    let k1 = mon.issue_sync_ticket(tl).expect("k1");
    let f1 = mon.allocate_fence(k1).expect("f1");
    assert_eq!(mon.validate_fence(f1), Ok(k1));
    assert!(mon.fence_slot(f1).is_some());
    assert_eq!(
        mon.validate_fence(FenceId {
            index: f1.index,
            generation: f1.generation + 1,
        }),
        Err(MonitorError::InvalidFence)
    );

    // Retire requires ticket retired; recycling requires retired && active_refs == 0.
    assert_eq!(mon.retire_fence(f1), Err(MonitorError::WouldConflict));
    mon.advance_timeline_observed(tl, k1.seq).expect("adv");
    mon.retire_fence(f1).expect("retire");
    // Still referenced (active_refs == 1), so a second allocate gets a new slot.
    let f2 = mon.allocate_fence(Ticket::NONE).expect("f2");
    assert_ne!(f1.index, f2.index);
    mon.release_fence(f1).expect("release f1");
    // Now f1 is retired with 0 refs and can be recycled with incremented generation.
    let f3 = mon.allocate_fence(Ticket::NONE).expect("f3");
    assert_eq!(f3.index, f1.index);
    assert_eq!(f3.generation, f1.generation + 1);
    assert_eq!(mon.validate_fence(f1), Err(MonitorError::InvalidFence));

    // ReadOnlySlab registration and gather validation.
    let slab = mon
        .register_ro_slab(
            16,
            256,
            TierKind::Dram,
            Ghost::assume_new(),
            Tracked::assume_new(),
            Ghost::assume_new(),
        )
        .expect("slab");
    assert_eq!(mon.slab_count(), 1);
    let plan = mon
        .gather_slab_to_host_grant(slab, &[0, 5, 15], 1024)
        .expect("gather");
    assert_eq!(plan.row_count, 3);
    assert_eq!(plan.total_bytes, 768);
    assert_eq!(
        mon.gather_slab_to_host_grant(slab, &[0, 16], 1024),
        Err(MonitorError::InvalidRange)
    );
    assert_eq!(
        mon.gather_slab_to_host_grant(slab, &[0, 1, 2], 512),
        Err(MonitorError::InvalidRange)
    );
}

#[test]
fn wire_cap_codec_crc32_and_rdma_lifecycle() {
    let frames = [
        CapWireFrame::Grant(GrantCapFrame {
            grant_tag: 0x0102_0304_0506_0708,
            peer_node: 99,
            remote_addr: 0xDEAD_BEEF_CAFE_0000,
            rkey: 0x1234_5678,
            range: SubRange {
                byte_offset: 64,
                byte_len: 512,
            },
            version: VersionId(77),
        }),
        CapWireFrame::Release(ReleaseCapFrame {
            grant_tag: 7,
            peer_node: 99,
        }),
        CapWireFrame::RevokeFence(RevokeFenceFrame {
            grant_tag: 7,
            peer_node: 99,
            fence_seq: 12345,
        }),
    ];
    for f in frames {
        let mut wire = encode_frame(&f);
        assert_eq!(decode_frame(&wire), Ok(f));
        wire[6] ^= 0x01;
        assert_eq!(decode_frame(&wire), Err(MonitorError::WireDecodeError));
    }

    let mut mon = new_monitor();
    let arena = mon.register_arena(2048).expect("arena");
    let (tier, _) = mon
        .register_tier(
            arena,
            TierKind::Dram,
            0,
            2,
            Ghost::assume_new(),
            Tracked::assume_new(),
        )
        .expect("tier");
    let tl = mon
        .register_timeline(TimelineKind::RdmaQp { peer_node: 2 })
        .expect("rdma tl");

    let key = ScopedKey {
        tenant: TenantId::DEFAULT,
        arena: ArenaId(0),
        key: make_key(9),
    };
    let m = mon.alloc_mut(TenantId::DEFAULT, tier).expect("alloc");
    let s = m.slot();
    let (pin, wt) = mon
        .seal_mut_with_write(m, key, None, Ghost::assume_new())
        .expect("seal");
    assert_eq!(wt, Ticket::NONE);
    mon.publish_slot(s).expect("pub");
    mon.release_pin(pin).expect("unpin");

    // Cooperative release path.
    let bt1 = mon.issue_sync_ticket(tl).expect("bt1");
    let (mw1, grant1, lease1) = mon
        .rdma_bind_grant(
            s,
            SubRange {
                byte_offset: 0,
                byte_len: 1024,
            },
            2,
            0xABCD,
            0x1000,
            bt1,
        )
        .expect("bind1");
    assert_eq!(mon.find_mw_by_grant_tag(grant1.grant_tag), Some(mw1));
    mon.advance_timeline_observed(tl, bt1.seq).expect("adv bt1");
    mon.complete_rdma_bind(mw1).expect("complete bind1");
    mon.complete_rdma_release(
        mw1,
        ReleaseCapFrame {
            grant_tag: grant1.grant_tag,
            peer_node: grant1.peer_node,
        },
        lease1,
    )
    .expect("coop release");

    // Unilateral Option-A fenced revocation path.
    let bt2 = mon.issue_sync_ticket(tl).expect("bt2");
    let (mw2, grant2, _lease2) = mon
        .rdma_bind_grant(
            s,
            SubRange {
                byte_offset: 1024,
                byte_len: 1024,
            },
            2,
            0xABCE,
            0x2000,
            bt2,
        )
        .expect("bind2");
    assert_ne!(grant1.grant_tag, grant2.grant_tag);
    mon.advance_timeline_observed(tl, bt2.seq).expect("adv bt2");
    mon.complete_rdma_bind(mw2).expect("complete bind2");
    let rt = mon.issue_sync_ticket(tl).expect("rt");
    let rev_frame = mon.rdma_revoke_grant(mw2, rt).expect("revoke grant");
    assert_eq!(rev_frame.grant_tag, grant2.grant_tag);
    mon.advance_timeline_observed(tl, rt.seq).expect("adv rt");
    mon.complete_rdma_revoke(mw2).expect("complete revoke");

    // Multi-shard pull assembly path.
    let dst = mon.alloc_mut(TenantId::DEFAULT, tier).expect("dst");
    let pull = mon
        .begin_rdma_pull(&dst, 2048, Ghost::assume_new())
        .expect("pull");
    let p1 = mon.issue_sync_ticket(tl).expect("p1");
    let p2 = mon.issue_sync_ticket(tl).expect("p2");
    mon.record_rdma_pull_shard(pull, 0, 1024, p1, Ghost::assume_new())
        .expect("shard 1");
    mon.record_rdma_pull_shard(pull, 1024, 1024, p2, Ghost::assume_new())
        .expect("shard 2");
    mon.advance_timeline_observed(tl, p2.seq).expect("adv p2");
    let (dst_id, _dgen, _tk, count, _vb, _shards) =
        mon.complete_rdma_pull(pull).expect("complete pull");
    assert_eq!(dst_id, dst.slot());
    assert_eq!(count, 2);
    mon.free_mut(dst, Some(tl)).expect("free dst");
}
