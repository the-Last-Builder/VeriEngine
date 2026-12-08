#![forbid(unsafe_code)]

use std::mem::{align_of, size_of};
use vericache_kernel::catalog::{Catalog, CatalogEntry};
use vericache_kernel::frame::{
    FrameSyncMeta, FLAG_IN_READY_QUEUE, FLAG_RESERVED, FLAG_TOKEN_CHECKED_OUT, STATE_DRAINING,
    STATE_EMPTY, STATE_MUTABLE, STATE_PUBLISHED, STATE_SEALING,
};
use vericache_kernel::kernel::CacheCore;
use vericache_kernel::spec::{
    ArenaId, CoreError, FrameId, ObjectKey, ScopedKey, Ticket, TierDescriptor, TierId, TierKind,
    MAX_ARENA_SLOTS,
};
use vericache_kernel::timeline::TimelineKind;
use vstd::prelude::{Ghost, Tracked};

fn tier_desc(id: u16, arena: u16, local_slot: u8, kind: TierKind) -> TierDescriptor {
    TierDescriptor {
        id: TierId(id),
        arena: ArenaId(arena),
        local_slot,
        kind,
        device_id: None,
        host_accessible: true,
        rdma_capable: false,
    }
}

fn make_key(tag: u64) -> ObjectKey {
    ObjectKey([tag, tag.wrapping_mul(0x9e37_79b9_7f4a_7c15), 1, 2])
}

fn assert_err<T>(r: Result<T, CoreError>, expected: CoreError) {
    match r {
        Err(actual) => assert_eq!(actual, expected),
        Ok(_) => panic!("expected error {expected:?}, got Ok"),
    }
}

#[test]
fn frame_sync_meta_and_catalog_entry_layout() {
    assert_eq!(size_of::<FrameSyncMeta>(), 64);
    assert_eq!(align_of::<FrameSyncMeta>(), 64);
    assert_eq!(size_of::<CatalogEntry>(), 32);
    assert_eq!(align_of::<CatalogEntry>(), 8);

    assert_eq!(STATE_EMPTY, 0);
    assert_eq!(STATE_MUTABLE, 1);
    assert_eq!(STATE_SEALING, 2);
    assert_eq!(STATE_PUBLISHED, 3);
    assert_eq!(STATE_DRAINING, 4);

    assert_eq!(ArenaId::DEFAULT, ArenaId(0));
    assert_eq!(MAX_ARENA_SLOTS, 3);
    let k1 = ScopedKey::new(ArenaId(1), make_key(7));
    let k2 = ScopedKey::new(ArenaId(2), make_key(7));
    assert_ne!(k1, k2);
}

#[test]
fn five_state_lifecycle_and_local_mut_reads() {
    let mut core = CacheCore::new(0, 4096, Vec::new(), 16, Tracked::assume_new());
    let (tier, first) = core
        .register_tier_with_reserved(
            tier_desc(0, 0, 0, TierKind::GpuVram),
            4096,
            0,
            Ghost::assume_new(),
            3,
            Tracked::assume_new(),
        )
        .unwrap();
    assert_eq!(tier, TierId(0));
    assert_eq!(first, FrameId(0));
    let tl = core.register_timeline(TimelineKind::Host).unwrap();

    // EMPTY -> MUTABLE via begin_mut.
    let f = core.begin_mut(tier).unwrap();
    let m = core.frame_meta(f).unwrap();
    assert_eq!(m.state, STATE_MUTABLE);
    assert_eq!(m.flags & FLAG_IN_READY_QUEUE, 0);
    assert_eq!(m.flags & FLAG_TOKEN_CHECKED_OUT, 0);
    assert_eq!(m.active_local_reads, 0);

    // Pin a LocalMut cooperative read lease; blocks checkout and freeze while active.
    let (mut_lease, mut_cap) = core
        .acquire_mut_read_lease(f, false, Tracked::assume_new(), Tracked::assume_new())
        .unwrap_or_else(|e| panic!("acquire_mut_read_lease failed: {e:?}"));
    assert_eq!(core.frame_meta(f).unwrap().active_local_reads, 1);
    assert_err(core.checkout_in_flight_token(f), CoreError::WouldConflict);

    let key = make_key(42);
    let w_ticket = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    assert_eq!(
        core.freeze_to_sealing(f, key, w_ticket).unwrap_err(),
        CoreError::WouldConflict
    );
    assert_eq!(
        core.freeze_transient_to_sealing(f, w_ticket).unwrap_err(),
        CoreError::WouldConflict
    );

    // Record a read ticket watermark on STATE_MUTABLE, then release the LocalMut lease.
    let r_ticket = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    core.record_read_ticket(f, r_ticket).unwrap();
    core.release_local_lease(mut_lease, mut_cap, r_ticket, Tracked::assume_new())
        .unwrap();
    assert_eq!(core.frame_meta(f).unwrap().active_local_reads, 0);

    // Check out token on MUTABLE, blocking LocalMut reads, then freeze to checked-out SEALING.
    let tok = core
        .checkout_in_flight_token(f)
        .unwrap_or_else(|e| panic!("checkout_in_flight_token failed: {e:?}"));
    assert_ne!(
        core.frame_meta(f).unwrap().flags & FLAG_TOKEN_CHECKED_OUT,
        0
    );
    assert_err(
        core.acquire_mut_read_lease(f, false, Tracked::assume_new(), Tracked::assume_new()),
        CoreError::StaleReplica,
    );

    core.freeze_transient_to_sealing(f, w_ticket).unwrap();
    assert_eq!(core.frame_state(f), Some(STATE_SEALING));
    assert_ne!(
        core.frame_meta(f).unwrap().flags & FLAG_TOKEN_CHECKED_OUT,
        0
    );
    // Checked-out SEALING forbids attach_sealing_read until token returns.
    assert_err(
        core.attach_sealing_read(f, false, Tracked::assume_new(), Tracked::assume_new()),
        CoreError::StaleReplica,
    );

    // Park transient SEALING, unseal back to MUTABLE, then freeze with bound key/version.
    core.park_in_flight_write(f, tok, w_ticket);
    assert_eq!(core.frame_state(f), Some(STATE_SEALING));
    assert_eq!(
        core.frame_meta(f).unwrap().flags & FLAG_TOKEN_CHECKED_OUT,
        0
    );
    core.unseal_transient_to_mut(f).unwrap();
    assert_eq!(core.frame_state(f), Some(STATE_MUTABLE));

    let ver = core.freeze_to_sealing(f, key, w_ticket).unwrap();
    assert_eq!(core.frame_state(f), Some(STATE_SEALING));

    // Attach sealing read + record read ticket across SEALING -> PUBLISHED.
    let (seal_lease, seal_cap) = core
        .attach_sealing_read(f, false, Tracked::assume_new(), Tracked::assume_new())
        .unwrap_or_else(|e| panic!("attach_sealing_read failed: {e:?}"));
    assert_eq!(core.frame_meta(f).unwrap().active_local_reads, 1);

    core.publish_parked_write(f, w_ticket, Ghost::assume_new());
    assert_eq!(core.frame_state(f), Some(STATE_PUBLISHED));
    assert_eq!(core.frame_meta(f).unwrap().active_local_reads, 1);
    assert_eq!(core.lookup_tier(key, tier), Some((f, ver)));
    assert_eq!(
        core.lookup_best(ArenaId(0), key, &[tier]),
        Some((f, tier, ver))
    );

    // Release reader, evict to DRAINING, advance timeline watermarks, and reclaim to EMPTY.
    let post_read_ticket = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    core.record_read_ticket(f, post_read_ticket).unwrap();
    core.release_local_lease(
        seal_lease,
        seal_cap,
        post_read_ticket,
        Tracked::assume_new(),
    )
    .unwrap();
    assert_eq!(core.frame_meta(f).unwrap().active_local_reads, 0);

    core.evict_frame(f).unwrap();
    assert_eq!(core.frame_state(f), Some(STATE_DRAINING));
    assert!(core.lookup_tier(key, tier).is_none());

    // Cannot reclaim while tickets are unconfirmed.
    assert_eq!(core.reclaim_draining(tier, 8), 0);
    core.mark_timeline_complete(tl, post_read_ticket.seq(), Tracked::assume_new());
    assert_eq!(core.reclaim_draining(tier, 8), 1);
    assert_eq!(core.frame_state(f), Some(STATE_EMPTY));
    assert_ne!(core.frame_meta(f).unwrap().flags & FLAG_IN_READY_QUEUE, 0);
}

#[test]
fn free_mut_and_free_in_flight_paths() {
    let mut core = CacheCore::new(0, 4096, Vec::new(), 16, Tracked::assume_new());
    let (tier, _) = core
        .register_tier_with_reserved(
            tier_desc(0, 0, 0, TierKind::HostDram),
            4096,
            0,
            Ghost::assume_new(),
            4,
            Tracked::assume_new(),
        )
        .unwrap();
    let tl = core.register_timeline(TimelineKind::Host).unwrap();

    // 1. Parked MUTABLE with no active reads or fence -> immediate reclaim to EMPTY.
    let f1 = core.begin_mut(tier).unwrap();
    assert_eq!(core.free_mut(f1, tier, Ticket::NONE).unwrap(), true);
    assert_eq!(core.frame_state(f1), Some(STATE_EMPTY));
    assert_ne!(core.frame_meta(f1).unwrap().flags & FLAG_IN_READY_QUEUE, 0);

    // 2. Parked MUTABLE with active LocalMut read -> DRAINING until released & retired.
    let f2 = core.begin_mut(tier).unwrap();
    let (lease, cap) = core
        .acquire_mut_read_lease(f2, false, Tracked::assume_new(), Tracked::assume_new())
        .unwrap_or_else(|e| panic!("acquire_mut_read_lease failed: {e:?}"));
    let fence = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    assert_eq!(core.free_mut(f2, tier, fence).unwrap(), false);
    assert_eq!(core.frame_state(f2), Some(STATE_DRAINING));
    assert_eq!(core.reclaim_draining(tier, 4), 0);
    core.release_local_lease(lease, cap, fence, Tracked::assume_new())
        .unwrap();
    core.mark_timeline_complete(tl, fence.seq(), Tracked::assume_new());
    assert_eq!(core.reclaim_draining(tier, 4), 1);
    assert_eq!(core.frame_state(f2), Some(STATE_EMPTY));

    // 3. Parked SEALING -> free_in_flight_parked with active fence moves to DRAINING.
    let f3 = core.begin_mut(tier).unwrap();
    core.freeze_transient_to_sealing(f3, Ticket::NONE).unwrap();
    let fence2 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    assert_eq!(core.free_in_flight_parked(f3, tier, fence2).unwrap(), false);
    assert_eq!(core.frame_state(f3), Some(STATE_DRAINING));
    assert_eq!(
        core.frame_meta(f3).unwrap().flags & FLAG_TOKEN_CHECKED_OUT,
        0
    );
    core.mark_timeline_complete(tl, fence2.seq(), Tracked::assume_new());
    assert_eq!(core.reclaim_draining(tier, 4), 1);
    assert_eq!(core.frame_state(f3), Some(STATE_EMPTY));

    // 4. Checked-out SEALING -> free_in_flight_checked_out transitions cleanly on return.
    let (wh, tok) = core
        .begin_write(tier, make_key(99))
        .unwrap_or_else(|e| panic!("begin_write failed: {e:?}"));
    let fence3 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    let reclaimed_now = core.free_in_flight_checked_out(wh.frame, tier, fence3, tok);
    assert!(!reclaimed_now);
    assert_eq!(core.frame_state(wh.frame), Some(STATE_DRAINING));
    assert_eq!(
        core.frame_meta(wh.frame).unwrap().flags & FLAG_TOKEN_CHECKED_OUT,
        0
    );
    core.mark_timeline_complete(tl, fence3.seq(), Tracked::assume_new());
    assert_eq!(core.reclaim_draining(tier, 4), 1);
    assert_eq!(core.frame_state(wh.frame), Some(STATE_EMPTY));
}

#[test]
fn link_if_absent_dedup_preserves_colder_tiers() {
    let mut core = CacheCore::new(0, 4096, Vec::new(), 16, Tracked::assume_new());
    let (hot_tier, _) = core
        .register_tier_with_reserved(
            tier_desc(0, 1, 0, TierKind::GpuVram),
            4096,
            0,
            Ghost::assume_new(),
            4,
            Tracked::assume_new(),
        )
        .unwrap();
    let (cold_tier, _) = core
        .register_tier_with_reserved(
            tier_desc(1, 1, 1, TierKind::HostDram),
            4096,
            0,
            Ghost::assume_new(),
            4,
            Tracked::assume_new(),
        )
        .unwrap();
    let tl = core.register_timeline(TimelineKind::Host).unwrap();
    let key = make_key(777);

    // Publish version 1 on cold_tier.
    let (cold_wh, cold_tok) = core
        .begin_write(cold_tier, key)
        .unwrap_or_else(|e| panic!("begin_write failed: {e:?}"));
    let cold_frame = cold_wh.frame;
    let cold_ver = cold_wh.version;
    let w1 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    core.finish_write(cold_wh, cold_tok, w1, Ghost::assume_new());
    assert_eq!(
        core.lookup_tier(key, cold_tier),
        Some((cold_frame, cold_ver))
    );

    // Competing new version on hot_tier using finish_write_if_absent deduplicates
    // to the existing cold_tier frame without clearing cold_tier's replica.
    let (hot_wh_conflict, hot_tok_conflict) = core
        .begin_write(hot_tier, key)
        .unwrap_or_else(|e| panic!("begin_write failed: {e:?}"));
    let hot_conflict_frame = hot_wh_conflict.frame;
    let w2 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    let err = core
        .finish_write_if_absent(hot_wh_conflict, hot_tok_conflict, w2, Ghost::assume_new())
        .unwrap_err();
    assert_eq!(err, cold_frame);
    assert_eq!(core.frame_state(hot_conflict_frame), Some(STATE_DRAINING));
    assert_eq!(
        core.lookup_tier(key, cold_tier),
        Some((cold_frame, cold_ver))
    );
    assert!(core.lookup_tier(key, hot_tier).is_none());

    // Matching version (hydration / promotion into hot_tier) via publish_parked_write_if_absent
    // attaches hot_tier while retaining cold_tier.
    let (hot_wh_same, hot_tok_same) = core
        .begin_write_version(hot_tier, key, cold_ver)
        .unwrap_or_else(|e| panic!("begin_write_version failed: {e:?}"));
    let hot_same_frame = hot_wh_same.frame;
    let w3 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    core.park_write(hot_wh_same, hot_tok_same, w3);
    core.publish_parked_write_if_absent(hot_same_frame, w3, Ghost::assume_new())
        .unwrap();
    assert_eq!(
        core.lookup_tier(key, hot_tier),
        Some((hot_same_frame, cold_ver))
    );
    assert_eq!(
        core.lookup_tier(key, cold_tier),
        Some((cold_frame, cold_ver))
    );

    // Second insert_if_absent on the already-occupied hot_tier deduplicates to hot_same_frame.
    let (hot_wh_dup, hot_tok_dup) = core
        .begin_write_version(hot_tier, key, cold_ver)
        .unwrap_or_else(|e| panic!("begin_write_version failed: {e:?}"));
    let hot_dup_frame = hot_wh_dup.frame;
    let w4 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    let err2 = core
        .finish_write_if_absent(hot_wh_dup, hot_tok_dup, w4, Ghost::assume_new())
        .unwrap_err();
    assert_eq!(err2, hot_same_frame);
    assert_eq!(core.frame_state(hot_dup_frame), Some(STATE_DRAINING));

    // Also verify Catalog bucket configuration directly.
    let cat = Catalog::with_capacity(4, 16);
    assert_eq!(cat.bucket_count(), 16);
}

#[test]
fn multi_arena_isolation_and_per_arena_frame_sizes() {
    let mut core = CacheCore::new(0, 4096, Vec::new(), 16, Tracked::assume_new());
    let (t_a1, _) = core
        .register_tier_with_reserved(
            tier_desc(0, 1, 0, TierKind::GpuVram),
            4096,
            0,
            Ghost::assume_new(),
            2,
            Tracked::assume_new(),
        )
        .unwrap();
    let (t_a2, _) = core
        .register_tier_with_reserved(
            tier_desc(1, 2, 0, TierKind::HostDram),
            16384,
            0,
            Ghost::assume_new(),
            2,
            Tracked::assume_new(),
        )
        .unwrap();
    assert_eq!(core.tier_frame_size(t_a1), Some(4096));
    assert_eq!(core.tier_frame_size(t_a2), Some(16384));

    // Reject a second tier in ArenaId(1) with mismatched frame_size.
    assert_eq!(
        core.register_tier_with_reserved(
            tier_desc(2, 1, 1, TierKind::HostDram),
            8192,
            0,
            Ghost::assume_new(),
            2,
            Tracked::assume_new(),
        )
        .unwrap_err(),
        CoreError::InvalidArgument
    );
    // Reject duplicate (arena, local_slot).
    assert_eq!(
        core.register_tier_with_reserved(
            tier_desc(2, 1, 0, TierKind::HostDram),
            4096,
            0,
            Ghost::assume_new(),
            2,
            Tracked::assume_new(),
        )
        .unwrap_err(),
        CoreError::WouldConflict
    );

    let tl = core.register_timeline(TimelineKind::Host).unwrap();
    let shared_key = make_key(12345);

    let (wh1, tok1) = core
        .begin_write(t_a1, shared_key)
        .unwrap_or_else(|e| panic!("begin_write failed: {e:?}"));
    let f1 = wh1.frame;
    let v1 = wh1.version;
    let w1 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    core.finish_write(wh1, tok1, w1, Ghost::assume_new());

    let (wh2, tok2) = core
        .begin_write(t_a2, shared_key)
        .unwrap_or_else(|e| panic!("begin_write failed: {e:?}"));
    let f2 = wh2.frame;
    let v2 = wh2.version;
    let w2 = core.issue_ticket(tl, Tracked::assume_new()).unwrap();
    core.finish_write(wh2, tok2, w2, Ghost::assume_new());

    assert_ne!(v1, v2);
    assert_eq!(
        core.lookup_best(ArenaId(1), shared_key, &[t_a1, t_a2]),
        Some((f1, t_a1, v1))
    );
    assert_eq!(
        core.lookup_best(ArenaId(2), shared_key, &[t_a1, t_a2]),
        Some((f2, t_a2, v2))
    );
    assert!(core
        .lookup_best(ArenaId(3), shared_key, &[t_a1, t_a2])
        .is_none());

    // Evicting from ArenaId(1) leaves ArenaId(2) untouched.
    core.evict_frame(f1).unwrap();
    assert!(core.lookup_best(ArenaId(1), shared_key, &[t_a1]).is_none());
    assert_eq!(
        core.lookup_best(ArenaId(2), shared_key, &[t_a2]),
        Some((f2, t_a2, v2))
    );
}

#[test]
fn reserved_prefix_blocks_are_permanently_excluded() {
    let mut core = CacheCore::new(0, 4096, Vec::new(), 16, Tracked::assume_new());
    let (tier, first) = core
        .register_tier_with_reserved(
            tier_desc(0, 1, 0, TierKind::GpuVram),
            4096,
            2,
            Ghost::assume_new(),
            5,
            Tracked::assume_new(),
        )
        .unwrap();
    assert_eq!(first, FrameId(0));
    assert_eq!(core.frame_count(), 5);
    assert_eq!(core.tier_ready_count(tier), Some(3));
    assert_eq!(core.tier_draining_count(tier), Some(0));

    // Reject reserved_prefix_blocks >= num_frames.
    assert_eq!(
        core.register_tier_slab_with_reserved(
            tier,
            2,
            Ghost::assume_new(),
            2,
            Tracked::assume_new(),
        )
        .unwrap_err(),
        CoreError::InvalidArgument
    );

    // Prefix frames 0 and 1 are marked STATE_EMPTY | FLAG_RESERVED and not queued.
    for idx in 0..2u32 {
        let m = core.frame_meta(FrameId(idx)).unwrap();
        assert_eq!(m.state, STATE_EMPTY);
        assert_ne!(m.flags & FLAG_RESERVED, 0);
        assert_eq!(m.flags & FLAG_IN_READY_QUEUE, 0);
        assert_eq!(
            core.evict_frame(FrameId(idx)).unwrap_err(),
            CoreError::StaleReplica
        );
    }

    // Allocate all 3 non-reserved frames; reserved prefix frames are never handed out.
    let mut allocated = Vec::new();
    for _ in 0..3 {
        let f = core.begin_mut(tier).unwrap();
        assert!(f.0 >= 2);
        allocated.push(f);
    }
    assert_eq!(core.tier_ready_count(tier), Some(0));
    assert_eq!(
        core.begin_mut(tier).unwrap_err(),
        CoreError::CapacityExhausted
    );
    assert_err(
        core.begin_write(tier, make_key(1)),
        CoreError::CapacityExhausted,
    );

    // Free and reclaim the 3 dynamic frames; ready_count returns strictly to 3.
    for f in allocated {
        assert_eq!(core.free_mut(f, tier, Ticket::NONE).unwrap(), true);
    }
    assert_eq!(core.tier_ready_count(tier), Some(3));
    assert_eq!(core.reclaim_draining(tier, 8), 0);
    for idx in 0..2u32 {
        let m = core.frame_meta(FrameId(idx)).unwrap();
        assert_eq!(m.state, STATE_EMPTY);
        assert_ne!(m.flags & FLAG_RESERVED, 0);
        assert_eq!(m.flags & FLAG_IN_READY_QUEUE, 0);
    }
}
