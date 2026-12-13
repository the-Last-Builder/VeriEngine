//! End-to-end pure-CPU integration tests for the verified `DriverGate` layer.
#![forbid(unsafe_code)]

use std::net::{TcpListener, TcpStream};
use vericache_drivers::sys::host_ffi::HostSlab;
use vericache_drivers::sys::rdma_ffi::TcpChannel;
use vericache_drivers::{DriverError, DriverGate, StreamId};
use vericache_kernel::rdma::wire_cap::{
    CapWireFrame, GrantCapFrame, ReleaseCapFrame, RevokeFenceFrame,
};
use vericache_kernel::timeline::FenceId;
use vericache_kernel::types::{
    ObjectKey, ScopedKey, SlotState, SubRange, TenantId, Ticket, VersionId,
    STATE_DRAINING, STATE_EMPTY, STATE_MUTABLE, STATE_PUBLISHED,
};

fn make_key(tag: u8) -> ObjectKey {
    let mut b = [0u8; 32];
    b[0] = tag;
    b[15] = tag.wrapping_mul(13);
    b[31] = tag.wrapping_mul(37);
    ObjectKey(b)
}

#[test]
fn host_lifecycle_mirror_tenant_isolation_and_reclaim() {
    let mut gate = DriverGate::open(2001, 1024).expect("open DriverGate");
    assert_eq!(gate.node_id(), 2001);
    let view = gate.slot_state_view();

    let arena = gate.register_arena(4096).expect("register_arena");
    let (tier, first) = gate
        .register_arena_host(arena, 4)
        .expect("register_arena_host");
    assert_eq!(gate.slot_state(first), Ok(SlotState::Empty));
    assert_eq!(view.load(first.0 as usize), Some(STATE_EMPTY));
    assert_eq!(
        view.as_arc()[first.0 as usize].load(std::sync::atomic::Ordering::Acquire),
        STATE_EMPTY
    );

    let tenant_a = TenantId(11);
    let tenant_b = TenantId(22);
    let shared_obj = make_key(5);
    let key_a = ScopedKey {
        tenant: tenant_a,
        arena,
        key: shared_obj,
    };
    let key_b = ScopedKey {
        tenant: tenant_b,
        arena,
        key: shared_obj,
    };

    // Allocate, write, readback, and verify lock-free mirror transitions.
    let m_a = gate.alloc_mut(arena, tier, tenant_a).expect("alloc_mut");
    let slot_a = m_a.slot();
    assert_eq!(gate.slot_state(slot_a), Ok(SlotState::Mutable));
    assert_eq!(view.load(slot_a.0 as usize), Some(STATE_MUTABLE));

    let payload: Vec<u8> = (0..4096).map(|i| ((i * 29 + 3) & 0xff) as u8).collect();
    gate.write_mut_host(&m_a, 0, &payload).expect("write_mut_host");
    let mut mut_rb = vec![0u8; 4096];
    gate.read_mut_host(&m_a, 0, &mut mut_rb).expect("read_mut_host");
    assert_eq!(mut_rb, payload);

    // Out-of-bounds host write must fail cleanly.
    assert_eq!(
        gate.write_mut_host(&m_a, 4000, &[1u8; 128]),
        Err(DriverError::InvalidArgument)
    );

    // Seal synchronously -> Published immediately.
    let (pin_a, fence_opt) = gate.seal_mut(m_a, key_a, None).expect("seal_mut");
    assert!(fence_opt.is_none());
    assert_eq!(gate.slot_state(slot_a), Ok(SlotState::Published));
    assert_eq!(view.load(slot_a.0 as usize), Some(STATE_PUBLISHED));

    let mut pin_rb = vec![0u8; 4096];
    gate.read_pin_host(&pin_a, 0, &mut pin_rb).expect("read_pin_host");
    assert_eq!(pin_rb, payload);

    // Tenant B cannot locate Tenant A's key.
    assert!(gate.locate(key_b).is_empty());
    assert_eq!(gate.locate(key_a), vec![(tier, slot_a)]);
    assert_eq!(gate.tenant_usage(tenant_a, arena, tier), 1);
    assert_eq!(gate.tenant_usage(tenant_b, arena, tier), 0);

    // Snapshot resident & tier stats.
    let snap = gate
        .snapshot_resident(arena, tier)
        .expect("snapshot_resident");
    assert_eq!(snap.len(), 1);
    assert_eq!(snap[0].slot, slot_a);
    assert_eq!(snap[0].state, SlotState::Published);
    assert_eq!(snap[0].version, VersionId(1));

    let stats = gate.tier_stats(arena, tier).expect("tier_stats");
    assert_eq!(stats.published_slots, 1);

    // Second pin and batch read recording.
    let pin_a2 = gate.pin(key_a, tier).expect("pin");
    gate.record_reads(&[&pin_a, &pin_a2], Ticket::NONE)
        .expect("record_reads");

    // Evict with unlink_if_pinned=false must fail while pinned; true unlinks -> Draining.
    assert_eq!(gate.evict(key_a, tier, false), Err(DriverError::Busy));
    let evicted = gate.evict(key_a, tier, true).expect("evict");
    assert_eq!(evicted, slot_a);
    assert_eq!(view.load(slot_a.0 as usize), Some(STATE_DRAINING));
    assert_eq!(
        gate.has_reclaimable_in_flight(arena, tier),
        Ok(false)
    );

    gate.release_pin(pin_a).expect("release pin_a");
    gate.release_pin(pin_a2).expect("release pin_a2");
    assert_eq!(
        gate.has_reclaimable_in_flight(arena, tier),
        Ok(true)
    );

    let reclaimed = gate.reclaim(arena, tier, 4).expect("reclaim");
    assert_eq!(reclaimed, 1);
    assert_eq!(gate.slot_state(slot_a), Ok(SlotState::Empty));
    assert_eq!(view.load(slot_a.0 as usize), Some(STATE_EMPTY));

    // Free mutable slot path.
    let m_free = gate.alloc_mut(arena, tier, tenant_b).expect("alloc free");
    let s_free = m_free.slot();
    gate.free_mut(m_free, None).expect("free_mut");
    assert_eq!(view.load(s_free.0 as usize), Some(STATE_DRAINING));
    assert_eq!(gate.reclaim(arena, tier, 4), Ok(1));
    assert_eq!(view.load(s_free.0 as usize), Some(STATE_EMPTY));

    // Duplicate open on the same node_id must fail with Busy.
    assert!(matches!(DriverGate::open(2001, 64), Err(DriverError::Busy)));

    gate.shutdown();
}

#[test]
fn host_copy_subrange_and_mut_to_mut_scratch() {
    let mut gate = DriverGate::open(2002, 1024).expect("open");
    let arena_big = gate.register_arena(4096).expect("arena_big");
    let arena_sub = gate.register_arena(512).expect("arena_sub");
    let (tier_big, _) = gate.register_arena_host(arena_big, 4).expect("tier_big");
    let (tier_sub, _) = gate.register_arena_host(arena_sub, 2).expect("tier_sub");

    let tenant = TenantId(3);
    let key_src = ScopedKey {
        tenant,
        arena: arena_big,
        key: make_key(10),
    };
    let key_full = ScopedKey {
        tenant,
        arena: arena_big,
        key: make_key(11),
    };
    let key_slice = ScopedKey {
        tenant,
        arena: arena_sub,
        key: make_key(12),
    };

    let m_src = gate.alloc_mut(arena_big, tier_big, tenant).expect("alloc src");
    let data: Vec<u8> = (0..4096).map(|i| ((i * 7 + 19) & 0xff) as u8).collect();
    gate.write_mut_host(&m_src, 0, &data).expect("write src");

    // Mut-to-mut speculative scratch copy with zero catalog churn.
    let m_scratch = gate
        .alloc_mut(arena_big, tier_big, tenant)
        .expect("alloc scratch");
    let scratch_fence = gate
        .copy_mut_to_mut_async(&m_src, &m_scratch, None)
        .expect("copy_mut_to_mut_async");
    assert!(scratch_fence.is_none());
    let mut scratch_rb = vec![0u8; 4096];
    gate.read_mut_host(&m_scratch, 0, &mut scratch_rb)
        .expect("read scratch");
    assert_eq!(scratch_rb, data);
    assert!(gate.locate(key_src).is_empty());
    gate.free_mut(m_scratch, None).expect("free scratch");

    let (pin_src, _) = gate.seal_mut(m_src, key_src, None).expect("seal src");

    // Full-slot host-to-host copy.
    let m_full = gate.alloc_mut(arena_big, tier_big, tenant).expect("alloc full");
    let (pin_full, f_full) = gate
        .copy_slot_async(&pin_src, m_full, key_full, None, None)
        .expect("full copy");
    assert!(f_full.is_none());
    let mut full_rb = vec![0u8; 4096];
    gate.read_pin_host(&pin_full, 0, &mut full_rb)
        .expect("read full");
    assert_eq!(full_rb, data);

    // Sub-range slice copy (512 bytes at offset 1024) into smaller arena.
    let m_slice = gate
        .alloc_mut(arena_sub, tier_sub, tenant)
        .expect("alloc slice");
    let sub = SubRange {
        byte_offset: 1024,
        byte_len: 512,
    };
    let (pin_slice, f_slice) = gate
        .copy_slot_async(&pin_src, m_slice, key_slice, Some(sub), None)
        .expect("slice copy");
    assert!(f_slice.is_none());
    let mut slice_rb = vec![0u8; 512];
    gate.read_pin_host(&pin_slice, 0, &mut slice_rb)
        .expect("read slice");
    assert_eq!(slice_rb, &data[1024..1536]);

    gate.release_pin(pin_slice).expect("unpin slice");
    gate.release_pin(pin_full).expect("unpin full");
    gate.release_pin(pin_src).expect("unpin src");
    gate.shutdown();
}

#[test]
fn ro_slab_host_gather_bounds_and_fence_validation() {
    let mut gate = DriverGate::open(2003, 1024).expect("open");
    let arena = gate.register_arena(4096).expect("arena");
    let (tier, _) = gate.register_arena_host(arena, 2).expect("host tier");

    // Create 32 rows x 256 bytes immutable host slab.
    let row_bytes = 256usize;
    let num_rows = 32usize;
    let backing = HostSlab::alloc(row_bytes * num_rows).expect("alloc ro backing");
    for r in 0..num_rows {
        let row: Vec<u8> = (0..row_bytes)
            .map(|j| ((r * 23 + j * 5 + 1) & 0xff) as u8)
            .collect();
        backing.write_slice(r * row_bytes, &row).expect("fill row");
    }
    let expected_base = backing.base_addr();
    let slab_id = gate
        .register_ro_slab_host(num_rows as u64, row_bytes as u64, backing)
        .expect("register_ro_slab_host");
    assert_eq!(gate.ro_slab_host_addr(slab_id), Ok(expected_base));

    let dst = gate
        .alloc_mut(arena, tier, TenantId::DEFAULT)
        .expect("alloc dst");
    let row_ids = [3u32, 4, 5, 0, 31, 4, 12];
    let async_opt = gate
        .gather_ro_slab_to_host(slab_id, &row_ids, &dst)
        .expect("gather_ro_slab_to_host");
    assert!(async_opt.is_none());

    for (out_idx, &rid) in row_ids.iter().enumerate() {
        let mut got = vec![0u8; row_bytes];
        gate.read_mut_host(&dst, out_idx * row_bytes, &mut got)
            .expect("read gathered row");
        let want: Vec<u8> = (0..row_bytes)
            .map(|j| (((rid as usize) * 23 + j * 5 + 1) & 0xff) as u8)
            .collect();
        assert_eq!(got, want, "row mismatch at position {out_idx}");
    }

    // Out-of-bounds row_id and exceeding destination slot capacity must fail cleanly.
    assert_eq!(
        gate.gather_ro_slab_to_host(slab_id, &[0, 32], &dst),
        Err(DriverError::InvalidArgument)
    );
    let too_many = [0u32; 17]; // 17 * 256 = 4352 > 4096
    assert_eq!(
        gate.gather_ro_slab_to_host(slab_id, &too_many, &dst),
        Err(DriverError::InvalidArgument)
    );

    // Invalid/stale fence validation fails closed.
    let bogus = FenceId {
        index: 0,
        generation: 99,
    };
    assert_eq!(
        gate.retain_fence(bogus),
        Err(DriverError::InvalidArgument)
    );
    assert_eq!(
        gate.release_fence(bogus),
        Err(DriverError::InvalidArgument)
    );
    assert_eq!(
        gate.stream_wait_fences(StreamId(0), &[bogus]),
        Err(DriverError::InvalidArgument)
    );

    gate.free_mut(dst, None).expect("free dst");
    gate.shutdown();
}

#[test]
fn rdma_tcp_wire_cap_control_plane_roundtrip() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");

    let mut gate_a = DriverGate::open(2004, 128).expect("open a");
    let mut gate_b = DriverGate::open(2005, 128).expect("open b");
    gate_a
        .add_rdma_peer(2005, TcpChannel::new(client).expect("ch_a"), None)
        .expect("add peer b");
    gate_b
        .add_rdma_peer(2004, TcpChannel::new(server).expect("ch_b"), None)
        .expect("add peer a");

    let grant = GrantCapFrame {
        grant_tag: 0xAA55_1122,
        peer_node: 2005,
        remote_addr: 0x1000_2000,
        rkey: 0xCAFE_BABE,
        range: SubRange {
            byte_offset: 0,
            byte_len: 4096,
        },
        version: VersionId(7),
    };
    let revoke = RevokeFenceFrame {
        grant_tag: 0xAA55_1122,
        peer_node: 2005,
        fence_seq: 42,
    };
    let rel = ReleaseCapFrame {
        grant_tag: 0xAA55_1122,
        peer_node: 2005,
    };

    gate_a
        .send_rdma_control(2005, &CapWireFrame::Grant(grant))
        .expect("send grant");
    gate_a
        .send_rdma_control(2005, &CapWireFrame::RevokeFence(revoke))
        .expect("send revoke");
    gate_b
        .send_rdma_control(2004, &CapWireFrame::Release(rel))
        .expect("send release");

    // Non-blocking poll receives verified wire_cap frames cleanly.
    let mut got_grant = false;
    let mut got_revoke = false;
    for _ in 0..1000 {
        let rep = gate_b.poll().expect("poll b");
        if rep.inbound_grants.contains(&grant) {
            got_grant = true;
        }
        if rep.inbound_revokes.contains(&revoke) {
            got_revoke = true;
        }
        let _ = gate_a.poll().expect("poll a");
        if got_grant && got_revoke {
            break;
        }
    }
    assert!(got_grant, "expected GrantCapFrame over TcpChannel");
    assert!(got_revoke, "expected RevokeFenceFrame over TcpChannel");

    gate_a.shutdown();
    gate_b.shutdown();
}

#[cfg(feature = "nvme")]
#[test]
fn nvme_io_uring_copy_and_ro_slab_gather_roundtrip() {
    use vericache_drivers::sys::nvme_ffi::{create_temp_direct, UringHandle};
    if UringHandle::new(8).is_err() {
        return;
    }

    let tmp_dir = std::env::temp_dir();
    let dir_str = tmp_dir.to_str().expect("temp_dir utf8");
    let mut gate = DriverGate::open(2006, 256).expect("open nvme gate");
    let arena = gate.register_arena(8192).expect("arena 8KiB");
    let (dram_tier, _) = gate.register_arena_host(arena, 4).expect("dram tier");
    let (nvme_tier, _) = match gate.register_arena_nvme_temp(arena, dir_str, 4) {
        Ok(pair) => pair,
        Err(DriverError::InvalidArgument) => {
            gate.shutdown();
            return;
        },
        Err(e) => panic!("register_arena_nvme_temp failed: {e:?}"),
    };

    let tenant = TenantId(9);
    let key_dram = ScopedKey {
        tenant,
        arena,
        key: make_key(50),
    };
    let key_nvme = ScopedKey {
        tenant,
        arena,
        key: make_key(51),
    };
    let key_back = ScopedKey {
        tenant,
        arena,
        key: make_key(52),
    };

    let m_src = gate.alloc_mut(arena, dram_tier, tenant).expect("alloc src");
    let pattern: Vec<u8> = (0..8192).map(|i| ((i * 41 + 11) & 0xff) as u8).collect();
    gate.write_mut_host(&m_src, 0, &pattern).expect("write dram");
    let (pin_dram, _) = gate.seal_mut(m_src, key_dram, None).expect("seal dram");

    // Async Host -> NVMe copy via io_uring.
    let m_nvme = gate.alloc_mut(arena, nvme_tier, tenant).expect("alloc nvme");
    let nvme_slot = m_nvme.slot();
    let (pin_nvme, _) = gate
        .copy_slot_async(&pin_dram, m_nvme, key_nvme, None, None)
        .expect("dram->nvme");
    assert_eq!(gate.slot_state(nvme_slot), Ok(SlotState::Sealing));

    let mut nvme_published = false;
    for _ in 0..10_000 {
        let rep = gate.poll().expect("poll dram->nvme");
        if rep.published_slots.iter().any(|&(s, _)| s == nvme_slot) {
            nvme_published = true;
            break;
        }
    }
    assert!(nvme_published, "NVMe slot should publish on io_uring CQE");

    // Async NVMe -> Host copy back via io_uring.
    let m_back = gate
        .alloc_mut(arena, dram_tier, tenant)
        .expect("alloc back");
    let back_slot = m_back.slot();
    let (pin_back, _) = gate
        .copy_slot_async(&pin_nvme, m_back, key_back, None, None)
        .expect("nvme->dram");
    let mut back_published = false;
    for _ in 0..10_000 {
        let rep = gate.poll().expect("poll nvme->dram");
        if rep.published_slots.iter().any(|&(s, _)| s == back_slot) {
            back_published = true;
            break;
        }
    }
    assert!(back_published, "DRAM readback slot should publish");

    let mut got = vec![0u8; 8192];
    gate.read_pin_host(&pin_back, 0, &mut got)
        .expect("read nvme roundtrip");
    assert_eq!(got, pattern);

    // Async NVMe ReadOnlySlab gather (4 rows x 4096 bytes).
    let ro_file = create_temp_direct(dir_str, 4 * 4096).expect("create ro_file");
    let staging = HostSlab::alloc(4 * 4096).expect("staging");
    for r in 0..4usize {
        let row = vec![(0xA0 + r) as u8; 4096];
        staging.write_slice(r * 4096, &row).expect("fill staging");
    }
    let mut init_ring = UringHandle::new(8).expect("init_ring");
    init_ring
        .stage_host_write(&ro_file, 0, &staging, 0, 4 * 4096, 1)
        .expect("stage init write");
    init_ring.submit(1).expect("submit init write");
    init_ring.wait_one().expect("wait init write");
    let init_cqes = init_ring.poll_cqes_vec(4);
    assert_eq!(init_cqes, vec![(1, 4 * 4096)]);
    drop(init_ring);

    let ro_slab = gate
        .register_ro_slab_nvme(4, 4096, ro_file)
        .expect("register_ro_slab_nvme");
    let m_gather = gate
        .alloc_mut(arena, dram_tier, tenant)
        .expect("alloc gather dst");
    let gather_id = gate
        .gather_ro_slab_to_host(ro_slab, &[3, 1], &m_gather)
        .expect("gather nvme")
        .expect("expected async gather_id");

    let mut gather_done = None;
    for _ in 0..10_000 {
        let rep = gate.poll().expect("poll gather");
        if let Some(&(_, res)) = rep.completed_gathers.iter().find(|&&(id, _)| id == gather_id) {
            gather_done = Some(res);
            break;
        }
    }
    assert_eq!(gather_done, Some(Ok(8192)));

    let mut row_buf = vec![0u8; 4096];
    gate.read_mut_host(&m_gather, 0, &mut row_buf)
        .expect("read gathered row 0");
    assert!(row_buf.iter().all(|&b| b == 0xA3));
    gate.read_mut_host(&m_gather, 4096, &mut row_buf)
        .expect("read gathered row 1");
    assert!(row_buf.iter().all(|&b| b == 0xA1));

    gate.free_mut(m_gather, None).expect("free gather");
    gate.release_pin(pin_back).expect("unpin back");
    gate.release_pin(pin_nvme).expect("unpin nvme");
    gate.release_pin(pin_dram).expect("unpin dram");
    gate.shutdown();
}
