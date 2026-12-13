//! Verus-verified happens-before multi-proxy Data-Race-Freedom (DRF) and collective/mbarrier/
//! cross-rank Deadlock-Freedom meta-theorems.
pub mod deadlock;
pub mod hb;

pub use deadlock::{
    check_cluster_barrier_progress, check_cta_barrier_progress, check_mbarrier_epoch_progress,
    check_named_barrier_partition, ClusterBarrierEpoch, CtaBarrierEpoch, MbarrierEpoch,
    NamedBarrierEpoch, RankWaitEdge,
};
pub use hb::{
    exec_events_conflict, exec_scope_covers_actors, ActorId, MemEvent, MemSpace, ProxyKind,
};

#[cfg(verus_only)]
pub use deadlock::{
    all_waits_deadlock_free, has_wait_edge, is_wait_cycle, lemma_acyclic_wait_graph_has_no_cycle,
    lemma_well_formed_waits_imply_deadlock_free, spec_cluster_barrier_progress,
    spec_cta_barrier_progress, spec_mbarrier_progress, spec_named_barrier_progress,
    spec_rank_wait_edge_ok, spec_sum_u32,
};
#[cfg(verus_only)]
pub use hb::{
    compatible_commutative_atomics, events_conflict, is_strict_partial_order,
    lemma_async_proxy_fence_and_wait_group_orders, lemma_barrier_orders_phases,
    lemma_cp_async_group_ordered, lemma_gpu_scope_insufficient_cross_rank,
    lemma_mbarrier_ring_slot_phase_alternates, lemma_protocol_and_disjointness_imply_drf,
    lemma_release_acquire_orders_when_scope_covers, lemma_strict_partial_order_asymmetric,
    mbarrier_ring_phase, mbarrier_ring_slot, pair_discharged, ranges_disjoint, ranges_overlap,
    scope_covers_actors, spec_min_scope, trace_is_drf,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AtomicOp, AtomicScope};

    #[test]
    fn gpu_vs_sys_scope_conflict_and_commutative_atomics() {
        let a0 = ActorId {
            rank: 0,
            cta: 0,
            thread: 0,
        };
        let a1 = ActorId {
            rank: 1,
            cta: 0,
            thread: 0,
        };
        assert!(!exec_scope_covers_actors(AtomicScope::Gpu, a0, a1));
        assert!(exec_scope_covers_actors(AtomicScope::Sys, a0, a1));

        // Same-address cross-rank `atom.relaxed.gpu.add` still conflicts (insufficient scope!).
        let ev_gpu_r0 = MemEvent {
            actor: a0,
            proxy: ProxyKind::Generic,
            space: MemSpace::Global,
            byte_start: 0,
            byte_end: 4,
            is_write: true,
            atomic: Some((AtomicOp::Add, AtomicScope::Gpu)),
        };
        let ev_gpu_r1 = MemEvent {
            actor: a1,
            proxy: ProxyKind::Generic,
            space: MemSpace::Global,
            byte_start: 0,
            byte_end: 4,
            is_write: true,
            atomic: Some((AtomicOp::Add, AtomicScope::Gpu)),
        };
        assert!(exec_events_conflict(ev_gpu_r0, ev_gpu_r1));

        // Upgrading both to `.sys` resolves the commutative atomic conflict.
        let ev_sys_r0 = MemEvent {
            atomic: Some((AtomicOp::Add, AtomicScope::Sys)),
            ..ev_gpu_r0
        };
        let ev_sys_r1 = MemEvent {
            atomic: Some((AtomicOp::Add, AtomicScope::Sys)),
            ..ev_gpu_r1
        };
        assert!(!exec_events_conflict(ev_sys_r0, ev_sys_r1));

        // Non-commutative atomic (`Cas`) still conflicts even under `.sys`.
        let ev_cas_r0 = MemEvent {
            atomic: Some((AtomicOp::Cas, AtomicScope::Sys)),
            ..ev_gpu_r0
        };
        let ev_cas_r1 = MemEvent {
            atomic: Some((AtomicOp::Cas, AtomicScope::Sys)),
            ..ev_gpu_r1
        };
        assert!(exec_events_conflict(ev_cas_r0, ev_cas_r1));
    }

    #[test]
    fn named_warpgroup_barrier_and_mbarrier_progress_checkers() {
        // 3 warpgroups = 384 threads: 1 TMA producer warpgroup (128) + 2 consumer warpgroups (256).
        assert!(check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128, 128],
            true
        ));
        // Under-arrival (128 != 256) or over-arrival (384 != 256) or bar_id >= 16 must fail.
        assert!(!check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128],
            true
        ));
        assert!(!check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128, 128, 128],
            true
        ));
        assert!(!check_named_barrier_partition(
            16,
            384,
            256,
            &vec![128, 128],
            true
        ));
        // Divergent non-warp-uniform participation must fail.
        assert!(!check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128, 128],
            false
        ));

        // Mbarrier progress requires initialized, fenced, matching parity, arrival, and tx_bytes.
        let good_mb = MbarrierEpoch {
            mb_id: 0,
            initialized: true,
            fenced: true,
            active_parity: 0,
            waited_parity: 0,
            expected_arrivals: 1,
            submitted_arrivals: 1,
            expected_tx_bytes: 16384,
            submitted_tx_bytes: 16384,
        };
        assert!(check_mbarrier_epoch_progress(&good_mb));
        assert!(!check_mbarrier_epoch_progress(&MbarrierEpoch {
            waited_parity: 1,
            ..good_mb
        }));
        assert!(!check_mbarrier_epoch_progress(&MbarrierEpoch {
            submitted_tx_bytes: 8192,
            ..good_mb
        }));
    }
}
