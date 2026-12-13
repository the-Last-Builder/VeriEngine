//! Deterministic Sans-IO 2-band LRU eviction, tenant quota enforcement, and cascading tier planner.

use std::collections::{BTreeMap, BTreeSet};

use crate::config::{PolicyConfig, TenantQuota};
use crate::types::{ArenaId, CacheError, ObjectKey, TenantId, TierKind};

pub(crate) const fn tier_code(tier: TierKind) -> u8 {
    match tier {
        TierKind::Gpu => 0,
        TierKind::Dram => 1,
        TierKind::Nvme => 2,
    }
}

pub(crate) type KeyTuple = (u32, u16, u8, [u8; 32]);
type OrderTuple = (u16, u8, u8, u64, u32, [u8; 32]);
type QuotaKey = (u32, u16, u8);

#[derive(Clone, Copy, Debug)]
struct LruMeta {
    band: u8,
    seq: u64,
}

/// Pure-CPU deterministic 2-band LRU and multi-tenant quota controller.
///
/// Uses `BTreeMap` exclusively for bit-identical victim selection across runs.
/// Band `0` holds cold/demoted entries (evicted first); band `1` holds hot entries.
pub(crate) struct PolicyState {
    config: PolicyConfig,
    clock: u64,
    entries: BTreeMap<KeyTuple, LruMeta>,
    order: BTreeMap<OrderTuple, ()>,
    quotas: BTreeMap<QuotaKey, TenantQuota>,
}

impl PolicyState {
    pub(crate) fn new(config: PolicyConfig) -> Self {
        Self {
            config,
            clock: 1,
            entries: BTreeMap::new(),
            order: BTreeMap::new(),
            quotas: BTreeMap::new(),
        }
    }

    pub(crate) fn config(&self) -> PolicyConfig {
        self.config
    }

    pub(crate) fn set_config(&mut self, config: PolicyConfig) {
        self.config = config;
    }

    pub(crate) fn set_tenant_quota(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        quota: TenantQuota,
    ) -> Result<(), CacheError> {
        if quota.min_guaranteed > quota.soft_limit || quota.soft_limit > quota.hard_limit {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "invalid tenant quota for tenant={} arena={} tier={tier:?}: require min_guaranteed ({}) <= soft_limit ({}) <= hard_limit ({})",
                    tenant.0, arena.0, quota.min_guaranteed, quota.soft_limit, quota.hard_limit
                ),
            });
        }
        self.quotas
            .insert((tenant.0, arena.0, tier_code(tier)), quota);
        Ok(())
    }

    pub(crate) fn tenant_quota(
        &self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
    ) -> Option<TenantQuota> {
        self.quotas
            .get(&(tenant.0, arena.0, tier_code(tier)))
            .copied()
    }

    pub(crate) fn check_hard_quota(
        &self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        current_usage: u32,
    ) -> Result<(), CacheError> {
        if let Some(quota) = self.tenant_quota(tenant, arena, tier)
            && current_usage >= quota.hard_limit
        {
            return Err(CacheError::QuotaExceeded {
                tenant,
                arena,
                tier,
            });
        }
        Ok(())
    }

    pub(crate) fn downstream_tier(&self, tier: TierKind) -> Option<TierKind> {
        match tier {
            TierKind::Gpu if self.config.demote_gpu_to_dram => Some(TierKind::Dram),
            TierKind::Dram if self.config.demote_dram_to_nvme => Some(TierKind::Nvme),
            TierKind::Gpu | TierKind::Dram | TierKind::Nvme => None,
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.clock;
        self.clock = self.clock.saturating_add(1);
        s
    }

    pub(crate) fn on_insert(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        cold_band: bool,
    ) {
        let tc = tier_code(tier);
        let k: KeyTuple = (tenant.0, arena.0, tc, key.0);
        if let Some(prev) = self.entries.remove(&k) {
            self.order
                .remove(&(arena.0, tc, prev.band, prev.seq, tenant.0, key.0));
        }
        let seq = self.next_seq();
        let band = if cold_band { 0 } else { 1 };
        self.entries.insert(k, LruMeta { band, seq });
        self.order
            .insert((arena.0, tc, band, seq, tenant.0, key.0), ());
    }

    pub(crate) fn on_touch(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
    ) {
        let tc = tier_code(tier);
        let k: KeyTuple = (tenant.0, arena.0, tc, key.0);
        if let Some(prev) = self.entries.remove(&k) {
            self.order
                .remove(&(arena.0, tc, prev.band, prev.seq, tenant.0, key.0));
            let seq = self.next_seq();
            self.entries.insert(k, LruMeta { band: 1, seq });
            self.order
                .insert((arena.0, tc, 1, seq, tenant.0, key.0), ());
        }
    }

    pub(crate) fn on_remove(
        &mut self,
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
    ) {
        let tc = tier_code(tier);
        let k: KeyTuple = (tenant.0, arena.0, tc, key.0);
        if let Some(prev) = self.entries.remove(&k) {
            self.order
                .remove(&(arena.0, tc, prev.band, prev.seq, tenant.0, key.0));
        }
    }

    /// Selects up to `limit` unpinned victim `(TenantId, ObjectKey)` pairs in deterministic 2-band
    /// LRU order, skipping keys in `pinned`, prioritizing tenants over `soft_limit`, and respecting
    /// `min_guaranteed` floors unless `tenant_filter` explicitly targets a single tenant.
    pub(crate) fn select_victims(
        &self,
        arena: ArenaId,
        tier: TierKind,
        tenant_filter: Option<TenantId>,
        tenant_usage: &BTreeMap<u32, u32>,
        pinned: &BTreeSet<(u32, [u8; 32])>,
        limit: usize,
    ) -> Vec<(TenantId, ObjectKey)> {
        if limit == 0 {
            return Vec::new();
        }
        let tc = tier_code(tier);
        let start: OrderTuple = (arena.0, tc, 0, 0, 0, [0u8; 32]);
        let end: OrderTuple = (arena.0, tc, u8::MAX, u64::MAX, u32::MAX, [u8::MAX; 32]);

        let mut remaining_usage = tenant_usage.clone();
        let mut chosen: Vec<(TenantId, ObjectKey)> = Vec::new();
        let mut chosen_set: BTreeSet<(u32, [u8; 32])> = BTreeSet::new();

        // Pass 1: evict from tenants exceeding `soft_limit` first.
        for (&(_, _, _, _, t_id, k_bytes), _) in self.order.range(start..=end) {
            if chosen.len() >= limit {
                return chosen;
            }
            if let Some(tf) = tenant_filter
                && tf.0 != t_id
            {
                continue;
            }
            if pinned.contains(&(t_id, k_bytes)) {
                continue;
            }
            let usage = remaining_usage.get(&t_id).copied().unwrap_or(0);
            let soft = self
                .quotas
                .get(&(t_id, arena.0, tc))
                .map_or(u32::MAX, |q| q.soft_limit);
            if usage > soft {
                chosen.push((TenantId(t_id), ObjectKey(k_bytes)));
                chosen_set.insert((t_id, k_bytes));
                remaining_usage.insert(t_id, usage.saturating_sub(1));
            }
        }

        // Pass 2: evict remaining entries strictly above each tenant's `min_guaranteed` floor.
        for (&(_, _, _, _, t_id, k_bytes), _) in self.order.range(start..=end) {
            if chosen.len() >= limit {
                return chosen;
            }
            if let Some(tf) = tenant_filter
                && tf.0 != t_id
            {
                continue;
            }
            if pinned.contains(&(t_id, k_bytes)) || chosen_set.contains(&(t_id, k_bytes)) {
                continue;
            }
            let usage = remaining_usage.get(&t_id).copied().unwrap_or(0);
            let floor = self
                .quotas
                .get(&(t_id, arena.0, tc))
                .map_or(0, |q| q.min_guaranteed);
            if usage > floor {
                chosen.push((TenantId(t_id), ObjectKey(k_bytes)));
                chosen_set.insert((t_id, k_bytes));
                remaining_usage.insert(t_id, usage.saturating_sub(1));
            }
        }

        // Pass 3: explicit single-tenant purge may drop below `min_guaranteed`.
        if let Some(tf) = tenant_filter {
            for (&(_, _, _, _, t_id, k_bytes), _) in self.order.range(start..=end) {
                if chosen.len() >= limit {
                    break;
                }
                if t_id != tf.0
                    || pinned.contains(&(t_id, k_bytes))
                    || chosen_set.contains(&(t_id, k_bytes))
                {
                    continue;
                }
                chosen.push((TenantId(t_id), ObjectKey(k_bytes)));
                chosen_set.insert((t_id, k_bytes));
            }
        }

        chosen
    }
}
