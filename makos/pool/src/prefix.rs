//! Deterministic compressed radix prefix index over frozen [`Checkpoint`] snapshots.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::pool::{Checkpoint, PoolError};

/// Result of a longest-prefix lookup in [`PrefixIndex`].
#[derive(Clone, Debug)]
pub struct PrefixMatch {
    /// Number of leading prompt tokens matched by `checkpoint`.
    pub matched_len: usize,
    /// Immutable frozen checkpoint covering at least `matched_len` tokens.
    pub checkpoint: Checkpoint,
}

struct CachedEntry {
    tenant_id: String,
    tokens: Vec<u32>,
    checkpoint: Checkpoint,
    last_step: u64,
}

#[derive(Default)]
struct RadixNode {
    /// Compressed edge tokens leading from parent to this node (empty for a tenant root).
    edge: Vec<u32>,
    /// Child edges indexed by their first token for deterministic ordered traversal.
    children: BTreeMap<u32, usize>,
    /// Entry whose token sequence terminates at this exact node.
    exact_entry: Option<u64>,
    /// Count of pure-paged (slotless) entries stored in this subtree (including `exact_entry`).
    paged_subtree_count: usize,
}

/// Deterministic, clock-free, tenant-isolated compressed radix prefix cache index keyed by
/// `(tenant_id, token_ids)`.
///
/// - Each tenant owns an isolated radix root inside a shared recycled node arena while
///   sharing one global LRU eviction queue across all tenants.
/// - Pure-paged checkpoints (`!checkpoint.has_slot()`) can match at any longest common
///   prefix length (`1..=checkpoint.token_len()`) within the same tenant.
/// - Checkpoints with per-sequence state (`checkpoint.has_slot()`) match ONLY at their
///   exact stored token boundary so recurrent hidden states never misalign.
/// - Evicted, merged, and emptied tenant root nodes are recycled through an internal free
///   list so arena memory remains bounded under continuous churn.
pub struct PrefixIndex {
    tenant_roots: BTreeMap<String, usize>,
    nodes: Vec<Option<RadixNode>>,
    free_nodes: Vec<usize>,
    entries: BTreeMap<u64, CachedEntry>,
    lru: BTreeSet<(u64, u64)>,
    next_entry_id: u64,
}

impl Default for PrefixIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixIndex {
    /// Creates an empty compressed radix prefix index.
    pub fn new() -> Self {
        Self {
            tenant_roots: BTreeMap::new(),
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            entries: BTreeMap::new(),
            lru: BTreeSet::new(),
            next_entry_id: 1,
        }
    }

    /// Number of cached checkpoints currently stored across all tenants.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no checkpoints are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of currently live radix nodes (including active tenant roots).
    pub fn live_node_count(&self) -> usize {
        self.nodes.len().saturating_sub(self.free_nodes.len())
    }

    /// Total arena slots currently allocated for radix nodes (live + free-list slots).
    pub fn node_arena_len(&self) -> usize {
        self.nodes.len()
    }

    /// Iterates over all cached checkpoints in deterministic entry-ID order.
    pub fn checkpoints(&self) -> impl Iterator<Item = &Checkpoint> {
        self.entries.values().map(|e| &e.checkpoint)
    }

    /// Inserts a frozen `checkpoint` indexed by `(tenant_id, tokens)` at caller-supplied
    /// `logical_step`.
    ///
    /// If an entry already exists for the exact `(tenant_id, tokens)` key, it is replaced in
    /// place without detaching the radix node.
    pub fn insert(
        &mut self,
        tenant_id: &str,
        tokens: &[u32],
        checkpoint: Checkpoint,
        logical_step: u64,
    ) -> Result<(), PoolError> {
        if tenant_id.is_empty() {
            return Err(PoolError::InvalidSpec {
                name: String::new(),
                detail: "tenant_id must not be empty in PrefixIndex".to_owned(),
            });
        }
        if tokens.is_empty() {
            return Err(PoolError::InvalidLength {
                detail: "cannot insert empty token sequence into PrefixIndex".to_owned(),
            });
        }
        if tokens.len() != checkpoint.token_len() {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "token length ({}) does not match checkpoint token_len ({})",
                    tokens.len(),
                    checkpoint.token_len()
                ),
            });
        }

        let root_idx = if let Some(&existing_root) = self.tenant_roots.get(tenant_id) {
            existing_root
        } else {
            let new_root = self.alloc_node(RadixNode::default());
            self.tenant_roots.insert(tenant_id.to_owned(), new_root);
            new_root
        };

        let entry_id = self.next_entry_id;
        self.next_entry_id = self.next_entry_id.saturating_add(1);
        let is_pure_paged = !checkpoint.has_slot();

        let mut cur = root_idx;
        let mut offset = 0usize;
        let mut path = vec![root_idx];

        while offset < tokens.len() {
            let first = tokens[offset];
            let child_opt = self.node(cur).and_then(|n| n.children.get(&first).copied());

            let Some(child_idx) = child_opt else {
                let leaf_idx = self.alloc_node(RadixNode {
                    edge: tokens[offset..].to_vec(),
                    children: BTreeMap::new(),
                    exact_entry: Some(entry_id),
                    paged_subtree_count: usize::from(is_pure_paged),
                });
                if let Some(parent) = self.node_mut(cur) {
                    parent.children.insert(first, leaf_idx);
                }
                if is_pure_paged {
                    self.adjust_paged_counts(&path, 1);
                }
                break;
            };

            let (edge_len, common) = match self.node(child_idx) {
                Some(child) => (
                    child.edge.len(),
                    longest_common_prefix(&tokens[offset..], &child.edge),
                ),
                None => break,
            };

            if common == edge_len {
                offset += common;
                cur = child_idx;
                path.push(cur);

                if offset == tokens.len() {
                    let old_id = self.node(cur).and_then(|n| n.exact_entry);
                    let old_is_pure_paged = old_id.and_then(|oid| {
                        let old = self.entries.remove(&oid)?;
                        self.lru.remove(&(old.last_step, oid));
                        Some(!old.checkpoint.has_slot())
                    });
                    if let Some(node) = self.node_mut(cur) {
                        node.exact_entry = Some(entry_id);
                    }
                    match (old_is_pure_paged, is_pure_paged) {
                        (None | Some(false), true) => self.adjust_paged_counts(&path, 1),
                        (Some(true), false) => self.adjust_paged_counts(&path, -1),
                        _ => {}
                    }
                    break;
                }
                continue;
            }

            // Split `child_idx` at `common` so the shared edge prefix becomes an internal node.
            let (prefix_edge, suffix_first, child_paged_count) = match self.node_mut(child_idx) {
                Some(child) => {
                    let suffix = child.edge.split_off(common);
                    let prefix = std::mem::replace(&mut child.edge, suffix);
                    let suf_first = child.edge[0];
                    (prefix, suf_first, child.paged_subtree_count)
                }
                None => break,
            };

            let mut split_children = BTreeMap::new();
            split_children.insert(suffix_first, child_idx);
            let split_idx = self.alloc_node(RadixNode {
                edge: prefix_edge,
                children: split_children,
                exact_entry: None,
                paged_subtree_count: child_paged_count,
            });
            if let Some(parent) = self.node_mut(cur) {
                parent.children.insert(first, split_idx);
            }
            path.push(split_idx);
            offset += common;

            if offset == tokens.len() {
                if let Some(split_node) = self.node_mut(split_idx) {
                    split_node.exact_entry = Some(entry_id);
                }
                if is_pure_paged {
                    self.adjust_paged_counts(&path, 1);
                }
            } else {
                let rem_first = tokens[offset];
                let leaf_idx = self.alloc_node(RadixNode {
                    edge: tokens[offset..].to_vec(),
                    children: BTreeMap::new(),
                    exact_entry: Some(entry_id),
                    paged_subtree_count: usize::from(is_pure_paged),
                });
                if let Some(split_node) = self.node_mut(split_idx) {
                    split_node.children.insert(rem_first, leaf_idx);
                }
                if is_pure_paged {
                    self.adjust_paged_counts(&path, 1);
                }
            }
            break;
        }

        self.entries.insert(
            entry_id,
            CachedEntry {
                tenant_id: tenant_id.to_owned(),
                tokens: tokens.to_vec(),
                checkpoint,
                last_step: logical_step,
            },
        );
        self.lru.insert((logical_step, entry_id));
        Ok(())
    }

    /// Finds the longest valid cached prefix for `(tenant_id, tokens)` and refreshes its LRU
    /// timestamp. Never matches prefixes stored under another tenant.
    pub fn match_longest(
        &mut self,
        tenant_id: &str,
        tokens: &[u32],
        logical_step: u64,
    ) -> Option<PrefixMatch> {
        if tenant_id.is_empty() || tokens.is_empty() || self.entries.is_empty() {
            return None;
        }
        let root_idx = *self.tenant_roots.get(tenant_id)?;

        let mut cur = root_idx;
        let mut offset = 0usize;
        let mut best_exact: Option<(usize, u64)> = None;
        let mut best_paged: Option<(usize, usize)> = None;

        while offset < tokens.len() {
            let first = tokens[offset];
            let Some(&child_idx) = self.node(cur).and_then(|n| n.children.get(&first)) else {
                break;
            };
            let Some(child) = self.node(child_idx) else {
                break;
            };

            let common = longest_common_prefix(&tokens[offset..], &child.edge);
            if common == 0 {
                break;
            }
            let matched = offset + common;

            if common < child.edge.len() {
                if child.paged_subtree_count > 0 {
                    best_paged = Some((matched, child_idx));
                }
                break;
            }

            if let Some(exact_id) = child.exact_entry {
                best_exact = Some((matched, exact_id));
            } else if child.paged_subtree_count > 0 {
                best_paged = Some((matched, child_idx));
            }

            cur = child_idx;
            offset = matched;
        }

        let (matched_len, entry_id) = match (best_exact, best_paged) {
            (Some((e_len, _e_id)), Some((p_len, p_node))) if p_len > e_len => {
                (p_len, self.first_pure_paged_in_subtree(p_node)?)
            }
            (Some((e_len, e_id)), _) => (e_len, e_id),
            (None, Some((p_len, p_node))) => (p_len, self.first_pure_paged_in_subtree(p_node)?),
            (None, None) => return None,
        };

        let checkpoint = {
            let entry = self.entries.get_mut(&entry_id)?;
            self.lru.remove(&(entry.last_step, entry_id));
            entry.last_step = logical_step;
            self.lru.insert((logical_step, entry_id));
            entry.checkpoint.clone()
        };
        Some(PrefixMatch {
            matched_len,
            checkpoint,
        })
    }

    /// Evicts and returns the least-recently-used cached [`Checkpoint`].
    pub fn evict_lru(&mut self) -> Option<Checkpoint> {
        let (_, entry_id) = self.lru.pop_first()?;
        self.remove_entry_by_id(entry_id)
    }

    /// Drops all cached checkpoints and resets all tenant roots and the node arena.
    pub fn clear(&mut self) {
        self.tenant_roots.clear();
        self.entries.clear();
        self.lru.clear();
        self.free_nodes.clear();
        self.nodes.clear();
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(idx) = self.free_nodes.pop() {
            self.nodes[idx] = Some(node);
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(Some(node));
            idx
        }
    }

    fn free_node(&mut self, idx: usize) {
        if idx < self.nodes.len() && self.nodes[idx].take().is_some() {
            self.free_nodes.push(idx);
        }
    }

    fn node(&self, idx: usize) -> Option<&RadixNode> {
        self.nodes.get(idx).and_then(Option::as_ref)
    }

    fn node_mut(&mut self, idx: usize) -> Option<&mut RadixNode> {
        self.nodes.get_mut(idx).and_then(Option::as_mut)
    }

    fn adjust_paged_counts(&mut self, path: &[usize], delta: isize) {
        for &idx in path {
            if let Some(node) = self.node_mut(idx) {
                if delta >= 0 {
                    node.paged_subtree_count =
                        node.paged_subtree_count.saturating_add(delta as usize);
                } else {
                    node.paged_subtree_count = node
                        .paged_subtree_count
                        .saturating_sub(delta.unsigned_abs());
                }
            }
        }
    }

    fn first_pure_paged_in_subtree(&self, start_idx: usize) -> Option<u64> {
        let mut cur = start_idx;
        loop {
            let node = self.node(cur)?;
            if let Some(eid) = node.exact_entry
                && self
                    .entries
                    .get(&eid)
                    .is_some_and(|e| !e.checkpoint.has_slot())
            {
                return Some(eid);
            }
            let next = node
                .children
                .values()
                .copied()
                .find(|&cid| self.node(cid).is_some_and(|c| c.paged_subtree_count > 0))?;
            cur = next;
        }
    }

    fn remove_entry_by_id(&mut self, entry_id: u64) -> Option<Checkpoint> {
        let entry = self.entries.remove(&entry_id)?;
        self.lru.remove(&(entry.last_step, entry_id));

        let Some(&root_idx) = self.tenant_roots.get(&entry.tenant_id) else {
            return Some(entry.checkpoint);
        };
        let is_pure_paged = !entry.checkpoint.has_slot();
        let mut cur = root_idx;
        let mut offset = 0usize;
        let mut path = vec![root_idx];

        while offset < entry.tokens.len() {
            let first = entry.tokens[offset];
            let Some(&child_idx) = self.node(cur).and_then(|n| n.children.get(&first)) else {
                return Some(entry.checkpoint);
            };
            let Some(child) = self.node(child_idx) else {
                return Some(entry.checkpoint);
            };
            let edge_len = child.edge.len();
            if offset + edge_len > entry.tokens.len()
                || entry.tokens[offset..offset + edge_len] != child.edge[..]
            {
                return Some(entry.checkpoint);
            }
            offset += edge_len;
            cur = child_idx;
            path.push(cur);
        }

        if let Some(leaf) = self.node_mut(cur)
            && leaf.exact_entry == Some(entry_id)
        {
            leaf.exact_entry = None;
        }
        if is_pure_paged {
            self.adjust_paged_counts(&path, -1);
        }

        // Prune empty leaves and re-compress single-child internal nodes from leaf upward.
        for pos in (1..path.len()).rev() {
            let idx = path[pos];
            let parent_idx = path[pos - 1];
            let (edge_first, exact_is_none, child_count, sole_child) = match self.node(idx) {
                Some(n) => (
                    n.edge.first().copied(),
                    n.exact_entry.is_none(),
                    n.children.len(),
                    n.children.values().next().copied(),
                ),
                None => continue,
            };
            let Some(first_tok) = edge_first else {
                continue;
            };

            if exact_is_none && child_count == 0 {
                if let Some(parent) = self.node_mut(parent_idx) {
                    parent.children.remove(&first_tok);
                }
                self.free_node(idx);
            } else if exact_is_none
                && child_count == 1
                && let Some(sole_child_idx) = sole_child
            {
                let mut merged_edge = self
                    .node_mut(idx)
                    .map(|n| std::mem::take(&mut n.edge))
                    .unwrap_or_default();
                if let Some(child_node) = self.node_mut(sole_child_idx) {
                    merged_edge.extend_from_slice(&child_node.edge);
                    child_node.edge = merged_edge;
                }
                if let Some(parent) = self.node_mut(parent_idx) {
                    parent.children.insert(first_tok, sole_child_idx);
                }
                self.free_node(idx);
            } else {
                break;
            }
        }

        // Recycle an emptied tenant root so arena memory remains bounded across tenant churn.
        let root_empty = self
            .node(root_idx)
            .is_some_and(|r| r.exact_entry.is_none() && r.children.is_empty());
        if root_empty {
            self.tenant_roots.remove(&entry.tenant_id);
            self.free_node(root_idx);
        }

        Some(entry.checkpoint)
    }
}

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use vericache::{
        CpuOnlyRuntime, DefaultPolicy, NoTransport, PageLedger, StorageConfig, VeriCache,
    };

    use super::*;
    use crate::keys::{KeyNamespace, layout_fingerprint};
    use crate::pool::{Pool, PoolConfig};
    use crate::spec::StateSpec;

    fn with_cpu_ledger<F>(total_pages: u32, f: F)
    where
        F: FnOnce(&mut dyn PageLedger),
    {
        let cfg = StorageConfig::new(0, 4096, total_pages).with_version_quota(1 << 20);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                f(cache);
                Ok(())
            },
        )
        .expect("CPU VeriCache session");
    }

    fn test_ns(tag: &str) -> KeyNamespace {
        let specs = vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        }];
        let fp = layout_fingerprint(&specs, tag).unwrap();
        KeyNamespace::new("tenant-prefix", fp).unwrap()
    }

    #[test]
    fn paged_prefix_allows_truncation_and_lru_eviction() {
        with_cpu_ledger(16, |ledger| {
            let cfg = PoolConfig::new(16, 4, 0, false).unwrap();
            let pool = Pool::new(cfg, test_ns("paged-lru")).unwrap();
            let mut idx = PrefixIndex::new();

            let (mut l1, _) = pool.lease(ledger, 8).unwrap();
            l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
            let c1 = pool.retire(ledger, l1, 6, None).unwrap();
            idx.insert("t0", &[10, 20, 30, 40, 50, 60], c1, 1).unwrap();

            let (mut l2, _) = pool.lease(ledger, 8).unwrap();
            l2.advance_filled_tokens(&[1, 2, 3, 4]).unwrap();
            let c2 = pool.retire(ledger, l2, 4, None).unwrap();
            idx.insert("t0", &[1, 2, 3, 4], c2, 2).unwrap();

            // Partial match on pure-paged entry returns longest common prefix (length 4)
            // and promotes entry 1 to MRU at step 3.
            let m = idx.match_longest("t0", &[10, 20, 30, 40, 99], 3).unwrap();
            assert_eq!(m.matched_len, 4);

            // LRU eviction removes entry 2 (last accessed at step 2) before entry 1 (step 3).
            let evicted = idx.evict_lru().unwrap();
            assert_eq!(evicted.token_len(), 4);
            assert!(idx.match_longest("t0", &[1, 2, 3, 4], 4).is_none());
            assert!(idx.match_longest("t0", &[10, 20, 30, 40], 4).is_some());
        });
    }

    #[test]
    fn per_seq_prefix_only_matches_exact_boundaries() {
        with_cpu_ledger(16, |ledger| {
            let cfg = PoolConfig::new(16, 4, 4, true).unwrap();
            let pool = Pool::new(cfg, test_ns("per-seq")).unwrap();
            let mut idx = PrefixIndex::new();

            let (mut l1, _) = pool.lease(ledger, 8).unwrap();
            l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
            let c1 = pool.retire(ledger, l1, 6, None).unwrap();
            idx.insert("t0", &[10, 20, 30, 40, 50, 60], c1, 1).unwrap();

            assert!(idx.match_longest("t0", &[10, 20, 30, 40], 2).is_none());
            assert!(
                idx.match_longest("t0", &[10, 20, 30, 40, 99, 99], 2)
                    .is_none()
            );
            let m = idx
                .match_longest("t0", &[10, 20, 30, 40, 50, 60, 70, 80], 2)
                .unwrap();
            assert_eq!(m.matched_len, 6);
            assert!(m.checkpoint.has_slot());
        });
    }

    #[test]
    fn overwrite_existing_key_remains_searchable_and_reclaims_old_pages() {
        with_cpu_ledger(8, |ledger| {
            let cfg = PoolConfig::new(8, 4, 0, false).unwrap();
            let pool = Pool::new(cfg, test_ns("overwrite")).unwrap();
            let mut idx = PrefixIndex::new();

            let (mut l1, _) = pool.lease(ledger, 8).unwrap();
            l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
            let c1 = pool.retire(ledger, l1, 6, None).unwrap();
            let c1_pages = c1.page_ids();
            idx.insert("t0", &[10, 20, 30, 40, 50, 60], c1, 1).unwrap();
            assert_eq!(idx.len(), 1);
            assert_eq!(pool.stats(ledger).free_pages, 6);

            // Overwriting with identical tokens deduplicates onto the canonical VeriCache pages!
            let (mut l2, _) = pool.lease(ledger, 8).unwrap();
            l2.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
            let c2 = pool.retire(ledger, l2, 6, None).unwrap();
            let c2_pages = c2.page_ids();
            assert_eq!(c1_pages, c2_pages);
            idx.insert("t0", &[10, 20, 30, 40, 50, 60], c2, 2).unwrap();
            let _ = pool.poll(ledger).unwrap();

            assert_eq!(idx.len(), 1);
            assert_eq!(pool.stats(ledger).free_pages, 6);
            let m = idx
                .match_longest("t0", &[10, 20, 30, 40, 50, 60], 3)
                .unwrap();
            assert_eq!(m.matched_len, 6);
            assert_eq!(m.checkpoint.page_ids(), c2_pages);

            let m_part = idx.match_longest("t0", &[10, 20, 30, 99], 4).unwrap();
            assert_eq!(m_part.matched_len, 3);
            assert_eq!(m_part.checkpoint.page_ids(), c2_pages);

            drop(m);
            drop(m_part);
            idx.clear();
            let _ = pool.poll(ledger).unwrap();
            let _ = ledger.evict_cold(8).unwrap();
            assert_eq!(pool.stats(ledger).free_pages, 8);
        });
    }

    #[test]
    fn radix_compression_and_node_recycling_keep_arena_bounded() {
        let long_tokens: Vec<u32> = (1..=4096).collect();
        with_cpu_ledger(1024, |ledger_long| {
            let cfg_long = PoolConfig::new(1024, 4, 0, false).unwrap();
            let pool_long = Pool::new(cfg_long, test_ns("long")).unwrap();
            let mut idx = PrefixIndex::new();
            let (mut ll, _) = pool_long.lease(ledger_long, 4096).unwrap();
            ll.advance_filled_tokens(&long_tokens).unwrap();
            let cl = pool_long.retire(ledger_long, ll, 4096, None).unwrap();
            idx.insert("t0", &long_tokens, cl, 1).unwrap();
            assert_eq!(idx.live_node_count(), 2);
            let m = idx.match_longest("t0", &long_tokens[..1000], 2).unwrap();
            assert_eq!(m.matched_len, 1000);
            drop(m);
            assert!(idx.evict_lru().is_some());
            assert_eq!(idx.live_node_count(), 0);
        });

        with_cpu_ledger(32, |ledger| {
            let cfg = PoolConfig::new(32, 4, 0, false).unwrap();
            let pool = Pool::new(cfg, test_ns("churn")).unwrap();
            let mut idx = PrefixIndex::new();

            for step in 1..=500u64 {
                let base = (step as u32) * 10;
                let toks = [base, base + 1, base + 2, base + 3];
                let (mut l, _) = pool.lease(ledger, 4).unwrap();
                l.advance_filled_tokens(&toks).unwrap();
                let c = pool.retire(ledger, l, 4, None).unwrap();
                let tenant = format!("tenant-{step}");
                idx.insert(&tenant, &toks, c, step).unwrap();
                assert!(idx.match_longest(&tenant, &toks, step).is_some());
                assert!(idx.evict_lru().is_some());
                let _ = pool.poll(ledger).unwrap();
            }
            assert_eq!(idx.live_node_count(), 0);
            assert!(
                idx.node_arena_len() <= 4,
                "radix arena leaked nodes across churn: {}",
                idx.node_arena_len()
            );
            let _ = ledger.evict_cold(32).unwrap();
            assert_eq!(pool.stats(ledger).free_pages, 32);
        });
    }

    #[test]
    fn tenant_isolation_and_randomized_differential_oracle() {
        with_cpu_ledger(256, |ledger| {
            let pool_paged =
                Pool::new(PoolConfig::new(256, 4, 0, false).unwrap(), test_ns("iso")).unwrap();
            let mut idx = PrefixIndex::new();
            assert!(
                idx.insert(
                    "",
                    &[1, 2],
                    {
                        let (mut l, _) = pool_paged.lease(ledger, 4).unwrap();
                        l.advance_filled_tokens(&[1, 2]).unwrap();
                        pool_paged.retire(ledger, l, 2, None).unwrap()
                    },
                    1
                )
                .is_err()
            );

            let (mut l_a, _) = pool_paged.lease(ledger, 4).unwrap();
            l_a.advance_filled_tokens(&[1, 2, 3, 4]).unwrap();
            let c_a = pool_paged.retire(ledger, l_a, 4, None).unwrap();
            idx.insert("tenant-a", &[1, 2, 3, 4], c_a, 1).unwrap();
            assert!(idx.match_longest("tenant-b", &[1, 2, 3, 4], 2).is_none());
            assert_eq!(
                idx.match_longest("tenant-a", &[1, 2, 3, 4], 2)
                    .unwrap()
                    .matched_len,
                4
            );
            idx.clear();
        });

        for has_per_seq in [false, true] {
            with_cpu_ledger(512, |ledger| {
                let pool = Pool::new(
                    PoolConfig::new(512, 4, if has_per_seq { 256 } else { 0 }, has_per_seq)
                        .unwrap(),
                    test_ns(if has_per_seq { "diff-rec" } else { "diff-kv" }),
                )
                .unwrap();
                let mut radix = PrefixIndex::new();
                let mut oracle: BTreeMap<(String, Vec<u32>), (Checkpoint, u64, u64)> =
                    BTreeMap::new();
                let mut rng = fastrand::Rng::with_seed(if has_per_seq {
                    0xCAFE_0002
                } else {
                    0xCAFE_0001
                });
                let tenants = ["t1", "t2", "t3"];
                let mut seq_num = 1u64;

                for step in 1..=600u64 {
                    let tenant = tenants[rng.usize(0..tenants.len())];
                    let action = rng.u8(0..10);
                    match action {
                        0..=4 => {
                            let len = rng.usize(1..=6);
                            let tokens: Vec<u32> = (0..len).map(|_| rng.u32(1..=3)).collect();
                            if let Ok((mut l, _)) = pool.lease(ledger, len) {
                                l.advance_filled_tokens(&tokens).unwrap();
                                let ckpt = pool.retire(ledger, l, len, None).unwrap();
                                radix.insert(tenant, &tokens, ckpt.clone(), step).unwrap();
                                oracle.insert((tenant.to_owned(), tokens), (ckpt, step, seq_num));
                                seq_num += 1;
                            }
                        }
                        5..=7 => {
                            let len = rng.usize(1..=7);
                            let query: Vec<u32> = (0..len).map(|_| rng.u32(1..=3)).collect();
                            let expected_len = oracle
                                .iter()
                                .filter(|((t, _), _)| t == tenant)
                                .filter_map(|((_, k), _)| {
                                    let lcp = longest_common_prefix(&query, k);
                                    if lcp == 0 {
                                        None
                                    } else if has_per_seq {
                                        (lcp == k.len()).then_some(lcp)
                                    } else {
                                        Some(lcp)
                                    }
                                })
                                .max();
                            let got = radix.match_longest(tenant, &query, step);
                            assert_eq!(
                                got.as_ref().map(|m| m.matched_len),
                                expected_len,
                                "radix match diverged from oracle at step {step} (has_per_seq={has_per_seq})"
                            );
                            if let Some(ref m) = got
                                && let Some((_, val)) =
                                    oracle.iter_mut().find(|((t, k), (c, _, _))| {
                                        t == tenant
                                            && k.len() >= m.matched_len
                                            && k[..m.matched_len] == query[..m.matched_len]
                                            && c.page_ids() == m.checkpoint.page_ids()
                                            && c.slot_id() == m.checkpoint.slot_id()
                                    })
                            {
                                val.1 = step;
                            }
                        }
                        _ => {
                            let evicted = radix.evict_lru();
                            if let Some(lru_key) = oracle
                                .iter()
                                .min_by_key(|(_, (_, s, id))| (*s, *id))
                                .map(|(k, _)| k.clone())
                            {
                                assert!(evicted.is_some());
                                oracle.remove(&lru_key);
                            } else {
                                assert!(evicted.is_none());
                            }
                            drop(evicted);
                            let _ = pool.poll(ledger).unwrap();
                        }
                    }
                    assert_eq!(radix.len(), oracle.len());
                }
                radix.clear();
                oracle.clear();
                let _ = pool.poll(ledger).unwrap();
                let _ = ledger.evict_cold(512).unwrap();
                assert_eq!(radix.live_node_count(), 0);
                assert_eq!(pool.stats(ledger).free_pages, 512);
            });
        }
    }
}
