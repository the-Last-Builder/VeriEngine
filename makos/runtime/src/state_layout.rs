//! Shared runtime state-layout indexing, pure-CPU [`Pool`] construction, `VeriCache` session
//! configuration, and [`StepBatch`] state-table packing reused across online and offline drivers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use makos_contract::{StepBatch, pack_page_tables};
use makos_cuda::ResidentCacheConfig;
use makos_pool::{KeyNamespace, Lease, Pool, PoolConfig, StateSpec, layout_fingerprint};
use makos_step::Diagnostic;

use crate::runner::map_pool_err;

/// Pre-indexed persistent state layout derived once from `ModelPackage::state_specs()`.
#[derive(Clone, Debug)]
pub struct StateRuntimeLayout {
    pub specs: Vec<StateSpec>,
    pub paged_states: Vec<(String, u32)>,
    pub per_seq_states: Vec<String>,
    pub primary_tpp: Option<usize>,
    pub max_pages_per_seq: usize,
}

impl StateRuntimeLayout {
    /// Indexes `specs` and validates that all `Paged` states share a uniform `tokens_per_page`.
    pub fn from_specs(
        specs: Vec<StateSpec>,
        max_context_tokens: usize,
    ) -> Result<Self, Diagnostic> {
        let mut paged_states = Vec::new();
        let mut per_seq_states = Vec::new();
        let mut primary_tpp: Option<usize> = None;
        let mut max_pages_per_seq = 1usize;

        for spec in &specs {
            match spec {
                StateSpec::Paged {
                    name,
                    tokens_per_page,
                    ..
                } => {
                    let tpp = *tokens_per_page as usize;
                    if tpp == 0 {
                        return Err(Diagnostic::verify(
                            format!("state_specs.{name}.tokens_per_page"),
                            ">= 1",
                            "0",
                            "paged state tokens_per_page must be positive",
                        ));
                    }
                    if let Some(first_tpp) = primary_tpp {
                        if tpp != first_tpp {
                            return Err(Diagnostic::verify(
                                "state_specs.tokens_per_page",
                                format!("uniform tokens_per_page={first_tpp}"),
                                tpp.to_string(),
                                "all Paged states must share tokens_per_page",
                            ));
                        }
                    } else {
                        primary_tpp = Some(tpp);
                    }
                    paged_states.push((name.clone(), *tokens_per_page));
                    max_pages_per_seq = max_pages_per_seq.max(max_context_tokens.div_ceil(tpp));
                }
                StateSpec::PerSeq { name, .. } => {
                    per_seq_states.push(name.clone());
                }
                StateSpec::Fixed { .. } => {}
            }
        }

        Ok(Self {
            specs,
            paged_states,
            per_seq_states,
            primary_tpp,
            max_pages_per_seq,
        })
    }

    /// Constructs a validated pure-CPU [`Pool`] and [`KeyNamespace`] for `tenant_id`.
    pub fn build_pool(
        &self,
        kv_pool_pages: u32,
        per_seq_slots: u32,
        layout_tag: &str,
        tenant_id: &str,
    ) -> Result<(Pool, KeyNamespace), Diagnostic> {
        let pool_cfg = PoolConfig::from_specs(&self.specs, kv_pool_pages, per_seq_slots)
            .map_err(map_pool_err)?;
        let fp = layout_fingerprint(&self.specs, layout_tag).map_err(map_pool_err)?;
        let ns = KeyNamespace::new(tenant_id, fp).map_err(map_pool_err)?;
        let pool = Pool::new(pool_cfg, ns.clone()).map_err(map_pool_err)?;
        Ok((pool, ns))
    }

    /// Builds a [`ResidentCacheConfig`] (ephemeral when `dram_frames == 0`), creating the NVMe
    /// directory on demand when configured.
    pub fn build_cache_config(
        dram_frames: u32,
        nvme_dir: Option<&Path>,
        nvme_frames: u32,
    ) -> Result<ResidentCacheConfig, Diagnostic> {
        Self::build_cache_config_with_per_seq(dram_frames, None, nvme_dir, nvme_frames, None)
    }

    /// Builds a [`ResidentCacheConfig`] with optional per-sequence arena DRAM and NVMe frame
    /// overrides (ephemeral when `dram_frames == 0`).
    pub fn build_cache_config_with_per_seq(
        dram_frames: u32,
        per_seq_dram_frames: Option<u32>,
        nvme_dir: Option<&Path>,
        nvme_frames: u32,
        per_seq_nvme_frames: Option<u32>,
    ) -> Result<ResidentCacheConfig, Diagnostic> {
        if dram_frames == 0 {
            return Ok(ResidentCacheConfig::ephemeral());
        }
        let mut cfg = ResidentCacheConfig::new(dram_frames);
        if let Some(frames) = per_seq_dram_frames {
            cfg = cfg.with_per_seq_dram_frames(frames);
        }
        if let Some(dir) = nvme_dir {
            fs::create_dir_all(dir).map_err(|err| {
                Diagnostic::caller_api(
                    dir.display().to_string(),
                    "creatable NVMe cache directory",
                    err.to_string(),
                    "failed to create VeriCache NVMe directory",
                )
            })?;
            cfg = cfg.with_nvme(dir, nvme_frames);
            if let Some(frames) = per_seq_nvme_frames {
                cfg = cfg.with_per_seq_nvme_frames(frames);
            }
        }
        Ok(cfg)
    }

    /// Packs flattened page tables and per-sequence slot IDs for `leases`.
    pub fn pack_batch_states(
        &self,
        leases: &[&Lease],
    ) -> (BTreeMap<String, Vec<u32>>, BTreeMap<String, Vec<u32>>) {
        let pt_refs: Vec<&[u32]> = leases.iter().map(|l| l.page_table()).collect();
        let mut page_tables = BTreeMap::new();
        for (state_name, _) in &self.paged_states {
            page_tables.insert(
                state_name.clone(),
                pack_page_tables(&pt_refs, self.max_pages_per_seq),
            );
        }
        let mut slot_ids = BTreeMap::new();
        if !self.per_seq_states.is_empty() {
            let sids: Vec<u32> = leases.iter().filter_map(|l| l.slot_id()).collect();
            for state_name in &self.per_seq_states {
                slot_ids.insert(state_name.clone(), sids.clone());
            }
        }
        (page_tables, slot_ids)
    }

    /// Builds a single-sequence [`StepBatch`] for `chunk` starting at `start_pos`.
    pub fn build_single_prompt_batch(
        &self,
        lease: &Lease,
        chunk: &[u32],
        start_pos: usize,
    ) -> StepBatch {
        let len = chunk.len();
        let (page_tables, slot_ids) = self.pack_batch_states(&[lease]);
        StepBatch {
            tokens: chunk.to_vec(),
            positions: (start_pos..start_pos + len).map(|p| p as u32).collect(),
            token_seq_indices: vec![0; len],
            seq_lens: vec![(start_pos + len) as u32],
            query_lens: vec![len as u32],
            page_tables,
            slot_ids,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_runtime_layout_validates_uniform_tokens_per_page() {
        let valid = vec![
            StateSpec::Paged {
                name: "kv_a".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            },
            StateSpec::Paged {
                name: "kv_b".to_owned(),
                bytes_per_token: 512,
                tokens_per_page: 16,
            },
            StateSpec::PerSeq {
                name: "recurrent".to_owned(),
                bytes_per_seq: 128,
            },
        ];
        let layout = StateRuntimeLayout::from_specs(valid, 40).unwrap();
        assert_eq!(layout.primary_tpp, Some(16));
        assert_eq!(layout.max_pages_per_seq, 3);
        assert_eq!(layout.paged_states.len(), 2);
        assert_eq!(layout.per_seq_states, vec!["recurrent".to_owned()]);

        let mismatched = vec![
            StateSpec::Paged {
                name: "kv_a".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            },
            StateSpec::Paged {
                name: "kv_b".to_owned(),
                bytes_per_token: 512,
                tokens_per_page: 32,
            },
        ];
        let err = StateRuntimeLayout::from_specs(mismatched, 40).unwrap_err();
        assert_eq!(err.category, makos_step::ErrorCategory::Verify);
        assert_eq!(err.subject, "state_specs.tokens_per_page");
    }

    #[test]
    fn build_cache_config_preserves_per_seq_overrides() {
        let eph = StateRuntimeLayout::build_cache_config_with_per_seq(0, Some(8), None, 0, None)
            .expect("ephemeral");
        assert_eq!(eph.dram_frames, 2);
        assert_eq!(eph.per_seq_dram_frames, None);

        let cfg =
            StateRuntimeLayout::build_cache_config_with_per_seq(4096, Some(16), None, 0, Some(4))
                .expect("paged+per_seq");
        assert_eq!(cfg.dram_frames, 4096);
        assert_eq!(cfg.per_seq_dram_frames, Some(16));
        assert_eq!(cfg.per_seq_nvme_frames, None);
    }
}
