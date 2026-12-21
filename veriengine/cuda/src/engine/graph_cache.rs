//! Per-engine LRU of graph executables, shared across all program/shape buckets.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;

use veriengine_step::{LaunchAction, StepGraphIr};

use crate::error::CudaError;

pub(super) fn graph_limit() -> Result<usize, CudaError> {
    parse_limit(std::env::var_os("VERIENGINE_MAX_CUDA_GRAPHS"))
}

fn parse_limit(raw: Option<OsString>) -> Result<usize, CudaError> {
    let Some(raw) = raw else { return Ok(32) };
    raw.to_str().and_then(|s| s.parse().ok()).ok_or_else(|| {
        CudaError::caller_api(
            "VERIENGINE_MAX_CUDA_GRAPHS",
            "non-negative integer (0 = unbounded)",
            raw.to_string_lossy(),
            "invalid CUDA Graph cache limit",
        )
    })
}

struct Entry<T> {
    exec: Option<T>,
    cupti_attributed: bool,
    last_use: u64,
    // Re-recording the slot can only move its completion fence later on lane 0.
    event_slot: usize,
}

pub(super) struct GraphCache<T> {
    programs: Vec<BTreeMap<Vec<u64>, Entry<T>>>,
    limit: usize,
    lockstep: BTreeSet<usize>,
    clock: u64,
}

impl<T> GraphCache<T> {
    pub(super) fn new(graph: &StepGraphIr, limit: usize) -> Self {
        let mut lockstep = BTreeSet::new();
        for (index, program) in graph.programs.iter().enumerate() {
            let launches = program
                .calls
                .iter()
                .flat_map(|call| &graph.ops[call.op.index()].launches);
            for launch in launches {
                let group = match launch.action {
                    LaunchAction::Collective { group, .. }
                    | LaunchAction::Send { group, .. }
                    | LaunchAction::Recv { group, .. } => group,
                    _ => continue,
                };
                if graph.groups[group.index()].size > 1 {
                    lockstep.insert(index);
                    break;
                }
            }
        }
        Self {
            programs: graph.programs.iter().map(|_| BTreeMap::new()).collect(),
            limit,
            lockstep,
            clock: 0,
        }
    }

    pub(super) fn reset(&mut self, graph: &StepGraphIr) {
        *self = Self::new(graph, self.limit);
    }

    pub(super) fn len(&self) -> usize {
        self.programs
            .iter()
            .flat_map(BTreeMap::values)
            .filter(|entry| entry.exec.is_some())
            .count()
    }

    fn preserve_lru(&self) -> bool {
        self.limit != 0 && !self.lockstep.is_empty()
    }

    pub(super) fn get(
        &mut self,
        program: usize,
        shape: &[u64],
        tracing: bool,
        event_slot: usize,
    ) -> Option<&T> {
        let entry = self.programs[program].get_mut(shape)?;
        if tracing && !entry.cupti_attributed {
            return None;
        }
        let exec = entry.exec.as_ref()?;
        self.clock = self.clock.saturating_add(1);
        entry.last_use = self.clock;
        entry.event_slot = event_slot;
        Some(exec)
    }

    /// Never use rank-local event timing to select a victim: NCCL ranks must make
    /// identical LRU decisions. CUDA defers freeing an in-flight graph until completion.
    pub(super) fn make_room(&mut self, program: usize, shape: &[u64]) {
        // A CUPTI recapture replaces exactly this bucket, not an unrelated LRU entry.
        if self.programs[program].remove(shape).is_some() || self.limit == 0 {
            return;
        }
        if self.programs.iter().map(BTreeMap::len).sum::<usize>() < self.limit {
            return;
        }
        let oldest = self
            .programs
            .iter()
            .enumerate()
            .flat_map(|(index, buckets)| {
                buckets
                    .iter()
                    .map(move |(key, entry)| (entry.last_use, index, key))
            })
            .min_by_key(|&(stamp, _, _)| stamp);
        if let Some((_, index, key)) = oldest {
            let key = key.clone();
            self.programs[index].remove(&key);
        }
    }

    /// `None` is exclusively an instantiation OOM. Retry the same capture once if any
    /// completed executables could be reclaimed, otherwise let the caller execute eagerly.
    pub(super) fn instantiate(
        &mut self,
        program: usize,
        mut instantiate: impl FnMut() -> Result<Option<T>, CudaError>,
        mut idle: impl FnMut(usize) -> Result<bool, CudaError>,
    ) -> Result<Option<T>, CudaError> {
        if let Some(exec) = instantiate()? {
            return Ok(Some(exec));
        }
        // NCCL capture and replay are collective. A local retry/eviction or eager fallback
        // could diverge from the peer ranks and deadlock the next collective.
        if self.lockstep.contains(&program) {
            return Err(CudaError::cuda_driver(
                "cuGraphInstantiateWithFlags",
                "CUDA_SUCCESS (0)",
                "CUDA_ERROR_OUT_OF_MEMORY (2)",
                "cannot recover locally from multi-rank NCCL graph OOM; increase the VRAM reserve or enable eager execution on all ranks",
            ));
        }
        let preserve_lru = self.preserve_lru();
        let mut evicted = 0;
        for (index, buckets) in self.programs.iter_mut().enumerate() {
            if self.lockstep.contains(&index) {
                continue;
            }
            for entry in buckets.values_mut() {
                if entry.exec.is_some() && idle(entry.event_slot)? {
                    entry.exec = None;
                    evicted += 1;
                }
            }
            // Keep only bounded shape metadata on mixed engines so a local OOM cannot
            // change which NCCL graph is evicted on a later capacity miss.
            if !preserve_lru {
                buckets.retain(|_, entry| entry.exec.is_some());
            }
        }
        if evicted == 0 {
            return Ok(None);
        }
        eprintln!(
            "[veriengine-cuda] warning: cuGraphInstantiateWithFlags: CUDA_ERROR_OUT_OF_MEMORY; evicted {evicted} inactive graphs, retrying once"
        );
        instantiate()
    }

    pub(super) fn insert(
        &mut self,
        program: usize,
        shape: Vec<u64>,
        exec: Option<T>,
        cupti_attributed: bool,
        event_slot: usize,
    ) {
        if exec.is_none() && !self.preserve_lru() {
            return;
        }
        self.clock = self.clock.saturating_add(1);
        self.programs[program].insert(
            shape,
            Entry {
                exec,
                cupti_attributed,
                last_use: self.clock,
                event_slot,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veriengine_step::{ParamIdx, ResourceSlice, StepBuilder, graph_ir};

    fn cache(limit: usize) -> GraphCache<u64> {
        let mut builder = StepBuilder::new();
        builder.step_program("a", true, |_| {});
        builder.step_program("b", true, |_| {});
        GraphCache::new(graph_ir(&builder.build()), limit)
    }

    #[test]
    fn multi_rank_nccl_oom_never_diverges_or_evicts_peer_graphs() {
        let mut builder = StepBuilder::new();
        let group = builder.group("g", 2);
        let send = builder.op("transfer", |op| {
            op.send(group, 1, ResourceSlice::param(ParamIdx(0)), 1u64);
        });
        builder.step_program("a", true, |p| {
            p.call(send, |_| {});
        });
        builder.step_program("b", true, |_| {});
        let mut cache = GraphCache::new(graph_ir(&builder.build()), 3);
        cache.insert(0, vec![1], Some(1), false, 0);
        cache.insert(1, vec![1], Some(2), false, 1);
        let mut attempts = [None].into_iter();
        let err = cache
            .instantiate(0, || Ok(attempts.next().unwrap()), |_| Ok(true))
            .unwrap_err();
        assert_eq!(err.category, veriengine_step::ErrorCategory::CudaDriver);
        assert_eq!(err.subject, "cuGraphInstantiateWithFlags");
        assert!(err.actual.contains("CUDA_ERROR_OUT_OF_MEMORY"));
        assert_eq!(cache.len(), 2);
        // A local program can still recover without disturbing collective replay or LRU.
        let fallback = cache.instantiate(1, || Ok(None), |_| Ok(true)).unwrap();
        assert_eq!(fallback, None);
        cache.insert(1, vec![2], fallback, false, 2);
        assert_eq!(cache.len(), 1);
        cache.make_room(1, &[3]);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn graph_limit_defaults_and_rejects_malformed_values() {
        assert_eq!(parse_limit(None).unwrap(), 32);
        assert_eq!(parse_limit(Some("0".into())).unwrap(), 0);
        for value in ["", "-1", "1.5", "many", "18446744073709551616"] {
            let err = parse_limit(Some(value.into())).unwrap_err();
            assert_eq!(err.category, veriengine_step::ErrorCategory::CallerApi);
            assert_eq!(err.subject, "VERIENGINE_MAX_CUDA_GRAPHS");
        }
    }

    #[test]
    fn lru_is_global_and_hits_refresh_recency_without_replacing_other_shapes() {
        let mut cache = cache(2);
        cache.insert(0, vec![1], Some(11), false, 0);
        cache.insert(1, vec![1], Some(21), false, 1);
        assert_eq!(cache.get(0, &[1], false, 2), Some(&11));
        cache.make_room(0, &[2]);
        assert_eq!(cache.len(), 1);
        cache.insert(0, vec![2], Some(12), false, 3);
        assert_eq!(cache.get(1, &[1], false, 4), None);
        assert_eq!(cache.get(0, &[1], true, 4), None);
        cache.make_room(0, &[1]);
        cache.insert(0, vec![1], Some(13), true, 4);
        assert_eq!(cache.get(0, &[1], true, 5), Some(&13));
        assert_eq!(cache.get(0, &[2], false, 6), Some(&12));
        cache.reset(graph_ir(&StepBuilder::new().build()));
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn cap_zero_is_unbounded() {
        let mut unlimited = cache(0);
        for i in 0..64 {
            unlimited.make_room(0, &[i]);
            unlimited.insert(0, vec![i], Some(i), false, 0);
        }
        assert_eq!(unlimited.len(), 64);
    }

    #[test]
    fn instantiate_retries_only_after_reclaiming_inactive_graphs() {
        for retry in [Some(3), None] {
            let mut cache = cache(32);
            cache.insert(0, vec![], Some(1), false, 0);
            cache.insert(1, vec![], Some(2), false, 1);
            let mut attempts = [None, retry].into_iter();
            let result = cache
                .instantiate(0, || Ok(attempts.next().unwrap()), |slot| Ok(slot == 0))
                .unwrap();
            assert_eq!(result, retry);
            assert_eq!(attempts.len(), 0);
            assert_eq!(cache.len(), 1);
            assert_eq!(cache.get(1, &[], false, 2), Some(&2));
            let mut calls = 0;
            assert_eq!(
                cache
                    .instantiate(
                        0,
                        || {
                            calls += 1;
                            Ok(None)
                        },
                        |_| Ok(false)
                    )
                    .unwrap(),
                None
            );
            assert_eq!(calls, 1);
            let err = cache
                .instantiate(
                    0,
                    || {
                        Err(CudaError::cuda_driver(
                            "driver",
                            "success",
                            "failure",
                            "unrelated",
                        ))
                    },
                    |_| Ok(true),
                )
                .unwrap_err();
            assert_eq!(err.subject, "driver");
            assert_eq!(cache.len(), 1);
        }
    }
}
