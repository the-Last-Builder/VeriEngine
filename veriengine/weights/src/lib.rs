#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Pure-CPU checkpoint weight binding DSL (`WeightBind`, `WeightBindings`), rank-sharding
//! planner, and zero-`mmap` multi-threaded `pread` `.safetensors` I/O.

mod bind;
mod safetensors;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use veriengine_step::{
    BufferKind, DType, Diagnostic, GroupDecl, StepGraph, VerifiedStepGraph, VerifyErrors,
    WeightOrigin, graph_ir,
};

pub use bind::{
    CopySegment, ResolvedWeightPlan, materialize_plan_to_host, read_disjoint_ops_to_host,
    resolve_weight_bind,
};
pub use safetensors::{SafetensorsDir, write_safetensors};
pub use veriengine_step::sha256_hex;

/// Declarative checkpoint weight binding syntax supporting both single-GPU and multi-GPU loaders.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightBind {
    /// Direct binding of one checkpoint tensor.
    Tensor { source_name: String },
    /// Composable N-D slice of a child binding along `axis` across topology `group`.
    Shard {
        source: Box<WeightBind>,
        group: String,
        axis: u32,
    },
    /// Concatenate multiple tensors along `axis`.
    Concat { sources: Vec<WeightBind>, axis: u32 },
    /// Interleave multiple tensors in fixed `group_size` blocks.
    Interleave {
        sources: Vec<WeightBind>,
        group_size: u32,
    },
    /// Select a distinct tensor binding for each rank in topology `group`.
    ByGroup {
        group: String,
        per_rank: Vec<WeightBind>,
    },
}

impl WeightBind {
    /// Direct unsharded binding of a single checkpoint tensor.
    #[must_use]
    pub fn tensor(source_name: impl Into<String>) -> Self {
        Self::Tensor {
            source_name: source_name.into(),
        }
    }

    /// Composes an N-D shard along `axis` across topology `group` over `self`.
    #[must_use]
    pub fn shard(self, group: impl Into<String>, axis: u32) -> Self {
        Self::Shard {
            source: Box::new(self),
            group: group.into(),
            axis,
        }
    }

    /// Concatenates multiple checkpoint tensor bindings along `axis`.
    #[must_use]
    pub fn concat(axis: u32, sources: Vec<WeightBind>) -> Self {
        Self::Concat { sources, axis }
    }
}

/// External checkpoint binding map associating `StepGraph` `Weight(External)` and `Staging`
/// buffer names with their [`WeightBind`] source expressions.
///
/// Keeping checkpoint bindings outside `StepGraph` decouples the pure execution IR
/// from checkpoint file formats while remaining invariant across graph optimizations.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightBindings {
    pub bindings: BTreeMap<String, WeightBind>,
}

impl WeightBindings {
    /// Creates an empty [`WeightBindings`] map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds buffer `buffer_name` to `bind`.
    pub fn bind(mut self, buffer_name: impl Into<String>, bind: WeightBind) -> Self {
        self.bindings.insert(buffer_name.into(), bind);
        self
    }

    /// Looks up the [`WeightBind`] for `buffer_name`.
    #[must_use]
    pub fn get(&self, buffer_name: &str) -> Option<&WeightBind> {
        self.bindings.get(buffer_name)
    }

    /// Statically validates that `self` covers every `Weight { origin: External | HostMapped }` and
    /// `Staging` buffer in `verified`, rejects bindings on non-checkpoint buffers, and validates
    /// every recursive `WeightBind` node against the graph's declared topology groups.
    pub fn validate_against_graph(&self, verified: &VerifiedStepGraph) -> Result<(), VerifyErrors> {
        let graph = graph_ir(verified.graph());
        let mut errors = VerifyErrors::new();
        let groups: BTreeMap<&str, u32> = graph
            .groups
            .iter()
            .map(|g| (g.name.as_str(), g.size))
            .collect();

        let mut expected_bufs: BTreeMap<&str, BufferKind> = BTreeMap::new();
        for buf in &graph.buffers {
            if matches!(
                buf.kind,
                BufferKind::Weight {
                    origin: WeightOrigin::External | WeightOrigin::HostMapped
                } | BufferKind::Staging
            ) {
                expected_bufs.insert(buf.name.as_str(), buf.kind);
                if !self.bindings.contains_key(&buf.name) {
                    errors.push(Diagnostic::weight_artifact(
                        format!("weights.{}", buf.name),
                        "declared WeightBind entry",
                        "missing",
                        "external or host-mapped Weight or Staging buffer has no entry in WeightBindings",
                    ));
                }
            }
        }

        for (buf_name, bind) in &self.bindings {
            if !expected_bufs.contains_key(buf_name.as_str()) {
                errors.push(Diagnostic::weight_artifact(
                    format!("weights.{buf_name}"),
                    "Weight(External | HostMapped) or Staging buffer in StepGraph",
                    buf_name,
                    "WeightBindings entry targets an undeclared or non-external buffer",
                ));
            }
            let mut active_shard_groups = BTreeSet::new();
            validate_weight_bind(
                &format!("weights.{buf_name}"),
                bind,
                &groups,
                &mut active_shard_groups,
                &mut errors,
            );
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

fn validate_weight_bind<'a>(
    subject: &str,
    bind: &'a WeightBind,
    groups: &BTreeMap<&str, u32>,
    active_shard_groups: &mut BTreeSet<&'a str>,
    errors: &mut VerifyErrors,
) {
    match bind {
        WeightBind::Tensor { source_name } => {
            if source_name.trim().is_empty() {
                errors.push(Diagnostic::weight_artifact(
                    subject,
                    "non-empty checkpoint tensor name",
                    "empty string",
                    "WeightBind::Tensor source_name must not be empty",
                ));
            }
        }
        WeightBind::Shard { source, group, .. } => {
            if !groups.contains_key(group.as_str()) {
                errors.push(Diagnostic::weight_artifact(
                    format!("{subject}.shard.group"),
                    "declared topology group in StepGraph",
                    group,
                    "WeightBind::Shard references undeclared topology group",
                ));
            }
            let inserted = active_shard_groups.insert(group.as_str());
            if !inserted {
                errors.push(Diagnostic::weight_artifact(
                    format!("{subject}.shard.group"),
                    "distinct topology group along ancestor shard chain",
                    group,
                    "nested WeightBind::Shard cannot shard the same topology group twice",
                ));
            }
            validate_weight_bind(
                &format!("{subject}.shard"),
                source,
                groups,
                active_shard_groups,
                errors,
            );
            if inserted {
                active_shard_groups.remove(group.as_str());
            }
        }
        WeightBind::Concat { sources, .. } => {
            if sources.is_empty() {
                errors.push(Diagnostic::weight_artifact(
                    subject,
                    "at least 1 source in WeightBind::Concat",
                    "0 sources",
                    "WeightBind::Concat must contain at least one source",
                ));
            }
            for (idx, src) in sources.iter().enumerate() {
                validate_weight_bind(
                    &format!("{subject}.concat[{idx}]"),
                    src,
                    groups,
                    active_shard_groups,
                    errors,
                );
            }
        }
        WeightBind::Interleave {
            sources,
            group_size,
        } => {
            if sources.is_empty() {
                errors.push(Diagnostic::weight_artifact(
                    subject,
                    "at least 1 source in WeightBind::Interleave",
                    "0 sources",
                    "WeightBind::Interleave must contain at least one source",
                ));
            }
            if *group_size == 0 {
                errors.push(Diagnostic::weight_artifact(
                    format!("{subject}.group_size"),
                    ">= 1",
                    "0",
                    "WeightBind::Interleave group_size must be positive",
                ));
            }
            for (idx, src) in sources.iter().enumerate() {
                validate_weight_bind(
                    &format!("{subject}.interleave[{idx}]"),
                    src,
                    groups,
                    active_shard_groups,
                    errors,
                );
            }
        }
        WeightBind::ByGroup { group, per_rank } => {
            match groups.get(group.as_str()).copied() {
                Some(world) if per_rank.len() != world as usize => {
                    errors.push(Diagnostic::weight_artifact(
                        format!("{subject}.per_rank"),
                        format!("{world} entries matching group `{group}`"),
                        per_rank.len().to_string(),
                        "WeightBind::ByGroup per_rank length does not match topology group size",
                    ));
                }
                None => {
                    errors.push(Diagnostic::weight_artifact(
                        format!("{subject}.group"),
                        "declared topology group in StepGraph",
                        group,
                        "WeightBind::ByGroup references undeclared topology group",
                    ));
                }
                Some(_) => {}
            }
            for (idx, src) in per_rank.iter().enumerate() {
                validate_weight_bind(
                    &format!("{subject}.per_rank[{idx}]"),
                    src,
                    groups,
                    active_shard_groups,
                    errors,
                );
            }
        }
    }
}

/// Per-rank group assignment for SPMD weight sharding (`WeightBind::Shard` and `WeightBind::ByGroup`)
/// and orthogonal multi-dimensional topology meshes (e.g. `TP × EP`).
///
/// Single-device runs use [`RankAssignment::single_gpu()`] (rank 0, world_size 1).
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankAssignment {
    groups: BTreeMap<String, (u32, u32)>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    subgroups: BTreeMap<String, u32>,
}

impl RankAssignment {
    /// Creates an empty single-device assignment (every group defaults to rank 0 of 1).
    pub fn single_gpu() -> Self {
        Self::default()
    }

    /// Returns the explicit `(rank, world_size)` map for all assigned topology groups.
    #[must_use]
    pub fn groups(&self) -> &BTreeMap<String, (u32, u32)> {
        &self.groups
    }

    /// Assigns `(rank, world_size)` for topology `group` within default subgroup `0`, clearing any
    /// previous non-zero subgroup identifier for `group`.
    pub fn with_group(
        mut self,
        group: impl Into<String>,
        rank: u32,
        world_size: u32,
    ) -> Result<Self, Diagnostic> {
        let group = group.into();
        if world_size == 0 || rank >= world_size {
            return Err(Diagnostic::caller_api(
                format!("RankAssignment.{group}"),
                "world_size >= 1 and 0 <= rank < world_size",
                format!("rank={rank}, world_size={world_size}"),
                "invalid rank assignment for topology group",
            ));
        }
        self.subgroups.remove(&group);
        self.groups.insert(group, (rank, world_size));
        Ok(self)
    }

    /// Assigns `(rank, world_size)` for topology `group` within orthogonal communicator
    /// `subgroup_id` (for 2D/ND meshes such as `TP × EP`).
    pub fn with_subgroup(
        mut self,
        group: impl Into<String>,
        rank: u32,
        world_size: u32,
        subgroup_id: u32,
    ) -> Result<Self, Diagnostic> {
        let group = group.into();
        if world_size == 0 || rank >= world_size {
            return Err(Diagnostic::caller_api(
                format!("RankAssignment.{group}"),
                "world_size >= 1 and 0 <= rank < world_size",
                format!("rank={rank}, world_size={world_size}, subgroup={subgroup_id}"),
                "invalid rank assignment for topology group",
            ));
        }
        self.groups.insert(group.clone(), (rank, world_size));
        if subgroup_id == 0 {
            self.subgroups.remove(&group);
        } else {
            self.subgroups.insert(group, subgroup_id);
        }
        Ok(self)
    }

    /// Returns the orthogonal subgroup identifier for `group` (defaults to `0`).
    #[must_use]
    pub fn subgroup_id(&self, group: &str) -> u32 {
        self.subgroups.get(group).copied().unwrap_or(0)
    }

    /// Resolves `(rank, world_size)` for `group`.
    pub fn resolve(&self, group: &str) -> Result<(u32, u32), Diagnostic> {
        if let Some(&pair) = self.groups.get(group) {
            return Ok(pair);
        }
        if self.groups.is_empty() {
            return Ok((0, 1));
        }
        Err(Diagnostic::caller_api(
            format!("RankAssignment.{group}"),
            "rank assignment for declared topology group",
            "missing",
            "weight binding references topology group with no rank assignment",
        ))
    }

    /// Validates this rank assignment against a [`StepGraph`]'s declared topology groups.
    pub fn validate_for_graph(&self, graph: &StepGraph) -> Result<Self, Diagnostic> {
        resolve_ranks_for_groups(self, &graph_ir(graph).groups)
    }
}

/// Validates a [`RankAssignment`] against a raw `GroupDecl` slice.
pub fn resolve_ranks_for_groups(
    ranks: &RankAssignment,
    groups: &[GroupDecl],
) -> Result<RankAssignment, Diagnostic> {
    let mut resolved = ranks.groups.clone();
    for g in groups {
        let expected_world = g.size;
        match ranks.groups.get(&g.name) {
            Some(&(rank, world)) => {
                if world != expected_world || rank >= expected_world {
                    return Err(Diagnostic::caller_api(
                        format!("RankAssignment.{}", g.name),
                        format!("rank in 0..{expected_world} with world_size={expected_world}"),
                        format!("rank={rank}, world_size={world}"),
                        "rank assignment does not match StepGraph topology group size",
                    ));
                }
            }
            None if expected_world == 1 => {
                resolved.insert(g.name.clone(), (0, 1));
            }
            None => {
                return Err(Diagnostic::caller_api(
                    format!("RankAssignment.{}", g.name),
                    format!("explicit rank assignment for world_size={expected_world}"),
                    "missing",
                    "multi-device topology group requires an explicit rank assignment",
                ));
            }
        }
    }
    let subgroups = ranks
        .subgroups
        .iter()
        .filter(|(name, _)| resolved.contains_key(*name))
        .map(|(name, &sub)| (name.clone(), sub))
        .collect();
    Ok(RankAssignment {
        groups: resolved,
        subgroups,
    })
}

/// Metadata describing one checkpoint tensor inside a [`HostTensors`] store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

/// Pure-CPU weight source abstraction for reading checkpoint tensor metadata and host slices.
pub trait HostTensors: Send + Sync {
    /// Returns metadata for tensor `name`, or `WeightArtifact` if absent.
    fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic>;

    /// Reads exact `dst.len()` bytes starting at `byte_offset` from tensor `name` into host slice `dst`.
    fn read_into_host(
        &self,
        name: &str,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Diagnostic>;

    /// Cumulative bytes read from disk by this tensor source (`0` for memory-resident sources).
    fn bytes_read_from_disk(&self) -> u64;
}

/// Computes the checked element count product of a tensor shape.
pub fn checked_shape_product(shape: &[u64]) -> Option<u64> {
    let mut acc = 1u64;
    for &dim in shape {
        acc = acc.checked_mul(dim)?;
    }
    Some(acc)
}

#[cfg(test)]
pub(crate) mod test_util {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct TestTempDir {
        pub(crate) path: PathBuf,
    }

    impl TestTempDir {
        pub(crate) fn new(label: &str) -> Self {
            let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "veriengine-weights-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        pub(crate) fn join(&self, rel: impl AsRef<Path>) -> PathBuf {
            self.path.join(rel)
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use veriengine_step::{Access, KernelArg, ModuleKind, StepBuilder};

    #[test]
    fn rank_assignment_subgroups_preserve_through_validation_and_serde() {
        let ra = RankAssignment::single_gpu()
            .with_subgroup("tp", 1, 2, 3)
            .unwrap()
            .with_subgroup("ep", 2, 4, 0)
            .unwrap();
        assert_eq!(ra.subgroup_id("tp"), 3);
        assert_eq!(ra.subgroup_id("ep"), 0);
        assert_eq!(ra.subgroup_id("missing"), 0);

        let json = serde_json::to_string(&ra).unwrap();
        let rt: RankAssignment = serde_json::from_str(&json).unwrap();
        assert_eq!(rt, ra);
        assert_eq!(rt.subgroup_id("tp"), 3);

        let groups = vec![
            GroupDecl {
                name: "tp".to_owned(),
                size: 2,
            },
            GroupDecl {
                name: "ep".to_owned(),
                size: 4,
            },
        ];
        let resolved = resolve_ranks_for_groups(&ra, &groups).unwrap();
        assert_eq!(resolved.subgroup_id("tp"), 3);
        assert_eq!(resolved.subgroup_id("ep"), 0);

        // `with_group` clears any previous non-zero subgroup ID.
        let cleared = ra.with_group("tp", 0, 2).unwrap();
        assert_eq!(cleared.subgroup_id("tp"), 0);
    }

    #[test]
    fn weight_bindings_validates_host_weight_including_shard() {
        let mut g = StepBuilder::new();
        let _ep = g.group("ep", 4);
        let hw = g.host_weight("ple_table", DType::BF16, [256, 16]);
        let out = g.output("out", DType::BF16, [256, 16]);
        let m = g.module("m", "0".repeat(64), "m.cubin", ModuleKind::Cubin, "sm_120");
        let op = g.op("copy", |o| {
            let p0 = o.buf("w", DType::BF16, Access::In);
            let p1 = o.buf("o", DType::BF16, Access::Out);
            o.kernel_1d(
                m,
                "k",
                1u64,
                32,
                vec![KernelArg::param(p0), KernelArg::param(p1)],
            );
        });
        g.step_program("step", true, |p| {
            p.call(op, |c| {
                c.buf(hw).buf(out);
            });
        });
        let verified = g.verify().unwrap();

        // Missing host_weight binding must fail.
        assert!(
            WeightBindings::new()
                .validate_against_graph(&verified)
                .is_err()
        );

        // Sharded host_weight binding passes validation.
        let bindings = WeightBindings::new()
            .bind("ple_table", WeightBind::tensor("ple.weight").shard("ep", 0));
        bindings
            .validate_against_graph(&verified)
            .expect("sharded host_weight binding must validate");
    }
}
