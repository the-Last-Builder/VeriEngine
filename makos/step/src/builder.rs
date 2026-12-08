//! Fluent Rust builders for constructing [`StepGraph`], [`ProgramDecl`], and [`CallDecl`]
//! specifications.

use std::collections::BTreeMap;

use crate::ir::{
    BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, DType, InputRole, ModuleDecl, OpDecl,
    OutputRole, ProgramDecl, ProgramKind, ScalarExpr, StateDecl, StepGraph, VarDecl, VerifyErrors,
    WeightBind,
};
use crate::manifest::MaterializedManifest;
use crate::verify::{VerifiedStepGraph, verify};

/// Ergonomic builder for assembling [`StepGraph`] objects programmatically.
#[must_use]
#[derive(Clone, Debug, Default)]
pub struct StepBuilder {
    graph: StepGraph,
}

impl StepBuilder {
    /// Creates an empty [`StepBuilder`].
    pub fn new() -> Self {
        Self {
            graph: StepGraph::default(),
        }
    }

    /// Declares a dynamic runtime scalar variable with upper bound `max`.
    pub fn var(mut self, name: impl Into<String>, max: u64) -> Self {
        self.graph.vars.insert(name.into(), VarDecl { max });
        self
    }

    /// Declares an SPMD rank topology group.
    pub fn topology_group(mut self, name: impl Into<String>, size: u32) -> Self {
        self.graph.topology.groups.insert(name.into(), size);
        self
    }

    /// Declares a typed GPU/host buffer.
    pub fn buffer(mut self, name: impl Into<String>, decl: BufferDecl) -> Self {
        self.graph.buffers.insert(name.into(), decl);
        self
    }

    /// Inserts multiple typed GPU/host buffers from an iterator.
    pub fn buffers<K, I>(mut self, iter: I) -> Self
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, BufferDecl)>,
    {
        for (name, decl) in iter {
            self.graph.buffers.insert(name.into(), decl);
        }
        self
    }

    /// Declares an opaque persistent state pool reference.
    pub fn state(mut self, name: impl Into<String>, decl: StateDecl) -> Self {
        self.graph.states.insert(name.into(), decl);
        self
    }

    /// Inserts multiple opaque persistent state pool references from an iterator.
    pub fn states<K, I>(mut self, iter: I) -> Self
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, StateDecl)>,
    {
        for (name, decl) in iter {
            self.graph.states.insert(name.into(), decl);
        }
        self
    }

    /// Declares a content-addressed `.cubin` or `.nv_fatbin` module artifact.
    pub fn module(mut self, name: impl Into<String>, decl: ModuleDecl) -> Self {
        self.graph.modules.insert(name.into(), decl);
        self
    }

    /// Inserts multiple module artifacts from an iterator.
    pub fn modules<K, I>(mut self, iter: I) -> Self
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, ModuleDecl)>,
    {
        for (name, decl) in iter {
            self.graph.modules.insert(name.into(), decl);
        }
        self
    }

    /// Declares an op interface and implementation.
    pub fn op(mut self, name: impl Into<String>, decl: OpDecl) -> Self {
        self.graph.ops.insert(name.into(), decl);
        self
    }

    /// Inserts multiple op declarations from an iterator.
    pub fn ops<K, I>(mut self, iter: I) -> Self
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, OpDecl)>,
    {
        for (name, decl) in iter {
            self.graph.ops.insert(name.into(), decl);
        }
        self
    }

    /// Inserts all modules and ops from a [`MaterializedManifest`].
    pub fn load_manifest(self, manifest: MaterializedManifest) -> Self {
        self.modules(manifest.modules).ops(manifest.ops)
    }

    /// Declares a non-exported role-annotated `Input` buffer.
    pub fn input_buf(
        self,
        name: impl Into<String>,
        fill: InputRole,
        dtype: DType,
        size_bytes: ScalarExpr,
    ) -> Self {
        self.buffer(
            name,
            BufferDecl {
                kind: BufferKind::Input { fill: Some(fill) },
                dtype,
                size_bytes,
                export: false,
            },
        )
    }

    /// Declares a non-exported role-annotated `Output` buffer.
    pub fn output_buf(
        self,
        name: impl Into<String>,
        role: OutputRole,
        dtype: DType,
        size_bytes: ScalarExpr,
    ) -> Self {
        self.buffer(
            name,
            BufferDecl {
                kind: BufferKind::Output { role: Some(role) },
                dtype,
                size_bytes,
                export: false,
            },
        )
    }

    /// Declares a non-exported step-local `Workspace` buffer.
    pub fn workspace(self, name: impl Into<String>, dtype: DType, size_bytes: ScalarExpr) -> Self {
        self.buffer(
            name,
            BufferDecl {
                kind: BufferKind::Workspace,
                dtype,
                size_bytes,
                export: false,
            },
        )
    }

    /// Declares a non-exported resident `Weight` buffer bound directly from checkpoint tensors.
    pub fn weight_bound(
        self,
        name: impl Into<String>,
        dtype: DType,
        size_bytes: u64,
        bind: WeightBind,
    ) -> Self {
        self.buffer(
            name,
            BufferDecl {
                kind: BufferKind::Weight { bind: Some(bind) },
                dtype,
                size_bytes: ScalarExpr::constant(size_bytes),
                export: false,
            },
        )
    }

    /// Declares a non-exported resident `Weight` buffer initialized at load time by `Derive`/`Once`.
    pub fn weight_derived(self, name: impl Into<String>, dtype: DType, size_bytes: u64) -> Self {
        self.buffer(
            name,
            BufferDecl {
                kind: BufferKind::Weight { bind: None },
                dtype,
                size_bytes: ScalarExpr::constant(size_bytes),
                export: false,
            },
        )
    }

    /// Declares a non-exported load-time temporary `Source` buffer consumed by `Derive`.
    pub fn source_buf(
        self,
        name: impl Into<String>,
        dtype: DType,
        size_bytes: u64,
        bind: WeightBind,
    ) -> Self {
        self.buffer(
            name,
            BufferDecl {
                kind: BufferKind::Source { bind },
                dtype,
                size_bytes: ScalarExpr::constant(size_bytes),
                export: false,
            },
        )
    }

    /// Declares a `Step`, `Derive`, or `Once` program.
    pub fn program(mut self, name: impl Into<String>, decl: ProgramDecl) -> Self {
        self.graph.programs.insert(name.into(), decl);
        self
    }

    /// Declares a `ProgramKind::Derive` program built via [`ProgramBuilder`].
    pub fn derive_program(
        self,
        name: impl Into<String>,
        f: impl FnOnce(&mut ProgramBuilder),
    ) -> Self {
        let mut pb = ProgramBuilder::new();
        f(&mut pb);
        self.program(
            name,
            ProgramDecl {
                kind: ProgramKind::Derive,
                calls: pb.into_calls(),
            },
        )
    }

    /// Declares a `ProgramKind::Once` program built via [`ProgramBuilder`].
    pub fn once_program(
        self,
        name: impl Into<String>,
        f: impl FnOnce(&mut ProgramBuilder),
    ) -> Self {
        let mut pb = ProgramBuilder::new();
        f(&mut pb);
        self.program(
            name,
            ProgramDecl {
                kind: ProgramKind::Once,
                calls: pb.into_calls(),
            },
        )
    }

    /// Declares a `ProgramKind::Step` program built via [`ProgramBuilder`].
    pub fn step_program(
        self,
        name: impl Into<String>,
        graph_capture: bool,
        batch_role: Option<BatchRole>,
        f: impl FnOnce(&mut ProgramBuilder),
    ) -> Self {
        let mut pb = ProgramBuilder::new();
        f(&mut pb);
        self.program(
            name,
            ProgramDecl {
                kind: ProgramKind::Step {
                    graph_capture,
                    batch_role,
                },
                calls: pb.into_calls(),
            },
        )
    }

    /// Consumes the builder and returns the unverified [`StepGraph`].
    pub fn build(self) -> StepGraph {
        self.graph
    }

    /// Consumes the builder and runs exhaustive static verification.
    pub fn verify(self) -> Result<VerifiedStepGraph, VerifyErrors> {
        verify(self.graph)
    }
}

/// Accumulates calls within a program and returns each call's index for bug-free `after` edges.
#[derive(Clone, Debug, Default)]
pub struct ProgramBuilder {
    calls: Vec<CallDecl>,
}

impl ProgramBuilder {
    /// Creates an empty [`ProgramBuilder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends one op invocation configured via [`CallBuilder`] and returns its call index.
    pub fn call(
        &mut self,
        op: impl Into<String>,
        f: impl FnOnce(&mut CallBuilder) -> &mut CallBuilder,
    ) -> usize {
        let mut cb = CallBuilder::new(op);
        let _ = f(&mut cb);
        self.push(cb.build())
    }

    /// Appends a pre-constructed [`CallDecl`] and returns its call index.
    pub fn push(&mut self, call: CallDecl) -> usize {
        let idx = self.calls.len();
        self.calls.push(call);
        idx
    }

    /// Number of calls recorded so far.
    pub fn len(&self) -> usize {
        self.calls.len()
    }

    /// Returns `true` if no calls have been added yet.
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    /// Consumes the builder and returns the accumulated call list.
    pub fn into_calls(self) -> Vec<CallDecl> {
        self.calls
    }
}

/// Fluent call-site argument and lane/dependency builder.
#[derive(Clone, Debug)]
pub struct CallBuilder {
    op: String,
    args: BTreeMap<String, CallArg>,
    lane: u32,
    after: Vec<usize>,
}

impl CallBuilder {
    /// Creates a [`CallBuilder`] targeting `op` on lane `0` with no explicit `after` edges.
    pub fn new(op: impl Into<String>) -> Self {
        Self {
            op: op.into(),
            args: BTreeMap::new(),
            lane: 0,
            after: Vec::new(),
        }
    }

    /// Binds formal parameter `param` to `buffer` at byte offset `0`.
    pub fn buf(&mut self, param: impl Into<String>, buffer: impl Into<String>) -> &mut Self {
        self.buf_at(param, buffer, ScalarExpr::constant(0))
    }

    /// Binds formal parameter `param` to `buffer` at `byte_offset`.
    pub fn buf_at(
        &mut self,
        param: impl Into<String>,
        buffer: impl Into<String>,
        byte_offset: ScalarExpr,
    ) -> &mut Self {
        self.args.insert(
            param.into(),
            CallArg::Buffer {
                name: buffer.into(),
                byte_offset,
            },
        );
        self
    }

    /// Binds multiple `(param, buffer)` pairs at byte offset `0`.
    pub fn bufs<P, B, I>(&mut self, pairs: I) -> &mut Self
    where
        P: Into<String>,
        B: Into<String>,
        I: IntoIterator<Item = (P, B)>,
    {
        for (param, buffer) in pairs {
            self.buf(param, buffer);
        }
        self
    }

    /// Binds formal parameter `param` to persistent `state` at byte offset `0`.
    pub fn state(&mut self, param: impl Into<String>, state: impl Into<String>) -> &mut Self {
        self.state_at(param, state, ScalarExpr::constant(0))
    }

    /// Binds formal parameter `param` to persistent `state` at `byte_offset`.
    pub fn state_at(
        &mut self,
        param: impl Into<String>,
        state: impl Into<String>,
        byte_offset: ScalarExpr,
    ) -> &mut Self {
        self.args.insert(
            param.into(),
            CallArg::State {
                name: state.into(),
                byte_offset,
            },
        );
        self
    }

    /// Binds scalar formal parameter `param` to `expr`.
    pub fn scalar(&mut self, param: impl Into<String>, expr: ScalarExpr) -> &mut Self {
        self.args.insert(param.into(), CallArg::Scalar(expr));
        self
    }

    /// Binds scalar formal parameter `param` to constant `value`.
    pub fn scalar_const(&mut self, param: impl Into<String>, value: u64) -> &mut Self {
        self.scalar(param, ScalarExpr::constant(value))
    }

    /// Binds scalar formal parameter `param` to raw IEEE-754 bit pattern of `value`.
    pub fn scalar_f32(&mut self, param: impl Into<String>, value: f32) -> &mut Self {
        self.scalar_const(param, u64::from(value.to_bits()))
    }

    /// Sets the concurrency lane for this call.
    pub fn lane(&mut self, lane: u32) -> &mut Self {
        self.lane = lane;
        self
    }

    /// Adds explicit dependency edges pointing to earlier call indices.
    pub fn after(&mut self, deps: impl IntoIterator<Item = usize>) -> &mut Self {
        self.after.extend(deps);
        self
    }

    /// Consumes the builder and returns the constructed [`CallDecl`].
    pub fn build(self) -> CallDecl {
        CallDecl {
            op: self.op,
            args: self.args,
            lane: self.lane,
            after: self.after,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ShardAxis, StateKind, WeightShard};
    use crate::manifest::{ManifestBindings, parse_op_manifest_toml};

    #[test]
    fn ergonomic_builders_and_ir_constructors_produce_verified_multi_lane_graph() {
        let sha = "c".repeat(64);
        let manifest = parse_op_manifest_toml(
            &format!(
                r#"
[modules.main_mod]
source = "main.cubin"
sha256 = "{sha}"
target_sm = "sm_120"

[ops.init_w]
params = [{{ name = "dst", kind = "buffer", dtype = "f32", access = "out" }}]
[[ops.init_w.launches]]
module = "main_mod"
entry = "k_init"
grid = [1, 1, 1]
block = [64, 1, 1]
args = ["param:dst"]

[ops.derive_w]
params = [
  {{ name = "src", kind = "buffer", dtype = "f32", access = "in" }},
  {{ name = "dst", kind = "buffer", dtype = "f32", access = "out" }},
]
[[ops.derive_w.launches]]
module = "main_mod"
entry = "k_derive"
grid = [1, 1, 1]
block = [64, 1, 1]
args = ["param:src", "param:dst"]

[ops.branch_op]
params = [
  {{ name = "x", kind = "buffer", dtype = "f32", access = "in" }},
  {{ name = "w", kind = "buffer", dtype = "f32", access = "in" }},
  {{ name = "st", kind = "state", access = "inout" }},
  {{ name = "y", kind = "buffer", dtype = "f32", access = "out" }},
  {{ name = "scale_bits", kind = "scalar", dtype = "u32" }},
]
[[ops.branch_op.launches]]
module = "main_mod"
entry = "k_branch"
grid = ["var:n", 1, 1]
block = [64, 1, 1]
args = ["param:x", "param:w", "param:st", "param:y", "param:scale_bits"]

[ops.merge_op]
params = [
  {{ name = "a", kind = "buffer", dtype = "f32", access = "in" }},
  {{ name = "b", kind = "buffer", dtype = "f32", access = "in" }},
  {{ name = "out", kind = "buffer", dtype = "f32", access = "out" }},
]
[[ops.merge_op.launches]]
module = "main_mod"
entry = "k_merge"
grid = ["var:n", 1, 1]
block = [64, 1, 1]
args = ["param:a", "param:b", "param:out"]
"#
            ),
            "builder_test.toml",
        )
        .unwrap()
        .materialize(&ManifestBindings::new())
        .unwrap();

        let verified = StepBuilder::new()
            .var("n", 32)
            .var("s", 4)
            .topology_group("tp", 2)
            .input_buf(
                "in_a",
                InputRole::Custom("x".to_owned()),
                DType::F32,
                ScalarExpr::var("n") * 16,
            )
            .source_buf("src_w", DType::F32, 64, WeightBind::tensor("raw.w"))
            .weight_derived("derived_w", DType::F32, 64)
            .weight_derived("once_w", DType::F32, 64)
            .weight_bound(
                "sharded_w",
                DType::F32,
                64,
                WeightBind::tensor_sharded("layer.w", "tp", ShardAxis::Col),
            )
            .workspace("ws_a", DType::F32, ScalarExpr::var("n") * 16)
            .workspace("ws_b", DType::F32, ScalarExpr::var("n") * 16)
            .output_buf(
                "out_y",
                OutputRole::Logits,
                DType::F32,
                ScalarExpr::var("n") * 16,
            )
            .states([
                (
                    "st_a",
                    StateDecl {
                        kind: StateKind::Fixed { bytes: 256 },
                        export: false,
                        shard: None,
                    },
                ),
                (
                    "st_b",
                    StateDecl {
                        kind: StateKind::Fixed { bytes: 256 },
                        export: false,
                        shard: None,
                    },
                ),
            ])
            .load_manifest(manifest)
            .once_program("init_once", |p| {
                assert!(p.is_empty());
                p.call("init_w", |c| c.buf("dst", "once_w"));
                assert_eq!(p.len(), 1);
            })
            .derive_program("derive_init", |p| {
                p.call("derive_w", |c| {
                    c.bufs([("src", "src_w"), ("dst", "derived_w")])
                });
            })
            .step_program(
                "forward",
                true,
                Some(BatchRole::tokens_and_seqs("n", "s")),
                |p| {
                    let c0 = p.call("branch_op", |c| {
                        c.bufs([("x", "in_a"), ("w", "once_w"), ("y", "ws_a")])
                            .state("st", "st_a")
                            .scalar_f32("scale_bits", 1.0)
                            .lane(0)
                    });
                    let c1 = p.call("branch_op", |c| {
                        c.buf("x", "in_a")
                            .buf_at("w", "derived_w", ScalarExpr::constant(0))
                            .state_at("st", "st_b", ScalarExpr::constant(128))
                            .buf("y", "ws_b")
                            .scalar_const("scale_bits", 0x3f80_0000)
                            .lane(1)
                    });
                    let c2 = p.call("merge_op", |c| {
                        c.bufs([("a", "ws_a"), ("b", "ws_b"), ("out", "out_y")])
                            .lane(0)
                            .after([c0, c1])
                    });
                    assert_eq!((c0, c1, c2), (0, 1, 2));
                },
            )
            .verify()
            .expect("multi-lane builder StepGraph must verify");

        let g = verified.graph();
        assert_eq!(g.programs["forward"].calls[2].after, vec![0, 1]);
        assert_eq!(
            g.buffers["sharded_w"].kind,
            BufferKind::Weight {
                bind: Some(WeightBind::Tensor {
                    source_name: "layer.w".to_owned(),
                    shard: Some(WeightShard {
                        group: "tp".to_owned(),
                        axis: ShardAxis::Col,
                    }),
                }),
            }
        );
        assert_eq!(
            WeightBind::concat(0, vec![WeightBind::tensor("a"), WeightBind::tensor("b")]),
            WeightBind::Concat {
                axis: 0,
                sources: vec![
                    WeightBind::Tensor {
                        source_name: "a".to_owned(),
                        shard: None,
                    },
                    WeightBind::Tensor {
                        source_name: "b".to_owned(),
                        shard: None,
                    },
                ],
            }
        );
        assert_eq!(
            (ScalarExpr::var("n") * 4 + 8).ceil_div(16),
            ScalarExpr::ceil_div(
                ScalarExpr::add_const(ScalarExpr::mul_const(ScalarExpr::var("n"), 4), 8),
                16
            )
        );
    }
}
