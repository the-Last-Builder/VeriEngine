//! Fluent Rust builder for constructing [`StepGraph`] specifications.

use crate::ir::{
    BufferDecl, ModuleDecl, OpDecl, ProgramDecl, StateDecl, StepGraph, VarDecl, VerifyErrors,
};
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

    /// Declares an opaque persistent state pool reference.
    pub fn state(mut self, name: impl Into<String>, decl: StateDecl) -> Self {
        self.graph.states.insert(name.into(), decl);
        self
    }

    /// Declares a content-addressed `.cubin` or `.nv_fatbin` module artifact.
    pub fn module(mut self, name: impl Into<String>, decl: ModuleDecl) -> Self {
        self.graph.modules.insert(name.into(), decl);
        self
    }

    /// Declares an op interface and implementation.
    pub fn op(mut self, name: impl Into<String>, decl: OpDecl) -> Self {
        self.graph.ops.insert(name.into(), decl);
        self
    }

    /// Declares a `Step`, `Derive`, or `Once` program.
    pub fn program(mut self, name: impl Into<String>, decl: ProgramDecl) -> Self {
        self.graph.programs.insert(name.into(), decl);
        self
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
