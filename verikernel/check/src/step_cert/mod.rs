//! Typed step contracts over canonical kernel frames. The checker owns the
//! verified kernels while the caller retains the immutable input frames.
use verimath_model::opspec::{Access, Storage};
use vstd::prelude::*;

pub mod address;
pub mod allreduce;
pub mod budget;
pub mod certify;
pub mod collective;
pub mod composition;
pub mod contract;
pub mod dispatch;
pub mod flow;
pub mod frame;
pub mod layout;
pub mod parallel;
pub mod partial;
pub mod partition;
pub mod projection;
pub mod reduction;
pub mod sequence;
pub mod shape;
pub mod specialization;
pub mod stage;
pub mod tensor;
pub mod transfer;
pub mod tree;
pub mod views;
pub mod wiring;

pub use certify::{verify_step, CheckedStep};

verus! {

/// The runtime supplies one integer in 1..=max per axis.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Axis {
    Fixed(u64),
    Rows { dim: usize, width: u64 },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Role {
    Input,
    Output,
    Scratch,
    /// A read-only concatenation of two equal scratch vectors.
    Concat { left: usize, right: usize },
    /// The caller supplies at least this many zero-based physical pages.
    Paged { capacity: u32 },
}

#[derive(Debug)]
pub struct Slot {
    pub role: Role,
    pub dtype: Storage,
    pub shape: Vec<Axis>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub slot: usize,
    pub index: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub slot: usize,
    pub access: Access,
    pub page: Option<u32>,
}

/// A closed interval on the dispatch axis with one frozen implementation.
pub struct Bucket<'a> {
    pub min: u64,
    pub max: u64,
    pub spec: &'a [u8],
    pub program: &'a [u8],
    pub launch: &'a [u8],
}

/// End offsets of consecutive equal-width shards. Error magnitudes are
/// multiples of 2^exponent in the local and combined absolute budgets.
#[derive(Debug)]
pub struct Reduction {
    pub world_size: u32,
    pub ends: Vec<u64>,
    pub width: u64,
    pub local_error: u64,
    pub add_error: u64,
    pub total_error: u64,
    pub exponent: i64,
}

pub struct Stage<'a> {
    pub axis: usize,
    pub bindings: Vec<Binding>,
    pub buckets: Vec<Bucket<'a>>,
    pub reduction: Option<Reduction>,
}

pub struct Step<'a> {
    pub target: verikernel_model::launch::TargetArch,
    pub maxima: Vec<u64>,
    pub slots: Vec<Slot>,
    pub stages: Vec<Stage<'a>>,
    pub writes: Vec<Page>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Issue {
    EmptyStep,
    InvalidAxis,
    InvalidSlot { slot: usize },
    Uninitialized { slot: usize },
    Aliased { slot: usize },
    Access { slot: usize },
    Frame { slot: usize },
    OutputMissing { slot: usize },
    Gap { bucket: usize },
    Conflict { bucket: usize },
    OutOfDomain { bucket: usize },
    Contract { bucket: usize },
    WrongTarget { bucket: usize },
    InvalidKernel { bucket: usize },
    Inconclusive { bucket: usize },
    NonuniformGrid,
    ShardPartition,
    ShardSum { bucket: usize },
    ErrorBudget,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StepError {
    pub stage: usize,
    pub issue: Issue,
}

} // verus!
