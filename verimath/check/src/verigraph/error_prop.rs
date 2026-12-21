//! Verified end-to-end numerical error propagation and concrete execution soundness
//! (`check_graph_numerics`) across multi-kernel `GraphSpec` realizations.
mod advance;
mod advance_concrete;
mod advance_ideal;
mod bounds;
mod branch;
mod chain;
mod discrete;
mod eval_leaf;
mod eval_node;
mod eval_ops;
mod eval_read;
mod eval_reduce;
mod finalize;
mod fold;
mod guard;
mod index_slots;
mod init;
mod lemmas;
mod reduction;
pub mod spec;
mod store;
mod sum_concrete;
mod sum_ideal;

pub use chain::*;

pub(crate) use finalize::*;
pub(crate) use spec::*;
