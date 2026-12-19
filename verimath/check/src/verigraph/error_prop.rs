//! Verified end-to-end numerical error propagation and concrete execution soundness
//! (`check_graph_numerics`) across multi-kernel `GraphSpec` realizations.
mod advance;
mod advance_concrete;
mod advance_ideal;
mod bounds;
mod eval_leaf;
mod eval_node;
mod eval_ops;
mod eval_read;
mod eval_reduce;
mod finalize;
mod init;
mod lemmas;
mod spec;
mod sum_concrete;
mod sum_ideal;

pub(crate) use finalize::*;
pub(crate) use spec::*;
