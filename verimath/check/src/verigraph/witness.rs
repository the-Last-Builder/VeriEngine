//! Verified concrete witness construction (`find_valid_witness`), interval expression
//! evaluation (`eval_interval_node`), and sound semantic-mismatch refutation
//! (`try_refute_mismatch`).
mod construct;
mod eval;
mod indices;
mod lemmas;
mod refute;

pub(crate) use construct::*;
pub(crate) use eval::*;
pub(crate) use lemmas::*;
pub(crate) use refute::*;
