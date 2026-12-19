//! Verified `VeriGraph` cut extraction, composition checking, counterexample witness
//! refutation, and end-to-end error propagation.
#![allow(clippy::result_large_err)]
pub mod compose;
pub mod cut_env;
pub mod error_prop;
pub mod extract;
pub mod lemmas;
pub mod rounding_err;
pub mod types;
pub mod verify;
pub mod well_formed;
pub mod witness;

pub use extract::extract_cut_spec;
pub use types::*;
pub use verify::verify_graph_decomposition;
pub use well_formed::{check_graph_well_formed, check_spec_well_formed, GraphLayout};
