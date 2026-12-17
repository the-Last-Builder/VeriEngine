//! Structured N-dimensional safety obligations and arithmetic certificate replay.
pub mod arith_cert;
mod arrays;
mod bounds;
mod chunks;
pub mod context;
mod farkas;
pub mod fast_prove;
mod induction;
pub mod ir;
mod lanes;
pub mod pair;
pub mod projections;
mod shared;
mod subst;
mod validation;
pub mod vc_gen;
pub mod writer;
mod xor;

#[cfg(verus_only)]
pub use arith_cert::spec_arith_obligation_valid;
pub use arith_cert::{
    check_arith_obligation_cert, check_general_program_with_certs,
    check_general_program_with_context_and_certs, check_program_obligation_cert, ArithProofCert,
    GeneralCheckErr,
};
pub use context::{
    ArithPred, ArrayElemInvariant, ArrayReadDef, ChunkPartitionInvariant, ProgramArithContext,
};
pub use shared::THREAD_ID;
