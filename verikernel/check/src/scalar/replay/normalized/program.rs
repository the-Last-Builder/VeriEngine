//! Symbolic structural matcher and O(1) inductive thread-trace verifier for
//! two-pass shifted-exponential normalized weighted-sum counted-loop kernels.
mod epilogue_div;
mod epilogue_store;
mod matcher;
mod pass1;
mod pass2_acc;
mod pass2_center;
mod pass2_induct;
mod pass2_trip;
mod pass2_v;
mod pass2_weight;
mod prologue;
mod spec;
mod thread;

pub(super) use matcher::*;
pub(super) use spec::*;
pub(super) use thread::*;
