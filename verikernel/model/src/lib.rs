//! Canonical PTX IR, execution semantics, structural lowering and PTX 8.7 byte syntax.
//!
//! Purely declarative specifications (`spec fn` and data types only; zero proofs).
//! Encoding/lowering lemmas live in `verikernel_format::encoding_lemmas`; semantics,
//! hardware, and satisfaction proofs live in `verikernel_check::spec_laws`. Neither runs PTX.
//!
//! For byte correspondence, follow `ir::KernelProgram` and the separate `CoreLaunch`
//! through `machine::spec_lower_body` and `machine::spec_ast_refines_program`.
//! Compare `encoding::spec_encode_ptx_module` with the intended PTX syntax. The
//! witness in `theorems::spec_ptx_refines_program` connects those bytes to those
//! flat lines, not to the result of assembling or executing them.
//!
//! For single-thread F32 correctness, work backwards from
//! `satisfaction::kernel_satisfies_spec`. Each legal input needs a physical binding;
//! every binding and scalar choice stream needs a finite `kernel_return`. Inspect
//! `operational::spec_step` for the fetched line and faults, and compare two views
//! of the same prefix. `ideal::ideal_outputs_match` requires a defined ideal fold
//! and, in `ExactAlgebraic` mode, formula agreement. `effects::f32_observation`
//! supplies the bits and write counts for `run_obligations`. For indexed accesses,
//! distinguish `address::f32_access_effects` from `effects::f32_accesses_allowed`:
//! a successful store can still be outside every declared buffer.
//!
//! For one full-warp BF16 MMA, read `warp::mma_step` with `fragments::mma_dot`
//! and `Bf16Dot::permits` in `hardware::tensor`. This separate relation
//! assumes participation and uses a numerical enclosure, not a measured result.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(verus_only),
    allow(unused_variables, unused_imports, unused_mut, dead_code)
)]

pub mod address;
pub mod coherence;
pub mod counted_loop;
pub mod dispatch;
pub mod effects;
pub mod encoding;
pub mod footprint;
pub mod fragments;
pub mod geometry;
pub mod global_effects;
pub mod hardware;
pub mod hazards;
pub mod ideal;
pub mod interference;
pub mod ir;
pub mod launch;
pub mod machine;
pub mod operational;
pub mod satisfaction;
pub mod theorems;
pub mod visibility;
pub mod warp;

pub use encoding::*;
pub use ir::*;
pub use machine::*;
pub use operational::*;
pub use theorems::*;
