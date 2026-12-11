//! Zero-dependency pure-`std` authoring eDSL for NVIDIA Blackwell (`sm_120a`) canonical PTX.
//!
//! Mechanically enforced by `verikernel/scripts/audit-tcb.sh` (`cargo tree` + manifest audit)
//! to carry **zero** dependencies — sharing neither verification code nor JSON schemas with
//! `verikernel-core`, `verikernel`, or `makos-*`. Emitted `.ptx` is verified independently as
//! an untrusted artifact.

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

mod builder;
pub mod flagship;
mod primitives;

pub use builder::{
    KernelBuilder, ParamType, Pred, Reg16, Reg32, Reg64, RegF32, SmemAlign, SmemRegion,
};
pub use primitives::{Mbarrier, MmaAcc, MmaLaneCoords, SwizzleLayout, SwizzledTile};
