//! Untrusted VKIR and proof JSON adapters, PTX lifting, and witness synthesis.
//! Only the certified checker can establish that a candidate program satisfies its contract.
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

pub mod arith_synth;
pub mod func_synth;
pub mod num_synth;
pub mod ptx;
pub mod ptx_bridge;
pub mod synth;
pub mod wire;

pub use ptx_bridge::{PtxAttribution, attribute_emitted_ptx, lift_ptx_to_core_program};
pub use synth::synthesize_witness;
pub use wire::{
    ProofWitnessJson, VkirProgramJson, lower_launch_and_vkir_to_core, parse_proof_json,
    parse_vkir_json, witness_from_json, witness_to_json,
};
