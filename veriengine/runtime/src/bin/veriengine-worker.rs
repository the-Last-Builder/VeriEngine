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
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Lightweight 1-GPU worker subprocess executable for distributed `veriengine-runtime` clusters.
//!
//! Reads `VERIENGINE_WORKER_CONTROL_SOCK` and `VERIENGINE_WORKER_LIFELINE_SOCK`, pins Linux NUMA CPU
//! affinity to its assigned GPU before retaining any CUDA context, and executes deterministic
//! lockstep commands from the pure-CPU parent supervisor.

use std::process::ExitCode;

fn main() -> ExitCode {
    match veriengine_runtime::try_run_worker_from_env() {
        Some(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        None => {
            eprintln!(
                "veriengine-worker: missing VERIENGINE_WORKER_CONTROL_SOCK environment variable"
            );
            ExitCode::from(2)
        }
    }
}
