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
    )
)]

use clap::{Parser, Subcommand};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use verikernel_cli::inspect;

// This binary is the only stdout writer in the CLI package; the library target in `lib.rs`
// denies `clippy::print_stdout` outside tests. The clap surface below exposes only `inspect`:
// removed verification, compilation, proof, cubin and attestation routes are rejected by clap,
// and successful inspection prints `INSPECT ONLY · not verified` rather than a verdict token.

// Existing `///` doc comments on clap declarations are rendered as `--help` text. Keep those
// bytes stable by writing new explanation as plain `//` comments and never adding `///` to a
// clap struct, enum, variant or field without treating it as a CLI output change.
#[derive(Parser)]
#[command(name = "verikernel", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// The only command variant reads the four named inputs; clap parses and validates the command
// line before `run` opens any file and exits 2 on unknown subcommands or unexpected arguments.
// `tests/inspect.rs::inspect_cli_rejects_removed_commands_and_flags` pins that rejection.
#[derive(Subcommand)]
enum Command {
    /// Parse inputs for inspection only. Does not verify, assemble or publish a kernel.
    Inspect {
        /// Canonical straight-line PTX 8.7 source.
        #[arg(long)]
        ptx: PathBuf,
        /// Rust math functions (parsed, not executed).
        #[arg(long)]
        math: PathBuf,
        /// Operator manifest JSON for the Rust functions.
        #[arg(long)]
        spec: PathBuf,
        /// Launch JSON with entry, target_sm, block, grid and ordered {name, buffer} params.
        #[arg(long)]
        launch: PathBuf,
    },
}

// Read one UTF-8 input file. The error includes the path but no file is opened for writing.
fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))
}

// Data flow of the public command: read the four files, hand `(ptx, math, spec, launch)` to
// `verikernel_cli::inspect`, then print the bound launch metadata, each parameter, the parsed
// `KernelProgram` and the deterministic `FrozenOpSpec` JSON projection. `inspect` returning
// `Ok` means only that the untrusted conversion and binding succeeded; it proves nothing about
// operator correctness, hardware behavior, assembled bytes or authorization.
fn run() -> Result<(), String> {
    let Command::Inspect {
        ptx,
        math,
        spec,
        launch,
    } = Cli::parse().command;
    // Read errors and conversion errors both use `?`; `main` turns every error into stderr plus
    // exit status 2. `inspect` reports math/manifest failures as `math/spec: ...` diagnostics, and
    // launch or PTX failures with their own messages.
    let inputs = inspect(&read(&ptx)?, &read(&math)?, &read(&spec)?, &read(&launch)?)?;
    let launch = inputs.launch();
    let spec = inputs.frozen().to_json_value();
    // The first line is the fixed inspection banner, never `PASS` or `FAIL`. The rest is a
    // human-readable dump of typed data; nothing is written to disk or assembled.
    println!("INSPECT ONLY · not verified");
    // `entry_name` and `param.name` are byte vectors in `CoreLaunch`. `inspect` has already
    // required ASCII identifiers, and lossy decoding here only avoids panicking while printing.
    // `param.kind` is `CoreParamKind::Ptr { buf_id }`: parameter order follows the PTX `.param`
    // list, while `buf_id` indexes the manifest's declared buffer order; the two can differ.
    println!(
        "entry={} target={:?} block={:?} grid={:?}",
        String::from_utf8_lossy(&launch.entry_name),
        launch.target_arch,
        launch.block,
        launch.grid
    );
    for param in &launch.params {
        println!(
            "param[{}] {}: {:?}",
            param.param_id,
            String::from_utf8_lossy(&param.name),
            param.kind
        );
    }
    println!("{:#?}\n{spec:#}", inputs.program());
    Ok(())
}

// Exit 0 means inspection parsed and bound its inputs; every input error prints
// `input error: ...` to stderr and exits 2 (clap uses the same usage-error status). There is no
// explicit exit-1 verdict path in this binary.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("input error: {error}");
            ExitCode::from(2)
        }
    }
}
