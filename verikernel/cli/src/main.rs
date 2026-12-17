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

#[derive(Parser)]
#[command(name = "verikernel", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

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

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))
}

fn run() -> Result<(), String> {
    let Command::Inspect {
        ptx,
        math,
        spec,
        launch,
    } = Cli::parse().command;
    let inputs = inspect(&read(&ptx)?, &read(&math)?, &read(&spec)?, &read(&launch)?)?;
    let launch = inputs.launch();
    let spec = inputs.frozen().to_json_value();
    println!("INSPECT ONLY · not verified");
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

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("input error: {error}");
            ExitCode::from(2)
        }
    }
}
