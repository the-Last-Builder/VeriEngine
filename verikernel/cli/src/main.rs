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

//! `verikernel` CLI binary: formally verify `sm_120`/`sm_120a` PTX against `OpSpec` +
//! `LaunchBinding` (`verify`) and gate `.cubin` compilation + `makos` `OpCandidate` emission
//! (`compile`).

use clap::error::ErrorKind;
use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::process::ExitCode;
use verikernel::smt::SolverMode;
use verikernel_cli::runner::{
    CompileArgs, VerifyArgs, format_cli_arg_error, parse_domains_csv, run_compile, run_verify,
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum SolverArg {
    Dual,
    Z3,
    Cvc5,
}

impl From<SolverArg> for SolverMode {
    fn from(value: SolverArg) -> Self {
        match value {
            SolverArg::Dual => SolverMode::Dual,
            SolverArg::Z3 => SolverMode::Z3,
            SolverArg::Cvc5 => SolverMode::Cvc5,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "verikernel",
    version,
    about = "Formal PTX verification and verified cubin/OpCandidate compilation for sm_120a"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Formally verify a PTX kernel against its OpSpec and LaunchBinding.
    Verify {
        #[arg(long)]
        ptx: PathBuf,
        #[arg(long)]
        spec: PathBuf,
        #[arg(long)]
        launch: PathBuf,
        #[arg(long, value_enum, default_value_t = SolverArg::Dual)]
        solver: SolverArg,
        #[arg(long, default_value = "contract,memory,sync,functional,numerics")]
        require: String,
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        #[arg(long)]
        json: bool,
    },
    /// Verify a PTX kernel under full dual-SMT across all 5 domains, compile it to a zero-spill
    /// .cubin for `launch.target_sm`, and optionally emit a makos OpCandidate.
    Compile {
        #[arg(long)]
        ptx: PathBuf,
        #[arg(long)]
        spec: PathBuf,
        #[arg(long)]
        launch: PathBuf,
        #[arg(long)]
        out_cubin: PathBuf,
        #[arg(long)]
        out_candidate: Option<PathBuf>,
        #[arg(long)]
        op: Option<String>,
        #[arg(long)]
        module_name: Option<String>,
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                print!("{err}");
                return ExitCode::SUCCESS;
            }
            let raw_args: Vec<String> = std::env::args().collect();
            let json = raw_args.iter().any(|a| a == "--json");
            let command = match raw_args.get(1).map(String::as_str) {
                Some("compile") => "compile",
                Some("verify") => "verify",
                _ => "cli",
            };
            let outcome =
                format_cli_arg_error(command, None, err.to_string().trim().to_owned(), json);
            print!("{}", outcome.stdout);
            return ExitCode::from(1);
        }
    };
    let outcome = match cli.command {
        Command::Verify {
            ptx,
            spec,
            launch,
            solver,
            require,
            timeout_ms,
            json,
        } => {
            let solver_mode = SolverMode::from(solver);
            match parse_domains_csv(&require) {
                Ok(domains) => run_verify(&VerifyArgs {
                    ptx_path: ptx,
                    spec_path: spec,
                    launch_path: launch,
                    solver: solver_mode,
                    required_domains: domains,
                    timeout_ms,
                    json,
                }),
                Err(msg) => format_cli_arg_error("verify", Some(solver_mode), msg, json),
            }
        }
        Command::Compile {
            ptx,
            spec,
            launch,
            out_cubin,
            out_candidate,
            op,
            module_name,
            timeout_ms,
            json,
        } => run_compile(&CompileArgs {
            ptx_path: ptx,
            spec_path: spec,
            launch_path: launch,
            out_cubin,
            out_candidate,
            op_name: op,
            module_name,
            timeout_ms,
            json,
        }),
    };

    print!("{}", outcome.stdout);
    let code = u8::try_from(outcome.exit_code()).unwrap_or(1);
    ExitCode::from(code)
}
