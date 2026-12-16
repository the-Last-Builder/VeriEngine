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

//! `verikernel` CLI binary: formally verify Hopper/Blackwell PTX against `OpSpec` +
//! `LaunchBinding` (`verify`), derive fused mathematical `OpSpec`s + `StepGraph` fusion plans
//! (`fuse-spec`), and gate `.cubin` compilation + `makos` `OpCandidate`/`FusePatternSpec` emission
//! (`compile`).

use clap::error::ErrorKind;
use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::process::ExitCode;
use verikernel::smt::SolverMode;
use verikernel::spec::CastElisionPolicy;
use verikernel::verify::VerifyConfig;
use verikernel_cli::runner::{
    CompileArgs, FuseSpecArgs, FuseSpecMode, GraphVerifyArgs, VerifyArgs, format_cli_arg_error,
    parse_domains_csv, run_compile, run_fuse_spec, run_graph_verify, run_partition_compile,
    run_verify,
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

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CastElisionArg {
    Mathematical,
    Preserve,
}

impl From<CastElisionArg> for CastElisionPolicy {
    fn from(value: CastElisionArg) -> Self {
        match value {
            CastElisionArg::Mathematical => CastElisionPolicy::Mathematical,
            CastElisionArg::Preserve => CastElisionPolicy::Preserve,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "verikernel",
    version,
    about = "Formal PTX verification, mathematical OpSpec fusion, and verified cubin/makos compilation"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Verify a PTX kernel or check a final StepGraph against an independent model OpSpec.
    Verify {
        #[arg(long, required_unless_present = "graph")]
        ptx: Option<PathBuf>,
        #[arg(long)]
        spec: PathBuf,
        #[arg(long, required_unless_present = "graph")]
        launch: Option<PathBuf>,
        /// Check the completed graph, its launch bindings and its assembled modules.
        #[arg(long, conflicts_with_all = ["ptx", "launch"])]
        graph: Option<PathBuf>,
        /// Select one Step program. Optional when the graph has a single Step.
        #[arg(long, requires = "graph")]
        program: Option<String>,
        /// JSON mapping module names to PTX, specification and launch files.
        #[arg(long, requires = "graph")]
        evidence: Option<PathBuf>,
        /// Also replay one concrete JSON input with the PTX simulator and f64 reference.
        #[arg(long, requires = "graph")]
        sample: Option<PathBuf>,
        /// Require state ranges and output budgets to hold across repeated Step calls.
        #[arg(long, requires = "graph")]
        inductive: bool,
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
    /// .cubin for `launch.target_sm`, and optionally emit makos OpCandidate / FusePatternSpec /
    /// OptRecipe artifacts.
    Compile {
        #[arg(long, required_unless_present = "partition")]
        ptx: Option<PathBuf>,
        #[arg(long)]
        spec: PathBuf,
        #[arg(long, required_unless_present = "partition")]
        launch: Option<PathBuf>,
        #[arg(long, required_unless_present = "partition")]
        out_cubin: Option<PathBuf>,
        /// Compile a named cut of --spec using two PTX/launch pairs from a JSON request.
        #[arg(long, requires = "out_dir", conflicts_with_all = ["ptx", "launch", "out_cubin",
            "out_candidate", "fusion_plan", "out_fuse_pattern", "out_recipe", "op", "module_name"])]
        partition: Option<PathBuf>,
        /// New directory for the checked partition, cubins, certificates and candidate.json.
        #[arg(long, requires = "partition")]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        out_candidate: Option<PathBuf>,
        #[arg(long)]
        fusion_plan: Option<PathBuf>,
        #[arg(long)]
        out_fuse_pattern: Option<PathBuf>,
        #[arg(long)]
        out_recipe: Option<PathBuf>,
        #[arg(long)]
        op: Option<String>,
        #[arg(long)]
        module_name: Option<String>,
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        #[arg(long)]
        json: bool,
    },
    /// Deterministically fuse component OpSpecs under mathematical composition semantics
    /// (standalone via `--request` or driven by a verified makos `StepGraph` via `--graph`).
    FuseSpec {
        /// Standalone Layer 1 JSON fusion request manifest.
        #[arg(long, conflicts_with_all = ["graph", "program", "ops", "specs", "fused_op", "out_plan"])]
        request: Option<PathBuf>,
        /// Layer 2 makos `StepGraph` JSON file.
        #[arg(long)]
        graph: Option<PathBuf>,
        /// Target `Step` program name inside `--graph`.
        #[arg(long)]
        program: Option<String>,
        /// Comma-separated contiguous op sequence to fuse (e.g. `residual_add,rmsnorm`).
        #[arg(long)]
        ops: Option<String>,
        /// Directory of `<op>.json` / `<op>/spec.json` files or a JSON spec-map manifest.
        #[arg(long)]
        specs: Option<PathBuf>,
        /// Resulting fused operator name (required with `--graph`).
        #[arg(long)]
        fused_op: Option<String>,
        /// Fuse all matching occurrences in `--program` (default `true`).
        #[arg(long, default_value_t = true, action = ArgAction::Set)]
        all_occurrences: bool,
        /// Policy for internal storage-epilogue casts (`mathematical` or `preserve`).
        #[arg(long, value_enum, default_value_t = CastElisionArg::Mathematical)]
        cast_elision: CastElisionArg,
        /// Destination path for the machine-derived fused `OpSpec` JSON.
        #[arg(long)]
        out_spec: PathBuf,
        /// Optional destination path for the tamper-evident `FusionPlan` JSON (with `--graph`).
        #[arg(long)]
        out_plan: Option<PathBuf>,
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
                Some("fuse-spec") => "fuse-spec",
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
            graph,
            program,
            evidence,
            sample,
            inductive,
            solver,
            require,
            timeout_ms,
            json,
        } => {
            let solver_mode = SolverMode::from(solver);
            match (parse_domains_csv(&require), graph, ptx, launch) {
                (Ok(domains), Some(path), None, None)
                    if solver_mode == SolverMode::Dual
                        && domains == VerifyConfig::default().required_domains =>
                {
                    run_graph_verify(&GraphVerifyArgs {
                        spec,
                        graph: path,
                        program,
                        evidence,
                        sample,
                        inductive,
                        timeout_ms,
                        json,
                    })
                }
                (Ok(domains), None, Some(ptx), Some(launch)) => run_verify(&VerifyArgs {
                    ptx_path: ptx,
                    spec_path: spec,
                    launch_path: launch,
                    solver: solver_mode,
                    required_domains: domains,
                    timeout_ms,
                    json,
                }),
                (Err(msg), ..) => format_cli_arg_error("verify", Some(solver_mode), msg, json),
                _ => format_cli_arg_error(
                    "verify",
                    Some(solver_mode),
                    "graph verification requires both solvers and all five domains".into(),
                    json,
                ),
            }
        }
        Command::Compile {
            ptx,
            spec,
            launch,
            out_cubin,
            partition,
            out_dir,
            out_candidate,
            fusion_plan,
            out_fuse_pattern,
            out_recipe,
            op,
            module_name,
            timeout_ms,
            json,
        } => match (partition, out_dir, ptx, launch, out_cubin) {
            (Some(request), Some(dir), None, None, None) => {
                run_partition_compile(&spec, &request, &dir, timeout_ms, json)
            }
            (None, None, Some(ptx_path), Some(launch_path), Some(out_cubin)) => {
                run_compile(&CompileArgs {
                    ptx_path,
                    spec_path: spec,
                    launch_path,
                    out_cubin,
                    out_candidate,
                    fusion_plan,
                    out_fuse_pattern,
                    out_recipe,
                    op_name: op,
                    module_name,
                    timeout_ms,
                    json,
                })
            }
            _ => format_cli_arg_error(
                "compile",
                Some(SolverMode::Dual),
                "provide --ptx, --launch and --out-cubin or --partition and --out-dir".into(),
                json,
            ),
        },
        Command::FuseSpec {
            request,
            graph,
            program,
            ops,
            specs,
            fused_op,
            all_occurrences,
            cast_elision,
            out_spec,
            out_plan,
            json,
        } => {
            if let Some(request_path) = request {
                run_fuse_spec(&FuseSpecArgs {
                    mode: FuseSpecMode::Standalone { request_path },
                    out_spec,
                    json,
                })
            } else {
                match (graph, program, ops, specs, fused_op) {
                    (
                        Some(graph_path),
                        Some(program),
                        Some(ops_csv),
                        Some(specs_path),
                        Some(fused_op),
                    ) => {
                        let op_sequence: Vec<String> = ops_csv
                            .split(',')
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                            .collect();
                        run_fuse_spec(&FuseSpecArgs {
                            mode: FuseSpecMode::StepGraph {
                                graph_path,
                                program,
                                op_sequence,
                                specs_path,
                                fused_op,
                                all_occurrences,
                                cast_elision: CastElisionPolicy::from(cast_elision),
                                out_plan,
                            },
                            out_spec,
                            json,
                        })
                    }
                    _ => format_cli_arg_error(
                        "fuse-spec",
                        None,
                        "specify either `--request <manifest.json>` or all of `--graph`, `--program`, `--ops`, `--specs`, and `--fused-op`".to_owned(),
                        json,
                    ),
                }
            }
        }
    };

    print!("{}", outcome.stdout);
    let code = u8::try_from(outcome.exit_code()).unwrap_or(1);
    ExitCode::from(code)
}
