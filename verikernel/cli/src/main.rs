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

//! Command-line interface to the certified checker and PTX emitter.

use clap::Parser;
use clap::error::ErrorKind;
use std::process::ExitCode;
use verikernel_cli::certified::{Command, argument_error};

#[derive(Parser)]
#[command(
    name = "verikernel",
    version,
    about = "Certify VKIR or lifted PTX and emit canonical PTX or a zero-spill cubin"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

fn main() -> ExitCode {
    let outcome = match Cli::try_parse() {
        Ok(cli) => cli.command.run(),
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) =>
        {
            eprint!("{err}");
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            let command = match std::env::args_os()
                .nth(1)
                .as_deref()
                .and_then(|s| s.to_str())
            {
                Some("compile") => "compile",
                Some("verify") => "verify",
                _ => "cli",
            };
            argument_error(
                command,
                err.to_string().trim().to_owned(),
                std::env::args_os().any(|s| s == "--json"),
            )
        }
    };
    print!("{}", outcome.stdout);
    ExitCode::from(outcome.exit_code)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &str) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("verikernel").chain(args.split_ascii_whitespace()))
    }

    #[test]
    fn both_commands_require_one_kernel_and_a_contract() {
        for command in ["verify", "compile --out-cubin c"] {
            let base = format!("{command} --spec s --launch l");
            assert!(parse(&base).is_err());
            assert!(parse(&format!("{base} --ptx p --ir i")).is_err());
            for kernel in ["--ir i", "--ptx p"] {
                assert!(parse(&format!("{command} {kernel} --spec s")).is_err());
                assert!(parse(&format!("{command} {kernel} --launch l")).is_err());
                parse(&format!(
                    "{base} {kernel} --proof w --out-proof o --out-ptx p --json"
                ))
                .unwrap();
            }
        }
        let projections = "verify --lifted --ptx p --spec s --launch l";
        parse(projections).unwrap();
        for flag in ["--proof", "--out-proof", "--out-ptx"] {
            assert!(parse(&format!("{projections} {flag} path")).is_err());
        }
        assert!(parse("verify --lifted --ir i --spec s --launch l").is_err());
        assert!(parse("compile --lifted --ptx p --spec s --launch l --out-cubin c").is_err());
        assert!(parse("compile --ir i --spec s --launch l").is_err());
        assert!(parse("verify --ir i --spec s --launch l --out-attestation a").is_err());
    }
}
