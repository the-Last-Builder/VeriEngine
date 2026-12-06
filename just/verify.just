set working-directory := '..'

makos_cpu_pkgs := "-p makos-pool -p makos-step -p makos-contract -p makos-verify"

[private]
default:
    @just --list verify

# Open a CPU-only shell in the verify container.
shell:
    script/verify shell

# Run a command in the CPU-only verify container.
exec +cmd:
    script/verify exec bash -lc {{quote(cmd)}}

# Open a GPU shell in the verify container (example: just verify gpu-shell 0).
gpu-shell gpus="0":
    script/verify gpu-shell {{gpus}}

# Run a verify-container command with explicit GPU access.
gpu gpus +cmd:
    script/verify gpu {{gpus}} bash -lc {{quote(cmd)}}

# Smoke check all installed verification toolchains (Verus, Z3, CVC5, nightly miri, nextest, llvm-cov, mutants, fuzz).
smoke:
    script/verify exec bash -lc 'rustc --version && verus --version && z3 --version && cvc5 --version | head -n 2 && verusfmt --version && cargo +"$MAKOS_RUST_NIGHTLY" --version && cargo +"$MAKOS_RUST_NIGHTLY" miri --version && cargo nextest --version && cargo llvm-cov --version && cargo mutants --version && cargo fuzz --version && clang --version | head -n 1 && jq --version'

# VeriCache formal fast gate: Z3 verify + --no-cheating + AST/TCB audit + verusfmt check.
vericache:
    script/verify exec just --justfile vericache/Justfile check

# VeriCache high-assurance dual-SMT gate: (Z3 AND CVC5) verify + audit + verusfmt check.
vericache-dual:
    script/verify exec just --justfile vericache/Justfile check-dual

# Run Miri UB checks on pure-CPU makos crates (override target args as needed).
miri *args:
    script/verify exec bash -euo pipefail -c 'cargo +"$MAKOS_RUST_NIGHTLY" miri test {{ if args == "" { makos_cpu_pkgs } else { args } }}'

# Run cargo-nextest on pure-CPU makos crates (or pass custom nextest args).
nextest *args:
    script/verify exec bash -euo pipefail -c 'cargo nextest run {{ if args == "" { makos_cpu_pkgs } else { args } }}'

# Generate LLVM branch/line coverage summary for pure-CPU makos crates (or pass custom llvm-cov args).
cov *args:
    script/verify exec bash -euo pipefail -c 'cargo llvm-cov {{ if args == "" { makos_cpu_pkgs } else { args } }}'

# Run mutation testing with cargo-mutants (defaults to makos-step and makos-verify).
mutants *args:
    script/verify exec bash -euo pipefail -c 'cargo mutants {{ if args == "" { "-p makos-step -p makos-verify" } else { args } }}'

# Run NVIDIA compute-sanitizer (memcheck | racecheck | initcheck | synccheck) on single-GPU makos tests.
sanitizer gpus="0" tool="memcheck":
    script/verify gpu {{gpus}} bash -euo pipefail -c '\
        cargo test -p makos-cuda --test gpu_runtime --no-run && \
        bin="$(cargo test -p makos-cuda --test gpu_runtime --no-run --message-format=json | jq -r "select(.executable != null and .target.name == \"gpu_runtime\") | .executable" | tail -n 1)" && \
        compute-sanitizer --tool {{tool}} --error-exitcode 1 "$bin" --nocapture \
    '
