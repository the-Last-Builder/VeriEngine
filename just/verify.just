set working-directory := '..'

veriengine_cpu_pkgs := "-p veriengine-pool -p veriengine-step -p veriengine-contract -p veriengine-verify"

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

# Smoke check all installed verification toolchains (Verus, Z3, nightly miri, nextest, llvm-cov, mutants, fuzz).
smoke:
    script/verify exec bash -lc 'rustc --version && verus --version && z3 --version && verusfmt --version && cargo +"$VERIENGINE_RUST_NIGHTLY" --version && cargo +"$VERIENGINE_RUST_NIGHTLY" miri --version && cargo nextest --version && cargo llvm-cov --version && cargo mutants --version && cargo fuzz --version && clang --version | head -n 1 && jq --version'

# VeriCache formal gate: Z3 verify + --no-cheating + AST/TCB audit + verusfmt check.
vericache:
    script/verify exec just --justfile vericache/Justfile check

# Run Miri UB checks on pure-CPU VeriEngine crates (override target args as needed).
miri *args:
    script/verify exec bash -euo pipefail -c 'cargo +"$VERIENGINE_RUST_NIGHTLY" miri test {{ if args == "" { veriengine_cpu_pkgs } else { args } }}'

# Run cargo-nextest on pure-CPU VeriEngine crates (or pass custom nextest args).
nextest *args:
    script/verify exec bash -euo pipefail -c 'cargo nextest run {{ if args == "" { veriengine_cpu_pkgs } else { args } }}'

# Generate LLVM branch/line coverage summary for pure-CPU VeriEngine crates (or pass custom llvm-cov args).
cov *args:
    script/verify exec bash -euo pipefail -c 'cargo llvm-cov {{ if args == "" { veriengine_cpu_pkgs } else { args } }}'

# Run mutation testing with cargo-mutants (defaults to veriengine-step and veriengine-verify).
mutants *args:
    script/verify exec bash -euo pipefail -c 'cargo mutants {{ if args == "" { "-p veriengine-step -p veriengine-verify" } else { args } }}'

# Run NVIDIA compute-sanitizer (memcheck | racecheck | initcheck | synccheck) on single-GPU VeriEngine tests.
sanitizer gpus="0" tool="memcheck":
    script/verify gpu {{gpus}} bash -euo pipefail -c '\
        cargo test -p veriengine-cuda --test gpu_runtime --no-run && \
        bin="$(cargo test -p veriengine-cuda --test gpu_runtime --no-run --message-format=json | jq -r "select(.executable != null and .target.name == \"gpu_runtime\") | .executable" | tail -n 1)" && \
        compute-sanitizer --tool {{tool}} --error-exitcode 1 "$bin" --nocapture \
    '
