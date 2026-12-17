set working-directory := '..'

veriengine_pkgs := "-p veriengine-pool -p veriengine-step -p veriengine-weights -p veriengine-opt -p veriengine-contract -p veriengine-cuda -p veriengine-runtime -p veriengine-verify -p veriengine-bench -p veriengine-sim -p veriengine-cli -p veriengine -p veriengine-testing -p veriengine-model-package-template -p veriengine-policy-template -p veriengine-topology-template"

[private]
default:
    @just --list check

# Full VeriEngine CPU gate (zero GPU required): fmt + clippy + redline audits + CPU unit, property, and template tests.
veriengine:
    script/dev exec bash -euo pipefail -c '\
        cargo fmt {{veriengine_pkgs}} -- --check && \
        cargo clippy -p veriengine -p veriengine-testing --no-default-features --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
        cargo clippy {{veriengine_pkgs}} --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
        ast-grep test -c veriengine/sgconfig.yml --skip-snapshot-tests && \
        ./veriengine/scripts/audit-redlines.sh && \
        python3 veriengine/scripts/gen_public_api.py check . && \
        cargo test -p veriengine-pool -p veriengine-step -p veriengine-weights -p veriengine-opt -p veriengine-contract -p veriengine-verify -p veriengine-bench -p veriengine-sim && \
        cargo test -p veriengine-cuda --lib -- --skip ::gpu_tests:: && \
        cargo test -p veriengine-runtime --lib && \
        cargo test -p veriengine-cli --lib && \
        cargo test -p veriengine-model-package-template --lib && \
        cargo test -p veriengine-model-package-template --test cpu_gate && \
        cargo test -p veriengine-policy-template && \
        cargo test -p veriengine-topology-template --lib && \
        cargo test -p veriengine-topology-template --test cpu_gate && \
        bash templates/kernel/checks/pre_commit_gate.sh && \
        bash templates/step-graph/checks/pre_commit_gate.sh \
    '

# Optional veriengine-serve CPU gate (zero GPU required): fmt + clippy + redline audits + SimScheduler E2E HTTP/SSE tests.
serve:
    script/dev exec bash -euo pipefail -c '\
        cargo fmt -p veriengine-serve -- --check && \
        cargo clippy -p veriengine-serve -p veriengine -p veriengine-testing --features veriengine/serve,veriengine-testing/serve --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
        ./veriengine/scripts/audit-redlines.sh && \
        cargo test -p veriengine-serve \
    '

# Explicit single-GPU VeriEngine integration gate (fails explicitly if GPU or nvcc is unavailable).
# Run integration suites with `--test-threads=1` because process-global Blackwell CUPTI HES
# tracing (`cuptiActivityEnableHWTrace`) can deadlock concurrent CUDA Graph captures across threads.
gpu gpus="0":
    script/dev gpu {{gpus}} bash -euo pipefail -c '\
        cargo test -p veriengine-cuda --lib ::gpu_tests:: -- --nocapture && \
        cargo test -p veriengine-cuda --test gpu_runtime -- --test-threads=1 --nocapture && \
        cargo test -p veriengine-runtime --test gpu_cache_ops -- --test-threads=1 --nocapture && \
        cargo test -p veriengine-model-package-template --test gpu_toy -- --test-threads=1 --nocapture \
    '

# VeriCache formal gate (runs in veriengine-verify): Z3 verify + --no-cheating + AST/TCB audit + verusfmt check.
vericache:
    script/verify exec just --justfile vericache/Justfile check

# verikernel formal gate (runs in veriengine-verify): Z3 verify + --no-cheating + audit + verusfmt + hw-harness compile + clippy + CPU tests.
verikernel:
    script/verify exec just --justfile verikernel/Justfile check

# Compile the default verified VeriCache core crates without running proofs.
cache:
    script/dev exec cargo check

# Compile every monorepo workspace crate, including API, bench, Python, and VeriEngine crates.
workspace:
    script/dev exec cargo check --workspace

# Fast dev container image and toolchain smoke test.
smoke:
    script/dev exec bash -lc 'rustc --version && cargo --version && python3 --version && nvcc --version | tail -4 && ast-grep --version && just --version && rg --version'
