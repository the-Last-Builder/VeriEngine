set working-directory := '..'

makos_pkgs := "-p makos-pool -p makos-step -p makos-weights -p makos-opt -p makos-contract -p makos-cuda -p makos-runtime -p makos-verify -p makos-bench -p makos-sim -p makos-cli -p makos -p makos-testing -p makos-model-package-template -p makos-policy-template -p makos-topology-template"

[private]
default:
    @just --list check

# Full makos CPU gate (zero GPU required): fmt + clippy + redline audits + CPU unit, property, and template tests.
makos:
    script/dev exec bash -euo pipefail -c '\
        cargo fmt {{makos_pkgs}} -- --check && \
        cargo clippy -p makos -p makos-testing --no-default-features --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
        cargo clippy {{makos_pkgs}} --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
        ast-grep test -c makos/sgconfig.yml --skip-snapshot-tests && \
        ./makos/scripts/audit-redlines.sh && \
        python3 makos/scripts/gen_public_api.py check . && \
        cargo test -p makos-pool -p makos-step -p makos-weights -p makos-opt -p makos-contract -p makos-verify -p makos-bench -p makos-sim && \
        cargo test -p makos-cuda --lib -- --skip ::gpu_tests:: && \
        cargo test -p makos-runtime --lib && \
        cargo test -p makos-cli --lib && \
        cargo test -p makos-model-package-template --lib && \
        cargo test -p makos-model-package-template --test cpu_gate && \
        cargo test -p makos-policy-template && \
        cargo test -p makos-topology-template --lib && \
        cargo test -p makos-topology-template --test cpu_gate && \
        bash templates/kernel/checks/pre_commit_gate.sh && \
        bash templates/step-graph/checks/pre_commit_gate.sh \
    '

# Optional makos-serve CPU gate (zero GPU required): fmt + clippy + redline audits + SimScheduler E2E HTTP/SSE tests.
serve:
    script/dev exec bash -euo pipefail -c '\
        cargo fmt -p makos-serve -- --check && \
        cargo clippy -p makos-serve -p makos -p makos-testing --features makos/serve,makos-testing/serve --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
        ./makos/scripts/audit-redlines.sh && \
        cargo test -p makos-serve \
    '

# Explicit single-GPU makos integration gate (fails explicitly if GPU or nvcc is unavailable).
# Run integration suites with `--test-threads=1` because process-global Blackwell CUPTI HES
# tracing (`cuptiActivityEnableHWTrace`) can deadlock concurrent CUDA Graph captures across threads.
gpu gpus="0":
    script/dev gpu {{gpus}} bash -euo pipefail -c '\
        cargo test -p makos-cuda --lib ::gpu_tests:: -- --nocapture && \
        cargo test -p makos-cuda --test gpu_runtime -- --test-threads=1 --nocapture && \
        cargo test -p makos-runtime --test gpu_cache_ops -- --test-threads=1 --nocapture && \
        cargo test -p makos-model-package-template --test gpu_toy -- --test-threads=1 --nocapture \
    '

# VeriCache formal fast gate (runs in makos-verify): Z3 verify + --no-cheating + AST/TCB audit + verusfmt check.
vericache:
    script/verify exec just --justfile vericache/Justfile check

# VeriCache high-assurance dual-SMT gate (runs in makos-verify): (Z3 AND CVC5) verify + audit + verusfmt check.
vericache-dual:
    script/verify exec just --justfile vericache/Justfile check-dual

# verikernel formal fast gate (runs in makos-verify): Z3 verify + --no-cheating + audit + verusfmt + hw-harness compile + clippy + CPU tests.
verikernel:
    script/verify exec just --justfile verikernel/Justfile check

# verikernel high-assurance dual-SMT gate (runs in makos-verify): (Z3 AND CVC5) verify + audit + verusfmt + hw-harness compile + clippy + CPU tests.
verikernel-dual:
    script/verify exec just --justfile verikernel/Justfile check-dual

# Compile the default verified VeriCache core crates without running proofs.
cache:
    script/dev exec cargo check

# Compile every monorepo workspace crate, including API, bench, Python, and makos crates.
workspace:
    script/dev exec cargo check --workspace

# Fast dev container image and toolchain smoke test.
smoke:
    script/dev exec bash -lc 'rustc --version && cargo --version && python3 --version && nvcc --version | tail -4 && ast-grep --version && just --version && rg --version'
