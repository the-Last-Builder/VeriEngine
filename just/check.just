set working-directory := '..'

veriengine_pkgs := "-p veriengine-pool -p veriengine-step -p veriengine-weights -p veriengine-opt -p veriengine-contract -p veriengine-cuda -p veriengine-runtime -p veriengine-verify -p veriengine-bench -p veriengine-sim -p veriengine-cli -p veriengine -p veriengine-testing -p veriengine-model-package-template -p veriengine-policy-template -p veriengine-topology-template"

[private]
default:
    @just --list check

# Full VeriEngine CPU gate (zero GPU required): fmt + clippy + redline audits + CPU unit, property, and template tests.
veriengine:
    script/dev exec bash -euo pipefail -c '\
        tmp=$(mktemp -d); pids=(); \
        cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -rf "$tmp"; }; \
        trap cleanup EXIT; \
        cargo fmt {{veriengine_pkgs}} -- --check >"$tmp/fmt.log" 2>&1 & pids+=($!); \
        ast-grep test -c veriengine/sgconfig.yml --skip-snapshot-tests >"$tmp/ast.log" 2>&1 & pids+=($!); \
        ./veriengine/scripts/audit-redlines.sh >"$tmp/redlines.log" 2>&1 & pids+=($!); \
        python3 veriengine/scripts/gen_public_api.py check . >"$tmp/api.log" 2>&1 & pids+=($!); \
        bash templates/kernel/checks/pre_commit_gate.sh >"$tmp/kernel.log" 2>&1 & pids+=($!); \
        bash templates/step-graph/checks/pre_commit_gate.sh >"$tmp/stepgraph.log" 2>&1 & pids+=($!); \
        failed=0; \
        { \
            cargo clippy -p veriengine -p veriengine-testing --no-default-features --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
            cargo clippy {{veriengine_pkgs}} --all-targets --no-deps -- -D warnings -D clippy::disallowed_types -D clippy::disallowed_methods && \
            cargo test -p veriengine-pool -p veriengine-step -p veriengine-weights -p veriengine-opt -p veriengine-contract -p veriengine-verify -p veriengine-bench -p veriengine-sim -p veriengine-policy-template && \
            cargo test -p veriengine-cuda -p veriengine-runtime -p veriengine-cli -p veriengine-model-package-template -p veriengine-topology-template --lib -- --skip ::gpu_tests:: && \
            cargo test -p veriengine-model-package-template -p veriengine-topology-template --test cpu_gate; \
        } || failed=1; \
        for pair in "0:fmt.log" "1:ast.log" "2:redlines.log" "3:api.log" "4:kernel.log" "5:stepgraph.log"; do \
            idx="${pair%%:*}"; log="$tmp/${pair#*:}"; \
            if ! wait "${pids[$idx]}"; then cat "$log" >&2; failed=1; else cat "$log"; fi; \
        done; \
        pids=(); exit "$failed" \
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

# Diff-aware scoped VeriKernel gate: runs only affected formatting, audits, clippy/tests, and --no-cheating roots.
affected base="dev/verikernel-ptx":
    script/verify exec just --justfile verikernel/Justfile check-affected "{{base}}"

# Compile the default verified VeriCache core crates without running proofs.
cache:
    script/dev exec cargo check

# Compile every monorepo workspace crate, including API, bench, Python, and VeriEngine crates.
workspace:
    script/dev exec cargo check --workspace

# Fast dev container image and toolchain smoke test.
smoke:
    script/dev exec bash -lc 'rustc --version && cargo --version && python3 --version && nvcc --version | tail -4 && ast-grep --version && just --version && rg --version'
