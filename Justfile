default:
    @just --list

# Build the pinned rootless-Podman development image.
build:
    script/dev build

# Open a CPU-only shell in the dev container.
shell:
    script/dev shell

# Run a command in the CPU-only dev container.
exec +cmd:
    script/dev exec bash -lc {{quote(cmd)}}

# Open a GPU shell in the dev container (example: just gpu-shell 0).
gpu-shell gpus="0":
    script/dev gpu-shell {{gpus}}

# Run a command with explicit GPU access (example: just gpu 0 nvidia-smi).
gpu gpus +cmd:
    script/dev gpu {{gpus}} bash -lc {{quote(cmd)}}

# Build the heavyweight benchmark image (not part of the default dev loop).
bench-build:
    script/dev bench-build

# Open a CPU-only shell in the benchmark container.
bench-shell:
    script/dev bench-shell

# Run a benchmark-container command with explicit GPU access.
bench-gpu gpus +cmd:
    script/dev bench-gpu {{gpus}} bash -lc {{quote(cmd)}}

# Fast image/toolchain smoke test.
smoke:
    script/dev exec bash -lc 'rustc --version && cargo --version && python3 --version && nvcc --version | tail -4 && verus --version && z3 --version && ast-grep --version && just --version && rg --version'

# Compile the verified VeriCache core crates without running proofs.
cache-check:
    script/dev exec cargo check

# Compile every monorepo workspace crate, including API, bench, and Python edges.
workspace-check:
    script/dev exec cargo check --workspace

# Format all makos runtime crates and gated starter templates.
makos-fmt:
    script/dev exec cargo fmt -p makos-pool -p makos-step -p makos-contract -p makos-cuda -p makos-verify -p makos-cli -p makos-model-package-template

# Run ast-grep rule self-tests, redline scans, and Cargo dependency audits for makos.
makos-audit:
    script/dev exec bash -lc 'ast-grep test -c makos/sgconfig.yml --skip-snapshot-tests && ./makos/scripts/audit-redlines.sh'

# Full makos CPU gate (zero GPU required): fmt + clippy + redline audits + all CPU unit and property tests.
makos-check:
    script/dev exec bash -lc 'cargo fmt -p makos-pool -p makos-step -p makos-contract -p makos-cuda -p makos-verify -p makos-cli -p makos-model-package-template -- --check && cargo clippy -p makos-pool -p makos-step -p makos-contract -p makos-cuda -p makos-verify -p makos-cli -p makos-model-package-template --all-targets --no-deps -- -D warnings && ast-grep test -c makos/sgconfig.yml --skip-snapshot-tests && ./makos/scripts/audit-redlines.sh && cargo test -p makos-pool -p makos-step -p makos-contract -p makos-verify && cargo test -p makos-cuda --lib -- --skip ::gpu_tests:: && cargo test -p makos-cli --lib && cargo test -p makos-model-package-template --lib && cargo test -p makos-model-package-template --test cpu_gate'

# Explicit single-GPU integration gate (fails explicitly if GPU or nvcc is unavailable).
makos-gpu-check gpus="0":
    script/dev gpu {{gpus}} bash -lc 'cargo test -p makos-cuda --lib ::gpu_tests:: -- --nocapture && cargo test -p makos-cuda --test gpu_runtime -- --nocapture && cargo test -p makos-model-package-template --test gpu_toy -- --nocapture'
