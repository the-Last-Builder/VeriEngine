set working-directory := '..'

[private]
default:
    @just --list perf

# Open a CPU-only shell in the perf container (SYS_PTRACE + PERFMON enabled).
shell:
    script/perf shell

# Run a command in the CPU-only perf container.
exec +cmd:
    script/perf exec bash -lc {{quote(cmd)}}

# Open a GPU shell in the perf container (example: just perf gpu-shell 0).
gpu-shell gpus="0":
    script/perf gpu-shell {{gpus}}

# Run a perf-container command with explicit GPU access.
gpu gpus +cmd:
    script/perf gpu {{gpus}} bash -lc {{quote(cmd)}}

# Smoke check all installed profiling and observability toolchains.
smoke:
    script/perf exec bash -lc 'nsys --version && ncu --version && duckdb --version && sqlite3 --version && gdb --version | sed -n 1p && cuda-gdb --version | sed -n 1p && strace -V | sed -n 1p && hyperfine --version && inferno-collapse-perf --help | sed -n 1p && perf --version && command -v ib_read_bw && jq --version'

# Capture an Nsight Systems timeline on GPU and export a SQLite database for DuckDB/SQL queries.
nsys gpus="0" out="target/perf/trace" +cmd="":
    script/perf gpu {{gpus}} bash -euo pipefail -c '\
        mkdir -p "$(dirname "{{out}}")" && \
        nsys profile --trace=cuda,nvtx,osrt --force-overwrite=true -o "{{out}}" {{cmd}} && \
        nsys export --type=sqlite --force-overwrite=true -o "{{out}}.sqlite" "{{out}}.nsys-rep" \
    '

# Run Nsight Compute in CSV mode on GPU for machine-readable kernel metrics.
ncu gpus="0" +cmd="":
    script/perf gpu {{gpus}} bash -euo pipefail -c 'ncu --csv {{cmd}}'
