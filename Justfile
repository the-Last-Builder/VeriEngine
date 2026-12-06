mod check 'just/check.just'
mod audit 'just/audit.just'
mod fmt 'just/fmt.just'
mod verify 'just/verify.just'
mod perf 'just/perf.just'
mod bench 'just/bench.just'
mod build 'just/build.just'

[private]
default:
    @just --list --list-submodules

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
