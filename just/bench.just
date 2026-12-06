set working-directory := '..'

[private]
default:
    @just --list bench

# Open a CPU-only shell in the benchmark container.
shell:
    script/bench shell

# Run a command in the CPU-only benchmark container.
exec +cmd:
    script/bench exec bash -lc {{quote(cmd)}}

# Open a GPU shell in the benchmark container (example: just bench gpu-shell 0).
gpu-shell gpus="0":
    script/bench gpu-shell {{gpus}}

# Run a benchmark-container command with explicit GPU access (example: just bench gpu 0 nvidia-smi).
gpu gpus +cmd:
    script/bench gpu {{gpus}} bash -lc {{quote(cmd)}}
