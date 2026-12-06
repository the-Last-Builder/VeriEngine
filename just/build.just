set working-directory := '..'

[private]
default:
    @just --list build

# Build the pinned rootless-Podman development image (makos-dev).
dev:
    script/dev build

# Build the formal verification and deep soundness CI image (makos-verify, FROM makos-dev).
verify:
    script/verify build

# Build the GPU/CPU/RDMA profiling and observability image (makos-perf, FROM makos-dev).
perf:
    script/perf build

# Build the heavyweight Python/vLLM benchmark image (makos-bench, FROM makos-perf).
bench:
    script/bench build

# Build the core three images in dependency order (dev -> verify + perf).
core: dev verify perf

# Build all four images in dependency order (dev -> verify + perf -> bench).
all: dev verify perf bench
