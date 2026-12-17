set working-directory := '..'

[private]
default:
    @just --list build

# Build the pinned rootless-Podman development image (veriengine-dev).
dev:
    script/dev build

# Build the formal verification and deep soundness CI image (veriengine-verify, FROM veriengine-dev).
verify:
    script/verify build

# Build the GPU/CPU/RDMA profiling and observability image (veriengine-perf, FROM veriengine-dev).
perf:
    script/perf build

# Build the heavyweight Python/vLLM benchmark image (veriengine-bench, FROM veriengine-perf).
bench:
    script/bench build

# Build the core three images in dependency order (dev -> verify + perf).
core: dev verify perf

# Build all four images in dependency order (dev -> verify + perf -> bench).
all: dev verify perf bench
