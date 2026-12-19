set working-directory := '..'

veriengine_pkgs := "-p veriengine-pool -p veriengine-step -p veriengine-weights -p veriengine-opt -p veriengine-contract -p veriengine-cuda -p veriengine-runtime -p veriengine-verify -p veriengine-bench -p veriengine-sim -p veriengine-cli -p veriengine -p veriengine-testing -p veriengine-model-package-template -p veriengine-policy-template -p veriengine-topology-template"

[private]
default:
    @just --list fmt

# Format all VeriEngine runtime crates and gated starter templates.
veriengine:
    script/dev exec cargo fmt {{veriengine_pkgs}}

# Format the optional veriengine-serve edge crate.
serve:
    script/dev exec cargo fmt -p veriengine-serve

# Format every Rust/Verus source and test file across VeriCache (runs in veriengine-verify).
vericache:
    script/verify exec just --justfile vericache/Justfile fmt

# Format every Rust/Verus source and test file across verikernel (runs in veriengine-verify).
verikernel:
    script/verify exec bash -c 'cd verikernel && just fmt'
