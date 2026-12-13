set working-directory := '..'

makos_pkgs := "-p makos-pool -p makos-step -p makos-contract -p makos-cuda -p makos-runtime -p makos-verify -p makos-cli -p makos-model-package-template"

[private]
default:
    @just --list fmt

# Format all makos runtime crates and gated starter templates.
makos:
    script/dev exec cargo fmt {{makos_pkgs}}

# Format the optional makos-serve edge crate.
serve:
    script/dev exec cargo fmt -p makos-serve

# Format every Rust/Verus source and test file across VeriCache (runs in makos-verify).
vericache:
    script/verify exec just --justfile vericache/Justfile fmt

# Format every Rust/Verus source and test file across verikernel (runs in makos-verify).
verikernel:
    script/verify exec bash -c 'cd verikernel && just fmt'
