set working-directory := '..'

[private]
default:
    @just --list audit

# Run ast-grep rule self-tests, redline scans, Cargo dependency audits, and API/schema drift checks for makos.
makos:
    script/dev exec bash -euo pipefail -c 'ast-grep test -c makos/sgconfig.yml --skip-snapshot-tests && ./makos/scripts/audit-redlines.sh && python3 makos/scripts/gen_public_api.py check .'

# Regenerate all workspace crate-local `clippy.toml` files from `TIER_POLICIES` in `makos/scripts/audit_core.py`.
sync-clippy:
    script/dev exec python3 makos/scripts/audit_core.py sync-clippy .

# Refresh `makos/scripts/metrics_baseline.json` static debt ratchet thresholds.
sync-metrics:
    script/dev exec python3 makos/scripts/audit_core.py sync-metrics .

# Regenerate role-scoped `makos/{sdk,testing}/api/*` headers/schemas and `verikernel/dsl/PUBLIC_API.rs` from compiler `rustdoc` JSON.
sync-api:
    script/dev exec bash -euo pipefail -c 'python3 makos/scripts/gen_public_api.py write . && python3 verikernel/scripts/gen_dsl_api.py write .'

# Verify `makos/{sdk,testing}/api/*` and `verikernel/dsl/PUBLIC_API.rs` match compiler `rustdoc` JSON byte-for-byte with zero leaks, doc drift, or reachability gaps.
api:
    script/dev exec bash -euo pipefail -c 'python3 makos/scripts/gen_public_api.py check . && python3 verikernel/scripts/gen_dsl_api.py check .'

# Run tree-sitter-verus ast-grep rule tests and TCB whitelist audits across VeriCache (runs in makos-verify).
vericache:
    script/verify exec just --justfile vericache/Justfile audit

# Run tree-sitter-verus ast-grep rule tests and Zero-TCB / DSL isolation audits across verikernel (runs in makos-verify).
verikernel:
    script/verify exec just --justfile verikernel/Justfile audit

# Audit a standalone model package repository against model-package redlines.
package repo:
    @abs="$(realpath -m "{{repo}}")"; \
    case "$abs" in \
        "$PWD"/*) rel="$(realpath --relative-to="$PWD" "$abs")"; script/dev exec ./makos/scripts/audit-package.sh "$rel" ;; \
        *) MAKOS_EXTRA_MOUNTS="$abs:$PWD" script/dev exec ./makos/scripts/audit-package.sh "$abs" ;; \
    esac
