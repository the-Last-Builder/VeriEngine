set working-directory := '..'

[private]
default:
    @just --list audit

# Run ast-grep rule self-tests, redline scans, Cargo dependency audits, and API/schema drift checks for VeriEngine.
veriengine:
    script/dev exec bash -euo pipefail -c 'ast-grep test -c veriengine/sgconfig.yml --skip-snapshot-tests && ./veriengine/scripts/audit-redlines.sh && python3 veriengine/scripts/gen_public_api.py check .'

# Regenerate all workspace crate-local `clippy.toml` files from `TIER_POLICIES` in `veriengine/scripts/audit_core.py`.
sync-clippy:
    script/dev exec python3 veriengine/scripts/audit_core.py sync-clippy .

# Refresh `veriengine/scripts/metrics_baseline.json` static debt ratchet thresholds.
sync-metrics:
    script/dev exec python3 veriengine/scripts/audit_core.py sync-metrics .

# Regenerate role-scoped `veriengine/{sdk,testing}/api/*` headers/schemas and `verikernel/dsl/PUBLIC_API.rs` from compiler `rustdoc` JSON.
sync-api:
    script/dev exec bash -euo pipefail -c 'python3 veriengine/scripts/gen_public_api.py write . && python3 verikernel/scripts/gen_dsl_api.py write .'

# Verify `veriengine/{sdk,testing}/api/*` and `verikernel/dsl/PUBLIC_API.rs` match compiler `rustdoc` JSON byte-for-byte with zero leaks, doc drift, or reachability gaps.
api:
    script/dev exec bash -euo pipefail -c 'python3 veriengine/scripts/gen_public_api.py check . && python3 verikernel/scripts/gen_dsl_api.py check .'

# Run tree-sitter-verus ast-grep rule tests and TCB whitelist audits across VeriCache (runs in veriengine-verify).
vericache:
    script/verify exec just --justfile vericache/Justfile audit

# Run VeriKernel rule tests, the Minimal-TCB audit and DSL isolation checks in veriengine-verify.
verikernel:
    script/verify exec just --justfile verikernel/Justfile audit

# Audit a standalone model package repository against model-package redlines.
package repo:
    @abs="$(realpath -m "{{repo}}")"; \
    case "$abs" in \
        "$PWD"/*) rel="$(realpath --relative-to="$PWD" "$abs")"; script/dev exec ./veriengine/scripts/audit-package.sh "$rel" ;; \
        *) VERIENGINE_EXTRA_MOUNTS="$abs:$PWD" script/dev exec ./veriengine/scripts/audit-package.sh "$abs" ;; \
    esac
