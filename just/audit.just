set working-directory := '..'

[private]
default:
    @just --list audit

# Run ast-grep rule self-tests, redline scans, and Cargo dependency audits for makos.
makos:
    script/dev exec bash -lc 'ast-grep test -c makos/sgconfig.yml --skip-snapshot-tests && ./makos/scripts/audit-redlines.sh'

# Regenerate all workspace crate-local `clippy.toml` files from `TIER_POLICIES` in `makos/scripts/audit_core.py`.
sync-clippy:
    script/dev exec python3 makos/scripts/audit_core.py sync-clippy .

# Run tree-sitter-verus ast-grep rule tests and TCB whitelist audits across VeriCache (runs in makos-verify).
vericache:
    script/verify exec just --justfile vericache/Justfile audit

# Audit a standalone model package repository against model-package redlines.
package repo:
    @abs="$(realpath -m "{{repo}}")"; \
    case "$abs" in \
        "$PWD"/*) rel="$(realpath --relative-to="$PWD" "$abs")"; script/dev exec ./makos/scripts/audit-package.sh "$rel" ;; \
        *) MAKOS_EXTRA_MOUNTS="$abs:$PWD" script/dev exec ./makos/scripts/audit-package.sh "$abs" ;; \
    esac
