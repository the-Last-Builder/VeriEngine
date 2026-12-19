set working-directory := '..'

[private]
default:
    @just --list audit

# Run ast-grep rule self-tests, redline scans, Cargo dependency audits, and API/schema drift checks for VeriEngine.
veriengine:
    script/dev exec bash -euo pipefail -c '\
        tmp=$(mktemp -d); pids=(); \
        cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -rf "$tmp"; }; \
        trap cleanup EXIT; \
        ast-grep test -c veriengine/sgconfig.yml --skip-snapshot-tests >"$tmp/ast.log" 2>&1 & pids+=($!); \
        ./veriengine/scripts/audit-redlines.sh >"$tmp/redlines.log" 2>&1 & pids+=($!); \
        python3 veriengine/scripts/gen_public_api.py check . >"$tmp/api.log" 2>&1 & pids+=($!); \
        failed=0; \
        for pair in "0:ast.log" "1:redlines.log" "2:api.log"; do \
            idx="${pair%%:*}"; log="$tmp/${pair#*:}"; \
            if ! wait "${pids[$idx]}"; then cat "$log" >&2; failed=1; else cat "$log"; fi; \
        done; \
        pids=(); exit "$failed" \
    '

# Regenerate all workspace crate-local `clippy.toml` files from `TIER_POLICIES` in `veriengine/scripts/audit_core.py`.
sync-clippy:
    script/dev exec python3 veriengine/scripts/audit_core.py sync-clippy .

# Refresh `veriengine/scripts/metrics_baseline.json` static debt ratchet thresholds.
sync-metrics:
    script/dev exec python3 veriengine/scripts/audit_core.py sync-metrics .

# Regenerate role-scoped `veriengine/{sdk,testing}/api/*` headers/schemas and `verikernel/dsl/PUBLIC_API.rs` from compiler `rustdoc` JSON.
sync-api:
    script/dev exec bash -euo pipefail -c '\
        tmp=$(mktemp -d); pids=(); \
        cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -rf "$tmp"; }; \
        trap cleanup EXIT; \
        python3 veriengine/scripts/gen_public_api.py write . >"$tmp/public.log" 2>&1 & pids+=($!); \
        python3 verikernel/dsl/gen_dsl_api.py write . >"$tmp/dsl.log" 2>&1 & pids+=($!); \
        failed=0; \
        for pair in "0:public.log" "1:dsl.log"; do \
            idx="${pair%%:*}"; log="$tmp/${pair#*:}"; \
            if ! wait "${pids[$idx]}"; then cat "$log" >&2; failed=1; else cat "$log"; fi; \
        done; \
        pids=(); exit "$failed" \
    '

# Verify `veriengine/{sdk,testing}/api/*` and `verikernel/dsl/PUBLIC_API.rs` match compiler `rustdoc` JSON byte-for-byte with zero leaks, doc drift, or reachability gaps.
api:
    script/dev exec bash -euo pipefail -c '\
        tmp=$(mktemp -d); pids=(); \
        cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -rf "$tmp"; }; \
        trap cleanup EXIT; \
        python3 veriengine/scripts/gen_public_api.py check . >"$tmp/public.log" 2>&1 & pids+=($!); \
        python3 verikernel/dsl/gen_dsl_api.py check . >"$tmp/dsl.log" 2>&1 & pids+=($!); \
        failed=0; \
        for pair in "0:public.log" "1:dsl.log"; do \
            idx="${pair%%:*}"; log="$tmp/${pair#*:}"; \
            if ! wait "${pids[$idx]}"; then cat "$log" >&2; failed=1; else cat "$log"; fi; \
        done; \
        pids=(); exit "$failed" \
    '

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
