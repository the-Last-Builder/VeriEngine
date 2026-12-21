#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_codex_nonfast.sh [options]

Prepares an isolated git worktree (or reuses an existing one with --in-place),
verifies a non-fast CODEX_HOME configuration, and invokes codex exec with
configurable CODEX_MODEL (default: gpt-6.3-astra).

Options:
  --main <path>        Main git repository path (default: git rev-parse --show-toplevel)
  --worktree <path>    Target worktree directory (required)
  --branch <name>      Branch name to create/reset at --base (required unless --in-place)
  --base <rev>         Base commit/ref for worktree creation (default: main)
  --prompt-file <path> Prompt file passed to codex exec (required)
  --out <path>         Output summary markdown path (required)
  --codex-home <path>  Dedicated CODEX_HOME directory (default: <worktree>/../codex_home_standard)
  --model <name>       Codex model name (default: ${CODEX_MODEL:-gpt-6.3-astra})
  --in-place           Reuse existing --worktree without resetting branch/files
  --allow-fast         Permit service_tier="fast" (requires explicit authorization)
  --dry-run            Validate config and print command without executing codex
  -h, --help           Show this help message
EOF
}

MAIN_REPO=""
WORKTREE=""
BRANCH=""
BASE="main"
PROMPT_FILE=""
OUT_FILE=""
CODEX_HOME_DIR=""
MODEL="${CODEX_MODEL:-gpt-6.3-astra}"
IN_PLACE=0
ALLOW_FAST=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --main) MAIN_REPO="$2"; shift 2 ;;
    --worktree) WORKTREE="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    --prompt-file) PROMPT_FILE="$2"; shift 2 ;;
    --out) OUT_FILE="$2"; shift 2 ;;
    --codex-home) CODEX_HOME_DIR="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --in-place) IN_PLACE=1; shift ;;
    --allow-fast) ALLOW_FAST=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MAIN_REPO" ]]; then
  MAIN_REPO="$(git rev-parse --show-toplevel)"
fi
if [[ -z "$WORKTREE" || -z "$PROMPT_FILE" || -z "$OUT_FILE" ]]; then
  echo "FATAL: --worktree, --prompt-file, and --out are required." >&2
  usage >&2
  exit 2
fi
if [[ "$IN_PLACE" -eq 0 && -z "$BRANCH" ]]; then
  echo "FATAL: --branch is required unless --in-place is set." >&2
  exit 2
fi
if [[ ! -f "$PROMPT_FILE" ]]; then
  echo "FATAL: prompt file not found: $PROMPT_FILE" >&2
  exit 2
fi

if [[ -z "$CODEX_HOME_DIR" ]]; then
  CODEX_HOME_DIR="$(dirname "$WORKTREE")/codex_home_standard"
fi

# Provision a dedicated non-fast CODEX_HOME when absent
if [[ "$DRY_RUN" -eq 0 || -d "$CODEX_HOME_DIR" ]]; then
  if [[ ! -d "$CODEX_HOME_DIR" && "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$CODEX_HOME_DIR"
    if [[ -f "${HOME}/.codex/auth.json" ]]; then
      cp -p "${HOME}/.codex/auth.json" "$CODEX_HOME_DIR/auth.json"
    fi
    if [[ -f "${HOME}/.codex/config.toml" ]]; then
      grep -Ev '^[[:space:]]*service_tier[[:space:]]*=' "${HOME}/.codex/config.toml" > "$CODEX_HOME_DIR/config.toml" || true
    fi
  fi
fi

if [[ "$ALLOW_FAST" -eq 0 && -f "$CODEX_HOME_DIR/config.toml" ]]; then
  if grep -Eq 'service_tier[[:space:]]*=[[:space:]]*"fast"' "$CODEX_HOME_DIR/config.toml"; then
    echo "FATAL: service_tier=\"fast\" detected in $CODEX_HOME_DIR/config.toml (pass --allow-fast only if explicitly authorized)." >&2
    exit 1
  fi
fi

export CODEX_HOME="$CODEX_HOME_DIR"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "DRY_RUN_OK"
  echo "  MAIN_REPO=$MAIN_REPO"
  echo "  WORKTREE=$WORKTREE (in_place=$IN_PLACE, branch=${BRANCH:-<existing>}, base=$BASE)"
  echo "  CODEX_HOME=$CODEX_HOME (allow_fast=$ALLOW_FAST)"
  echo "  MODEL=$MODEL"
  echo "  PROMPT_FILE=$PROMPT_FILE"
  echo "  OUT_FILE=$OUT_FILE"
  echo "  CMD: codex exec -m $MODEL --yolo -C $WORKTREE -o $OUT_FILE <prompt>"
  exit 0
fi

if [[ "$IN_PLACE" -eq 0 ]]; then
  if [[ -d "$WORKTREE" ]]; then
    git -C "$MAIN_REPO" worktree remove --force "$WORKTREE" || rm -rf "$WORKTREE"
  fi
  git -C "$MAIN_REPO" branch -f "$BRANCH" "$BASE"
  git -C "$MAIN_REPO" worktree add "$WORKTREE" "$BRANCH"
  echo "CREATED $WORKTREE on $BRANCH at $(git -C "$WORKTREE" rev-parse HEAD)"
else
  if [[ ! -d "$WORKTREE" ]]; then
    echo "FATAL: --in-place specified but worktree does not exist: $WORKTREE" >&2
    exit 2
  fi
  echo "REUSING $WORKTREE at $(git -C "$WORKTREE" rev-parse HEAD)"
fi

mkdir -p "$(dirname "$OUT_FILE")"
PROMPT_TEXT="$(cat "$PROMPT_FILE")"
codex exec -m "$MODEL" --yolo -C "$WORKTREE" -o "$OUT_FILE" "$PROMPT_TEXT"
echo "=== CODEX COMPLETE ($MODEL) ==="
git -C "$WORKTREE" log --oneline -n 3
if [[ -f "$OUT_FILE" ]]; then
  cat "$OUT_FILE"
fi
