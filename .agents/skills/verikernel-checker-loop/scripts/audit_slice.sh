#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: audit_slice.sh [--repo <path>] [--base <git-rev>] [--blind-only]

Mechanically audits a VeriKernel checker slice worktree (committed base..HEAD
plus working-tree and untracked files) against loop redlines:
  - Frozen TCB & audit-tcb.sh immutability + TCB SHA-256 digests
  - Optional --blind-only restriction to verikernel/cli/tests/
  - Zero proof cheats, unsafe code, global --rlimit, or multicast SASS tokens
  - File size <= 300 LOC, <= 12 proof fns/file, <= 6 params/proof fn, rlimit <= 100
  - Advisory WARN on suspicious hardcoded model-width literals in check/src/

Options:
  --repo <path>   Target git repository or worktree (default: .)
  --base <rev>    Base commit/ref to diff against (default: main)
  --blind-only    Fail if any changed/untracked path lies outside verikernel/cli/tests/
  -h, --help      Show this help message
EOF
}

REPO="."
BASE="main"
BLIND_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    --blind-only) BLIND_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

python3 - "$REPO" "$BASE" "$BLIND_ONLY" <<'PY'
import hashlib
import re
import subprocess
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
base = sys.argv[2]
blind_only = sys.argv[3] == "1"

def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    )

def dir_sha256(rel: str) -> str:
    root = repo / rel
    if not root.exists():
        return "MISSING"
    files = sorted(p for p in root.rglob("*") if p.is_file())
    lines = []
    for p in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel_p = "./" + p.relative_to(root).as_posix()
        lines.append(f"{h}  {rel_p}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()

def strip_comments_and_strings(src: str) -> str:
    out = []
    i = 0
    n = len(src)
    block_depth = 0
    while i < n:
        if block_depth > 0:
            if src[i:i+2] == "/*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif src[i:i+2] == "*/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        if src[i:i+2] == "//":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if src[i:i+2] == "/*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if src[i] == '"':
            out.append(' ')
            i += 1
            while i < n:
                if src[i] == '\\':
                    out.append('  ')
                    i += 2
                    continue
                if src[i] == '"':
                    out.append(' ')
                    i += 1
                    break
                out.append('\n' if src[i] == '\n' else ' ')
                i += 1
            continue
        out.append(src[i])
        i += 1
    return "".join(out)

def parse_proof_fns(clean: str):
    results = []
    pat = re.compile(r"\bproof\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)")
    for m in pat.finditer(clean):
        name = m.group(1)
        i = m.end()
        n = len(clean)
        while i < n and clean[i].isspace():
            i += 1
        if i < n and clean[i] == "<":
            depth = 1
            i += 1
            while i < n and depth > 0:
                if clean[i] == "<":
                    depth += 1
                elif clean[i] == ">":
                    depth -= 1
                i += 1
        while i < n and clean[i].isspace():
            i += 1
        if i >= n or clean[i] != "(":
            results.append((name, 0))
            continue
        depth = 1
        start = i + 1
        i += 1
        while i < n and depth > 0:
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
            i += 1
        params_str = clean[start:i-1].strip()
        if not params_str:
            results.append((name, 0))
            continue
        count = 0
        cur = []
        d_p = d_b = d_c = d_a = 0
        for ch in params_str:
            if ch == "(": d_p += 1
            elif ch == ")": d_p -= 1
            elif ch == "[": d_b += 1
            elif ch == "]": d_b -= 1
            elif ch == "{": d_c += 1
            elif ch == "}": d_c -= 1
            elif ch == "<": d_a += 1
            elif ch == ">": d_a = max(0, d_a - 1)
            if ch == "," and d_p == 0 and d_b == 0 and d_c == 0 and d_a == 0:
                if "".join(cur).strip():
                    count += 1
                cur = []
            else:
                cur.append(ch)
        if "".join(cur).strip():
            count += 1
        results.append((name, count))
    return results

errors = []
warnings = []

base_sha = git("rev-parse", "--verify", base).strip()
head_sha = git("rev-parse", "--verify", "HEAD").strip()

committed = set(git("diff", "--name-only", f"{base_sha}..HEAD").splitlines())
unstaged = set(git("diff", "--name-only").splitlines())
staged = set(git("diff", "--cached", "--name-only").splitlines())
untracked = set(git("ls-files", "--others", "--exclude-standard").splitlines())
changed = sorted(p for p in (committed | unstaged | staged | untracked) if p)

base_files = set(git("ls-tree", "-r", "--name-only", base_sha).splitlines())

frozen_prefixes = (
    "verimath/model/",
    "verikernel/model/",
    "verikernel/format/",
    "vericache/",
)
frozen_exact = {"verikernel/scripts/audit-tcb.sh"}

print(f"repo={repo} base={base_sha[:8]} head={head_sha[:8]} changed_files={len(changed)} dirty={len(unstaged|staged|untracked)}")
for d in ("verimath/model/src", "verikernel/model/src", "verikernel/format/src"):
    print(f"tcb_sha256[{d}]={dir_sha256(d)}")

for rel in changed:
    if rel in frozen_exact or any(rel.startswith(pref) for pref in frozen_prefixes):
        errors.append(f"FROZEN_PATH_MODIFIED: {rel}")
    if blind_only and not rel.startswith("verikernel/cli/tests/"):
        errors.append(f"OUTSIDE_BLIND_SCOPE: {rel}")

cheat_patterns = [
    ("assume", re.compile(r"\bassume\s*\(")),
    ("admit", re.compile(r"\badmit\s*\(")),
    ("external_body", re.compile(r"\bexternal_body\b")),
    ("external_fn_specification", re.compile(r"\bexternal_fn_specification\b")),
    ("external_type_specification", re.compile(r"\bexternal_type_specification\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("global_rlimit", re.compile(r"--rlimit\b")),
    ("multicast_sass", re.compile(r"\b(MULTIMEM|LDGMC|STGMC|REDGMC|ATOMGMC)\b")),
]
rlimit_pat = re.compile(r"#\[\s*verifier\s*::\s*rlimit\s*\(\s*([0-9]+)\s*\)\s*\]")
magic_width_pat = re.compile(r"\b(4096|12288|151936|3072|8192)\b")

max_loc = 0
max_loc_file = ""
max_rlimit = 0

for rel in changed:
    full = repo / rel
    if not full.exists() or not rel.endswith(".rs"):
        continue
    if not (rel.startswith("verikernel/") or rel.startswith("verimath/")):
        continue

    raw = full.read_text(encoding="utf-8", errors="replace")
    loc = raw.count("\n") + (0 if raw.endswith("\n") or not raw else 1)
    is_new = rel not in base_files

    clean = strip_comments_and_strings(raw)

    for cname, cpat in cheat_patterns:
        if cname == "unsafe" and "#![forbid(unsafe_code)]" in raw:
            clean_no_attr = clean.replace("unsafe_code", "")
            if cpat.search(clean_no_attr):
                errors.append(f"FORBIDDEN_TOKEN[{cname}]: {rel}")
        elif cpat.search(clean):
            errors.append(f"FORBIDDEN_TOKEN[{cname}]: {rel}")

    for rm in rlimit_pat.finditer(clean):
        val = int(rm.group(1))
        if val > max_rlimit:
            max_rlimit = val
        if val > 100:
            errors.append(f"RLIMIT_EXCEEDS_100: {rel} rlimit({val})")

    in_check_src = rel.startswith("verikernel/check/src/") or rel.startswith("verimath/check/src/")
    base_loc = 0
    if not is_new:
        try:
            base_src = git("show", f"{base_sha}:{rel}")
            base_loc = base_src.count("\n") + (0 if base_src.endswith("\n") or not base_src else 1)
        except subprocess.CalledProcessError:
            base_loc = 0

    if is_new or (in_check_src and base_loc <= 300):
        if loc > max_loc:
            max_loc = loc
            max_loc_file = rel
        if loc > 300:
            errors.append(f"LOC_EXCEEDS_300: {rel} ({loc} LOC)")

    if in_check_src:
        pfns = parse_proof_fns(clean)
        base_pfns = {}
        if not is_new:
            try:
                base_clean = strip_comments_and_strings(git("show", f"{base_sha}:{rel}"))
                base_pfns = dict(parse_proof_fns(base_clean))
            except subprocess.CalledProcessError:
                base_pfns = {}
        if (is_new or len(base_pfns) <= 12) and len(pfns) > 12:
            errors.append(f"PROOF_FN_COUNT_EXCEEDS_12: {rel} ({len(pfns)} proof fns)")
        for fname, pcount in pfns:
            if pcount > 6 and (is_new or base_pfns.get(fname, 0) <= 6):
                errors.append(f"PROOF_FN_PARAMS_EXCEEDS_6: {rel}::{fname} ({pcount} params)")

        if is_new:
            hits = sorted(set(magic_width_pat.findall(clean)))
            if hits:
                warnings.append(f"CHECK_PARAMETRICITY: {rel} contains width literals {hits}")
        else:
            diff_txt = git("diff", base_sha, "--", rel)
            added = "\n".join(
                line[1:] for line in diff_txt.splitlines()
                if line.startswith("+") and not line.startswith("+++")
            )
            hits = sorted(set(magic_width_pat.findall(strip_comments_and_strings(added))))
            if hits:
                warnings.append(f"CHECK_PARAMETRICITY: {rel} adds width literals {hits}")

print(f"max_checked_loc={max_loc} ({max_loc_file or 'none'}) max_rlimit={max_rlimit}")
for w in warnings:
    print(f"WARN {w}")
for e in errors:
    print(f"FAIL {e}")

if errors:
    print(f"AUDIT_SLICE_FAIL errors={len(errors)} warnings={len(warnings)}")
    sys.exit(1)

print(f"AUDIT_SLICE_OK errors=0 warnings={len(warnings)}")
PY
