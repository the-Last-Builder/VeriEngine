#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "${ROOT_DIR}/splice_and_tile.py" --help >/dev/null
python3 - "${ROOT_DIR}" <<'PY'
import json, pathlib, subprocess, tempfile, tomllib, sys

root = pathlib.Path(sys.argv[1])
graph = json.loads((root / "starter_graph.json").read_text(encoding="utf-8"))
assert "forward" in graph["programs"]
assert len(graph["programs"]["forward"]["calls"]) == 3

recipe = tomllib.loads((root / "recipes" / "optimize.toml").read_text(encoding="utf-8"))
assert recipe["name"] == "starter_parallel_and_pdl"
assert len(recipe["transforms"]) == 2

for name in ("reference.toml", "optimized.toml", "batch_invariant.toml"):
    prof = tomllib.loads((root / "profiles" / name).read_text(encoding="utf-8"))
    assert "profile" in prof

# Exercise splice_and_tile.py end-to-end on a multi-tile bench JSON with a baseline fallback tile.
with tempfile.TemporaryDirectory(prefix="makos-sg-gate-") as tmp:
    tmp_dir = pathlib.Path(tmp)
    bench_json = tmp_dir / "bench.json"
    cand_map = tmp_dir / "cand_map.json"
    out_toml = tmp_dir / "tiled.toml"
    bench_json.write_text(
        json.dumps(
            {
                "details": {
                    "bench": {
                        "when_intervals": [
                            {
                                "target_op": "merge_add",
                                "var": "tokens",
                                "min": 1,
                                "max": 16,
                                "winner": "cand_small",
                                "weighted_cost_us": 100.0,
                            },
                            {
                                "target_op": "merge_add",
                                "var": "tokens",
                                "min": 17,
                                "max": 64,
                                "winner": "baseline",
                                "weighted_cost_us": 200.0,
                            },
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cand_map.write_text(json.dumps({"cand_small": "cands/small.json"}), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "splice_and_tile.py"),
            "--bench-json",
            str(bench_json),
            "--op",
            "merge_add",
            "--candidate-map",
            str(cand_map),
            "--out",
            str(out_toml),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"splice_and_tile.py failed: {proc.stderr}"
    parsed = tomllib.loads(out_toml.read_text(encoding="utf-8"))
    tiles = parsed["transforms"][0]["tiles"]
    assert len(tiles) == 2
    assert tiles[0]["candidate_path"] == "cands/small.json"
    assert tiles[1]["use_baseline"] is True

print("templates/step-graph structural check PASS")
PY
