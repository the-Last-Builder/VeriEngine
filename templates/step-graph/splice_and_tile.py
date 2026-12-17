#!/usr/bin/env python3
"""Convert `veriengine bench --json` minimal `when_intervals` output into a declarative
`OptRecipe` (`tile_op`) TOML file.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emit a declarative `tile_when` OptRecipe TOML from `veriengine bench --json` output."
    )
    parser.add_argument(
        "--bench-json",
        type=pathlib.Path,
        required=True,
        help="Path to JSON output from `veriengine bench --json`.",
    )
    parser.add_argument(
        "--op",
        required=True,
        help="Target StepGraph op name to tile.",
    )
    parser.add_argument(
        "--candidate-map",
        type=pathlib.Path,
        default=None,
        help="JSON mapping winner label -> candidate.json path (`baseline` uses `use_baseline = true`).",
    )
    parser.add_argument(
        "--recipe-name",
        default="auto_tiled_when",
        help="Name field for generated StepRecipe TOML.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="Output path for generated StepRecipe TOML.",
    )
    return parser.parse_args()


def render_tile_when_recipe(
    recipe_name: str,
    op_name: str,
    intervals: list[dict],
    cand_map: dict[str, str],
) -> str:
    op_scoped = [iv for iv in intervals if iv.get("target_op") == op_name]
    selected = op_scoped if op_scoped else [iv for iv in intervals if iv.get("target_op") is None]
    if not selected:
        raise ValueError(f"bench JSON contains no solved `when_intervals` matching op `{op_name}`")
    var = selected[0]["var"]
    lines = [
        f"name = {json.dumps(recipe_name)}",
        f"description = {json.dumps(f'Auto-generated minimal when tiles for {op_name} over {var}')}",
        "",
        "[[passes]]",
        'kind = "tile_op"',
        f"op = {json.dumps(op_name)}",
        f"dim_param = {json.dumps(var)}",
        "",
    ]
    for tile in selected:
        winner = tile["winner"]
        lines.extend(
            [
                "[[passes.tiles]]",
                f'min = {int(tile["min"])}',
                f'max = {int(tile["max"])}',
            ]
        )
        if winner in cand_map:
            lines.append(f"patch_path = {json.dumps(cand_map[winner])}")
        elif winner == "baseline":
            lines.append("use_baseline = true")
        else:
            raise KeyError(
                f"winner `{winner}` missing from --candidate-map (available: {sorted(cand_map)})"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    report = json.loads(args.bench_json.read_text(encoding="utf-8"))
    bench_obj = report.get("details", {}).get("bench", report)
    intervals = bench_obj.get("when_intervals", [])
    cand_map = (
        json.loads(args.candidate_map.read_text(encoding="utf-8"))
        if args.candidate_map is not None
        else {}
    )
    toml_text = render_tile_when_recipe(args.recipe_name, args.op, intervals, cand_map)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(toml_text, encoding="utf-8")
    print(f"wrote when tiles for `{args.op}` -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
