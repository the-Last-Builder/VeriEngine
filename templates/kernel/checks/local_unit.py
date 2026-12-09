#!/usr/bin/env python3
"""Pure-CPU structural self-check for the `templates/kernel/` starter scaffold."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tomllib


ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    contract = json.loads((ROOT / "op_contract.json").read_text(encoding="utf-8"))
    assert contract["op_name"] == "residual_add"
    assert len(contract["params"]) == 4

    cand = json.loads((ROOT / "candidate.json").read_text(encoding="utf-8"))
    assert cand["target"] == {"Op": "residual_add"}
    assert cand["provenance"]["kind"] == "Authored"
    assert len(cand["modules"]) == 1

    ki = tomllib.loads((ROOT / "kernel_index" / "starter.toml").read_text(encoding="utf-8"))
    assert ki["family"]["name"] == "starter_elementwise"
    assert len(ki["variant"]) == 1
    assert len(ki["pick"]) == 1

    # Verify build.py dry-run and mine.py --help cleanly execute on CPU.
    for cmd in (
        [sys.executable, str(ROOT / "build.py"), "--dry-run"],
        [sys.executable, str(ROOT / "mine.py"), "--help"],
    ):
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"command failed: {cmd}\n{proc.stderr}", file=sys.stderr)
            return proc.returncode

    print("templates/kernel local_unit PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
