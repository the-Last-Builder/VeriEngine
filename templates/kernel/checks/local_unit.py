#!/usr/bin/env python3
"""Pure-CPU structural self-check for the `templates/kernel/` starter scaffold."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    contract = json.loads((ROOT / "op_contract.json").read_text(encoding="utf-8"))
    assert contract["op_name"] == "residual_add"
    assert len(contract["params"]) == 4

    cand = json.loads((ROOT / "candidate.json").read_text(encoding="utf-8"))
    assert cand["op"] == "residual_add"
    assert cand["provenance"]["target_sm"] == "sm_120"
    assert cand["provenance"]["repro_cmd"]
    assert len(cand["modules"]) == 1

    # Verify build.py --dry-run cleanly executes on CPU (both CUDA and certified VeriKernel modes).
    cmd = [sys.executable, str(ROOT / "build.py"), "--dry-run"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"command failed: {cmd}\n{proc.stderr}", file=sys.stderr)
        return proc.returncode

    vk_cmd = [
        sys.executable,
        str(ROOT / "build.py"),
        "--verikernel",
        "--spec",
        "frame.spec",
        "--program",
        "frame.prog",
        "--launch",
        "frame.launch",
        "--dry-run",
    ]
    vk_proc = subprocess.run(vk_cmd, cwd=ROOT, capture_output=True, text=True)
    if vk_proc.returncode != 0:
        print(f"command failed: {vk_cmd}\n{vk_proc.stderr}", file=sys.stderr)
        return vk_proc.returncode
    for token in ("verikernel package", "--spec frame.spec", "--program frame.prog", "--launch frame.launch", "--op residual_add"):
        assert token in vk_proc.stdout, f"missing `{token}` in dry-run output: {vk_proc.stdout}"

    print("templates/kernel local_unit PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
