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

    # 1. Verify standalone CUDA build.py --dry-run executes cleanly on CPU.
    cmd = [sys.executable, str(ROOT / "build.py"), "--dry-run"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"command failed: {cmd}\n{proc.stderr}", file=sys.stderr)
        return proc.returncode

    # 2. Verify certified single-kernel VeriKernel packaging dry-run (with optional --hints).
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
        "--hints",
        "frame.hints",
        "--dry-run",
    ]
    vk_proc = subprocess.run(vk_cmd, cwd=ROOT, capture_output=True, text=True)
    if vk_proc.returncode != 0:
        print(f"command failed: {vk_cmd}\n{vk_proc.stderr}", file=sys.stderr)
        return vk_proc.returncode
    for token in (
        "verikernel package",
        "--spec frame.spec",
        "--program frame.prog",
        "--launch frame.launch",
        "--hints frame.hints",
        "--op residual_add",
    ):
        assert token in vk_proc.stdout, f"missing `{token}` in dry-run output: {vk_proc.stdout}"

    # 3. Verify certified multi-cut VeriGraph packaging dry-run.
    vg_cmd = [
        sys.executable,
        str(ROOT / "build.py"),
        "--verikernel-graph",
        "--manifest",
        "graph.json",
        "--out-dir",
        "blobs",
        "--dry-run",
    ]
    vg_proc = subprocess.run(vg_cmd, cwd=ROOT, capture_output=True, text=True)
    if vg_proc.returncode != 0:
        print(f"command failed: {vg_cmd}\n{vg_proc.stderr}", file=sys.stderr)
        return vg_proc.returncode
    for token in ("verikernel package-graph", "--manifest graph.json", "--out-dir blobs"):
        assert token in vg_proc.stdout, f"missing `{token}` in dry-run output: {vg_proc.stdout}"

    # 4. Verify SKILL.md documents the certified VeriKernel + VeriGraph workflow without retired tools.
    skill = (ROOT / ".agents/skills/kernel/SKILL.md").read_text(encoding="utf-8")
    for required in (
        "verimath",
        "verikernel::build",
        "verikernel verify",
        "verikernel package",
        "verikernel verify-graph",
        "verikernel package-graph",
    ):
        assert required in skill, f"SKILL.md missing certified workflow reference `{required}`"
    for retired in ("tools/ptx-dsl", "verikernel inspect"):
        assert retired not in skill, f"SKILL.md still references retired `{retired}`"

    print("templates/kernel local_unit PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
