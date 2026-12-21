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
    assert [p["name"] for p in contract["params"]] == ["pair", "out", "tokens"]

    cand = json.loads((ROOT / "candidate.json").read_text(encoding="utf-8"))
    assert cand["op"] == "residual_add"
    assert cand["provenance"]["target_sm"] == "sm_120"
    assert cand["provenance"]["repro_cmd"]
    assert len(cand["modules"]) == 1
    for m in cand["modules"]:
        assert len(bytes.fromhex(m["sha256"])) == 32 and m["source"] == m["sha256"]
        assert m["target_sm"] == "sm_120" and len(set(m["sha256"])) > 1
    kernels = [launch["action"]["Kernel"] for launch in cand["launches"]]
    kernel, = kernels
    assert kernel["entry"] == "add_halves_reverse" and kernel["module"] == 0
    assert kernel["grid"][0] == {"Param": 2} and kernel["block"] == [32, 1, 1]
    assert [ptr["Slice"]["resource"] for ptr in kernel["args"]] == [{"Param": 0}, {"Param": 1}]
    assert not cand["locals"]

    # 1. Exercise the default authoring command and the step packager.
    cmd = [sys.executable, str(ROOT / "build.py"), "--dry-run"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"command failed: {cmd}\n{proc.stderr}", file=sys.stderr)
        return proc.returncode

    assert "cargo run --locked --offline" in proc.stdout and "residual sm_120" in proc.stdout
    step = subprocess.check_output([*cmd, "--verikernel-step", "--manifest", "step.json"], text=True)
    assert "verikernel package-step --manifest step.json" in step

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
        "verikernel verify-step",
        "verikernel package-step",
    ):
        assert required in skill, f"SKILL.md missing certified workflow reference `{required}`"
    for retired in ("tools/ptx-dsl", "verikernel inspect"):
        assert retired not in skill, f"SKILL.md still references retired `{retired}`"

    print("templates/kernel local_unit PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
