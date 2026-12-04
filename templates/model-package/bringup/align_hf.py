#!/usr/bin/env python3
"""Generic HuggingFace PyTorch Eager (GPU) alignment template for standalone makos model packages.

Compares official HF PyTorch Eager per-layer hidden states and final next-token logits against
outputs dumped by `<model-cli> run --prompt-tokens ... --dump-logits ... --dump-call-tensors ...`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(af - bf))) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def main() -> int:
    parser = argparse.ArgumentParser(description="Align standalone makos model package vs HF PyTorch Eager GPU")
    parser.add_argument("--model-dir", required=True, help="Local HF model directory containing config.json + safetensors")
    parser.add_argument("--cli-bin", required=True, help="Path to compiled standalone model package CLI binary")
    parser.add_argument("--prompt-tokens", default="151644,872,198,3838,374,220,17,489,17,30,151645,198,151644,77091,198")
    parser.add_argument("--layer-call-indices", default="", help="Optional comma-separated StepGraph call indices for each layer output")
    parser.add_argument("--min-cosine", type=float, default=0.9995)
    parser.add_argument("--max-logits-mae", type=float, default=0.15)
    parser.add_argument("--extra-cli-arg", action="append", default=[])
    args = parser.parse_args()

    toks = [int(x.strip()) for x in args.prompt_tokens.split(",") if x.strip()]
    if not toks:
        print("error: empty --prompt-tokens", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    input_ids = torch.tensor([toks], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    hf_logits = out.logits[0, -1].float().cpu().numpy()
    hf_hidden = [h[0].float().cpu().numpy() for h in out.hidden_states]

    with tempfile.TemporaryDirectory(prefix="makos-hf-align-") as tmpdir:
        tmp = Path(tmpdir)
        logits_bin = tmp / "makos_logits.f32.bin"
        dump_dir = tmp / "calls"
        cmd = [
            args.cli_bin,
            *args.extra_cli_arg,
            "--eager",
            "run",
            "--prompt-tokens",
            ",".join(str(t) for t in toks),
            "--max-tokens",
            "1",
            "--dump-logits",
            str(logits_bin),
        ]
        if args.layer_call_indices:
            cmd.extend(["--dump-call-tensors", str(dump_dir), "--dump-calls", args.layer_call_indices])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"error: makos CLI exited with {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}", file=sys.stderr)
            return 2

        makos_logits = np.fromfile(logits_bin, dtype=np.float32)
        if makos_logits.shape != hf_logits.shape:
            print(f"FAIL · logits shape mismatch: expected {hf_logits.shape}, got {makos_logits.shape}")
            return 1

        if not np.all(np.isfinite(makos_logits)):
            print("FAIL · non-finite values in makos logits")
            return 1

        diff = np.abs(hf_logits - makos_logits)
        max_abs = float(np.max(diff))
        mean_abs = float(np.mean(diff))
        cos = cosine_sim(hf_logits, makos_logits)
        hf_top1 = int(np.argmax(hf_logits))
        makos_top1 = int(np.argmax(makos_logits))

        ok = True
        if args.layer_call_indices and (dump_dir / "manifest.json").exists():
            manifest = json.loads((dump_dir / "manifest.json").read_text())
            for idx, entry in enumerate(manifest):
                # hf_hidden[0] is post-embedding; hf_hidden[i+1] is post-layer-i.
                if idx + 1 >= len(hf_hidden):
                    break
                got = np.fromfile(dump_dir / entry["file_name"], dtype=np.float32).reshape(hf_hidden[idx + 1].shape)
                lcos = cosine_sim(hf_hidden[idx + 1], got)
                lmax = float(np.max(np.abs(hf_hidden[idx + 1] - got)))
                print(f"layer_{idx:02d} · call={entry['call_index']} cosine={lcos:.6f} max_abs={lmax:.5f}")
                if not math.isfinite(lcos) or lcos < args.min_cosine:
                    ok = False

        print(
            f"logits · top1_hf={hf_top1} top1_makos={makos_top1} cosine={cos:.6f} "
            f"mean_abs={mean_abs:.5f} max_abs={max_abs:.5f}"
        )
        if hf_top1 != makos_top1 or cos < args.min_cosine or mean_abs > args.max_logits_mae:
            ok = False

        if ok:
            print("PASS · HF PyTorch Eager GPU alignment passed")
            return 0
        print("FAIL · HF PyTorch Eager GPU alignment exceeded tolerance")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
