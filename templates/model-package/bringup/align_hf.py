#!/usr/bin/env python3
"""Generic HuggingFace PyTorch Eager (GPU) alignment template for standalone VeriEngine model packages.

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
from transformers import AutoModelForCausalLM, AutoTokenizer


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(af - bf))) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def kl_divergence_logits(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    c = cand_logits.astype(np.float64)
    r_max = float(np.max(r))
    c_max = float(np.max(c))
    r_lse = r_max + math.log(float(np.sum(np.exp(r - r_max))))
    c_lse = c_max + math.log(float(np.sum(np.exp(c - c_max))))
    log_p = r - r_lse
    log_q = c - c_lse
    p = np.exp(log_p)
    return max(0.0, float(np.sum(p * (log_p - log_q))))


def find_last_decoder_layer(model: torch.nn.Module) -> torch.nn.Module | None:
    for parent_attr, layers_attr in (("model", "layers"), ("transformer", "h")):
        parent = getattr(model, parent_attr, None)
        layers = getattr(parent, layers_attr, None) if parent is not None else None
        if layers is not None and len(layers) > 0:
            return layers[-1]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Align standalone VeriEngine model package vs HF PyTorch Eager GPU")
    parser.add_argument("--model-dir", required=True, help="Local HF model directory containing config.json + safetensors")
    parser.add_argument("--veriengine-bin", required=True, help="Path to compiled standalone `veriengine` CLI binary")
    parser.add_argument("--prompt-tokens", default="", help="Optional comma-separated token IDs (overrides --prompt)")
    parser.add_argument(
        "--prompt",
        default="Explain in two sentences why deterministic prefix caching accelerates inference.",
        help="Prompt text encoded via AutoTokenizer when --prompt-tokens is omitted",
    )
    parser.add_argument("--layer-call-indices", default="", help="Optional comma-separated StepGraph call indices for each layer output")
    parser.add_argument("--final-norm-call-index", type=int, default=None, help="Optional StepGraph call index for final norm output")
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--max-logits-mae", type=float, default=0.15)
    parser.add_argument("--max-kl", type=float, default=5e-3, help="Maximum allowed KL(HF || veriengine) in nats")
    parser.add_argument("--extra-cli-arg", action="append", default=[])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("error: CUDA GPU is required for HF PyTorch eager alignment", file=sys.stderr)
        return 2

    if args.prompt_tokens:
        toks = [int(x.strip()) for x in args.prompt_tokens.split(",") if x.strip()]
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=False)
        toks = tokenizer.encode(args.prompt, add_special_tokens=True)
    if not toks:
        print("error: empty prompt token sequence", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    # In HF causal LM models, `hidden_states[-1]` is post-final-norm rather than raw output of
    # the last decoder layer. Hook the last decoder layer directly so per-layer alignment compares
    # pre-norm hidden states cleanly while retaining post-final-norm separately.
    last_layer_pre_norm: dict[str, np.ndarray] = {}
    hook_handle = None
    last_layer_mod = find_last_decoder_layer(model)
    if last_layer_mod is not None:
        def _capture_last_layer(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            last_layer_pre_norm["h"] = tensor.detach().float().cpu().numpy()

        hook_handle = last_layer_mod.register_forward_hook(_capture_last_layer)

    input_ids = torch.tensor([toks], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    if hook_handle is not None:
        hook_handle.remove()

    hf_logits = out.logits[0, -1].float().cpu().numpy()
    hf_hidden = [h[0].float().cpu().numpy() for h in out.hidden_states]
    hf_final_norm = hf_hidden[-1]
    if "h" in last_layer_pre_norm and len(hf_hidden) >= 2:
        hf_hidden[-1] = last_layer_pre_norm["h"][0]

    del out, model
    torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(prefix="veriengine-hf-align-") as tmpdir:
        tmp = Path(tmpdir)
        logits_bin = tmp / "veriengine_logits.f32.bin"
        dump_dir = tmp / "calls"
        cmd = [
            args.veriengine_bin,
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
        dump_call_list = [int(x.strip()) for x in args.layer_call_indices.split(",") if x.strip()]
        if args.final_norm_call_index is not None:
            dump_call_list.append(args.final_norm_call_index)
        if dump_call_list:
            cmd.extend([
                "--dump-call-tensors",
                str(dump_dir),
                "--dump-calls",
                ",".join(str(c) for c in dump_call_list),
            ])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"error: VeriEngine CLI exited with {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}", file=sys.stderr)
            return 2

        veriengine_logits = np.fromfile(logits_bin, dtype=np.float32)
        if veriengine_logits.shape != hf_logits.shape:
            print(f"FAIL · logits shape mismatch: expected {hf_logits.shape}, got {veriengine_logits.shape}")
            return 1

        if not np.all(np.isfinite(veriengine_logits)):
            print("FAIL · non-finite values in veriengine logits")
            return 1

        diff = np.abs(hf_logits - veriengine_logits)
        max_abs = float(np.max(diff))
        mean_abs = float(np.mean(diff))
        cos = cosine_sim(hf_logits, veriengine_logits)
        kl = kl_divergence_logits(hf_logits, veriengine_logits)
        hf_top1 = int(np.argmax(hf_logits))
        veriengine_top1 = int(np.argmax(veriengine_logits))

        ok = True
        if dump_call_list and (dump_dir / "manifest.json").exists():
            manifest = json.loads((dump_dir / "manifest.json").read_text())
            by_call: dict[int, list[dict]] = {}
            for entry in manifest:
                by_call.setdefault(int(entry["call_index"]), []).append(entry)
            requested_calls = [
                int(x.strip()) for x in args.layer_call_indices.split(",") if x.strip()
            ]
            for idx, call_idx in enumerate(requested_calls):
                # hf_hidden[0] is post-embedding; hf_hidden[i+1] is pre-final-norm post-layer-i.
                if idx + 1 >= len(hf_hidden):
                    break
                expected_shape = hf_hidden[idx + 1].shape
                expected_elems = int(hf_hidden[idx + 1].size)
                candidates = by_call.get(call_idx, [])
                matching = [
                    e for e in candidates if int(e["num_elements"]) == expected_elems
                ]
                if not matching:
                    print(
                        f"FAIL · layer_{idx:02d} call={call_idx}: no dumped buffer matches expected hidden size {expected_elems} "
                        f"(dumped: {[e['buffer'] + ':' + str(e['num_elements']) for e in candidates]})"
                    )
                    ok = False
                    continue
                chosen = matching[-1]
                got = np.fromfile(dump_dir / chosen["file_name"], dtype=np.float32).reshape(
                    expected_shape
                )
                lcos = cosine_sim(hf_hidden[idx + 1], got)
                lmax = float(np.max(np.abs(hf_hidden[idx + 1] - got)))
                print(
                    f"layer_{idx:02d} · call={call_idx} buf={chosen['buffer']} cosine={lcos:.6f} max_abs={lmax:.5f}"
                )
                if not math.isfinite(lcos) or lcos < args.min_cosine:
                    ok = False

            if args.final_norm_call_index is not None:
                fn_candidates = by_call.get(args.final_norm_call_index, [])
                last_row_elems = int(hf_final_norm[-1].size)
                full_elems = int(hf_final_norm.size)
                fn_match = [
                    e for e in fn_candidates if int(e["num_elements"]) in (last_row_elems, full_elems)
                ]
                if not fn_match:
                    print(f"FAIL · final_norm call={args.final_norm_call_index}: missing matching dump")
                    ok = False
                else:
                    chosen = fn_match[-1]
                    got = np.fromfile(dump_dir / chosen["file_name"], dtype=np.float32)
                    ref_fn = hf_final_norm[-1] if got.size == last_row_elems else hf_final_norm.ravel()
                    fcos = cosine_sim(ref_fn, got)
                    fmax = float(np.max(np.abs(ref_fn - got)))
                    print(
                        f"final_norm · call={args.final_norm_call_index} buf={chosen['buffer']} cosine={fcos:.6f} max_abs={fmax:.5f}"
                    )
                    if not math.isfinite(fcos) or fcos < args.min_cosine:
                        ok = False

        print(
            f"logits · top1_hf={hf_top1} top1_veriengine={veriengine_top1} cosine={cos:.6f} "
            f"kl={kl:.6e} mean_abs={mean_abs:.5f} max_abs={max_abs:.5f}"
        )
        if (
            hf_top1 != veriengine_top1
            or not math.isfinite(cos)
            or cos < args.min_cosine
            or not math.isfinite(kl)
            or kl > args.max_kl
            or mean_abs > args.max_logits_mae
        ):
            ok = False

        if ok:
            print("PASS · HF PyTorch Eager GPU alignment passed")
            return 0
        print("FAIL · HF PyTorch Eager GPU alignment exceeded tolerance")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
