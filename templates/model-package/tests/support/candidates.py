"""Make sandbox fixtures from the CLI's emitted graph and certified candidate."""

from copy import deepcopy
import json
from pathlib import Path
import sys


def store(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def extract(graph, name):
    """Renumber the referenced modules into the patch's private table."""
    op, = [op for op in graph["ops"] if op["name"] == name]
    launches = deepcopy(op["launches"])
    ids = {}
    for launch in launches:
        kernel = launch["action"].get("Kernel")
        if kernel:
            kernel["module"] = ids.setdefault(kernel["module"], len(ids))
    modules = [graph["modules"][idx] for idx in ids]
    return {"op": name, "locals": op["locals"], "launches": launches,
            "modules": modules, "provenance": {"target_sm": modules[0]["target_sm"],
                                               "repro_cmd": "veriengine verify --emit-graph base_graph.json"}}


def stateful(root, graph, residual):
    store(root / "paged_attn_cand.json", extract(graph, "paged_attn"))
    rec = extract(graph, "recurrent_mix")
    store(root / "recurrent_mix_cand.json", rec)
    # The store requires a pointer in this position.
    update = next(k for launch in rec["launches"] if
                  (k := launch["action"].get("Kernel")) and k["entry"] == "persist")
    update["args"][1] = {"Dim": {"expr": {"Const": 1}, "dtype": "U32"}}
    store(root / "bad_rec_cand.json", rec)

    # For a multi-row batch, substitute a certified copy of the first half.
    # Geometry and ABI are valid, but the computation differs from the sum.
    maximum = next(v["max"] for v in graph["vars"] if v["name"] == "tokens")
    copy, = [m for m in graph["modules"] if m["source"] == "copy_rows.cubin"]
    add, = residual["launches"]
    wrong = deepcopy(add)
    add["when"] = {"param": 2, "min": 1, "max": 1}
    wrong["when"] = {"param": 2, "min": 2, "max": maximum}
    wrong["action"]["Kernel"].update(module=len(residual["modules"]), entry="copy_rows")
    residual["modules"].append({**copy, "name": "first_half"})
    residual["launches"].append(wrong)
    store(root / "trunc_cand.json", residual)


def main(candidate, graph=None):
    root = candidate.parent
    data = json.loads(candidate.read_bytes())
    if graph is None:
        module, = data["modules"]
        digest = module["sha256"]
        module["sha256"] = ("b" if digest[0] == "a" else "a") + digest[1:]
        store(root / "damaged.json", data)
    else:
        store(root / "cand_map.json", {"packed_add": str(candidate)})
        stateful(root, json.loads(graph.read_bytes()), data)


if __name__ == "__main__":
    main(*(Path(path) for path in sys.argv[1:]))
