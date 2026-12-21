# Certifying a StepGraph

A step manifest gives one ordered program, its typed storage, the permitted page writes, and a table of frozen kernel submissions for each stage. The checker replays every submission before the first assembler invocation. All commands below run at the repository root in the pinned verify container.

## Build and reproduce the starter

Choose fresh output directories. The author writes the original frames and a self-contained bundle. The CLI can verify the copy in the bundle after the original frames have been removed.

```sh
cargo build --offline --locked --release -p verikernel-cli
cargo run --offline --locked --release --manifest-path templates/kernel/Cargo.toml \
  --target-dir target/template-build -- step sm_120 target/rows
target/release/verikernel verify-step --manifest target/rows/bundle/proof/step.json --json
target/release/verikernel verify-step --manifest target/rows/step.json \
  --bundle target/rows/bundle --json
target/release/verikernel package-step --manifest target/rows/bundle/proof/step.json \
  --out-dir target/rows/rebuilt --json
diff -r target/rows/bundle target/rows/rebuilt
```

The starter copies the same 32-column input to two disjoint halves of one workspace. A third call adds corresponding elements. There are 64 row counts and a separately certified launch for each call and count. The CLI emits one grid expression for each call. The checked-in `starter_graph.json` is a byte-for-byte copy of the resulting graph.

```sh
python3 templates/kernel/build.py --template step --arch sm_120 --out-dir target/blobs
python3 templates/kernel/build.py --template residual --arch sm_120 --out-dir target/blobs
cargo test --offline --locked --release -p verikernel-cli --test package step_cert::
cargo test --offline --locked --release --manifest-path templates/kernel/Cargo.toml \
  --target-dir target/template-build --test sdk --test replay
```

## Manifest

Here is a complete one-row example. Save this JSON beside `target/rows/step.json` to use the generated frames. Paths are relative to the manifest.

```json
{
  "program": "copy_vector",
  "target_sm": "sm_120",
  "domains": [{"name": "rows", "max": 1}],
  "slots": [
    {"name": "source", "role": "Input", "dtype": "F32", "shape": [{"Fixed": 32}]},
    {"name": "result", "role": "Output", "dtype": "F32", "shape": [{"Fixed": 32}]}
  ],
  "writes": [],
  "stages": [{
    "name": "copy",
    "axis": 0,
    "bindings": [{"slot": 0, "access": "In"}, {"slot": 1, "access": "Out"}],
    "buckets": [{
      "min": 1, "max": 1,
      "spec": "frames/copy-1.s",
      "program": "frames/copy-1.p",
      "launch": "frames/copy-1.l"
    }]
  }]
}
```

The supported targets are `sm_90`, `sm_90a`, `sm_120`, and `sm_120a`. Each kernel launch must match the step target exactly. Program, dimension, slot and stage names are unique ASCII identifiers made of letters, digits and underscores. Optional `graph_capture` defaults to false. An optional nonempty `repro_cmd` specifies candidate provenance. The tool never executes this string.

All indices are zero-based. Each runtime dimension takes values in `1..=max` and fits in a U32. Each stage partitions its selected axis into sorted, disjoint, inclusive intervals with no gaps. Every other axis must be valid over its entire domain. Bindings follow the specification's buffer order. The launch ABI determines the pointer order. Dimension parameters follow all buffer and state parameters.

| Slot role | Contract |
| --- | --- |
| `"Input"` | Read with `In`. |
| `"Output"` | Exactly one producer with `Out`. |
| `"Scratch"` | Initialize with `Out` before any `In`. Each later read observes the most recent writer. |
| `{"Concat":{"left":1,"right":2}}` | Read two independently initialized, equal-length FP32 scratch vectors as one contiguous vector. Each half is exclusive to one view. |
| `{"Paged":{"capacity":8}}` | Bind a fixed FP32 vector with a `page` index below capacity. Reads use `In`. Updates must use `InOut`. |

A shape is a nonempty array of axes. `{"Fixed":32}` fixes one extent. `{"Rows":{"dim":0,"width":32}}` evaluates to 32 times the first runtime dimension. A static kernel can specialize this expression only in a singleton bucket on that dimension. A symbolic extent can directly bind the same dimension at width one. A stage cannot alias its operands.

An optional stage field `"grid_from_axis": true` requests a single unguarded launch with `grid.x` equal to that axis. Each bucket must contain exactly one shape. The checker substitutes that shape into the first launch and compares the complete canonical launch bytes and emitted PTX for every specialization. The CLI also compares the lowered ABI across buckets. If any field differs the request fails. Omitting this field keeps the individual guards.

The write set is exact. For example, `{"slot":3,"page":2,"access":"InOut"}` requires `{"slot":3,"index":2}` in `writes`. Several layers may update the same page. Supply each page only once in the write set. The caller reserves at least the declared capacity and keeps the state layout and page identities stable across steps. Page zero is valid. The engine accounts for the 128-byte-aligned plane base. The graph adds the page index times the stride of the entire 4096-byte-aligned frame.

## Tensor-parallel reductions

Attach the following `reduction` object to a stage with a four-element FP32 input and a one-element FP32 output. Each rank must provide a certified seedless sum over two adjacent elements. The fixture in [the CLI tests](../../verikernel/cli/tests/step_cert/fixtures.rs) includes the complete reduction, a second dispatch table and a paged exchange.

```json
{
  "world_size": 2, "width": 2, "ends": [2, 4],
  "local_error": 1, "add_error": 1, "total_error": 3, "exponent": -18
}
```

Rank `r` reads input elements starting at `r * width`. Each end is exclusive. The stage writes a private partial result and combines one FP32 contribution per rank with a lane-zero Sum AllReduce. Every rank executes the same collective sequence. All reductions share a group size.

Error units are multiples of `2^exponent`. The local absolute tolerance must match the frozen sum contract, with zero relative tolerance. For `n` ranks the total must cover `n * local_error + (n - 1) * add_error`. The checker also bounds each internal addition using the input value range. The theorem covers any binary addition tree using each rank once and FP32 round-to-nearest, ties-to-even. The bound applies per output coordinate. For one output element of `(X W) V`, the projection theorem also covers the effects of the preceding column split. Suppose each local column of `X W` has error at most `c`, the corresponding row weight in `V` has magnitude at most `w`, and each subsequent product has error at most `p`. The combined bound is the checked reduction budget plus `n * width * (c * w + p)`. Those upstream numerical contracts are separate obligations.

## Reviewing a certificate

The [step checker](../../verikernel/check/src/step_cert/) constructs a `CheckedStep` only after every bound frame has passed the kernel verifier. The following entry points connect the executable checks to the compositional proofs.

| Obligation | Entry points | What to check |
| --- | --- | --- |
| Stage composition | `certify::verify_step`, `flow::schedule`, `sequence::realize`, `transfer::producer` | Every selected launch has a grid execution for legal input data. A scratch read sees the last producer's words. |
| State across two steps | `sequence::consecutive`, `sequence::read_page`, `address::inactive` | The next step starts with the prior persistent pages. An untouched word keeps its bits at the same physical address. |
| Dispatch | `composition::select`, `specialization::select` | The assigned shape selects exactly one covering bucket. A substituted grid reproduces the selected canonical frame. |
| Shards and error | `tensor::column_parallel`, `collective::equivalence`, `tensor::row_parallel`, `projection::equivalence` | The split covers every column exactly once. The final stored FP32 sum meets the bound for any binary reduction tree that uses each rank once. |

The verifier can return `INCONCLUSIVE` for a mathematically valid symbolic kernel outside its supported domain. In that case, authors can freeze individual shapes and request `grid_from_axis` when the full table has the required structure. Each frozen shape must pass independently.

## Bundle and trust boundary

- `step_graph.json` and `candidates/<stage>.json` use the public engine schemas. Each candidate contains the entire dispatch table and uses local module indices.
- `bindings.json` records hashes for the graph, candidates, manifest, canonical frames, PTX and assembled modules. It also records the page layout and authorized writes.
- `proof/step.json` and `proof/frames/<sha256>` preserve the exact frozen inputs. Cubins are stored at the bundle root under their SHA-256 digests. Use `verify-step --bundle` with an independently trusted manifest and the same pinned assembler to rebuild and compare every expected artifact byte for byte. This leaves the bundle untouched and ignores unrelated files. Replaying a manifest from the bundle alone checks internal consistency. It cannot establish the origin of that manifest.
- `PASS` is exit 0. Rejected inputs or packaging failures return `FAIL` and exit 1. A kernel verification limit returns `INCONCLUSIVE` and exit 2. A failed build leaves any prior nonempty bundle intact.

Verus proves composition against the frozen mathematical contracts and canonical PTX semantics. The caller supplies legal tensor values, including declared ranges and element invariants. Assembly, graph serialization, hardware execution and subsequent schedule transformations remain separate checks. The SDK tests parse emitted artifacts, verify every replacement and compare physical frame sizes. CPU replay executes canonical PTX against the exact oracle and checks page contents bitwise. Run hardware parity checks before deploying on a target.
