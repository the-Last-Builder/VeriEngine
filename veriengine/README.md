# VeriEngine

VeriEngine is the shared, model-agnostic inference runtime. Model packages define
step graphs, weight bindings and serving contracts. VeriEngine plans execution,
schedules requests and runs the graphs across GPUs.

Start with the [SDK index](sdk/api/INDEX.md) and the [model package template](../templates/model-package/).
Use `veriengine` in production and `veriengine-testing` in dev-dependencies. The SDK
is CPU-only by default. A model package builds its own binary with the `cli` or
`serve` feature; `veriengine-cli` is a library, not a standalone inference binary.

From the repository root, verify the template without a GPU or model weights:

```sh
just build dev
just check veriengine
just check serve
script/dev exec cargo run -p veriengine-model-package-template --bin veriengine -- verify
```

## Deployment names

Update model packages, workers, gateways and monitoring together. There are no
legacy aliases. Use `VERIENGINE_*` for engine settings, `veriengine-worker` for the
separate worker executable and `veriengine_*` for Prometheus metrics.

Send tenant identity in `x-veriengine-tenant`. A missing or blank header falls
back to the request user, then the default tenant. Pass inline prefill/decode
handoffs in `veriengine_pd_handoff`. Recompute graph digests and combined corpus
hashes, and plan for cold caches: the object, layout and token keys use new
hash domains.
