# Authoring PTX with `verikernel-dsl`

Prefer the [typed Rust builder](PUBLIC_API.rs) for new kernels. It has no dependencies and can retain address, guard and loop structure as it emits PTX. Call `finish_with_hints()` to get PTX, the static shared byte count and optional JSON. Authors need not write proofs, supply hints or maintain another file. `finish()` returns just the same PTX and byte count.

```rust
use verikernel_dsl::KernelBuilder;

let mut kb = KernelBuilder::new("indexed_copy"); // sm_120a
let src = kb.param_ptr("src");
let dst = kb.param_ptr("dst");
let i = kb.const_u32(0);
let read = kb.global_addr_1d(src, i, 4);
let value = kb.ld_global_f32(read);
let write = kb.global_addr_1d(dst, i, 4);
kb.st_global_f32(write, value);
let (ptx, shared_bytes, hints) = kb.finish_with_hints();
```

The two `ld.param` rows and the constant precede the first address. This yields `{"global_addr_1d":[[3,0,0,4,2,3],[6,1,0,4,4,5]]}`. Spelling the same PTX with separate multiply and add calls does not produce these records.

## Control-flow labels

Guards, loops and waits share a one-based label counter (`L_1`, `L_2`, …). Each construct reserves its labels before emitting nested bodies. `return_if` still targets `L_DONE`. At finish, the builder reserves entry, parameter and shared names, including late declarations. It trims ASCII whitespace only for collision checks and renames the private numeric label, never the supplied symbol. This does not protect `L_DONE` or validate names. Avoid `L_` names for hints.

Use `if_then` for a guard with no else instructions. The structural encoder lowers an empty else to one label. An explicit `if_else` always retains both labels, the extra branch and the two body ranges, even when the else closure emits nothing. Its PTX therefore differs from that one-label encoding. Label numbering alone does not establish byte identity or correctness.

## Reading the optional candidates

The JSON groups numeric records by builder method, in static row order within each group. Register numbers are suffixes of `%rd`, `%r` or `%p`. Ranges are half-open. The outer range includes the expansion's branches and labels; each body range covers just the rows emitted by that closure, including nested calls.

| Key | Record |
| --- | --- |
| `global_addr_1d` | `[start,base_rd,index_r,stride,tmp_rd,addr_rd]` for the two rows starting at `start`: `mul.wide.u32` (`cvt.u64.u32` for stride 1), then `add.u64` |
| `if_then` | `[start,end,cond_p,body_start,body_end]` |
| `if_else` | `[start,end,cond_p,then_start,then_end,else_start,else_end]` |
| `while_lt_u32_step` | `[start,end,iv_r,bound_r,step,test_p,body_start,body_end]` |

Rows count from zero in the static PTX body, including labels and branches but excluding headers and declarations. They are provisional anchors, not site IDs, dynamic steps or trusted PCs. Expanding instructions and label handling can give formal lines different positions. Any consumer must rematch against the actual final PTX and independently establish data flow, control flow and all obligations. Both address helpers use wrapping `u64` additions. A guard does not establish a lasting fact; a loop may have a zero step, overwrite its induction register or fail to terminate.

No records, an unfinished closure, ambiguous rows, duplicate or non-simple symbols, body counts outside `u32`, more than 16,384 records or more than 1 MiB of JSON yield `None`, never a truncated set or a PTX error. Simple symbols use ASCII letters, digits and underscores, with no initial digit, lone `_` or `L_` prefix. This conservative filter is not PTX validation.

[VeriKernel's `bind_ptx`](../../verikernel/docs/architecture.md#local-indexed-f32-access-search) requires an exact match with the complete canonical encoding of an independently supplied program and launch. Do not assume the builder emits those bytes. On a match, reuse `BoundPtx::find_access` for both queries. It takes optional typed six-word candidates, not JSON, and checks the adjacent load or store too. Both triples still match if `const_u32(0)` becomes `const_u32(1)` and the program is re-encoded accordingly. The latter can return after writing outside the singleton output; a match is not a safety proof.

PTX and JSON are untrusted. The JSON is not a proof protocol or an input to `inspect`; the indexed instructions above are outside its [current subset](../../verikernel/docs/development.md#inspect-command). Keep the mathematical specification and launch binding independent of the builder.
