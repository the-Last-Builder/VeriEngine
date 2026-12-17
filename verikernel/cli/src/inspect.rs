//! Parse and bind the four inspection inputs without proving anything about the kernel.
//!
//! Reading path: `main.rs::run` reads the four file paths and calls [`inspect`] with
//! `(ptx, math, manifest, launch)`. The stages are deliberately ordered and independent:
//! 1. `freeze_op_spec_json` (in `math_frontend.rs`) decodes the manifest JSON and parses the
//!    Rust math source with `syn`, producing `FrozenOpSpec` (`OpSpec` plus declaration names).
//!    This is the untrusted syntax-to-spec frontend boundary, not a verified checker.
//! 2. The launch JSON is decoded into `Launch` and `Pointer` by `serde_json`, with unknown and
//!    duplicate fields rejected and named JSON objects required at both levels.
//! 3. Two independent identifier spaces are built. The launch `params` array order defines
//!    `CoreParamDecl::param_id` (`0`, then `1`) and must match the PTX `.param` order checked by
//!    `ptx::parse`. Each parameter's `buffer` name is found by exact match in manifest order
//!    (`FrozenOpSpec::buffer_names`) to produce `CoreParamKind::Ptr { buf_id }`. Parameter IDs
//!    and buffer IDs are not required to coincide, and buffer use/order is not inferred.
//! 4. Only after the launch contract is valid does `ptx::parse` consume the canonical
//!    straight-line PTX subset into `verikernel_ptx_semantics::KernelProgram`.
//!
//! Scope limits enforced here: target `sm_90a` or `sm_120a`; positive block and grid exactly
//! `[1,1,1]`; exactly two F32 buffers with no dimensions or scalars; two distinct parameter names
//! and distinct bound buffers; fixed zero shared memory, no tensor maps, no `maxnreg`. Unlike
//! `verikernel_ptx_semantics::satisfaction::f32_launch_valid`, inspection does not require
//! rank-one shapes, `buf_id == param_id` declaration order, reserved `L_` symbol rejection or
//! parameter names distinct from the entry name; rank-two `Matrix` examples inspect successfully.
//! Those stronger launch/program obligations belong to the satisfaction predicate and PTX
//! semantics, not to this parser.
//!
//! Every failure is a `String` diagnostic returned to `main`, which reports it on stderr and exits
//! 2. Success returns `Inspection`; it is not a verdict, authorization to assemble, proof of
//! behaviour, or a wire format consumed by a certified path.

use crate::math_frontend::{FrozenOpSpec, freeze_op_spec_json};
use crate::ptx;
use serde::Deserialize;
use serde_json::value::RawValue;
use verikernel_ptx_semantics::KernelProgram;
use verikernel_spec_model::opspec::Storage;
use verikernel_spec_model::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};

/// Read-only parsed inputs. No assertion about the behavior of the program is implied.
///
/// Holds the frozen `FrozenOpSpec` (canonical `OpSpec` plus declaration names), the bound
/// `CoreLaunch`, and the parsed `KernelProgram`. The getters below expose references only so
/// `main.rs` can print them; `Inspection` grants no verification or emission operation.
pub struct Inspection {
    frozen: FrozenOpSpec,
    launch: CoreLaunch,
    program: KernelProgram,
}

impl Inspection {
    pub fn frozen(&self) -> &FrozenOpSpec {
        &self.frozen
    }

    pub fn launch(&self) -> &CoreLaunch {
        &self.launch
    }

    pub fn program(&self) -> &KernelProgram {
        &self.program
    }
}

// Launch JSON schema. `params` has fixed length two and its array order is the PTX parameter
// order; each element is kept as `RawValue` so `object` can reject positional arrays and decode
// from the original object text (denying unknown fields and duplicate keys).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Launch<'a> {
    entry: String,
    target_sm: String,
    block: [u32; 3],
    grid: [u32; 3],
    #[serde(borrow)]
    params: [&'a RawValue; 2],
}

// One ordered launch parameter: a PTX `.param` symbol and the manifest buffer bound to it.
// Both are resolved by exact name, and both names are required to be distinct in `inspect`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pointer {
    name: String,
    buffer: String,
}

// Serde also accepts positional arrays for structs. Require named fields at both levels,
// decoding directly from the original text so duplicate fields remain visible.
// The leading `{` check rejects `["src", "x"]`-style positional objects before deserialization;
// calling `serde_json::from_str` on raw text instead of a pre-parsed `Value` preserves duplicate
// keys for serde's duplicate-field error instead of collapsing them last-key-wins.
fn object<'a, T: Deserialize<'a>>(text: &'a str) -> Result<T, String> {
    if !text.trim_start().starts_with('{') {
        return Err("malformed launch: expected a JSON object".into());
    }
    serde_json::from_str(text).map_err(|err| format!("malformed launch: {err}"))
}

// Conservative ASCII symbol gate for the entry and parameter names before they are formatted
// into the exact PTX header and copied into `CoreLaunch` byte vectors. It accepts only nonempty
// `[A-Za-z0-9_]` names with no leading digit and rejects the single discard name `_`. It does
// not implement the stricter symbol/launch rules from ptx_semantics: `kernel_symbol` also
// reserves the `L_` label prefix, and `f32_launch_valid` requires parameter names to differ from
// the entry name. Inspection is a textual binding check, not the satisfaction predicate.
fn identifier(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name == "_"
        || name.starts_with(|c: char| c.is_ascii_digit())
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return Err(format!("malformed launch: invalid PTX identifier {name:?}"));
    }
    Ok(())
}

/// Freeze Rust math and bind a single-thread, pointer-only launch to one PTX entry.
/// Pointer order defines parameter IDs; manifest order independently defines buffer IDs.
///
/// Returns parsed structures on success, never a verdict. Errors are flattened into one string
/// with a leading category (`math/spec:`, `malformed launch:`, `unsupported launch:`, or a PTX
/// error); the binary prints it to stderr and exits 2. The frontend runs first so math/manifest
/// diagnostics are reported before launch/PTX errors.
pub fn inspect(ptx: &str, math: &str, manifest: &str, launch: &str) -> Result<Inspection, String> {
    // Stage 1: freeze the math source and manifest into canonical `OpSpec` data. Frontend
    // diagnostics are collected and joined deterministically with newlines.
    let frozen = freeze_op_spec_json(math, manifest).map_err(|errors| {
        let diagnostics = errors.iter().map(ToString::to_string).collect::<Vec<_>>();
        format!("math/spec: {}", diagnostics.join("\n"))
    })?;
    // Stage 2: decode launch metadata. Only named JSON objects are accepted by `object`.
    let input: Launch = object(launch)?;
    // Only the two target spellings accepted by inspection are mapped to `TargetArch`; the raw
    // string is reused verbatim by `ptx::parse` for the exact `.target` header comparison.
    let target_arch = match input.target_sm.as_str() {
        "sm_90a" => TargetArch::Sm90a,
        "sm_120a" => TargetArch::Sm120a,
        other => {
            return Err(format!(
                "unsupported launch target {other:?}: expected sm_90a or sm_120a"
            ));
        }
    };
    // Zero block/grid extents are invalid launch metadata (`malformed launch`); positive extents
    // other than [1,1,1] are well-formed but outside the inspection subset (`unsupported launch`).
    if input.block.contains(&0) || input.grid.contains(&0) {
        return Err("malformed launch: block and grid dimensions must be positive".into());
    }
    if input.block != [1; 3] || input.grid != [1; 3] {
        return Err("unsupported launch: expected block and grid [1,1,1]".into());
    }
    // Inspection accepts matrix-shaped math too, so only buffer count and element dtype are
    // restricted here; rank, access direction and param-to-buffer order are not checked.
    let domain = &frozen.spec().domain;
    if !domain.dims.is_empty()
        || !domain.scalars.is_empty()
        || domain.buffers.len() != 2
        || domain.buffers.iter().any(|b| b.dtype != Storage::F32)
    {
        return Err(
            "unsupported launch: expected two F32 buffers without dimensions or scalars".into(),
        );
    }
    // Stage 3: require both nested parameter entries to be named objects and validate all
    // identifier spellings before resolving buffer names.
    let first: Pointer = object(input.params[0].get())?;
    let second: Pointer = object(input.params[1].get())?;
    identifier(&input.entry)?;
    identifier(&first.name)?;
    identifier(&second.name)?;
    // Distinct PTX parameter names and distinct manifest buffers prevent ambiguous bindings;
    // no access direction, lifetime or use of either buffer is inferred from the launch JSON.
    if first.name == second.name || first.buffer == second.buffer {
        return Err(
            "malformed launch: expected distinct parameter names and distinct buffers".into(),
        );
    }
    let mut params = Vec::new();
    // Parameter index comes from launch array order; buffer ID comes independently from the
    // manifest declaration order (`buffer_names`). Unknown names fail closed rather than falling
    // back to positional inference. Nothing here enforces `buf_id == param_id`.
    for (param_id, param) in (0u32..).zip([&first, &second]) {
        let buf_id = frozen
            .buffer_names()
            .iter()
            .position(|name| name == &param.buffer)
            .ok_or_else(|| format!("malformed launch: unknown buffer {:?}", param.buffer))?;
        params.push(CoreParamDecl {
            param_id,
            name: param.name.as_bytes().to_vec(),
            kind: CoreParamKind::Ptr {
                buf_id: u32::try_from(buf_id)
                    .map_err(|_| "unsupported launch: buffer ID exceeds u32")?,
            },
        });
    }
    // Stage 4: `ptx::parse` enforces the exact header parameter order and names `[first, second]`
    // as well as the target/entry spelling from launch metadata.
    let program = ptx::parse(
        ptx,
        &input.target_sm,
        &input.entry,
        [&first.name, &second.name],
    )?;
    // Fixed fields encode the narrow inspection subset: no shared memory, tensor maps, shared
    // regions or maxnreg directive was parsed; grid dimensions are positive constants [1,1,1].
    let launch = CoreLaunch {
        entry_name: input.entry.into_bytes(),
        target_arch,
        block: input.block,
        grid: input.grid.map(|n| DimExpr::Const { val: u64::from(n) }),
        static_smem_bytes: 0,
        dynamic_smem_bytes: 0,
        max_smem_limit: 0,
        maxnreg: None,
        params,
        tensor_maps: vec![],
        shared_regions: vec![],
    };
    Ok(Inspection {
        frozen,
        launch,
        program,
    })
}
