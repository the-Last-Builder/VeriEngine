use crate::math_frontend::{FrozenOpSpec, freeze_op_spec_json};
use crate::ptx;
use serde::Deserialize;
use serde_json::value::RawValue;
use verikernel_ptx_semantics::KernelProgram;
use verikernel_spec_model::opspec::Storage;
use verikernel_spec_model::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr, TargetArch};

/// Read-only parsed inputs. No assertion about the behavior of the program is implied.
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pointer {
    name: String,
    buffer: String,
}

// Serde also accepts positional arrays for structs. Require named fields at both levels,
// decoding directly from the original text so duplicate fields remain visible.
fn object<'a, T: Deserialize<'a>>(text: &'a str) -> Result<T, String> {
    if !text.trim_start().starts_with('{') {
        return Err("malformed launch: expected a JSON object".into());
    }
    serde_json::from_str(text).map_err(|err| format!("malformed launch: {err}"))
}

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
pub fn inspect(ptx: &str, math: &str, manifest: &str, launch: &str) -> Result<Inspection, String> {
    let frozen = freeze_op_spec_json(math, manifest).map_err(|errors| {
        let diagnostics = errors.iter().map(ToString::to_string).collect::<Vec<_>>();
        format!("math/spec: {}", diagnostics.join("\n"))
    })?;
    let input: Launch = object(launch)?;
    let target_arch = match input.target_sm.as_str() {
        "sm_90a" => TargetArch::Sm90a,
        "sm_120a" => TargetArch::Sm120a,
        other => {
            return Err(format!(
                "unsupported launch target {other:?}: expected sm_90a or sm_120a"
            ));
        }
    };
    if input.block.contains(&0) || input.grid.contains(&0) {
        return Err("malformed launch: block and grid dimensions must be positive".into());
    }
    if input.block != [1; 3] || input.grid != [1; 3] {
        return Err("unsupported launch: expected block and grid [1,1,1]".into());
    }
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
    let first: Pointer = object(input.params[0].get())?;
    let second: Pointer = object(input.params[1].get())?;
    identifier(&input.entry)?;
    identifier(&first.name)?;
    identifier(&second.name)?;
    if first.name == second.name || first.buffer == second.buffer {
        return Err(
            "malformed launch: expected distinct parameter names and distinct buffers".into(),
        );
    }
    let mut params = Vec::new();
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
    let program = ptx::parse(
        ptx,
        &input.target_sm,
        &input.entry,
        [&first.name, &second.name],
    )?;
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
