//! Pure-CPU declarative `OpManifest` schema, TOML/JSON parsers, and single-pass materializer.
//!
//! `OpManifest` separates static kernel ABI and launch declarations (authored in TOML or JSON)
//! from Rust model-topology assembly (`StepBuilder`), keeping `target_sm` and content digests
//! decoupled from checked-in operator interfaces unless `[modules]` entries are explicitly listed.

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::ir::{
    DType, Diagnostic, ExternOp, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind,
    OpDecl, OpImpl, OpParam, PackField, PackStruct, ParamAccess, ParamKind, ScalarExpr,
    ScratchDecl, SwizzleMode, TensorMapBase, TensorMapDecl, VerifyErrors, WhenRange,
};
use crate::verify::{is_valid_sha256, is_valid_target_sm};

/// Flat caller-supplied configuration constants resolved during [`OpManifest`] materialization.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManifestBindings {
    u64_consts: BTreeMap<String, u64>,
    f32_bits: BTreeMap<String, u32>,
}

impl ManifestBindings {
    /// Creates an empty binding map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds an unsigned 64-bit integer constant under `name`.
    pub fn u64(mut self, name: impl Into<String>, value: u64) -> Self {
        self.u64_consts.insert(name.into(), value);
        self
    }

    /// Binds an unsigned 32-bit integer constant under `name`.
    pub fn u32(self, name: impl Into<String>, value: u32) -> Self {
        self.u64(name, u64::from(value))
    }

    /// Binds an IEEE-754 `f32` constant (stored as exact raw bit pattern) under `name`.
    pub fn f32(mut self, name: impl Into<String>, value: f32) -> Self {
        self.f32_bits.insert(name.into(), value.to_bits());
        self
    }

    /// Looks up a bound `u64` constant by name.
    pub fn get_u64(&self, name: &str) -> Option<u64> {
        self.u64_consts.get(name).copied()
    }

    /// Looks up raw IEEE-754 `f32` bits by name.
    pub fn get_f32_bits(&self, name: &str) -> Option<u32> {
        self.f32_bits.get(name).copied()
    }
}

/// Concrete [`ModuleDecl`]s and [`OpDecl`]s produced by materializing an [`OpManifest`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaterializedManifest {
    pub modules: BTreeMap<String, ModuleDecl>,
    pub ops: BTreeMap<String, OpDecl>,
}

/// Declarative manifest describing optional `[modules]` and `[ops]` entries in TOML or JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpManifest {
    #[serde(default)]
    pub modules: BTreeMap<String, ModuleManifestEntry>,
    #[serde(default)]
    pub ops: BTreeMap<String, OpManifestEntry>,
}

/// Raw `[modules.<name>]` artifact entry inside an [`OpManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleManifestEntry {
    pub source: String,
    pub sha256: String,
    #[serde(default)]
    pub kind: Option<String>,
    pub target_sm: String,
}

/// Raw `[ops.<name>]` entry inside an [`OpManifest`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpManifestEntry {
    #[serde(default)]
    pub params: Vec<OpParamSpec>,
    #[serde(default)]
    pub scratch: BTreeMap<String, ScratchSpec>,
    #[serde(default)]
    pub launches: Vec<LaunchSpec>,
}

/// Raw formal parameter declaration inside an [`OpManifestEntry`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpParamSpec {
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub access: Option<String>,
}

/// Raw op-private scratch buffer declaration inside an [`OpManifestEntry`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScratchSpec {
    pub dtype: String,
    pub size_bytes: ExprSpec,
}

/// Compile-time unsigned constant literal or `"const:<name>"` reference.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum U64Spec {
    Literal(u64),
    Ref(String),
}

/// Closed arithmetic expression specification supporting constant folding and runtime `var:` refs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExprSpec {
    Literal(u64),
    Ref(String),
    Compound(CompoundExprSpec),
}

/// Compound arithmetic operators in [`ExprSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CompoundExprSpec {
    CeilDiv(Box<ExprSpec>, U64Spec),
    Mul(Box<ExprSpec>, U64Spec),
    Add(Box<ExprSpec>, U64Spec),
    Clamp {
        expr: Box<ExprSpec>,
        start: U64Spec,
        len: U64Spec,
    },
}

/// Raw external library target (`extern = { kind = "...", ... }`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExternSpec {
    #[serde(rename = "cublaslt_gemm")]
    CublasLtGemm {
        #[serde(default)]
        trans_a: bool,
        #[serde(default)]
        trans_b: bool,
        #[serde(default)]
        accumulate: bool,
    },
    NcclAllReduce {
        group: String,
    },
    NcclAllGather {
        group: String,
    },
    NcclReduceScatter {
        group: String,
    },
    NcclAllToAll {
        group: String,
    },
}

/// Raw `when` dispatch range specification (`min <= var <= max`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WhenSpec {
    pub var: String,
    pub min: U64Spec,
    pub max: U64Spec,
}

/// Raw single launch specification inside an [`OpManifestEntry`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchSpec {
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default)]
    pub entry: Option<String>,
    #[serde(default, rename = "extern")]
    pub extern_op: Option<ExternSpec>,
    #[serde(default)]
    pub grid: Option<[ExprSpec; 3]>,
    #[serde(default)]
    pub block: Option<[U64Spec; 3]>,
    #[serde(default)]
    pub shared_mem: Option<ExprSpec>,
    #[serde(default)]
    pub cluster: Option<[U64Spec; 3]>,
    #[serde(default)]
    pub pdl: bool,
    #[serde(default)]
    pub when: Option<WhenSpec>,
    #[serde(default)]
    pub args: Vec<LaunchArgSpec>,
}

/// Raw launch argument specification supporting both compact shorthands and structured tables.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LaunchArgSpec {
    Shorthand(String),
    Structured(StructuredLaunchArgSpec),
}

/// Structured launch argument covering 100% of [`crate::ir::LaunchArg`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum StructuredLaunchArgSpec {
    Param(OffsetResourceArgSpec),
    Scratch(OffsetResourceArgSpec),
    Scalar(ScalarArgSpec),
    Pack(PackArgSpec),
    Tensormap(TensorMapArgSpec),
}

/// Structured `param` or `scratch` launch argument with optional `byte_offset`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OffsetResourceArgSpec {
    pub name: String,
    #[serde(default)]
    pub byte_offset: Option<ExprSpec>,
}

/// Structured typed scalar launch argument.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalarArgSpec {
    pub dtype: String,
    pub expr: ExprSpec,
}

/// Structured byte-packed C-ABI parameter field specification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackFieldSpec {
    pub byte_offset: U64Spec,
    pub width_bytes: U64Spec,
    pub value: Box<LaunchArgSpec>,
}

/// Structured byte-packed C-ABI parameter struct specification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackArgSpec {
    pub total_bytes: U64Spec,
    pub fields: Vec<PackFieldSpec>,
}

/// Structured TMA `CUtensorMap` descriptor specification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorMapArgSpec {
    pub base: String,
    pub dtype: String,
    pub dims: Vec<U64Spec>,
    pub box_dims: Vec<U64Spec>,
    pub strides: Vec<U64Spec>,
    #[serde(default)]
    pub swizzle: Option<String>,
}

/// Parses an [`OpManifest`] from TOML with strict unknown-field rejection.
pub fn parse_op_manifest_toml(raw: &str, subject: &str) -> Result<OpManifest, Diagnostic> {
    toml::from_str(raw).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid TOML OpManifest",
            err.to_string(),
            "failed to parse TOML op manifest",
        )
    })
}

/// Parses an [`OpManifest`] from JSON with strict unknown-field rejection.
pub fn parse_op_manifest_json(raw: &str, subject: &str) -> Result<OpManifest, Diagnostic> {
    serde_json::from_str(raw).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid JSON OpManifest",
            err.to_string(),
            "failed to parse JSON op manifest",
        )
    })
}

/// Loads and parses an [`OpManifest`] from a `.toml` or `.json` file on disk.
///
/// Missing or unreadable files are attributed to [`crate::ErrorCategory::CallerApi`];
/// unsupported file extensions or malformed manifest contents are attributed to
/// [`crate::ErrorCategory::Verify`].
pub fn load_op_manifest(path: &Path) -> Result<OpManifest, Diagnostic> {
    let subject = path.display().to_string();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let is_toml = match ext.as_deref() {
        Some("toml") => true,
        Some("json") => false,
        other => {
            return Err(Diagnostic::verify(
                &subject,
                ".toml or .json file extension",
                other.unwrap_or("<none>"),
                "unsupported op manifest file extension",
            ));
        }
    };
    let raw = fs::read_to_string(path).map_err(|err| {
        Diagnostic::caller_api(
            &subject,
            "readable op manifest file on disk",
            err.to_string(),
            "failed to read op manifest file",
        )
    })?;
    if is_toml {
        parse_op_manifest_toml(&raw, &subject)
    } else {
        parse_op_manifest_json(&raw, &subject)
    }
}

impl OpManifest {
    /// Materializes every module and op in this manifest, collecting all diagnostics in one pass.
    pub fn materialize(
        &self,
        bindings: &ManifestBindings,
    ) -> Result<MaterializedManifest, VerifyErrors> {
        let mut errors = VerifyErrors::new();
        let mut modules = BTreeMap::new();
        let mut ops = BTreeMap::new();

        for (name, entry) in &self.modules {
            if let Some(decl) = materialize_module(name, entry, &mut errors) {
                modules.insert(name.clone(), decl);
            }
        }
        for (name, entry) in &self.ops {
            if let Some(decl) = materialize_op_entry(name, entry, bindings, &mut errors) {
                ops.insert(name.clone(), decl);
            }
        }

        if errors.is_empty() {
            Ok(MaterializedManifest { modules, ops })
        } else {
            Err(errors)
        }
    }

    /// Materializes a single named op (useful for selective loading or `Candidate` assembly).
    pub fn materialize_op(
        &self,
        name: &str,
        bindings: &ManifestBindings,
    ) -> Result<OpDecl, VerifyErrors> {
        let mut errors = VerifyErrors::new();
        let Some(entry) = self.ops.get(name) else {
            let subject = if name.is_empty() {
                "ops.<empty>".to_owned()
            } else {
                format!("ops.{name}")
            };
            errors.push(Diagnostic::verify(
                subject,
                "declared op in OpManifest",
                "missing",
                "requested op does not exist in manifest",
            ));
            return Err(errors);
        };
        let op = materialize_op_entry(name, entry, bindings, &mut errors);
        if errors.is_empty()
            && let Some(decl) = op
        {
            Ok(decl)
        } else {
            Err(errors)
        }
    }
}

fn materialize_module(
    name: &str,
    entry: &ModuleManifestEntry,
    errors: &mut VerifyErrors,
) -> Option<ModuleDecl> {
    let start_errs = errors.len();
    let subject = if name.is_empty() {
        errors.push(Diagnostic::verify(
            "modules.<empty>",
            "non-empty module name",
            "empty string",
            "module name must not be empty",
        ));
        "modules.<empty>".to_owned()
    } else {
        format!("modules.{name}")
    };

    if entry.source.is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.source"),
            "non-empty module artifact path",
            "empty string",
            "module source path must not be empty",
        ));
    }
    if !is_valid_sha256(&entry.sha256) {
        errors.push(Diagnostic::verify(
            format!("{subject}.sha256"),
            "lowercase 64-character hex SHA-256",
            &entry.sha256,
            "invalid module SHA-256 digest",
        ));
    }
    if !is_valid_target_sm(&entry.target_sm) {
        errors.push(Diagnostic::verify(
            format!("{subject}.target_sm"),
            "valid SM tag such as sm_90a or sm_120",
            &entry.target_sm,
            "invalid module target_sm tag",
        ));
    }
    let kind = match entry.kind.as_deref() {
        None => Some(ModuleKind::Cubin),
        Some(raw) => match parse_module_kind(raw) {
            Some(k) => Some(k),
            None => {
                errors.push(Diagnostic::verify(
                    format!("{subject}.kind"),
                    "one of {cubin, nv_fatbin}",
                    raw,
                    "unknown module artifact kind",
                ));
                None
            }
        },
    };

    if errors.len() == start_errs
        && let Some(kind) = kind
    {
        Some(ModuleDecl {
            sha256: entry.sha256.clone(),
            source: entry.source.clone(),
            kind,
            target_sm: entry.target_sm.clone(),
        })
    } else {
        None
    }
}

fn materialize_op_entry(
    name: &str,
    entry: &OpManifestEntry,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<OpDecl> {
    let start_errs = errors.len();
    let subject = if name.is_empty() {
        errors.push(Diagnostic::verify(
            "ops.<empty>",
            "non-empty op name",
            "empty string",
            "op name must not be empty",
        ));
        "ops.<empty>".to_owned()
    } else {
        format!("ops.{name}")
    };

    let mut seen_params = BTreeSet::new();
    let mut params = Vec::with_capacity(entry.params.len());
    for (idx, param) in entry.params.iter().enumerate() {
        let p_subj = if param.name.is_empty() {
            errors.push(Diagnostic::verify(
                format!("{subject}.params[{idx}].name"),
                "non-empty parameter name",
                "empty string",
                "op parameter name must not be empty",
            ));
            format!("{subject}.params[{idx}]")
        } else {
            if !seen_params.insert(param.name.clone()) {
                errors.push(Diagnostic::verify(
                    format!("{subject}.params.{}", param.name),
                    "unique parameter name",
                    &param.name,
                    "duplicate op parameter name",
                ));
            }
            format!("{subject}.params.{}", param.name)
        };
        if let Some(op_param) = materialize_param(&p_subj, param, errors) {
            params.push(op_param);
        }
    }

    let mut scratch = BTreeMap::new();
    for (s_name, spec) in &entry.scratch {
        let s_subj = if s_name.is_empty() {
            errors.push(Diagnostic::verify(
                format!("{subject}.scratch.<empty>"),
                "non-empty scratch name",
                "empty string",
                "op scratch name must not be empty",
            ));
            format!("{subject}.scratch.<empty>")
        } else {
            format!("{subject}.scratch.{s_name}")
        };
        let dtype = parse_dtype(&spec.dtype);
        if dtype.is_none() {
            errors.push(Diagnostic::verify(
                format!("{s_subj}.dtype"),
                "valid DType name",
                &spec.dtype,
                "unknown scratch buffer dtype",
            ));
        }
        let size_bytes = materialize_expr(
            &format!("{s_subj}.size_bytes"),
            &spec.size_bytes,
            bindings,
            errors,
        );
        if let (Some(dtype), Some(size_bytes)) = (dtype, size_bytes) {
            scratch.insert(s_name.clone(), ScratchDecl { dtype, size_bytes });
        }
    }

    if entry.launches.is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.launches"),
            "at least 1 launch",
            "0 launches",
            "op implementation must contain at least one launch",
        ));
    }

    let mut launches = Vec::with_capacity(entry.launches.len());
    for (idx, launch) in entry.launches.iter().enumerate() {
        let l_subj = format!("{subject}.launches[{idx}]");
        if let Some(decl) = materialize_launch(&l_subj, launch, bindings, errors) {
            launches.push(decl);
        }
    }

    if errors.len() == start_errs {
        Some(OpDecl {
            params,
            implementation: OpImpl { scratch, launches },
        })
    } else {
        None
    }
}

fn materialize_param(
    subject: &str,
    spec: &OpParamSpec,
    errors: &mut VerifyErrors,
) -> Option<OpParam> {
    let start_errs = errors.len();
    let kind_norm = spec.kind.to_ascii_lowercase();
    let (kind, access) = match kind_norm.as_str() {
        "buffer" => {
            let dtype = match spec.dtype.as_deref() {
                Some(raw) => match parse_dtype(raw) {
                    Some(dt) => Some(dt),
                    None => {
                        errors.push(Diagnostic::verify(
                            format!("{subject}.dtype"),
                            "valid DType name",
                            raw,
                            "unknown buffer parameter dtype",
                        ));
                        None
                    }
                },
                None => {
                    errors.push(Diagnostic::verify(
                        format!("{subject}.dtype"),
                        "required dtype for buffer parameter",
                        "missing",
                        "buffer op parameter must specify dtype",
                    ));
                    None
                }
            };
            let access = parse_required_access(subject, spec.access.as_deref(), errors);
            (dtype.map(|dt| ParamKind::Buffer { dtype: dt }), access)
        }
        "state" => {
            if let Some(ref raw_dt) = spec.dtype {
                errors.push(Diagnostic::verify(
                    format!("{subject}.dtype"),
                    "omitted (opaque state parameter has no dtype)",
                    raw_dt,
                    "state op parameter must not specify dtype",
                ));
            }
            let access = parse_required_access(subject, spec.access.as_deref(), errors);
            (Some(ParamKind::State), access)
        }
        "scalar" => {
            let dtype = match spec.dtype.as_deref() {
                Some(raw) => match parse_dtype(raw) {
                    Some(dt) if dt.max_int_value().is_some() => Some(dt),
                    Some(dt) => {
                        errors.push(Diagnostic::verify(
                            format!("{subject}.dtype"),
                            "integer dtype (u8/u16/u32/u64/i8/i32/i64)",
                            format!("{dt:?}"),
                            "scalar op parameter must have an integer dtype",
                        ));
                        None
                    }
                    None => {
                        errors.push(Diagnostic::verify(
                            format!("{subject}.dtype"),
                            "integer dtype (u8/u16/u32/u64/i8/i32/i64)",
                            raw,
                            "unknown scalar parameter dtype",
                        ));
                        None
                    }
                },
                None => {
                    errors.push(Diagnostic::verify(
                        format!("{subject}.dtype"),
                        "required integer dtype for scalar parameter",
                        "missing",
                        "scalar op parameter must specify an integer dtype",
                    ));
                    None
                }
            };
            let access = match spec.access.as_deref() {
                None => Some(ParamAccess::In),
                Some(raw) => match parse_access(raw) {
                    Some(ParamAccess::In) => Some(ParamAccess::In),
                    Some(other) => {
                        errors.push(Diagnostic::verify(
                            format!("{subject}.access"),
                            "in (scalar parameters are read-only)",
                            format!("{other:?}"),
                            "scalar op parameter must have read-only access (in)",
                        ));
                        None
                    }
                    None => {
                        errors.push(Diagnostic::verify(
                            format!("{subject}.access"),
                            "in",
                            raw,
                            "unknown parameter access mode",
                        ));
                        None
                    }
                },
            };
            (dtype.map(|dt| ParamKind::Scalar { dtype: dt }), access)
        }
        other => {
            errors.push(Diagnostic::verify(
                format!("{subject}.kind"),
                "one of {buffer, state, scalar}",
                other,
                "unknown op parameter kind",
            ));
            (None, None)
        }
    };

    if errors.len() == start_errs
        && !spec.name.is_empty()
        && let (Some(kind), Some(access)) = (kind, access)
    {
        Some(OpParam {
            name: spec.name.clone(),
            kind,
            access,
        })
    } else {
        None
    }
}

fn parse_required_access(
    subject: &str,
    raw: Option<&str>,
    errors: &mut VerifyErrors,
) -> Option<ParamAccess> {
    match raw {
        Some(val) => match parse_access(val) {
            Some(acc) => Some(acc),
            None => {
                errors.push(Diagnostic::verify(
                    format!("{subject}.access"),
                    "one of {in, out, inout}",
                    val,
                    "unknown parameter access mode",
                ));
                None
            }
        },
        None => {
            errors.push(Diagnostic::verify(
                format!("{subject}.access"),
                "one of {in, out, inout}",
                "missing",
                "parameter must specify access mode",
            ));
            None
        }
    }
}

fn materialize_launch(
    subject: &str,
    spec: &LaunchSpec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<LaunchDecl> {
    let start_errs = errors.len();

    let is_extern = spec.extern_op.is_some();

    if let Some(module) = &spec.module
        && module.is_empty()
    {
        errors.push(Diagnostic::verify(
            format!("{subject}.module"),
            "non-empty module name",
            "empty string",
            "kernel launch module name must not be empty",
        ));
    }
    if let Some(entry) = &spec.entry
        && entry.is_empty()
    {
        errors.push(Diagnostic::verify(
            format!("{subject}.entry"),
            "non-empty kernel entry symbol",
            "empty string",
            "kernel launch entry symbol must not be empty",
        ));
    }
    let extern_target = spec
        .extern_op
        .as_ref()
        .and_then(|ext| materialize_extern(subject, ext, errors));

    let target = match (&spec.extern_op, &spec.module, &spec.entry) {
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
            errors.push(Diagnostic::verify(
                format!("{subject}.target"),
                "either (module + entry) or extern, not both",
                "both extern and module/entry set",
                "launch cannot specify both extern and kernel module/entry",
            ));
            None
        }
        (Some(_), None, None) => extern_target.map(LaunchTarget::Extern),
        (None, Some(module), Some(entry)) => {
            if module.is_empty() || entry.is_empty() {
                None
            } else {
                Some(LaunchTarget::Kernel {
                    module: module.clone(),
                    entry: entry.clone(),
                })
            }
        }
        (None, Some(_), None) => {
            errors.push(Diagnostic::verify(
                format!("{subject}.entry"),
                "non-empty kernel entry symbol",
                "missing",
                "kernel launch with module must also specify entry",
            ));
            None
        }
        (None, None, Some(_)) => {
            errors.push(Diagnostic::verify(
                format!("{subject}.module"),
                "non-empty module name",
                "missing",
                "kernel launch with entry must also specify module",
            ));
            None
        }
        (None, None, None) => {
            errors.push(Diagnostic::verify(
                format!("{subject}.target"),
                "(module + entry) or extern",
                "missing",
                "launch must specify either (module + entry) or extern",
            ));
            None
        }
    };

    let grid = match &spec.grid {
        Some([gx, gy, gz]) => {
            let x = materialize_expr(&format!("{subject}.grid[0]"), gx, bindings, errors);
            let y = materialize_expr(&format!("{subject}.grid[1]"), gy, bindings, errors);
            let z = materialize_expr(&format!("{subject}.grid[2]"), gz, bindings, errors);
            match (x, y, z) {
                (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                _ => None,
            }
        }
        None if is_extern => Some([
            ScalarExpr::constant(1),
            ScalarExpr::constant(1),
            ScalarExpr::constant(1),
        ]),
        None => {
            errors.push(Diagnostic::verify(
                format!("{subject}.grid"),
                "[grid_x, grid_y, grid_z]",
                "missing",
                "kernel launch must specify 3D grid dimensions",
            ));
            None
        }
    };

    let block = match &spec.block {
        Some([bx, by, bz]) => {
            let x = resolve_u32_spec(&format!("{subject}.block[0]"), bx, bindings, errors);
            let y = resolve_u32_spec(&format!("{subject}.block[1]"), by, bindings, errors);
            let z = resolve_u32_spec(&format!("{subject}.block[2]"), bz, bindings, errors);
            match (x, y, z) {
                (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                _ => None,
            }
        }
        None if is_extern => Some([1, 1, 1]),
        None => {
            errors.push(Diagnostic::verify(
                format!("{subject}.block"),
                "[block_x, block_y, block_z]",
                "missing",
                "kernel launch must specify 3D block dimensions",
            ));
            None
        }
    };

    let shared_mem = match &spec.shared_mem {
        Some(expr) => materialize_expr(&format!("{subject}.shared_mem"), expr, bindings, errors),
        None => Some(ScalarExpr::constant(0)),
    };

    let cluster = match &spec.cluster {
        Some([cx, cy, cz]) => {
            let x = resolve_u32_spec(&format!("{subject}.cluster[0]"), cx, bindings, errors);
            let y = resolve_u32_spec(&format!("{subject}.cluster[1]"), cy, bindings, errors);
            let z = resolve_u32_spec(&format!("{subject}.cluster[2]"), cz, bindings, errors);
            match (x, y, z) {
                (Some(x), Some(y), Some(z)) => Some(Some([x, y, z])),
                _ => None,
            }
        }
        None => Some(None),
    };

    let when = match &spec.when {
        Some(w) => {
            if w.var.is_empty() {
                errors.push(Diagnostic::verify(
                    format!("{subject}.when.var"),
                    "non-empty runtime var name",
                    "empty string",
                    "when predicate var name must not be empty",
                ));
            }
            let min = resolve_u64_spec(&format!("{subject}.when.min"), &w.min, bindings, errors);
            let max = resolve_u64_spec(&format!("{subject}.when.max"), &w.max, bindings, errors);
            match (min, max) {
                (Some(min), Some(max)) => {
                    if min == 0 || min > max {
                        errors.push(Diagnostic::verify(
                            format!("{subject}.when"),
                            "1 <= min <= max",
                            format!("min={min}, max={max}"),
                            "when range is zero or inverted",
                        ));
                        None
                    } else if w.var.is_empty() {
                        None
                    } else {
                        Some(Some(WhenRange {
                            var: w.var.clone(),
                            min,
                            max,
                        }))
                    }
                }
                _ => None,
            }
        }
        None => Some(None),
    };

    let mut args = Vec::with_capacity(spec.args.len());
    for (idx, arg) in spec.args.iter().enumerate() {
        let a_subj = format!("{subject}.args[{idx}]");
        if let Some(materialized) = materialize_launch_arg(&a_subj, arg, bindings, errors) {
            args.push(materialized);
        }
    }

    if errors.len() == start_errs
        && let (Some(target), Some(grid), Some(block), Some(shared_mem), Some(cluster), Some(when)) =
            (target, grid, block, shared_mem, cluster, when)
    {
        Some(LaunchDecl {
            target,
            grid,
            block,
            shared_mem,
            cluster,
            pdl: spec.pdl,
            when,
            args,
        })
    } else {
        None
    }
}

fn materialize_extern(
    subject: &str,
    spec: &ExternSpec,
    errors: &mut VerifyErrors,
) -> Option<ExternOp> {
    match spec {
        ExternSpec::CublasLtGemm {
            trans_a,
            trans_b,
            accumulate,
        } => Some(ExternOp::CublasLtGemm {
            trans_a: *trans_a,
            trans_b: *trans_b,
            accumulate: *accumulate,
        }),
        ExternSpec::NcclAllReduce { group } => {
            check_non_empty_group(subject, group, errors)?;
            Some(ExternOp::NcclAllReduce {
                group: group.clone(),
            })
        }
        ExternSpec::NcclAllGather { group } => {
            check_non_empty_group(subject, group, errors)?;
            Some(ExternOp::NcclAllGather {
                group: group.clone(),
            })
        }
        ExternSpec::NcclReduceScatter { group } => {
            check_non_empty_group(subject, group, errors)?;
            Some(ExternOp::NcclReduceScatter {
                group: group.clone(),
            })
        }
        ExternSpec::NcclAllToAll { group } => {
            check_non_empty_group(subject, group, errors)?;
            Some(ExternOp::NcclAllToAll {
                group: group.clone(),
            })
        }
    }
}

fn check_non_empty_group(subject: &str, group: &str, errors: &mut VerifyErrors) -> Option<()> {
    if group.is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.extern.group"),
            "non-empty topology group name",
            "empty string",
            "collective extern op must specify a non-empty topology group",
        ));
        None
    } else {
        Some(())
    }
}

fn materialize_launch_arg(
    subject: &str,
    spec: &LaunchArgSpec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<LaunchArg> {
    match spec {
        LaunchArgSpec::Shorthand(raw) => materialize_shorthand_arg(subject, raw, bindings, errors),
        LaunchArgSpec::Structured(structured) => {
            materialize_structured_arg(subject, structured, bindings, errors)
        }
    }
}

fn materialize_shorthand_arg(
    subject: &str,
    raw: &str,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<LaunchArg> {
    let Some((prefix, rest)) = raw.split_once(':') else {
        errors.push(Diagnostic::verify(
            subject,
            "param:<name>, scratch:<name>, or <dtype>:(var:<name>|const:<name>|<literal>)",
            raw,
            "invalid launch argument shorthand syntax",
        ));
        return None;
    };

    if prefix == "param" {
        if !is_valid_ref_name(rest) {
            errors.push(Diagnostic::verify(
                subject,
                "param:<non-empty-name>",
                raw,
                "invalid param launch argument shorthand",
            ));
            return None;
        }
        return Some(LaunchArg::Param {
            name: rest.to_owned(),
            byte_offset: ScalarExpr::constant(0),
        });
    }

    if prefix == "scratch" {
        if !is_valid_ref_name(rest) {
            errors.push(Diagnostic::verify(
                subject,
                "scratch:<non-empty-name>",
                raw,
                "invalid scratch launch argument shorthand",
            ));
            return None;
        }
        return Some(LaunchArg::Scratch {
            name: rest.to_owned(),
            byte_offset: ScalarExpr::constant(0),
        });
    }

    let Some(dtype) = parse_dtype(prefix) else {
        errors.push(Diagnostic::verify(
            subject,
            "param:<name>, scratch:<name>, or <dtype>:(var:<name>|const:<name>|<literal>)",
            raw,
            "unknown prefix or dtype in launch argument shorthand",
        ));
        return None;
    };

    if let Some(var_name) = rest.strip_prefix("var:") {
        if dtype.max_int_value().is_none() {
            errors.push(Diagnostic::verify(
                subject,
                "integer dtype for dynamic var scalar launch argument",
                raw,
                "float or sub-byte scalar launch arguments cannot reference a dynamic var",
            ));
            return None;
        }
        if !is_valid_ref_name(var_name) {
            errors.push(Diagnostic::verify(
                subject,
                "<dtype>:var:<non-empty-name>",
                raw,
                "invalid var reference in scalar launch argument shorthand",
            ));
            return None;
        }
        return Some(LaunchArg::Scalar {
            expr: ScalarExpr::var(var_name),
            dtype,
        });
    }

    if let Some(const_name) = rest.strip_prefix("const:") {
        if !is_valid_ref_name(const_name) {
            errors.push(Diagnostic::verify(
                subject,
                "<dtype>:const:<non-empty-name>",
                raw,
                "invalid const reference in scalar launch argument shorthand",
            ));
            return None;
        }
        return materialize_const_scalar_binding(subject, dtype, const_name, bindings, errors);
    }

    if rest.is_empty() || rest.contains(':') {
        errors.push(Diagnostic::verify(
            subject,
            "<dtype>:<literal>",
            raw,
            "invalid literal in scalar launch argument shorthand",
        ));
        return None;
    }

    materialize_scalar_literal_str(subject, dtype, rest, errors)
}

fn materialize_const_scalar_binding(
    subject: &str,
    dtype: DType,
    const_name: &str,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<LaunchArg> {
    if dtype == DType::F32 {
        match bindings.get_f32_bits(const_name) {
            Some(bits) => {
                let val = f32::from_bits(bits);
                if !val.is_finite() {
                    errors.push(Diagnostic::verify(
                        subject,
                        format!("finite f32 value for binding `{const_name}`"),
                        format!("{val} (bits {bits:#010x})"),
                        "f32 constant binding must be finite",
                    ));
                    return None;
                }
                Some(LaunchArg::Scalar {
                    expr: ScalarExpr::constant(u64::from(bits)),
                    dtype: DType::F32,
                })
            }
            None => {
                let actual = if bindings.get_u64(const_name).is_some() {
                    format!("`{const_name}` bound as u64, not f32")
                } else {
                    format!("missing f32 binding `{const_name}`")
                };
                errors.push(Diagnostic::verify(
                    subject,
                    format!("f32 binding `{const_name}` in ManifestBindings"),
                    actual,
                    "unresolved f32 constant binding in op manifest",
                ));
                None
            }
        }
    } else if let Some(max_val) = dtype.max_int_value() {
        match bindings.get_u64(const_name) {
            Some(val) if val <= max_val => Some(LaunchArg::Scalar {
                expr: ScalarExpr::constant(val),
                dtype,
            }),
            Some(val) => {
                errors.push(Diagnostic::verify(
                    subject,
                    format!("<= {max_val} for {dtype:?}"),
                    val.to_string(),
                    "bound integer constant exceeds scalar launch argument dtype range",
                ));
                None
            }
            None => {
                let actual = if bindings.get_f32_bits(const_name).is_some() {
                    format!("`{const_name}` bound as f32, not u64")
                } else {
                    format!("missing u64 binding `{const_name}`")
                };
                errors.push(Diagnostic::verify(
                    subject,
                    format!("u64 binding `{const_name}` in ManifestBindings"),
                    actual,
                    "unresolved u64 constant binding in op manifest",
                ));
                None
            }
        }
    } else {
        errors.push(Diagnostic::verify(
            subject,
            "integer dtype or f32 for const binding",
            format!("{dtype:?}"),
            "const bindings are only supported for integer dtypes and f32",
        ));
        None
    }
}

fn materialize_scalar_literal_str(
    subject: &str,
    dtype: DType,
    literal: &str,
    errors: &mut VerifyErrors,
) -> Option<LaunchArg> {
    if dtype == DType::F32 {
        match literal.parse::<f32>() {
            Ok(val) if val.is_finite() => Some(LaunchArg::const_f32(val)),
            Ok(_) => {
                errors.push(Diagnostic::verify(
                    subject,
                    "finite f32 literal",
                    literal,
                    "f32 scalar literal must be finite (NaN/inf not allowed)",
                ));
                None
            }
            Err(_) => {
                errors.push(Diagnostic::verify(
                    subject,
                    "finite f32 literal",
                    literal,
                    "failed to parse f32 scalar literal",
                ));
                None
            }
        }
    } else if let Some(max_val) = dtype.max_int_value() {
        match parse_u64_literal(literal) {
            Some(val) if val <= max_val => Some(LaunchArg::Scalar {
                expr: ScalarExpr::constant(val),
                dtype,
            }),
            Some(val) => {
                errors.push(Diagnostic::verify(
                    subject,
                    format!("<= {max_val} for {dtype:?}"),
                    val.to_string(),
                    "integer scalar literal exceeds dtype range",
                ));
                None
            }
            None => {
                errors.push(Diagnostic::verify(
                    subject,
                    format!("non-negative integer literal for {dtype:?}"),
                    literal,
                    "failed to parse integer scalar literal",
                ));
                None
            }
        }
    } else if matches!(dtype, DType::F16 | DType::BF16) {
        match parse_u64_literal(literal) {
            Some(bits) if bits <= u64::from(u16::MAX) => Some(LaunchArg::Scalar {
                expr: ScalarExpr::constant(bits),
                dtype,
            }),
            Some(bits) => {
                errors.push(Diagnostic::verify(
                    subject,
                    format!("raw 16-bit IEEE-754 pattern <= 0xffff for {dtype:?}"),
                    format!("{bits:#x}"),
                    "16-bit float scalar bit pattern exceeds u16 range",
                ));
                None
            }
            None => {
                errors.push(Diagnostic::verify(
                    subject,
                    format!("raw 16-bit unsigned integer pattern for {dtype:?}"),
                    literal,
                    "failed to parse 16-bit float bit pattern",
                ));
                None
            }
        }
    } else {
        errors.push(Diagnostic::verify(
            subject,
            "integer dtype or constant f32/f16/bf16",
            format!("{dtype:?}"),
            "unsupported scalar launch argument dtype",
        ));
        None
    }
}

fn materialize_structured_arg(
    subject: &str,
    spec: &StructuredLaunchArgSpec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<LaunchArg> {
    match spec {
        StructuredLaunchArgSpec::Param(p) => {
            let start_errs = errors.len();
            if p.name.is_empty() {
                errors.push(Diagnostic::verify(
                    format!("{subject}.param.name"),
                    "non-empty op parameter name",
                    "empty string",
                    "param launch argument name must not be empty",
                ));
            }
            let byte_offset = match &p.byte_offset {
                Some(e) => {
                    materialize_expr(&format!("{subject}.param.byte_offset"), e, bindings, errors)
                }
                None => Some(ScalarExpr::constant(0)),
            };
            if errors.len() == start_errs
                && let Some(byte_offset) = byte_offset
            {
                Some(LaunchArg::Param {
                    name: p.name.clone(),
                    byte_offset,
                })
            } else {
                None
            }
        }
        StructuredLaunchArgSpec::Scratch(s) => {
            let start_errs = errors.len();
            if s.name.is_empty() {
                errors.push(Diagnostic::verify(
                    format!("{subject}.scratch.name"),
                    "non-empty scratch buffer name",
                    "empty string",
                    "scratch launch argument name must not be empty",
                ));
            }
            let byte_offset = match &s.byte_offset {
                Some(e) => materialize_expr(
                    &format!("{subject}.scratch.byte_offset"),
                    e,
                    bindings,
                    errors,
                ),
                None => Some(ScalarExpr::constant(0)),
            };
            if errors.len() == start_errs
                && let Some(byte_offset) = byte_offset
            {
                Some(LaunchArg::Scratch {
                    name: s.name.clone(),
                    byte_offset,
                })
            } else {
                None
            }
        }
        StructuredLaunchArgSpec::Scalar(s) => {
            let Some(dtype) = parse_dtype(&s.dtype) else {
                errors.push(Diagnostic::verify(
                    format!("{subject}.scalar.dtype"),
                    "valid DType name",
                    &s.dtype,
                    "unknown scalar launch argument dtype",
                ));
                return None;
            };
            let expr_subj = format!("{subject}.scalar.expr");
            if dtype == DType::F32 {
                match &s.expr {
                    ExprSpec::Ref(r) => {
                        if let Some(const_name) = r.strip_prefix("const:") {
                            if !is_valid_ref_name(const_name) {
                                errors.push(Diagnostic::verify(
                                    &expr_subj,
                                    "const:<non-empty-name>",
                                    r,
                                    "invalid f32 const reference",
                                ));
                                None
                            } else {
                                materialize_const_scalar_binding(
                                    &expr_subj, dtype, const_name, bindings, errors,
                                )
                            }
                        } else if r.starts_with("var:") {
                            errors.push(Diagnostic::verify(
                                &expr_subj,
                                "const:<name> or string f32 literal",
                                r,
                                "f32 scalar launch arguments cannot reference a dynamic var",
                            ));
                            None
                        } else {
                            materialize_scalar_literal_str(&expr_subj, dtype, r, errors)
                        }
                    }
                    ExprSpec::Literal(v) => {
                        errors.push(Diagnostic::verify(
                            &expr_subj,
                            "const:<name> or string f32 literal (e.g. \"1.0\")",
                            v.to_string(),
                            "integer literal is ambiguous for f32 scalar argument; use a string float literal or const binding",
                        ));
                        None
                    }
                    ExprSpec::Compound(_) => {
                        errors.push(Diagnostic::verify(
                            &expr_subj,
                            "const:<name> or string f32 literal",
                            "compound integer expression",
                            "compound integer expressions cannot be used for f32 scalar arguments",
                        ));
                        None
                    }
                }
            } else if let Some(max_val) = dtype.max_int_value() {
                let expr = materialize_expr(&expr_subj, &s.expr, bindings, errors)?;
                if let ScalarExpr::Const(v) = expr
                    && v > max_val
                {
                    errors.push(Diagnostic::verify(
                        &expr_subj,
                        format!("<= {max_val} for {dtype:?}"),
                        v.to_string(),
                        "constant scalar launch expression exceeds declared dtype range",
                    ));
                    return None;
                }
                Some(LaunchArg::Scalar { expr, dtype })
            } else if matches!(dtype, DType::F16 | DType::BF16) {
                match &s.expr {
                    ExprSpec::Literal(bits) if *bits <= u64::from(u16::MAX) => {
                        Some(LaunchArg::Scalar {
                            expr: ScalarExpr::constant(*bits),
                            dtype,
                        })
                    }
                    ExprSpec::Literal(bits) => {
                        errors.push(Diagnostic::verify(
                            &expr_subj,
                            format!("raw 16-bit IEEE-754 pattern <= 0xffff for {dtype:?}"),
                            format!("{bits:#x}"),
                            "16-bit float scalar bit pattern exceeds u16 range",
                        ));
                        None
                    }
                    ExprSpec::Ref(raw) => {
                        if raw.starts_with("var:") || raw.starts_with("const:") {
                            errors.push(Diagnostic::verify(
                                &expr_subj,
                                format!("raw 16-bit bit-pattern literal for {dtype:?}"),
                                raw,
                                "16-bit float scalar arguments cannot reference var or const bindings",
                            ));
                            None
                        } else {
                            materialize_scalar_literal_str(&expr_subj, dtype, raw, errors)
                        }
                    }
                    other => {
                        errors.push(Diagnostic::verify(
                            &expr_subj,
                            format!("raw 16-bit integer or hex string literal for {dtype:?}"),
                            format!("{other:?}"),
                            "16-bit float scalar arguments require an unsigned 16-bit bit-pattern literal",
                        ));
                        None
                    }
                }
            } else {
                errors.push(Diagnostic::verify(
                    format!("{subject}.scalar.dtype"),
                    "integer dtype or constant f32/f16/bf16",
                    format!("{dtype:?}"),
                    "unsupported scalar launch argument dtype",
                ));
                None
            }
        }
        StructuredLaunchArgSpec::Pack(p) => materialize_pack(subject, p, bindings, errors),
        StructuredLaunchArgSpec::Tensormap(tm) => {
            materialize_tensormap(subject, tm, bindings, errors)
        }
    }
}

fn materialize_pack(
    subject: &str,
    spec: &PackArgSpec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<LaunchArg> {
    let start_errs = errors.len();
    let total_bytes = resolve_u32_spec(
        &format!("{subject}.pack.total_bytes"),
        &spec.total_bytes,
        bindings,
        errors,
    );
    let mut fields = Vec::with_capacity(spec.fields.len());
    for (idx, field) in spec.fields.iter().enumerate() {
        let f_subj = format!("{subject}.pack.fields[{idx}]");
        let byte_offset = resolve_u32_spec(
            &format!("{f_subj}.byte_offset"),
            &field.byte_offset,
            bindings,
            errors,
        );
        let width_bytes = resolve_u32_spec(
            &format!("{f_subj}.width_bytes"),
            &field.width_bytes,
            bindings,
            errors,
        );
        let value =
            materialize_launch_arg(&format!("{f_subj}.value"), &field.value, bindings, errors);
        if let (Some(byte_offset), Some(width_bytes), Some(value)) =
            (byte_offset, width_bytes, value)
        {
            fields.push(PackField {
                byte_offset,
                width_bytes,
                value: Box::new(value),
            });
        }
    }
    if errors.len() == start_errs
        && let Some(total_bytes) = total_bytes
    {
        Some(LaunchArg::Pack(PackStruct {
            total_bytes,
            fields,
        }))
    } else {
        None
    }
}

fn materialize_tensormap(
    subject: &str,
    spec: &TensorMapArgSpec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<LaunchArg> {
    let start_errs = errors.len();
    let base = parse_tensormap_base(&format!("{subject}.tensormap.base"), &spec.base, errors);
    let dtype = match parse_dtype(&spec.dtype) {
        Some(dt) => Some(dt),
        None => {
            errors.push(Diagnostic::verify(
                format!("{subject}.tensormap.dtype"),
                "valid DType name",
                &spec.dtype,
                "unknown tensormap dtype",
            ));
            None
        }
    };
    let swizzle = match spec.swizzle.as_deref() {
        None => Some(SwizzleMode::None),
        Some(raw) => match parse_swizzle(raw) {
            Some(sw) => Some(sw),
            None => {
                errors.push(Diagnostic::verify(
                    format!("{subject}.tensormap.swizzle"),
                    "one of {none, b32, b64, b128}",
                    raw,
                    "unknown tensormap swizzle mode",
                ));
                None
            }
        },
    };

    let mut dims = Vec::with_capacity(spec.dims.len());
    for (idx, dim) in spec.dims.iter().enumerate() {
        if let Some(v) = resolve_u64_spec(
            &format!("{subject}.tensormap.dims[{idx}]"),
            dim,
            bindings,
            errors,
        ) {
            dims.push(v);
        }
    }
    let mut box_dims = Vec::with_capacity(spec.box_dims.len());
    for (idx, bd) in spec.box_dims.iter().enumerate() {
        if let Some(v) = resolve_u32_spec(
            &format!("{subject}.tensormap.box_dims[{idx}]"),
            bd,
            bindings,
            errors,
        ) {
            box_dims.push(v);
        }
    }
    let mut strides = Vec::with_capacity(spec.strides.len());
    for (idx, st) in spec.strides.iter().enumerate() {
        if let Some(v) = resolve_u64_spec(
            &format!("{subject}.tensormap.strides[{idx}]"),
            st,
            bindings,
            errors,
        ) {
            strides.push(v);
        }
    }

    if errors.len() == start_errs
        && let (Some(base), Some(dtype), Some(swizzle)) = (base, dtype, swizzle)
    {
        Some(LaunchArg::TensorMap(TensorMapDecl {
            base,
            dtype,
            dims,
            box_dims,
            strides,
            swizzle,
        }))
    } else {
        None
    }
}

fn parse_tensormap_base(
    subject: &str,
    raw: &str,
    errors: &mut VerifyErrors,
) -> Option<TensorMapBase> {
    if let Some(name) = raw.strip_prefix("param:") {
        if is_valid_ref_name(name) {
            return Some(TensorMapBase::Param(name.to_owned()));
        }
    } else if let Some(name) = raw.strip_prefix("scratch:")
        && is_valid_ref_name(name)
    {
        return Some(TensorMapBase::Scratch(name.to_owned()));
    }
    errors.push(Diagnostic::verify(
        subject,
        "param:<name> or scratch:<name>",
        raw,
        "invalid tensormap base reference",
    ));
    None
}

fn resolve_u64_spec(
    subject: &str,
    spec: &U64Spec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<u64> {
    match spec {
        U64Spec::Literal(v) => Some(*v),
        U64Spec::Ref(raw) => {
            if let Some(const_name) = raw.strip_prefix("const:") {
                if !is_valid_ref_name(const_name) {
                    errors.push(Diagnostic::verify(
                        subject,
                        "const:<non-empty-name> or u64 literal",
                        raw,
                        "invalid constant reference",
                    ));
                    return None;
                }
                match bindings.get_u64(const_name) {
                    Some(v) => Some(v),
                    None => {
                        let actual = if bindings.get_f32_bits(const_name).is_some() {
                            format!("`{const_name}` bound as f32, not u64")
                        } else {
                            format!("missing u64 binding `{const_name}`")
                        };
                        errors.push(Diagnostic::verify(
                            subject,
                            format!("u64 binding `{const_name}` in ManifestBindings"),
                            actual,
                            "unresolved u64 constant binding in op manifest",
                        ));
                        None
                    }
                }
            } else if raw.starts_with("var:") {
                errors.push(Diagnostic::verify(
                    subject,
                    "u64 literal or const:<name>",
                    raw,
                    "dynamic var reference is not permitted where a static constant is required",
                ));
                None
            } else {
                errors.push(Diagnostic::verify(
                    subject,
                    "u64 literal or const:<name>",
                    raw,
                    "invalid constant specification",
                ));
                None
            }
        }
    }
}

fn resolve_u32_spec(
    subject: &str,
    spec: &U64Spec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<u32> {
    let val = resolve_u64_spec(subject, spec, bindings, errors)?;
    match u32::try_from(val) {
        Ok(v) => Some(v),
        Err(_) => {
            errors.push(Diagnostic::verify(
                subject,
                format!("u32 value <= {}", u32::MAX),
                val.to_string(),
                "constant value exceeds u32 range",
            ));
            None
        }
    }
}

fn materialize_expr(
    subject: &str,
    spec: &ExprSpec,
    bindings: &ManifestBindings,
    errors: &mut VerifyErrors,
) -> Option<ScalarExpr> {
    match spec {
        ExprSpec::Literal(v) => Some(ScalarExpr::Const(*v)),
        ExprSpec::Ref(raw) => {
            if let Some(var_name) = raw.strip_prefix("var:") {
                if !is_valid_ref_name(var_name) {
                    errors.push(Diagnostic::verify(
                        subject,
                        "var:<non-empty-name>",
                        raw,
                        "invalid var expression reference",
                    ));
                    return None;
                }
                Some(ScalarExpr::Var(var_name.to_owned()))
            } else if let Some(const_name) = raw.strip_prefix("const:") {
                if !is_valid_ref_name(const_name) {
                    errors.push(Diagnostic::verify(
                        subject,
                        "const:<non-empty-name>",
                        raw,
                        "invalid const expression reference",
                    ));
                    return None;
                }
                match bindings.get_u64(const_name) {
                    Some(v) => Some(ScalarExpr::Const(v)),
                    None => {
                        let actual = if bindings.get_f32_bits(const_name).is_some() {
                            format!("`{const_name}` bound as f32, not u64")
                        } else {
                            format!("missing u64 binding `{const_name}`")
                        };
                        errors.push(Diagnostic::verify(
                            subject,
                            format!("u64 binding `{const_name}` in ManifestBindings"),
                            actual,
                            "unresolved u64 constant binding in expression",
                        ));
                        None
                    }
                }
            } else {
                errors.push(Diagnostic::verify(
                    subject,
                    "u64 literal, var:<name>, const:<name>, or compound expression",
                    raw,
                    "invalid scalar expression string",
                ));
                None
            }
        }
        ExprSpec::Compound(compound) => match compound {
            CompoundExprSpec::CeilDiv(inner, divisor_spec) => {
                let lhs = materialize_expr(subject, inner, bindings, errors);
                let rhs = resolve_u64_spec(subject, divisor_spec, bindings, errors);
                if let Some(0) = rhs {
                    errors.push(Diagnostic::verify(
                        subject,
                        "ceil_div divisor >= 1",
                        "0",
                        "ceil_div divisor must be at least 1",
                    ));
                    return None;
                }
                match (lhs, rhs) {
                    (Some(ScalarExpr::Const(v)), Some(d)) => Some(ScalarExpr::Const(v.div_ceil(d))),
                    (Some(expr), Some(d)) => Some(expr.ceil_div(d)),
                    _ => None,
                }
            }
            CompoundExprSpec::Mul(inner, factor_spec) => {
                let lhs = materialize_expr(subject, inner, bindings, errors);
                let rhs = resolve_u64_spec(subject, factor_spec, bindings, errors);
                match (lhs, rhs) {
                    (Some(ScalarExpr::Const(v)), Some(f)) => match v.checked_mul(f) {
                        Some(prod) => Some(ScalarExpr::Const(prod)),
                        None => {
                            errors.push(Diagnostic::verify(
                                subject,
                                "u64 product without overflow",
                                format!("mul({v}, {f})"),
                                "u64 overflow while constant-folding mul expression",
                            ));
                            None
                        }
                    },
                    (Some(expr), Some(f)) => Some(expr * f),
                    _ => None,
                }
            }
            CompoundExprSpec::Add(inner, offset_spec) => {
                let lhs = materialize_expr(subject, inner, bindings, errors);
                let rhs = resolve_u64_spec(subject, offset_spec, bindings, errors);
                match (lhs, rhs) {
                    (Some(ScalarExpr::Const(v)), Some(off)) => match v.checked_add(off) {
                        Some(sum) => Some(ScalarExpr::Const(sum)),
                        None => {
                            errors.push(Diagnostic::verify(
                                subject,
                                "u64 sum without overflow",
                                format!("add({v}, {off})"),
                                "u64 overflow while constant-folding add expression",
                            ));
                            None
                        }
                    },
                    (Some(expr), Some(off)) => Some(expr + off),
                    _ => None,
                }
            }
            CompoundExprSpec::Clamp { expr, start, len } => {
                let inner = materialize_expr(subject, expr, bindings, errors);
                let start_val = resolve_u64_spec(subject, start, bindings, errors);
                let len_val = resolve_u64_spec(subject, len, bindings, errors);
                match (inner, start_val, len_val) {
                    (Some(ScalarExpr::Const(v)), Some(s), Some(l)) => {
                        Some(ScalarExpr::Const(v.saturating_sub(s).min(l)))
                    }
                    (Some(e), Some(s), Some(l)) => Some(e.clamp(s, l)),
                    _ => None,
                }
            }
        },
    }
}

fn is_valid_ref_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(':') && !name.chars().any(char::is_whitespace)
}

fn parse_u64_literal(raw: &str) -> Option<u64> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else {
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        raw.parse::<u64>().ok()
    }
}

fn parse_dtype(raw: &str) -> Option<DType> {
    match raw.to_ascii_lowercase().as_str() {
        "f32" => Some(DType::F32),
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        "fp8e4m3" | "fp8_e4m3" => Some(DType::FP8E4M3),
        "fp8e5m2" | "fp8_e5m2" => Some(DType::FP8E5M2),
        "fp8e8m0" | "fp8_e8m0" => Some(DType::FP8E8M0),
        "fp4e2m1" | "fp4_e2m1" => Some(DType::FP4E2M1),
        "i8" => Some(DType::I8),
        "i32" => Some(DType::I32),
        "i64" => Some(DType::I64),
        "u8" => Some(DType::U8),
        "u16" => Some(DType::U16),
        "u32" => Some(DType::U32),
        "u64" => Some(DType::U64),
        _ => None,
    }
}

fn parse_access(raw: &str) -> Option<ParamAccess> {
    match raw.to_ascii_lowercase().as_str() {
        "in" => Some(ParamAccess::In),
        "out" => Some(ParamAccess::Out),
        "inout" | "in_out" => Some(ParamAccess::InOut),
        _ => None,
    }
}

fn parse_swizzle(raw: &str) -> Option<SwizzleMode> {
    match raw.to_ascii_lowercase().as_str() {
        "none" => Some(SwizzleMode::None),
        "b32" => Some(SwizzleMode::B32),
        "b64" => Some(SwizzleMode::B64),
        "b128" => Some(SwizzleMode::B128),
        _ => None,
    }
}

fn parse_module_kind(raw: &str) -> Option<ModuleKind> {
    match raw.to_ascii_lowercase().as_str() {
        "cubin" => Some(ModuleKind::Cubin),
        "nv_fatbin" | "nvfatbin" => Some(ModuleKind::NvFatbin),
        _ => None,
    }
}
