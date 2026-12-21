//! Model-agnostic GPU execution runner with cached flat engine handles and zero-allocation
//! steady-state decode scratch buffers.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use veriengine_contract::{
    DraftLayout, GraphRoleBindings, OutputRole, SampledTokensLayout, SamplingParams,
    ServingBindings, StepBatch, StepInputs, StepItem, TokenOutput, log_softmax_top_k,
    resolve_draft_tokens_layout, resolve_sampled_tokens_layout, sample_from_logits_with_params,
    state_specs_from_graph, validate_draft_logits_layout, verify_speculative_tokens,
};
use veriengine_cuda::{
    BufferHandle, CacheSession, CacheSessionConfig, Engine, EngineConfig, PreparedGraphSwap,
    ProgramHandle, RankAssignment, StatePoolCapacity, VarHandle,
};
use veriengine_pool::{Lease, MediaSpan, NULL_SLOT_ID, Pool, VeriCache};
use veriengine_step::{
    Access, BufferDecl, BufferKind, CallArg, DType, Diagnostic, ProgramKind, StepGraphIr,
    VerifiedStepGraph, bf16_to_f32, f16_to_f32, graph_ir, sha256_hex, verify,
};

use crate::ModelRuntimeBundle;
use crate::state_layout::StateRuntimeLayout;
use crate::vericache::RunTurnOutput;

/// Preceding token context for the first step on a newly hydrated or COW-rotated slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefixTail {
    start_pos: usize,
    tokens: [u32; 2],
}

impl PrefixTail {
    pub(crate) fn from_prefix(prefix: &[u32]) -> Option<Self> {
        let (&last, preceding) = prefix.split_last()?;
        Some(Self {
            start_pos: prefix.len(),
            tokens: [preceding.last().copied().unwrap_or(u32::MAX), last],
        })
    }

    pub(crate) fn advance(cur: Option<Self>, start_pos: usize, accepted: &[u32]) -> Option<Self> {
        let (&last, rest) = accepted.split_last()?;
        let prev = if let Some(&penultimate) = rest.last() {
            penultimate
        } else {
            cur.filter(|t| t.start_pos == start_pos)
                .map_or(u32::MAX, |t| t.tokens[1])
        };
        Some(Self {
            start_pos: start_pos.saturating_add(accepted.len()),
            tokens: [prev, last],
        })
    }

    pub(crate) fn at_pos(self, pos: usize) -> Option<Self> {
        (self.start_pos == pos).then_some(self)
    }

    fn insert(self, inputs: &mut Arc<BTreeMap<String, Vec<u8>>>) {
        // Two little-endian u32s, oldest first. A one-token prefix has no penultimate ID.
        Arc::make_mut(inputs).insert(
            "prefix_tail_tokens_u32".to_owned(),
            self.tokens.into_iter().flat_map(u32::to_le_bytes).collect(),
        );
    }
}

pub(crate) fn step_custom_inputs<L>(
    items: &[StepItem<'_, L>],
    prefix_tail: impl Fn(&L) -> Option<PrefixTail>,
) -> Vec<Arc<BTreeMap<String, Vec<u8>>>> {
    let mut inputs = Vec::new();
    for (index, item) in items.iter().enumerate() {
        // Attached only on the exact transition step whose start_pos matches the recorded
        // hydration or COW checkpoint slot-rotation cursor (`prefix_tail` is `None` for cold
        // leases and P/D handoff decode, and `start_pos` advances past it on steady-state steps).
        let tail = if item.start_pos > 0 {
            prefix_tail(item.lease).filter(|tail| tail.start_pos == item.start_pos)
        } else {
            None
        };
        if inputs.is_empty() && (tail.is_some() || !item.custom_inputs.is_empty()) {
            inputs.extend(items.iter().map(|item| Arc::clone(item.custom_inputs)));
        }
        if let Some(tail) = tail {
            tail.insert(&mut inputs[index]);
        }
    }
    inputs
}

/// Optional CUDA Graph shape bucketing configuration for pure single-token autoregressive steps.
///
/// When `single_token_batch_buckets` is non-empty, single-token steps whose sequence count `n`
/// falls within the configured buckets are padded to the smallest bucket `B >= n` using an
/// isolated padding page (and `NULL_SLOT_ID = 0` for `PerSeq` states), keeping captured CUDA
/// Graph counts bounded without mutating any live request state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShapeBucketingConfig {
    pub single_token_batch_buckets: Vec<usize>,
}

impl ShapeBucketingConfig {
    /// Selects the smallest configured bucket `B` satisfying `actual_seqs <= B <= max_batch_seqs`.
    #[must_use]
    pub fn select_bucket(&self, actual_seqs: usize, max_batch_seqs: usize) -> Option<usize> {
        if actual_seqs == 0 || self.single_token_batch_buckets.is_empty() {
            return None;
        }
        self.single_token_batch_buckets
            .iter()
            .copied()
            .filter(|&b| b >= actual_seqs && b <= max_batch_seqs)
            .min()
    }
}

struct SampledTokensBinding {
    buf_name: String,
    handle: BufferHandle,
    decl: BufferDecl,
    programs: BTreeMap<String, SampledTokensLayout>,
}

pub(crate) struct DraftTokensBinding {
    pub(crate) buf_name: String,
    pub(crate) handle: BufferHandle,
    pub(crate) decl: BufferDecl,
    pub(crate) programs: BTreeMap<String, DraftLayout>,
}

pub(crate) struct DraftLogitsBinding {
    pub(crate) buf_name: String,
    pub(crate) handle: BufferHandle,
    pub(crate) decl: BufferDecl,
    pub(crate) programs: BTreeMap<String, (DraftLayout, usize)>,
}

struct HotPathCache {
    graph_gen: u64,
    logits_handle: BufferHandle,
    logits_decl: BufferDecl,
    sampled_tokens: Option<SampledTokensBinding>,
    draft_tokens: Option<DraftTokensBinding>,
    draft_logits: Option<DraftLogitsBinding>,
    program_handles: BTreeMap<String, ProgramHandle>,
    input_handles: BTreeMap<String, BufferHandle>,
    var_handles: BTreeMap<String, VarHandle>,
    var_names: Vec<String>,
    var_vals_buf: Vec<u64>,
    staged_inputs: StepInputs,
    staged_vars: Vec<(VarHandle, u64)>,
    last_program_name: String,
    logits_raw: Vec<u8>,
    logits_f32: Vec<f32>,
    sampled_tokens_raw: Vec<u8>,
    draft_tokens_raw: Vec<u8>,
    draft_logits_raw: Vec<u8>,
    draft_logits_f32: Vec<f32>,
}

fn eval_buffer_bytes(
    decl: &BufferDecl,
    var_names: &[String],
    vars: &BTreeMap<String, u64>,
    scratch_vals: &mut Vec<u64>,
) -> Result<usize, Diagnostic> {
    scratch_vals.clear();
    scratch_vals.reserve(var_names.len());
    for name in var_names {
        let val = vars.get(name).copied().unwrap_or(0);
        scratch_vals.push(val);
    }
    let bytes = decl.eval_bytes(scratch_vals).map_err(|err| {
        Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "evaluatable active byte count",
            err.to_string(),
            err.to_string(),
        )
    })?;
    usize::try_from(bytes).map_err(|_| {
        Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "byte size fitting in usize",
            bytes.to_string(),
            "active buffer byte size exceeds usize",
        )
    })
}

fn step_programs_writing_buf(
    graph: &StepGraphIr,
    buf_id: veriengine_step::BufId,
) -> BTreeSet<String> {
    let mut writers = BTreeSet::new();
    for prog in &graph.programs {
        if !matches!(prog.kind, ProgramKind::Step { .. }) {
            continue;
        }
        let writes_buf = prog.calls.iter().any(|call| {
            let Some(op_decl) = graph.op(call.op) else {
                return false;
            };
            op_decl.params.iter().zip(&call.args).any(|(param, arg)| {
                param.access.is_write()
                    && matches!(arg, CallArg::Buffer { buf, .. } if *buf == buf_id)
            })
        });
        if writes_buf {
            writers.insert(prog.name.clone());
        }
    }
    writers
}

pub(crate) fn discover_sampled_tokens_binding(
    graph: &StepGraphIr,
    serving: &ServingBindings,
) -> Option<(String, BufferDecl, BTreeMap<String, SampledTokensLayout>)> {
    let buf_name = serving.outputs.get(&OutputRole::SampledTokens)?;
    let buf_id = graph.buf_id(buf_name)?;
    let decl = graph.buf(buf_id)?;
    if !matches!(decl.kind, BufferKind::Io(Access::Out | Access::InOut))
        || !matches!(decl.dtype, DType::U32 | DType::I32)
    {
        return None;
    }

    let writers = step_programs_writing_buf(graph, buf_id);
    let mut programs = BTreeMap::new();
    for prog_name in writers {
        if let Some(batch_role) = serving.program_batches.get(&prog_name)
            && let Ok(layout) = resolve_sampled_tokens_layout(graph, decl, batch_role)
        {
            programs.insert(prog_name, layout);
        }
    }
    if programs.is_empty() {
        return None;
    }
    Some((buf_name.clone(), decl.clone(), programs))
}

/// Computes the maximum statically declared speculative draft count `K` across all `Step`
/// programs writing `OutputRole::DraftTokens` (`0` when speculative drafting is not declared).
pub(crate) fn max_speculative_k_from_graph(
    graph: &StepGraphIr,
    serving: &ServingBindings,
) -> usize {
    let Some(buf_name) = serving.outputs.get(&OutputRole::DraftTokens) else {
        return 0;
    };
    let Some(buf_id) = graph.buf_id(buf_name) else {
        return 0;
    };
    let Some(decl) = graph.buf(buf_id) else {
        return 0;
    };
    if !matches!(decl.kind, BufferKind::Io(Access::Out | Access::InOut))
        || !matches!(decl.dtype, DType::U32 | DType::I32)
    {
        return 0;
    }
    let writers = step_programs_writing_buf(graph, buf_id);
    let mut max_k = 0usize;
    for prog_name in writers {
        if let Some(batch_role) = serving.program_batches.get(&prog_name)
            && let Ok(layout) = resolve_draft_tokens_layout(graph, decl, batch_role)
        {
            max_k = max_k.max(layout.k());
        }
    }
    max_k
}

/// Pure-CPU capability-invariance check run prior to hot-swapping an active graph.
///
/// Rejects any candidate graph that alters `OutputRole::Logits` dtype, in-graph
/// `OutputRole::SampledTokens` availability, or `max_speculative_tokens`, and returns the
/// candidate's canonical SHA-256 manifest digest.
pub(crate) fn validate_swap_capabilities(
    serving: &ServingBindings,
    old_logits_dtype: DType,
    old_sampled_tokens: bool,
    old_max_spec: usize,
    max_context_tokens: usize,
    new_verified: &VerifiedStepGraph,
) -> Result<String, Diagnostic> {
    let projected = GraphRoleBindings::project(new_verified, serving, max_context_tokens, None)
        .map_err(|errs| {
            Diagnostic::verify(
                "swap_graph.GraphRoleBindings",
                "valid serving role projection",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
    let logits_buf_name = projected.outputs.get(&OutputRole::Logits).ok_or_else(|| {
        Diagnostic::verify(
            "swap_graph.outputs",
            "OutputRole::Logits buffer",
            "missing",
            "candidate graph omits OutputRole::Logits",
        )
    })?;
    let ir = graph_ir(new_verified.graph());
    let new_logits_dtype = ir
        .buf_id(logits_buf_name)
        .and_then(|id| ir.buf(id))
        .map(|b| b.dtype)
        .ok_or_else(|| {
            Diagnostic::verify(
                format!("swap_graph.buffers.{logits_buf_name}"),
                "declared logits buffer",
                "missing",
                "candidate logits buffer missing from IR",
            )
        })?;
    if new_logits_dtype != old_logits_dtype {
        return Err(Diagnostic::verify(
            format!("swap_graph.buffers.{logits_buf_name}.dtype"),
            format!("{old_logits_dtype:?}"),
            format!("{new_logits_dtype:?}"),
            "candidate swap_graph changed logits dtype",
        ));
    }
    let new_sampled = discover_sampled_tokens_binding(ir, serving).is_some();
    if new_sampled != old_sampled_tokens {
        return Err(Diagnostic::verify(
            "swap_graph.OutputRole::SampledTokens",
            old_sampled_tokens.to_string(),
            new_sampled.to_string(),
            "candidate swap_graph changed OutputRole::SampledTokens capability",
        ));
    }
    let new_max_spec = max_speculative_k_from_graph(ir, serving);
    if new_max_spec != old_max_spec {
        return Err(Diagnostic::verify(
            "swap_graph.max_speculative_tokens",
            old_max_spec.to_string(),
            new_max_spec.to_string(),
            "candidate swap_graph changed max_speculative_tokens capability",
        ));
    }
    let graph_json = serde_json::to_vec(new_verified.graph()).map_err(|err| {
        Diagnostic::verify(
            "swap_graph.serialize",
            "serializable StepGraph",
            err.to_string(),
            "failed to hash candidate StepGraph manifest",
        )
    })?;
    Ok(sha256_hex(&graph_json))
}

/// Discovers optional `OutputRole::DraftTokens` and `OutputRole::DraftLogits` handle bindings and
/// their validated per-program [`DraftLayout`]s.
pub(crate) fn discover_draft_bindings(
    graph: &StepGraphIr,
    serving: &ServingBindings,
    engine: &Engine,
) -> Result<(Option<DraftTokensBinding>, Option<DraftLogitsBinding>), Diagnostic> {
    let draft_tokens = if let Some(buf_name) = serving.outputs.get(&OutputRole::DraftTokens)
        && let Some(buf_id) = graph.buf_id(buf_name)
        && let Some(decl) = graph.buf(buf_id)
        && matches!(decl.kind, BufferKind::Io(Access::Out | Access::InOut))
        && matches!(decl.dtype, DType::U32 | DType::I32)
    {
        let writers = step_programs_writing_buf(graph, buf_id);
        let mut programs = BTreeMap::new();
        for prog_name in writers {
            if let Some(batch_role) = serving.program_batches.get(&prog_name) {
                let layout = resolve_draft_tokens_layout(graph, decl, batch_role)?;
                programs.insert(prog_name, layout);
            }
        }
        if programs.is_empty() {
            None
        } else {
            let handle = engine.buffer_handle(buf_name)?;
            Some(DraftTokensBinding {
                buf_name: buf_name.clone(),
                handle,
                decl: decl.clone(),
                programs,
            })
        }
    } else {
        None
    };

    let draft_logits = if let Some(ref dt) = draft_tokens
        && let Some(buf_name) = serving.outputs.get(&OutputRole::DraftLogits)
        && let Some(buf_id) = graph.buf_id(buf_name)
        && let Some(decl) = graph.buf(buf_id)
        && matches!(decl.kind, BufferKind::Io(Access::Out | Access::InOut))
        && matches!(decl.dtype, DType::F32 | DType::F16 | DType::BF16)
    {
        let writers = step_programs_writing_buf(graph, buf_id);
        let mut programs = BTreeMap::new();
        for prog_name in writers {
            if let Some(&layout) = dt.programs.get(&prog_name)
                && let Some(batch_role) = serving.program_batches.get(&prog_name)
            {
                let vocab = validate_draft_logits_layout(graph, decl, batch_role, layout)?;
                programs.insert(prog_name, (layout, vocab));
            }
        }
        if programs.is_empty() {
            None
        } else {
            let handle = engine.buffer_handle(buf_name)?;
            Some(DraftLogitsBinding {
                buf_name: buf_name.clone(),
                handle,
                decl: decl.clone(),
                programs,
            })
        }
    } else {
        None
    };

    Ok((draft_tokens, draft_logits))
}

impl HotPathCache {
    fn build(
        engine: &Engine,
        serving: &ServingBindings,
        logits_buf_name: &str,
    ) -> Result<Self, Diagnostic> {
        let graph = graph_ir(engine.active_graph());
        let logits_decl = graph
            .buf_id(logits_buf_name)
            .and_then(|id| graph.buf(id))
            .cloned()
            .ok_or_else(|| {
                Diagnostic::verify(
                    format!("buffers.{logits_buf_name}"),
                    "declared logits buffer",
                    "missing",
                    "logits buffer absent from active graph",
                )
            })?;
        let logits_handle = engine.buffer_handle(logits_buf_name)?;

        let sampled_tokens = match discover_sampled_tokens_binding(graph, serving) {
            Some((buf_name, decl, programs)) => {
                let handle = engine.buffer_handle(&buf_name)?;
                Some(SampledTokensBinding {
                    buf_name,
                    handle,
                    decl,
                    programs,
                })
            }
            None => None,
        };

        let (draft_tokens, draft_logits) = discover_draft_bindings(graph, serving, engine)?;

        let mut program_handles = BTreeMap::new();
        for prog in &graph.programs {
            if matches!(prog.kind, ProgramKind::Step { .. }) {
                program_handles.insert(prog.name.clone(), engine.program_handle(&prog.name)?);
            }
        }

        let mut input_handles = BTreeMap::new();
        for decl in &graph.buffers {
            if matches!(decl.kind, BufferKind::Io(Access::In | Access::InOut)) {
                input_handles.insert(decl.name.clone(), engine.buffer_handle(&decl.name)?);
            }
        }

        let mut var_handles = BTreeMap::new();
        let mut var_names = Vec::with_capacity(graph.vars.len());
        for var in &graph.vars {
            var_handles.insert(var.name.clone(), engine.var_handle(&var.name)?);
            var_names.push(var.name.clone());
        }

        Ok(Self {
            graph_gen: engine.active_graph_generation(),
            logits_handle,
            logits_decl,
            sampled_tokens,
            draft_tokens,
            draft_logits,
            program_handles,
            input_handles,
            var_handles,
            var_vals_buf: Vec::with_capacity(var_names.len()),
            var_names,
            staged_inputs: StepInputs::default(),
            staged_vars: Vec::with_capacity(graph.vars.len()),
            last_program_name: String::new(),
            logits_raw: Vec::new(),
            logits_f32: Vec::new(),
            sampled_tokens_raw: Vec::new(),
            draft_tokens_raw: Vec::new(),
            draft_logits_raw: Vec::new(),
            draft_logits_f32: Vec::new(),
        })
    }
}

/// Model-agnostic GPU execution runtime owning the loaded CUDA [`Engine`], pure-CPU [`Pool`],
/// indexed [`StateRuntimeLayout`], and hot-path handle caches.
#[must_use]
pub struct GpuModelRunner<'a> {
    pub(crate) bundle: &'a ModelRuntimeBundle,
    pub(crate) engine: Engine,
    pub(crate) pool: Pool,
    pub(crate) state_layout: StateRuntimeLayout,
    serving: ServingBindings,
    logits_buf_name: String,
    logits_dtype: DType,
    manifest_sha256: String,
    pub(crate) max_context_tokens: usize,
    hot: HotPathCache,
}

impl<'a> GpuModelRunner<'a> {
    /// Loads `verified_override` (or the model package's default reference graph) onto CUDA
    /// device `bundle.device_ordinal`, projects buffer/state roles purely from `StepGraph`,
    /// allocates permanent VMM state pools, and streams bound weights via `SafetensorsDir`.
    pub fn load(
        bundle: &'a ModelRuntimeBundle,
        verified_override: Option<VerifiedStepGraph>,
        eager_mode: bool,
    ) -> Result<Self, Diagnostic> {
        Self::load_with_opts(bundle, verified_override, eager_mode, false)
    }

    /// Loads `verified_override` (or the model package's default reference graph) onto CUDA
    /// device `bundle.device_ordinal` with explicit `eager_mode` and `batch_invariant` controls.
    pub fn load_with_opts(
        bundle: &'a ModelRuntimeBundle,
        verified_override: Option<VerifiedStepGraph>,
        eager_mode: bool,
        batch_invariant: bool,
    ) -> Result<Self, Diagnostic> {
        Self::load_inner(
            bundle,
            verified_override,
            eager_mode,
            batch_invariant,
            bundle.device_ordinal,
            0,
            0,
        )
    }

    pub(crate) fn load_inner(
        bundle: &'a ModelRuntimeBundle,
        verified_override: Option<VerifiedStepGraph>,
        eager_mode: bool,
        batch_invariant: bool,
        device_ordinal: i32,
        bucket_count: usize,
        pad_tokens: usize,
    ) -> Result<Self, Diagnostic> {
        let verified = match verified_override {
            Some(v) => v,
            None => verify(bundle.package.reference_graph()).map_err(|errs| {
                Diagnostic::verify(
                    "StepGraph",
                    "0 static verification errors",
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            })?,
        };

        let caps = bundle.package.capabilities();
        let serving = bundle.package.serving_bindings();
        let weight_bindings = bundle.package.weight_bindings();
        let projected = GraphRoleBindings::project(
            &verified,
            &serving,
            caps.max_context_tokens,
            caps.tool_parser_hint.clone(),
        )
        .map_err(|errs| {
            Diagnostic::verify(
                "GraphRoleBindings",
                "valid role projection",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;

        let logits_buf_name = projected
            .outputs
            .get(&OutputRole::Logits)
            .cloned()
            .ok_or_else(|| {
                Diagnostic::verify(
                    "GraphRoleBindings.outputs",
                    "Output buffer with OutputRole::Logits",
                    "missing",
                    "GpuModelRunner requires an OutputRole::Logits buffer",
                )
            })?;
        let verified_ir = graph_ir(verified.graph());
        let logits_dtype = verified_ir
            .buf_id(&logits_buf_name)
            .and_then(|id| verified_ir.buf(id))
            .map(|b| b.dtype)
            .ok_or_else(|| {
                Diagnostic::verify(
                    format!("buffers.{logits_buf_name}"),
                    "declared buffer",
                    "missing",
                    "projected logits buffer absent from graph",
                )
            })?;

        let graph_json = serde_json::to_vec(verified.graph()).map_err(|err| {
            Diagnostic::verify(
                "StepGraph.serialize",
                "serializable StepGraph",
                err.to_string(),
                "failed to hash StepGraph manifest",
            )
        })?;
        let manifest_sha256 = sha256_hex(&graph_json);

        let state_layout = StateRuntimeLayout::from_specs(
            state_specs_from_graph(verified.graph()),
            caps.max_context_tokens,
        )?;
        let (engine, pages) = crate::gpu_memory::load_runtime_engine(
            device_ordinal,
            verified,
            StatePoolCapacity::new(bundle.kv_pool_pages, bundle.per_seq_slots),
            &bundle.weights_path,
            EngineConfig {
                artifact_roots: bundle.artifact_roots.clone(),
                ranks: RankAssignment::single_gpu(),
                eager_mode,
                disable_workspace_reuse: false,
                batch_invariant,
                weight_bindings,
                ..EngineConfig::default()
            },
            bucket_count,
            state_layout.min_pool_pages(pad_tokens),
        )?;
        let (pool, _) =
            state_layout.build_pool(pages, bundle.per_seq_slots, &bundle.layout_tag, "default")?;

        let hot = HotPathCache::build(&engine, &serving, &logits_buf_name)?;

        Ok(Self {
            bundle,
            engine,
            pool,
            state_layout,
            serving,
            logits_buf_name,
            logits_dtype,
            manifest_sha256,
            max_context_tokens: caps.max_context_tokens,
            hot,
        })
    }

    /// Borrows the runtime bundle configuration.
    pub fn bundle(&self) -> &'a ModelRuntimeBundle {
        self.bundle
    }

    /// Borrows the underlying CUDA [`Engine`].
    pub fn cuda_engine(&self) -> &Engine {
        &self.engine
    }

    /// Mutably borrows the underlying CUDA [`Engine`].
    pub fn cuda_engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Borrows the pure-CPU [`Pool`] backing this runner.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Borrows the pre-indexed [`StateRuntimeLayout`].
    pub fn state_layout(&self) -> &StateRuntimeLayout {
        &self.state_layout
    }

    /// Canonical SHA-256 digest of the active `StepGraph` JSON manifest.
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Name of the `Step` program dispatched on the most recent execution call.
    #[must_use]
    pub fn last_program_name(&self) -> &str {
        &self.hot.last_program_name
    }

    /// Returns `true` when at least one `Step` program in the active graph writes an
    /// `OutputRole::SampledTokens` (`u32`/`i32`) buffer, enabling compact 4-byte-per-sequence
    /// greedy token readback instead of full logits D2H copies on those programs.
    #[must_use]
    pub fn supports_in_graph_sampled_tokens(&self) -> bool {
        self.hot.sampled_tokens.is_some()
    }

    pub(crate) fn logits_dtype(&self) -> DType {
        self.logits_dtype
    }

    pub(crate) fn serving_bindings(&self) -> &ServingBindings {
        &self.serving
    }

    pub(crate) fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    /// Commits a pure-CPU pre-verified [`PreparedGraphSwap`] onto this runner's CUDA [`Engine`],
    /// rebuilds flat hot-path handles, updates `manifest_sha256`, and warms configured single-token
    /// CUDA Graph shape buckets using `pad_lease` when graph capture is enabled.
    pub(crate) fn commit_prepared_swap_graph(
        &mut self,
        prepared: PreparedGraphSwap,
        new_manifest_sha256: String,
        pad_lease: Option<&Lease>,
        buckets: &[usize],
    ) -> Result<(), Diagnostic> {
        veriengine_cuda::engine_commit_prepared_graph_swap(&mut self.engine, prepared)?;
        self.hot = HotPathCache::build(&self.engine, &self.serving, &self.logits_buf_name)?;
        self.manifest_sha256 = new_manifest_sha256;
        if !self.engine.is_eager_mode()
            && let Some(pad) = pad_lease
        {
            let max_seqs = self.bundle.max_batch_seqs.max(1);
            for &bucket in buckets {
                if bucket == 0 || bucket > max_seqs {
                    continue;
                }
                let leases: Vec<&Lease> = vec![pad; bucket];
                let tokens = vec![0u32; bucket];
                let positions = vec![0u32; bucket];
                let batch = self.build_single_token_batch(&leases, &tokens, &positions);
                self.enqueue_and_sync_batch(&batch)?;
            }
        }
        Ok(())
    }

    /// Runs a single prompt through chunked prompt ingestion + autoregressive generation
    /// (without persistent `VeriCache`), returning the generated tokens and step-0 raw logits.
    pub fn run_single_turn(
        &mut self,
        prompt: &[u32],
        max_output_tokens: usize,
        sampling: &SamplingParams,
    ) -> Result<RunTurnOutput, Diagnostic> {
        if prompt.is_empty() {
            return Err(Diagnostic::caller_api(
                "run_single_turn.prompt",
                "at least 1 prompt token",
                "0 tokens",
                "prompt must not be empty",
            ));
        }
        let max_len = prompt.len().saturating_add(max_output_tokens);
        self.check_context_fit(max_len)?;

        let mut session = CacheSession::open(
            self.engine.state_pools_arc(),
            CacheSessionConfig::ephemeral(),
        )?;
        let (mut lease, plan) = self
            .pool
            .lease(session.cache_mut(), max_len)
            .map_err(map_pool_err)?;
        self.engine.apply_copy_plan_async(&plan)?;

        let first_logits = self.ingest_prompt_chunks(&mut lease, prompt, 0)?;
        let top5 = log_softmax_top_k(&first_logits, 5)?;
        let mut output_tokens = Vec::with_capacity(max_output_tokens);
        let eos = &self.bundle.eos_token_ids;

        let use_in_graph_greedy = sampling.is_greedy() && self.supports_in_graph_sampled_tokens();
        let mut next_tok = sample_from_logits_with_params(&first_logits, sampling, 0)?;
        for step_idx in 0..max_output_tokens {
            output_tokens.push(next_tok);
            if eos.contains(&next_tok) || step_idx + 1 == max_output_tokens {
                break;
            }
            let pos = prompt.len() + step_idx;
            let batch = self.build_single_token_batch(&[&lease], &[next_tok], &[pos as u32]);
            if use_in_graph_greedy {
                let toks = self.exec_batch_greedy_tokens(&batch)?;
                lease
                    .advance_filled_tokens(&[next_tok])
                    .map_err(map_pool_err)?;
                next_tok = toks.first().copied().ok_or_else(|| {
                    Diagnostic::cuda_driver(
                        "exec_batch_greedy_tokens",
                        "1 sampled token",
                        "0 tokens",
                        "missing sampled token during generation",
                    )
                })?;
            } else {
                let mut rows = self.exec_batch_logits(&batch)?;
                lease
                    .advance_filled_tokens(&[next_tok])
                    .map_err(map_pool_err)?;
                let cur_logits = rows.pop().ok_or_else(|| {
                    Diagnostic::cuda_driver(
                        "exec_batch_logits",
                        "1 logits row",
                        "0 rows",
                        "missing logits row during generation",
                    )
                })?;
                next_tok =
                    sample_from_logits_with_params(&cur_logits, sampling, (step_idx + 1) as u64)?;
            }
        }

        drop(lease);
        let _ = self.pool.poll(session.cache_mut()).map_err(map_pool_err)?;
        session.shutdown()?;
        Ok(RunTurnOutput {
            turn_index: 0,
            prompt_len: prompt.len(),
            hydrated_tokens: 0,
            dram_hit_pages: 0,
            nvme_hit_pages: 0,
            published_pages: 0,
            output_tokens,
            first_step_top5_ids: top5.top_ids,
            first_step_top5_logprobs: top5.top_logprobs,
            first_step_logits: first_logits,
        })
    }

    pub(crate) fn check_context_fit(&self, required_len: usize) -> Result<(), Diagnostic> {
        if required_len > self.max_context_tokens {
            return Err(Diagnostic::caller_api(
                "context_length",
                format!("<= max_context_tokens ({})", self.max_context_tokens),
                required_len.to_string(),
                "sequence length exceeds model max_context_tokens",
            ));
        }
        Ok(())
    }

    /// Ingests `prompt[start_pos..]` in chunks up to `bundle.max_batch_tokens`, returning the
    /// logits produced for the final prompt token.
    pub fn ingest_prompt_chunks(
        &mut self,
        lease: &mut Lease,
        prompt: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, Diagnostic> {
        self.ingest_prompt_chunks_with_tail(lease, prompt, start_pos, None)
    }

    pub(crate) fn ingest_prompt_chunks_with_tail(
        &mut self,
        lease: &mut Lease,
        prompt: &[u32],
        start_pos: usize,
        mut prefix_tail: Option<PrefixTail>,
    ) -> Result<Vec<f32>, Diagnostic> {
        if start_pos >= prompt.len() {
            return Err(Diagnostic::caller_api(
                "ingest_prompt_chunks",
                format!("start_pos < prompt.len() ({})", prompt.len()),
                start_pos.to_string(),
                "at least one prompt token must be ingested to produce next-token logits",
            ));
        }
        let max_chunk = self.bundle.max_batch_tokens.max(1);
        let mut cursor = start_pos;
        let mut last_logits = Vec::new();
        while cursor < prompt.len() {
            let end = (cursor + max_chunk).min(prompt.len());
            let mut batch = self.build_single_prompt_batch(lease, &prompt[cursor..end], cursor);
            if let Some(tail) = prefix_tail.take() {
                let mut inputs = Arc::default();
                tail.insert(&mut inputs);
                batch.seq_custom_inputs.push(inputs);
            }
            let mut rows = self.exec_batch_logits(&batch)?;
            lease
                .advance_filled_tokens(&prompt[cursor..end])
                .map_err(map_pool_err)?;
            last_logits = rows.pop().ok_or_else(|| {
                Diagnostic::cuda_driver(
                    "ingest_prompt_chunks",
                    "1 logits row",
                    "0 rows",
                    "missing logits row after prompt chunk",
                )
            })?;
            cursor = end;
        }
        Ok(last_logits)
    }

    /// Builds a single-sequence [`StepBatch`] for `chunk` starting at `start_pos`.
    pub fn build_single_prompt_batch(
        &self,
        lease: &Lease,
        chunk: &[u32],
        start_pos: usize,
    ) -> StepBatch {
        self.state_layout
            .build_single_prompt_batch(lease, chunk, start_pos)
    }

    /// Builds a multi-sequence [`StepBatch`] packing `(chunk, start_pos)` slices across `leases`.
    pub fn build_multi_prompt_batch(
        &self,
        leases: &[&Lease],
        chunks: &[(&[u32], usize)],
    ) -> StepBatch {
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut token_seq_indices = Vec::new();
        let mut seq_lens = Vec::with_capacity(leases.len());
        let mut query_lens = Vec::with_capacity(leases.len());

        for (seq_idx, &(chunk, start_pos)) in chunks.iter().enumerate() {
            tokens.extend_from_slice(chunk);
            for offset in 0..chunk.len() {
                positions.push((start_pos + offset) as u32);
                token_seq_indices.push(seq_idx as u32);
            }
            seq_lens.push((start_pos + chunk.len()) as u32);
            query_lens.push(chunk.len() as u32);
        }

        let (page_tables, slot_ids) = self.state_layout.pack_batch_states(leases);
        StepBatch {
            tokens,
            positions,
            token_seq_indices,
            seq_lens,
            query_lens,
            page_tables,
            slot_ids,
            seq_media_spans: Vec::new(),
            seq_custom_inputs: Vec::new(),
        }
    }

    /// Builds a multi-sequence [`StepBatch`] carrying optional per-sequence multimodal
    /// [`MediaSpan`]s and opaque custom step payloads alongside prompt chunks.
    pub(crate) fn build_multi_prompt_batch_with_media(
        &self,
        leases: &[&Lease],
        chunks: &[(&[u32], usize)],
        media_spans: &[&[MediaSpan]],
        custom_inputs: Vec<Arc<BTreeMap<String, Vec<u8>>>>,
    ) -> StepBatch {
        let mut batch = self.build_multi_prompt_batch(leases, chunks);
        if media_spans.iter().any(|spans| !spans.is_empty()) {
            batch.seq_media_spans = media_spans.iter().map(|spans| spans.to_vec()).collect();
        }
        batch.seq_custom_inputs = custom_inputs;
        batch
    }

    /// Builds a single-token-per-sequence [`StepBatch`] for autoregressive step execution.
    pub fn build_single_token_batch(
        &self,
        leases: &[&Lease],
        tokens: &[u32],
        positions: &[u32],
    ) -> StepBatch {
        let n = leases.len();
        let (page_tables, slot_ids) = self.state_layout.pack_batch_states(leases);
        StepBatch {
            tokens: tokens.to_vec(),
            positions: positions.to_vec(),
            token_seq_indices: (0..n as u32).collect(),
            seq_lens: positions.iter().map(|&p| p + 1).collect(),
            query_lens: vec![1; n],
            page_tables,
            slot_ids,
            seq_media_spans: Vec::new(),
            seq_custom_inputs: Vec::new(),
        }
    }

    fn enqueue_and_sync_batch(&mut self, batch: &StepBatch) -> Result<(), Diagnostic> {
        if self.hot.graph_gen != self.engine.active_graph_generation() {
            self.hot = HotPathCache::build(&self.engine, &self.serving, &self.logits_buf_name)?;
        }

        self.hot.staged_inputs.clear();
        let dispatch = self
            .bundle
            .package
            .plan_step(batch, &mut self.hot.staged_inputs);
        self.hot.last_program_name.clear();
        self.hot.last_program_name.push_str(&dispatch.program_name);

        for (buf_name, payload) in &self.hot.staged_inputs.buffers {
            let handle = match self.hot.input_handles.get(buf_name) {
                Some(&h) => h,
                None => self.engine.buffer_handle(buf_name)?,
            };
            self.engine.stage_input_handle(handle, payload)?;
        }

        let prog = match self.hot.program_handles.get(&dispatch.program_name) {
            Some(&h) => h,
            None => self.engine.program_handle(&dispatch.program_name)?,
        };

        let (kv_pages, per_seq_slots) = crate::gpu_memory::live_state_pool_capacity(&self.engine);
        crate::gpu_memory::inject_runtime_capacity_vars(
            &mut self.hot.staged_inputs.vars,
            &self.hot.var_handles,
            kv_pages,
            per_seq_slots,
        );

        self.hot.staged_vars.clear();
        for (var_name, &val) in &self.hot.staged_inputs.vars {
            let handle = match self.hot.var_handles.get(var_name) {
                Some(&h) => h,
                None => self.engine.var_handle(var_name)?,
            };
            self.hot.staged_vars.push((handle, val));
        }

        let pending = self.engine.enqueue_handles(prog, &self.hot.staged_vars)?;
        self.engine.synchronize(pending)?;
        Ok(())
    }

    /// Executes `batch` using cached flat handles and reusable host scratch buffers, returning
    /// per-sequence logits slices borrowed directly from the internal scratch buffer (zero
    /// per-step heap allocations for logits on steady-state generation).
    pub fn exec_batch_logits_slices(
        &mut self,
        batch: &StepBatch,
    ) -> Result<Vec<&[f32]>, Diagnostic> {
        self.enqueue_and_sync_batch(batch)?;

        let active_bytes = eval_buffer_bytes(
            &self.hot.logits_decl,
            &self.hot.var_names,
            &self.hot.staged_inputs.vars,
            &mut self.hot.var_vals_buf,
        )?;
        self.read_logits_slices_sized(batch, active_bytes)
    }

    fn read_active_sampled_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic> {
        let Some(ref binding) = self.hot.sampled_tokens else {
            return Err(Diagnostic::verify(
                "OutputRole::SampledTokens",
                "declared OutputRole::SampledTokens buffer",
                "missing",
                "exec_batch_sampled_tokens requires an OutputRole::SampledTokens buffer",
            ));
        };
        let buf_name = binding.buf_name.as_str();
        let handle = binding.handle;
        if !binding.programs.contains_key(&self.hot.last_program_name) {
            return Err(Diagnostic::verify(
                format!("programs.{}", self.hot.last_program_name),
                format!("Step program writing OutputRole::SampledTokens buffer `{buf_name}`"),
                "buffer not written by dispatched program",
                "dispatched Step program does not write OutputRole::SampledTokens",
            ));
        }

        let active_bytes = eval_buffer_bytes(
            &binding.decl,
            &self.hot.var_names,
            &self.hot.staged_inputs.vars,
            &mut self.hot.var_vals_buf,
        )?;
        self.hot.sampled_tokens_raw.resize(active_bytes, 0);
        self.engine
            .read_output_handle(handle, &mut self.hot.sampled_tokens_raw)?;
        extract_sampled_tokens_from_raw(
            buf_name,
            &self.hot.sampled_tokens_raw,
            batch.seq_lens.len(),
            batch.tokens.len(),
            &batch.query_lens,
        )
    }

    /// Executes `batch` and reads compact `u32` token IDs from `OutputRole::SampledTokens`
    /// without transferring full vocabulary logits over PCIe.
    ///
    /// Fails explicitly if the dispatched `Step` program does not write `OutputRole::SampledTokens`.
    pub fn exec_batch_sampled_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic> {
        self.enqueue_and_sync_batch(batch)?;
        self.read_active_sampled_tokens(batch)
    }

    /// Executes `batch` once and returns greedy argmax token IDs for every sequence, reading
    /// compact `OutputRole::SampledTokens` whenever the dispatched `Step` program writes it and
    /// falling back seamlessly to `OutputRole::Logits` argmax on heterogeneous programs that only
    /// write logits (for example, chunked prompt ingestion).
    pub fn exec_batch_greedy_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic> {
        self.enqueue_and_sync_batch(batch)?;
        if self
            .hot
            .sampled_tokens
            .as_ref()
            .is_some_and(|b| b.programs.contains_key(&self.hot.last_program_name))
        {
            return self.read_active_sampled_tokens(batch);
        }
        let active_bytes = eval_buffer_bytes(
            &self.hot.logits_decl,
            &self.hot.var_names,
            &self.hot.staged_inputs.vars,
            &mut self.hot.var_vals_buf,
        )?;
        let rows = self.read_logits_slices_sized(batch, active_bytes)?;
        let greedy = SamplingParams::greedy();
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(sample_from_logits_with_params(row, &greedy, 0)?);
        }
        Ok(out)
    }

    /// Executes `batch` with optional uniform-query CUDA Graph shape bucketing and returns greedy
    /// token IDs truncated to real sequences (using in-graph `OutputRole::SampledTokens` when
    /// written by the dispatched `Step` program, otherwise falling back to logits argmax).
    pub fn exec_batch_greedy_tokens_bucketed(
        &mut self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
    ) -> Result<Vec<u32>, Diagnostic> {
        let actual_seqs = batch.seq_lens.len();
        if let Some(padded) = self.try_pad_uniform_query_batch(batch, pad_lease, bucketing) {
            let mut toks = self.exec_batch_greedy_tokens(&padded)?;
            toks.truncate(actual_seqs);
            return Ok(toks);
        }
        self.exec_batch_greedy_tokens(batch)
    }

    /// Executes `batch` with optional uniform-query CUDA Graph shape bucketing and reads compact
    /// `OutputRole::SampledTokens` outputs truncated to real sequences.
    pub fn exec_batch_sampled_tokens_bucketed(
        &mut self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
    ) -> Result<Vec<u32>, Diagnostic> {
        let actual_seqs = batch.seq_lens.len();
        if let Some(padded) = self.try_pad_uniform_query_batch(batch, pad_lease, bucketing) {
            let mut toks = self.exec_batch_sampled_tokens(&padded)?;
            toks.truncate(actual_seqs);
            return Ok(toks);
        }
        self.exec_batch_sampled_tokens(batch)
    }

    /// Executes `batch` with optional uniform-query CUDA Graph shape bucketing.
    ///
    /// When every sequence in `batch` shares a uniform `query_len >= 1` and `bucketing` selects
    /// a padded bucket `B > batch.seq_lens.len()` whose `B * query_len <= max_batch_tokens` and
    /// `pad_lease` capacity `>= query_len`, pads the batch to `B` using `pad_lease`'s isolated
    /// physical pages and `NULL_SLOT_ID = 0` and returns only the real sequences' logits slices.
    pub fn exec_batch_logits_slices_bucketed(
        &mut self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
    ) -> Result<Vec<&[f32]>, Diagnostic> {
        let actual_seqs = batch.seq_lens.len();
        if let Some(padded) = self.try_pad_uniform_query_batch(batch, pad_lease, bucketing) {
            let mut rows = self.exec_batch_logits_slices(&padded)?;
            rows.truncate(actual_seqs);
            return Ok(rows);
        }
        self.exec_batch_logits_slices(batch)
    }

    /// Executes `batch` with optional uniform-query bucketing, returning either compact
    /// `OutputRole::SampledTokens` (when allowed by greedy settlement, including zero-logits
    /// `[tokens]` greedy MTP steps paired with `OutputRole::DraftTokens`) or packed per-sequence
    /// tail logits rows plus optional `DraftTokens` and `DraftLogits` outputs.
    pub(crate) fn exec_batch_speculative_bucketed(
        &mut self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
        tail_counts: &[usize],
        allow_sampled_tokens: bool,
        read_draft_logits: bool,
    ) -> Result<SpecStepRawOutput, Diagnostic> {
        let actual_seqs = batch.seq_lens.len();
        let padded_opt = self.try_pad_uniform_query_batch(batch, pad_lease, bucketing);
        let eff_batch = padded_opt.as_ref().unwrap_or(batch);
        self.enqueue_and_sync_batch(eff_batch)?;

        let draft_layout = self
            .hot
            .draft_tokens
            .as_ref()
            .and_then(|b| b.programs.get(&self.hot.last_program_name).copied());
        let shape = OutputBatchShape {
            seq_count: eff_batch.seq_lens.len(),
            actual_seq_count: actual_seqs,
            total_tokens: eff_batch.tokens.len(),
            query_lens: &eff_batch.query_lens,
        };
        let sampled_layout = self
            .hot
            .sampled_tokens
            .as_ref()
            .and_then(|b| b.programs.get(&self.hot.last_program_name).copied());
        let has_spec_drafts = tail_counts.iter().any(|&c| c > 1);

        if allow_sampled_tokens
            && let Some(s_layout) = sampled_layout
            && (s_layout == SampledTokensLayout::PerToken || !has_spec_drafts)
            && let Some(ref s_binding) = self.hot.sampled_tokens
        {
            let active_bytes = eval_buffer_bytes(
                &s_binding.decl,
                &self.hot.var_names,
                &self.hot.staged_inputs.vars,
                &mut self.hot.var_vals_buf,
            )?;
            self.hot.sampled_tokens_raw.resize(active_bytes, 0);
            self.engine
                .read_output_handle(s_binding.handle, &mut self.hot.sampled_tokens_raw)?;
            let toks = extract_tail_sampled_tokens_u32(
                &s_binding.buf_name,
                s_layout,
                &self.hot.sampled_tokens_raw,
                shape,
                tail_counts,
            )?;
            let draft_tokens_out =
                self.read_active_draft_tokens(draft_layout, shape, tail_counts)?;
            return Ok(SpecStepRawOutput {
                sampled_tokens: Some(toks),
                target_logits_flat: Vec::new(),
                draft_tokens_out,
                draft_logits_out: None,
            });
        }

        let active_bytes = eval_buffer_bytes(
            &self.hot.logits_decl,
            &self.hot.var_names,
            &self.hot.staged_inputs.vars,
            &mut self.hot.var_vals_buf,
        )?;
        self.hot.logits_raw.resize(active_bytes, 0);
        self.engine
            .read_output_handle(self.hot.logits_handle, &mut self.hot.logits_raw)?;
        bytes_to_f32_into(
            &self.hot.logits_raw,
            self.logits_dtype,
            &mut self.hot.logits_f32,
        )?;
        let target_logits_flat = extract_tail_logits_rows(
            &self.hot.logits_f32,
            self.bundle.vocab_size,
            shape,
            tail_counts,
        )?;

        let draft_tokens_out = self.read_active_draft_tokens(draft_layout, shape, tail_counts)?;

        let mut draft_logits_out = None;
        if read_draft_logits
            && draft_tokens_out.is_some()
            && let Some(ref binding) = self.hot.draft_logits
            && let Some(&(dl_layout, dl_vocab)) = binding.programs.get(&self.hot.last_program_name)
        {
            let dl_bytes = eval_buffer_bytes(
                &binding.decl,
                &self.hot.var_names,
                &self.hot.staged_inputs.vars,
                &mut self.hot.var_vals_buf,
            )?;
            self.hot.draft_logits_raw.resize(dl_bytes, 0);
            self.engine
                .read_output_handle(binding.handle, &mut self.hot.draft_logits_raw)?;
            bytes_to_f32_into(
                &self.hot.draft_logits_raw,
                binding.decl.dtype,
                &mut self.hot.draft_logits_f32,
            )?;
            let flat_dl = extract_draft_logits_f32(
                &binding.buf_name,
                dl_layout,
                dl_vocab,
                &self.hot.draft_logits_f32,
                shape,
                tail_counts,
            )?;
            draft_logits_out = Some((dl_layout, dl_vocab, flat_dl));
        }

        Ok(SpecStepRawOutput {
            sampled_tokens: None,
            target_logits_flat,
            draft_tokens_out,
            draft_logits_out,
        })
    }

    fn read_active_draft_tokens(
        &mut self,
        draft_layout: Option<DraftLayout>,
        shape: OutputBatchShape<'_>,
        tail_counts: &[usize],
    ) -> Result<Option<(DraftLayout, Vec<u32>)>, Diagnostic> {
        if let Some(layout) = draft_layout
            && let Some(ref binding) = self.hot.draft_tokens
        {
            let dt_bytes = eval_buffer_bytes(
                &binding.decl,
                &self.hot.var_names,
                &self.hot.staged_inputs.vars,
                &mut self.hot.var_vals_buf,
            )?;
            self.hot.draft_tokens_raw.resize(dt_bytes, 0);
            self.engine
                .read_output_handle(binding.handle, &mut self.hot.draft_tokens_raw)?;
            let flat_drafts = extract_draft_tokens_u32(
                &binding.buf_name,
                layout,
                &self.hot.draft_tokens_raw,
                shape,
                tail_counts,
            )?;
            return Ok(Some((layout, flat_drafts)));
        }
        Ok(None)
    }

    fn try_pad_uniform_query_batch(
        &self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
    ) -> Option<StepBatch> {
        let actual_seqs = batch.seq_lens.len();
        if actual_seqs == 0
            || batch.query_lens.len() != actual_seqs
            || !batch.seq_custom_inputs.iter().all(|m| m.is_empty())
        {
            return None;
        }
        let q_len_u32 = batch.query_lens[0];
        let q_len = usize::try_from(q_len_u32).ok()?;
        if q_len == 0
            || !batch.query_lens.iter().all(|&q| q == q_len_u32)
            || batch.tokens.len() != actual_seqs.saturating_mul(q_len)
        {
            return None;
        }
        let max_bucket = self
            .bundle
            .max_batch_seqs
            .min(self.bundle.max_batch_tokens / q_len);
        let bucket = bucketing.select_bucket(actual_seqs, max_bucket)?;
        if bucket <= actual_seqs {
            return None;
        }
        let needs_paged = !self.state_layout.paged_states.is_empty();
        if needs_paged && !pad_lease.is_some_and(|p| p.capacity_tokens() >= q_len) {
            return None;
        }
        Some(self.pad_uniform_query_batch(batch, bucket, q_len, pad_lease))
    }

    fn pad_uniform_query_batch(
        &self,
        batch: &StepBatch,
        target_seqs: usize,
        q_len: usize,
        pad_lease: Option<&Lease>,
    ) -> StepBatch {
        let actual_seqs = batch.seq_lens.len();
        let extra = target_seqs.saturating_sub(actual_seqs);
        if extra == 0 {
            return batch.clone();
        }
        let mut padded = batch.clone();
        let q_len_u32 = u32::try_from(q_len).unwrap_or(u32::MAX);
        for pad_idx in 0..extra {
            let seq_id = u32::try_from(actual_seqs + pad_idx).unwrap_or(u32::MAX);
            for pos in 0..q_len {
                padded.tokens.push(0);
                padded
                    .positions
                    .push(u32::try_from(pos).unwrap_or(u32::MAX));
                padded.token_seq_indices.push(seq_id);
            }
            padded.seq_lens.push(q_len_u32);
            padded.query_lens.push(q_len_u32);
        }
        if let Some(pad) = pad_lease {
            let max_pages = self.state_layout.max_pages_per_seq;
            let pad_pt = pad.page_table();
            let fallback_page = pad_pt.last().copied().unwrap_or(0);
            for pt_vec in padded.page_tables.values_mut() {
                for _ in 0..extra {
                    for slot_i in 0..max_pages {
                        pt_vec.push(pad_pt.get(slot_i).copied().unwrap_or(fallback_page));
                    }
                }
            }
        }
        for slot_vec in padded.slot_ids.values_mut() {
            for _ in 0..extra {
                slot_vec.push(NULL_SLOT_ID);
            }
        }
        if !padded.seq_media_spans.is_empty() {
            padded.seq_media_spans.resize_with(target_seqs, Vec::new);
        }
        if !padded.seq_custom_inputs.is_empty() {
            padded
                .seq_custom_inputs
                .resize_with(target_seqs, || Arc::new(BTreeMap::new()));
        }
        padded
    }

    /// Executes `batch` and returns owned `Vec<f32>` logits rows for each sequence.
    pub fn exec_batch_logits(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, Diagnostic> {
        let slices = self.exec_batch_logits_slices(batch)?;
        Ok(slices.into_iter().map(ToOwned::to_owned).collect())
    }

    /// Reads the active logits output buffer for an already-executed `batch` and variable map.
    pub fn read_logits_for_batch(
        &mut self,
        batch: &StepBatch,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        if self.hot.graph_gen != self.engine.active_graph_generation() {
            self.hot = HotPathCache::build(&self.engine, &self.serving, &self.logits_buf_name)?;
        }
        let active_bytes = eval_buffer_bytes(
            &self.hot.logits_decl,
            &self.hot.var_names,
            vars,
            &mut self.hot.var_vals_buf,
        )?;
        let slices = self.read_logits_slices_sized(batch, active_bytes)?;
        Ok(slices.into_iter().map(ToOwned::to_owned).collect())
    }

    fn read_logits_slices_sized(
        &mut self,
        batch: &StepBatch,
        active_bytes: usize,
    ) -> Result<Vec<&[f32]>, Diagnostic> {
        self.hot.logits_raw.resize(active_bytes, 0);
        self.engine
            .read_output_handle(self.hot.logits_handle, &mut self.hot.logits_raw)?;
        bytes_to_f32_into(
            &self.hot.logits_raw,
            self.logits_dtype,
            &mut self.hot.logits_f32,
        )?;
        let all_f32 = &self.hot.logits_f32;
        let v = self.bundle.vocab_size;
        if v == 0 || !all_f32.len().is_multiple_of(v) {
            return Err(Diagnostic::verify(
                format!("buffers.{}", self.logits_buf_name),
                format!("multiple of vocab_size ({v})"),
                all_f32.len().to_string(),
                "logits element count is not a multiple of vocab_size",
            ));
        }
        let total_rows = all_f32.len() / v;
        let num_seqs = batch.seq_lens.len();
        let num_toks = batch.tokens.len();

        let mut per_seq = Vec::with_capacity(num_seqs);
        if total_rows == num_seqs {
            for s in 0..num_seqs {
                per_seq.push(&all_f32[s * v..(s + 1) * v]);
            }
        } else if total_rows == num_toks {
            if batch.query_lens.len() != num_seqs {
                return Err(Diagnostic::caller_api(
                    "StepBatch.query_lens",
                    format!("query_lens length == num_seqs ({num_seqs})"),
                    format!("{}", batch.query_lens.len()),
                    "mismatched query_lens length for per-token logits indexing",
                ));
            }
            let mut acc = 0usize;
            for &ql in &batch.query_lens {
                let q = ql as usize;
                if q == 0 || acc + q > total_rows {
                    return Err(Diagnostic::caller_api(
                        "StepBatch.query_lens",
                        format!("positive query lengths summing to {total_rows}"),
                        format!("{:?}", batch.query_lens),
                        "invalid query_lens for per-token logits indexing",
                    ));
                }
                let row_idx = acc + q - 1;
                per_seq.push(&all_f32[row_idx * v..(row_idx + 1) * v]);
                acc += q;
            }
        } else {
            return Err(Diagnostic::verify(
                format!("buffers.{}", self.logits_buf_name),
                format!("rows == seqs ({num_seqs}) or rows == tokens ({num_toks})"),
                total_rows.to_string(),
                "logits output row count matches neither seqs nor tokens",
            ));
        }
        Ok(per_seq)
    }

    /// Computes the largest contiguous window `start..end` of `required_lens` that fits in the
    /// currently free GPU state pool pages/slots and `desired_bs`.
    pub fn plan_window_end(
        &self,
        cache: &VeriCache,
        start: usize,
        required_lens: &[usize],
        desired_bs: usize,
    ) -> Result<usize, Diagnostic> {
        let stats = self.pool.stats(cache);
        let cap_seqs = desired_bs
            .max(1)
            .min(self.bundle.max_batch_seqs.max(1))
            .min(if self.state_layout.per_seq_states.is_empty() {
                usize::MAX
            } else {
                stats.free_slots
            });
        if cap_seqs == 0 {
            return Err(Diagnostic::caller_api(
                "per_seq_slots",
                ">= 1 free per-sequence slot",
                format!(
                    "0 free slots ({} usable, {} quarantined)",
                    stats.usable_slots, stats.quarantined_slots
                ),
                "insufficient GPU PerSeq state slots to execute sequence; increase per_seq_slots",
            ));
        }
        let free_pages = stats.free_pages;
        let tpp = self.state_layout.primary_tpp.unwrap_or(1);

        let mut pages_used = 0usize;
        let mut end = start;
        while end < required_lens.len() && (end - start) < cap_seqs {
            let req_len = required_lens[end];
            self.check_context_fit(req_len)?;
            let need_pages = if self.state_layout.paged_states.is_empty() {
                0
            } else {
                req_len.div_ceil(tpp)
            };
            if pages_used + need_pages > free_pages {
                if end == start {
                    return Err(Diagnostic::caller_api(
                        "kv_pool_pages",
                        format!(">= {need_pages} pages for sequence length {req_len}"),
                        format!("{free_pages} free pages"),
                        "insufficient GPU state pool pages to execute sequence; increase --kv-pool-pages",
                    ));
                }
                break;
            }
            pages_used += need_pages;
            end += 1;
        }
        Ok(end)
    }

    /// Ingests `prompts` into `leases` from position 0, greedily packing consecutive prompts
    /// whose combined token length fits in `max_batch_tokens` into multi-sequence prompt steps
    /// when `batch_size > 1`, while keeping `batch_size <= 1` strictly single-sequence.
    pub fn prefill_window_packed(
        &mut self,
        leases: &mut [Lease],
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        let mut rows = Vec::with_capacity(prompts.len());
        let max_bt = self.bundle.max_batch_tokens;
        if batch_size <= 1 {
            for (local, lease) in leases.iter_mut().enumerate().take(prompts.len()) {
                let logits0 = self.ingest_prompt_chunks(lease, prompts[local], 0)?;
                rows.push(logits0);
            }
            return Ok(rows);
        }

        let mut idx = 0usize;
        while idx < prompts.len() {
            if prompts[idx].len() > max_bt {
                let logits0 = self.ingest_prompt_chunks(&mut leases[idx], prompts[idx], 0)?;
                rows.push(logits0);
                idx += 1;
                continue;
            }
            let mut end = idx;
            let mut sum_toks = 0usize;
            while end < prompts.len()
                && (end - idx) < batch_size
                && sum_toks.saturating_add(prompts[end].len()) <= max_bt
            {
                sum_toks += prompts[end].len();
                end += 1;
            }
            if end - idx > 1 {
                let lease_refs: Vec<&Lease> = leases[idx..end].iter().collect();
                let chunks: Vec<(&[u32], usize)> =
                    prompts[idx..end].iter().map(|&p| (p, 0)).collect();
                let batch = self.build_multi_prompt_batch(&lease_refs, &chunks);
                let batch_rows = self.exec_batch_logits(&batch)?;
                for local in idx..end {
                    leases[local]
                        .advance_filled_tokens(prompts[local])
                        .map_err(map_pool_err)?;
                }
                rows.extend(batch_rows);
            } else {
                let logits0 = self.ingest_prompt_chunks(&mut leases[idx], prompts[idx], 0)?;
                rows.push(logits0);
            }
            idx = end;
        }
        Ok(rows)
    }
}

/// Extracts per-sequence `u32` token IDs from an `OutputRole::SampledTokens` output buffer,
/// supporting both per-sequence (`[seqs]`) and per-token (`[tokens]`) layouts identically to
/// `read_logits_slices_sized`.
pub(crate) fn extract_sampled_tokens_from_raw(
    buf_name: &str,
    raw: &[u8],
    num_seqs: usize,
    num_toks: usize,
    query_lens: &[u32],
) -> Result<Vec<u32>, Diagnostic> {
    if !raw.len().is_multiple_of(4) {
        return Err(Diagnostic::verify(
            format!("buffers.{buf_name}.size_bytes"),
            "multiple of 4 bytes (u32)",
            raw.len().to_string(),
            "sampled_tokens buffer byte size is not a multiple of 4",
        ));
    }
    let count = raw.len() / 4;
    let read_u32 = |idx: usize| -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    };

    let mut out = Vec::with_capacity(num_seqs);
    if count == num_seqs {
        for s in 0..num_seqs {
            out.push(read_u32(s));
        }
    } else if count == num_toks {
        if query_lens.len() != num_seqs {
            return Err(Diagnostic::caller_api(
                "StepBatch.query_lens",
                format!("{num_seqs} query lengths"),
                query_lens.len().to_string(),
                "query_lens count does not match seq_lens count",
            ));
        }
        let mut acc = 0usize;
        for &ql in query_lens {
            let q = ql as usize;
            if q == 0 || acc + q > count {
                return Err(Diagnostic::caller_api(
                    "StepBatch.query_lens",
                    format!("positive query lengths summing to {count}"),
                    format!("{query_lens:?}"),
                    "invalid query_lens for per-token sampled_tokens indexing",
                ));
            }
            let tok_idx = acc + q - 1;
            out.push(read_u32(tok_idx));
            acc += q;
        }
    } else {
        return Err(Diagnostic::verify(
            format!("buffers.{buf_name}"),
            format!("count == seqs ({num_seqs}) or count == tokens ({num_toks})"),
            count.to_string(),
            "sampled_tokens element count matches neither seqs nor tokens",
        ));
    }
    Ok(out)
}

/// Active batch shape passed to logits and speculative draft extraction helpers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OutputBatchShape<'a> {
    pub(crate) seq_count: usize,
    pub(crate) actual_seq_count: usize,
    pub(crate) total_tokens: usize,
    pub(crate) query_lens: &'a [u32],
}

/// Raw GPU outputs produced by one forward step prior to host verification and sampling.
pub(crate) struct SpecStepRawOutput {
    pub(crate) sampled_tokens: Option<Vec<u32>>,
    pub(crate) target_logits_flat: Vec<f32>,
    pub(crate) draft_tokens_out: Option<(DraftLayout, Vec<u32>)>,
    pub(crate) draft_logits_out: Option<(DraftLayout, usize, Vec<f32>)>,
}

/// Extracts `tail_counts[i]` trailing logits rows per real sequence `i in 0..actual_seq_count`,
/// concatenating them into a flat `[sum(tail_counts), vocab_size]` buffer.
pub(crate) fn extract_tail_logits_rows(
    all_logits: &[f32],
    vocab_size: usize,
    shape: OutputBatchShape<'_>,
    tail_counts: &[usize],
) -> Result<Vec<f32>, Diagnostic> {
    if vocab_size == 0 || !all_logits.len().is_multiple_of(vocab_size) {
        return Err(Diagnostic::verify(
            "OutputRole::Logits",
            format!("multiple of vocab_size ({vocab_size})"),
            all_logits.len().to_string(),
            "logits element count is not divisible by vocab_size",
        ));
    }
    if tail_counts.len() != shape.actual_seq_count {
        return Err(Diagnostic::caller_api(
            "extract_tail_logits_rows.tail_counts",
            format!(
                "{} entries matching actual_seq_count",
                shape.actual_seq_count
            ),
            tail_counts.len().to_string(),
            "mismatched tail_counts length",
        ));
    }
    let rows = all_logits.len() / vocab_size;
    let total_tail: usize = tail_counts.iter().copied().sum();
    let mut out = Vec::with_capacity(total_tail.saturating_mul(vocab_size));

    if rows == shape.total_tokens {
        let mut cursor = 0usize;
        for (&ql, &tail) in shape
            .query_lens
            .iter()
            .take(shape.actual_seq_count)
            .zip(tail_counts)
        {
            let q = usize::try_from(ql).unwrap_or(0);
            if q == 0 || tail == 0 || tail > q || cursor.saturating_add(q) > rows {
                return Err(Diagnostic::caller_api(
                    "OutputRole::Logits",
                    format!("1 <= tail ({tail}) <= q ({q}) within {rows} rows"),
                    format!("cursor={cursor}, q={q}, tail={tail}"),
                    "invalid query_lens or tail_counts for per-token logits indexing",
                ));
            }
            let start_row = cursor + q - tail;
            let start = start_row.saturating_mul(vocab_size);
            let end = (cursor + q).saturating_mul(vocab_size);
            let slice = all_logits.get(start..end).ok_or_else(|| {
                Diagnostic::caller_api(
                    "OutputRole::Logits",
                    format!("rows {start_row}..{} within {rows}", cursor + q),
                    rows.to_string(),
                    "logits output shorter than query_lens sum",
                )
            })?;
            out.extend_from_slice(slice);
            cursor = cursor.saturating_add(q);
        }
        return Ok(out);
    }

    if rows == shape.seq_count {
        if tail_counts.iter().any(|&t| t != 1) {
            return Err(Diagnostic::verify(
                "OutputRole::Logits",
                "per-token [tokens, vocab] logits layout for speculative verification",
                format!("per-seq [{rows}, {vocab_size}]"),
                "speculative verification requires per-token logits rows (K + 1 rows per sequence)",
            ));
        }
        let elems = shape.actual_seq_count.saturating_mul(vocab_size);
        out.extend_from_slice(&all_logits[..elems.min(all_logits.len())]);
        return Ok(out);
    }

    Err(Diagnostic::verify(
        "OutputRole::Logits",
        format!("{} or {} rows", shape.seq_count, shape.total_tokens),
        rows.to_string(),
        "unexpected row count in logits buffer",
    ))
}

/// Computes `(start_row, end_row)` slices for the trailing `tail_counts[i]` token rows of each
/// real sequence in `shape`.
fn per_token_tail_row_ranges(
    subject: &str,
    shape: OutputBatchShape<'_>,
    tail_counts: &[usize],
) -> Result<(Vec<(usize, usize)>, usize), Diagnostic> {
    if tail_counts.len() != shape.actual_seq_count {
        return Err(Diagnostic::caller_api(
            subject,
            format!(
                "{} tail_counts entries matching actual_seq_count",
                shape.actual_seq_count
            ),
            tail_counts.len().to_string(),
            "mismatched tail_counts length for per-token draft extraction",
        ));
    }
    let mut ranges = Vec::with_capacity(shape.actual_seq_count);
    let mut cursor = 0usize;
    let mut total_tail = 0usize;
    for (&ql, &tail) in shape
        .query_lens
        .iter()
        .take(shape.actual_seq_count)
        .zip(tail_counts)
    {
        let q = usize::try_from(ql).unwrap_or(0);
        if q == 0 || tail == 0 || tail > q || cursor.saturating_add(q) > shape.total_tokens {
            return Err(Diagnostic::caller_api(
                subject,
                format!(
                    "1 <= tail ({tail}) <= q ({q}) within {} rows",
                    shape.total_tokens
                ),
                format!("cursor={cursor}, q={q}, tail={tail}"),
                "invalid query_lens or tail_counts for per-token draft extraction",
            ));
        }
        let start_row = cursor + q - tail;
        ranges.push((start_row, cursor + q));
        cursor = cursor.saturating_add(q);
        total_tail = total_tail.saturating_add(tail);
    }
    Ok((ranges, total_tail))
}

/// Decodes active `OutputRole::SampledTokens` (`u32`/`i32`) bytes, extracting `tail_counts[i]`
/// trailing token IDs per real sequence (`PerToken` layout) or 1 token ID per real sequence
/// (`PerSeq` layout when all `tail_counts == 1`).
pub(crate) fn extract_tail_sampled_tokens_u32(
    buf_name: &str,
    layout: SampledTokensLayout,
    raw: &[u8],
    shape: OutputBatchShape<'_>,
    tail_counts: &[usize],
) -> Result<Vec<u32>, Diagnostic> {
    if !raw.len().is_multiple_of(4) {
        return Err(Diagnostic::verify(
            format!("buffers.{buf_name}.size_bytes"),
            "multiple of 4 bytes (u32)",
            raw.len().to_string(),
            "sampled_tokens buffer byte size is not a multiple of 4",
        ));
    }
    let count = raw.len() / 4;
    let read_u32 = |idx: usize| -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    };
    match layout {
        SampledTokensLayout::PerSeq => {
            if count != shape.seq_count {
                return Err(Diagnostic::verify(
                    format!("buffers.{buf_name}"),
                    format!("{} u32 elements matching seq_count", shape.seq_count),
                    count.to_string(),
                    "per-seq sampled_tokens element count mismatch",
                ));
            }
            if tail_counts.len() != shape.actual_seq_count || tail_counts.iter().any(|&t| t != 1) {
                return Err(Diagnostic::verify(
                    format!("buffers.{buf_name}"),
                    "per-token [tokens] SampledTokens layout for speculative verification",
                    format!("per-seq [{count}]"),
                    "speculative greedy verification requires per-token SampledTokens layout",
                ));
            }
            Ok((0..shape.actual_seq_count).map(read_u32).collect())
        }
        SampledTokensLayout::PerToken => {
            if count != shape.total_tokens {
                return Err(Diagnostic::verify(
                    format!("buffers.{buf_name}"),
                    format!("{} u32 elements matching total_tokens", shape.total_tokens),
                    count.to_string(),
                    "per-token sampled_tokens element count mismatch",
                ));
            }
            let (ranges, total_tail) = per_token_tail_row_ranges(buf_name, shape, tail_counts)?;
            let mut out = Vec::with_capacity(total_tail);
            for (start_row, end_row) in ranges {
                for row in start_row..end_row {
                    out.push(read_u32(row));
                }
            }
            Ok(out)
        }
    }
}

/// Decodes active `OutputRole::DraftTokens` (`u32`/`i32`) bytes, slicing `PerToken` outputs strictly
/// to the trailing `tail_counts` rows per real sequence and `PerSeq` outputs to real sequences.
pub(crate) fn extract_draft_tokens_u32(
    buf_name: &str,
    layout: DraftLayout,
    raw: &[u8],
    shape: OutputBatchShape<'_>,
    tail_counts: &[usize],
) -> Result<Vec<u32>, Diagnostic> {
    if !raw.len().is_multiple_of(4) {
        return Err(Diagnostic::verify(
            format!("buffers.{buf_name}.size_bytes"),
            "multiple of 4 bytes (u32)",
            raw.len().to_string(),
            "draft_tokens buffer byte size is not a multiple of 4",
        ));
    }
    let count = raw.len() / 4;
    let k = layout.k();
    let chunks = raw.as_chunks::<4>().0;
    match layout {
        DraftLayout::PerToken { .. } => {
            let expected_total = shape.total_tokens.saturating_mul(k);
            if count != expected_total {
                return Err(Diagnostic::verify(
                    format!("buffers.{buf_name}"),
                    format!("{expected_total} u32 elements for {layout:?}"),
                    count.to_string(),
                    "draft_tokens element count does not match declared DraftLayout",
                ));
            }
            let (ranges, total_tail) =
                per_token_tail_row_ranges(&format!("buffers.{buf_name}"), shape, tail_counts)?;
            let mut out = Vec::with_capacity(total_tail.saturating_mul(k));
            for (start_row, end_row) in ranges {
                let start = start_row.saturating_mul(k);
                let end = end_row.saturating_mul(k);
                for chunk in &chunks[start..end] {
                    out.push(u32::from_le_bytes(*chunk));
                }
            }
            Ok(out)
        }
        DraftLayout::PerSeq { .. } => {
            let expected_total = shape.seq_count.saturating_mul(k);
            if count != expected_total {
                return Err(Diagnostic::verify(
                    format!("buffers.{buf_name}"),
                    format!("{expected_total} u32 elements for {layout:?}"),
                    count.to_string(),
                    "draft_tokens element count does not match declared DraftLayout",
                ));
            }
            let keep_elems = shape.actual_seq_count.saturating_mul(k);
            let mut out = Vec::with_capacity(keep_elems);
            for chunk in chunks.iter().take(keep_elems) {
                out.push(u32::from_le_bytes(*chunk));
            }
            Ok(out)
        }
    }
}

/// Slices active `OutputRole::DraftLogits` `f32` values strictly to the trailing `tail_counts` rows
/// per real sequence (`PerToken`) or real sequences (`PerSeq`).
pub(crate) fn extract_draft_logits_f32(
    buf_name: &str,
    layout: DraftLayout,
    draft_vocab: usize,
    all_f32: &[f32],
    shape: OutputBatchShape<'_>,
    tail_counts: &[usize],
) -> Result<Vec<f32>, Diagnostic> {
    let k = layout.k();
    let row_elems = k.saturating_mul(draft_vocab);
    match layout {
        DraftLayout::PerToken { .. } => {
            let expected_total = shape.total_tokens.saturating_mul(row_elems);
            if all_f32.len() != expected_total {
                return Err(Diagnostic::verify(
                    format!("buffers.{buf_name}"),
                    format!("{expected_total} f32 elements for {layout:?} x vocab {draft_vocab}"),
                    all_f32.len().to_string(),
                    "draft_logits element count does not match declared DraftLayout",
                ));
            }
            let (ranges, total_tail) =
                per_token_tail_row_ranges(&format!("buffers.{buf_name}"), shape, tail_counts)?;
            let mut out = Vec::with_capacity(total_tail.saturating_mul(row_elems));
            for (start_row, end_row) in ranges {
                let start = start_row.saturating_mul(row_elems);
                let end = end_row.saturating_mul(row_elems);
                out.extend_from_slice(&all_f32[start..end]);
            }
            Ok(out)
        }
        DraftLayout::PerSeq { .. } => {
            let expected_total = shape.seq_count.saturating_mul(row_elems);
            if all_f32.len() != expected_total {
                return Err(Diagnostic::verify(
                    format!("buffers.{buf_name}"),
                    format!("{expected_total} f32 elements for {layout:?} x vocab {draft_vocab}"),
                    all_f32.len().to_string(),
                    "draft_logits element count does not match declared DraftLayout",
                ));
            }
            let keep_elems = shape.actual_seq_count.saturating_mul(row_elems);
            Ok(all_f32[..keep_elems].to_vec())
        }
    }
}

/// Borrowed raw outputs consumed by [`settle_speculative_step_outputs`].
pub(crate) struct VerifyStepInput<'a> {
    pub(crate) vocab_size: usize,
    pub(crate) sampled_tokens: Option<&'a [u32]>,
    pub(crate) target_logits_flat: Option<&'a [f32]>,
    pub(crate) draft_tokens_out: Option<(DraftLayout, &'a [u32])>,
    pub(crate) draft_logits_out: Option<(DraftLayout, usize, &'a [f32])>,
}

/// Settled per-sequence outputs from [`settle_speculative_step_outputs`].
pub(crate) struct SettledStepOutputs {
    pub(crate) emitted_tokens: Vec<Vec<TokenOutput>>,
    pub(crate) accepted_chunk_lens: Vec<usize>,
    pub(crate) next_draft_tokens: Vec<Vec<u32>>,
}

/// Runs exact speculative verification (or direct `SampledTokens` passthrough), updates optional
/// per-lease stochastic draft logits cache, and extracts valid next-step draft proposals.
pub(crate) fn settle_speculative_step_outputs<L>(
    items: &[StepItem<'_, L>],
    lease_ids: &[u64],
    pending_draft_logits: &mut BTreeMap<u64, (Vec<u32>, Vec<f32>)>,
    raw: VerifyStepInput<'_>,
) -> Result<SettledStepOutputs, Diagnostic> {
    let mut emitted_tokens = Vec::with_capacity(items.len());
    let mut accepted_chunk_lens = Vec::with_capacity(items.len());
    let mut next_draft_tokens = Vec::with_capacity(items.len());

    if let Some(toks) = raw.sampled_tokens {
        return settle_sampled_tokens_fast_path(
            items,
            lease_ids,
            pending_draft_logits,
            toks,
            raw.draft_tokens_out,
        );
    }

    let flat = raw.target_logits_flat.ok_or_else(|| {
        Diagnostic::cuda_driver(
            "settle_speculative_step_outputs",
            "either sampled_tokens or target_logits_flat",
            "None",
            "backend returned neither sampled_tokens nor logits",
        )
    })?;
    let v = raw.vocab_size;
    if v == 0 {
        return Err(Diagnostic::verify(
            "vocab_size",
            ">= 1",
            "0",
            "vocab_size must be positive during speculative verification",
        ));
    }

    let mut row_cursor = 0usize;
    for (seq_idx, (item, &lid)) in items.iter().zip(lease_ids).enumerate() {
        let q_i = item.chunk_tokens.len();
        let k_in = item.draft_tokens.len();
        let tail_i = k_in.saturating_add(1);
        if q_i == 0 || k_in >= q_i || !item.chunk_tokens.ends_with(item.draft_tokens) {
            return Err(Diagnostic::caller_api(
                "StepItem.draft_tokens",
                "chunk_tokens ending with draft_tokens and chunk_tokens.len() > draft_tokens.len()",
                format!("chunk_len={q_i}, draft_len={k_in}"),
                "invalid speculative StepItem layout",
            ));
        }
        let end_elem = row_cursor.saturating_add(tail_i).saturating_mul(v);
        if end_elem > flat.len() {
            return Err(Diagnostic::cuda_driver(
                "OutputRole::Logits",
                format!("at least {end_elem} floats for tail verification"),
                flat.len().to_string(),
                "target logits buffer shorter than expected verification rows",
            ));
        }
        if !item.produces_output {
            emitted_tokens.push(Vec::new());
            accepted_chunk_lens.push(q_i);
            next_draft_tokens.push(Vec::new());
            row_cursor = row_cursor.saturating_add(tail_i);
            continue;
        }
        let prev_draft_logits = pending_draft_logits.remove(&lid);

        let mut target_rows: Vec<&[f32]> = Vec::with_capacity(tail_i);
        for r in 0..tail_i {
            let start = (row_cursor + r).saturating_mul(v);
            target_rows.push(&flat[start..start + v]);
        }
        let draft_rows: Option<Vec<&[f32]>> = if k_in > 0
            && !item.sampling.is_greedy()
            && let Some((ref saved_toks, ref saved_flat)) = prev_draft_logits
            && saved_toks.len() >= k_in
            && saved_toks[..k_in] == *item.draft_tokens
            && saved_flat.len() >= k_in.saturating_mul(v)
        {
            Some((0..k_in).map(|j| &saved_flat[j * v..(j + 1) * v]).collect())
        } else {
            None
        };

        let verify_res = verify_speculative_tokens(
            item.draft_tokens,
            &target_rows,
            draft_rows.as_deref(),
            &item.sampling,
            u64::try_from(item.generated_so_far).unwrap_or(u64::MAX),
        )?;
        let accepted_len = q_i
            .saturating_sub(k_in)
            .saturating_add(verify_res.accepted_drafts);
        let mut emitted = Vec::with_capacity(verify_res.accepted_drafts.saturating_add(1));
        for &tok_id in &item.draft_tokens[..verify_res.accepted_drafts] {
            emitted.push(TokenOutput {
                token_id: tok_id,
                logprob: None,
            });
        }
        emitted.push(TokenOutput {
            token_id: verify_res.bonus_token,
            logprob: None,
        });

        let bonus_matches_greedy = item.sampling.is_greedy()
            || sample_from_logits_with_params(
                target_rows[verify_res.accepted_drafts],
                &SamplingParams::greedy(),
                0,
            )? == verify_res.bonus_token;

        let next_drafts = if bonus_matches_greedy
            && let Some((row_idx, drafts)) = extract_next_draft_for_accepted(
                raw.draft_tokens_out,
                row_cursor,
                seq_idx,
                k_in,
                verify_res.accepted_drafts,
            ) {
            if !item.sampling.is_greedy()
                && let Some((layout, _)) = raw.draft_tokens_out
                && let Some((dl_layout, dl_vocab, dl_flat)) = raw.draft_logits_out
                && dl_layout == layout
                && dl_vocab == v
            {
                let k = layout.k();
                let dl_row_elems = k.saturating_mul(v);
                let dl_start = row_idx.saturating_mul(dl_row_elems);
                if let Some(dl_slice) = dl_flat.get(dl_start..dl_start + dl_row_elems) {
                    pending_draft_logits.insert(lid, (drafts.clone(), dl_slice.to_vec()));
                }
            }
            drafts
        } else {
            Vec::new()
        };

        emitted_tokens.push(emitted);
        accepted_chunk_lens.push(accepted_len);
        next_draft_tokens.push(next_drafts);
        row_cursor = row_cursor.saturating_add(tail_i);
    }

    Ok(SettledStepOutputs {
        emitted_tokens,
        accepted_chunk_lens,
        next_draft_tokens,
    })
}

fn settle_sampled_tokens_fast_path<L>(
    items: &[StepItem<'_, L>],
    lease_ids: &[u64],
    pending_draft_logits: &mut BTreeMap<u64, (Vec<u32>, Vec<f32>)>,
    toks: &[u32],
    draft_tokens_out: Option<(DraftLayout, &[u32])>,
) -> Result<SettledStepOutputs, Diagnostic> {
    let expected_total: usize = items
        .iter()
        .map(|item| item.draft_tokens.len().saturating_add(1))
        .sum();
    if toks.len() != expected_total {
        return Err(Diagnostic::cuda_driver(
            "settle_speculative_step_outputs",
            format!("{expected_total} sampled tokens matching sum(tail_counts)"),
            toks.len().to_string(),
            "sampled_tokens count does not match scheduled tail count sum",
        ));
    }
    let mut emitted_tokens = Vec::with_capacity(items.len());
    let mut accepted_chunk_lens = Vec::with_capacity(items.len());
    let mut next_draft_tokens = Vec::with_capacity(items.len());
    let mut row_cursor = 0usize;
    for (seq_idx, (item, &lid)) in items.iter().zip(lease_ids).enumerate() {
        let q_i = item.chunk_tokens.len();
        let k_in = item.draft_tokens.len();
        let tail_i = k_in.saturating_add(1);
        if q_i == 0 || k_in >= q_i || !item.chunk_tokens.ends_with(item.draft_tokens) {
            return Err(Diagnostic::caller_api(
                "StepItem.draft_tokens",
                "chunk_tokens ending with draft_tokens and chunk_tokens.len() > draft_tokens.len()",
                format!("chunk_len={q_i}, draft_len={k_in}"),
                "invalid speculative StepItem layout",
            ));
        }
        pending_draft_logits.remove(&lid);
        if !item.produces_output {
            emitted_tokens.push(Vec::new());
            accepted_chunk_lens.push(q_i);
            next_draft_tokens.push(Vec::new());
            row_cursor = row_cursor.saturating_add(tail_i);
            continue;
        }
        let tail_toks = &toks[row_cursor..row_cursor + tail_i];
        let accepted_drafts = (0..k_in)
            .take_while(|&j| item.draft_tokens[j] == tail_toks[j])
            .count();
        let bonus_token = tail_toks[accepted_drafts];
        let accepted_len = q_i.saturating_sub(k_in).saturating_add(accepted_drafts);
        let mut emitted = Vec::with_capacity(accepted_drafts.saturating_add(1));
        for &tok_id in &item.draft_tokens[..accepted_drafts] {
            emitted.push(TokenOutput {
                token_id: tok_id,
                logprob: None,
            });
        }
        emitted.push(TokenOutput {
            token_id: bonus_token,
            logprob: None,
        });
        let next_drafts = extract_next_draft_for_accepted(
            draft_tokens_out,
            row_cursor,
            seq_idx,
            k_in,
            accepted_drafts,
        )
        .map(|(_, drafts)| drafts)
        .unwrap_or_default();
        emitted_tokens.push(emitted);
        accepted_chunk_lens.push(accepted_len);
        next_draft_tokens.push(next_drafts);
        row_cursor = row_cursor.saturating_add(tail_i);
    }
    Ok(SettledStepOutputs {
        emitted_tokens,
        accepted_chunk_lens,
        next_draft_tokens,
    })
}

fn extract_next_draft_for_accepted(
    draft_tokens_out: Option<(DraftLayout, &[u32])>,
    row_cursor: usize,
    seq_idx: usize,
    k_in: usize,
    accepted_drafts: usize,
) -> Option<(usize, Vec<u32>)> {
    let (layout, flat_drafts) = draft_tokens_out?;
    let row_idx = match layout {
        DraftLayout::PerToken { .. } => row_cursor + accepted_drafts,
        DraftLayout::PerSeq { .. } if accepted_drafts == k_in => seq_idx,
        DraftLayout::PerSeq { .. } => return None,
    };
    let k = layout.k();
    let start = row_idx.saturating_mul(k);
    let end = start.saturating_add(k);
    let slice = flat_drafts.get(start..end)?;
    Some((row_idx, slice.to_vec()))
}

/// Loads a single-GPU [`GpuModelRunner`] on an explicit `device_ordinal` override (used by CLI
/// `--devices <id>` selection without mutating `&ModelRuntimeBundle`).
pub fn load_gpu_model_runner_on_device<'a>(
    bundle: &'a ModelRuntimeBundle,
    verified_override: Option<VerifiedStepGraph>,
    eager_mode: bool,
    device_ordinal: i32,
) -> Result<GpuModelRunner<'a>, Diagnostic> {
    GpuModelRunner::load_inner(
        bundle,
        verified_override,
        eager_mode,
        false,
        device_ordinal,
        0,
        0,
    )
}

/// Decodes little-endian `F32`, `BF16`, or `F16` bytes into a reusable `Vec<f32>`.
pub fn bytes_to_f32_into(raw: &[u8], dtype: DType, out: &mut Vec<f32>) -> Result<(), Diagnostic> {
    out.clear();
    match dtype {
        DType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(Diagnostic::verify(
                    "bytes_to_f32_vec",
                    "multiple of 4 bytes",
                    raw.len().to_string(),
                    "unaligned F32 buffer length",
                ));
            }
            out.reserve(raw.len() / 4);
            out.extend(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c)),
            );
            Ok(())
        }
        DType::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Diagnostic::verify(
                    "bytes_to_f32_vec",
                    "multiple of 2 bytes",
                    raw.len().to_string(),
                    "unaligned BF16 buffer length",
                ));
            }
            out.reserve(raw.len() / 2);
            out.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16_to_f32(u16::from_le_bytes(c))),
            );
            Ok(())
        }
        DType::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Diagnostic::verify(
                    "bytes_to_f32_vec",
                    "multiple of 2 bytes",
                    raw.len().to_string(),
                    "unaligned F16 buffer length",
                ));
            }
            out.reserve(raw.len() / 2);
            out.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c))),
            );
            Ok(())
        }
        other => Err(Diagnostic::verify(
            "bytes_to_f32_vec",
            "F32, BF16, or F16",
            format!("{other:?}"),
            "unsupported floating-point buffer dtype",
        )),
    }
}

/// Decodes little-endian `F32`, `BF16`, or `F16` bytes into `Vec<f32>`.
pub fn bytes_to_f32_vec(raw: &[u8], dtype: DType) -> Result<Vec<f32>, Diagnostic> {
    let mut out = Vec::new();
    bytes_to_f32_into(raw, dtype, &mut out)?;
    Ok(out)
}

/// Converts a pure-CPU [`veriengine_pool::PoolError`] into a blame-attributed [`Diagnostic`].
pub fn map_pool_err(err: veriengine_pool::PoolError) -> Diagnostic {
    match err {
        veriengine_pool::PoolError::CacheBridge { .. } => Diagnostic::cuda_driver(
            "state_pool",
            "successful VeriCache operation",
            "PoolError::CacheBridge",
            err.to_string(),
        ),
        other => Diagnostic::caller_api(
            "state_pool",
            "valid Pool operation",
            "PoolError",
            other.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use veriengine_step::f32_to_bf16;

    use super::*;

    #[test]
    fn bytes_to_f32_vec_decodes_supported_dtypes_and_rejects_bad_lengths() {
        let f32_bytes: Vec<u8> = [1.5f32, -2.25f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&f32_bytes, DType::F32).unwrap(),
            vec![1.5, -2.25]
        );
        assert!(bytes_to_f32_vec(&[0u8; 3], DType::F32).is_err());

        let bf16_bytes: Vec<u8> = [f32_to_bf16(3.0), f32_to_bf16(-0.5)]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&bf16_bytes, DType::BF16).unwrap(),
            vec![3.0, -0.5]
        );
        assert!(bytes_to_f32_vec(&[0u8; 1], DType::BF16).is_err());

        // IEEE-754 F16 1.0 = 0x3C00, -2.0 = 0xC000.
        let f16_bytes: Vec<u8> = [0x3C00u16, 0xC000u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&f16_bytes, DType::F16).unwrap(),
            vec![1.0, -2.0]
        );
        assert!(bytes_to_f32_vec(&[0u8; 3], DType::F16).is_err());
        assert!(bytes_to_f32_vec(&[0u8; 4], DType::U32).is_err());
    }

    #[test]
    fn extract_sampled_tokens_supports_per_seq_and_per_token_and_rejects_mismatched_counts() {
        let to_bytes =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        // Per-sequence `[seqs]` layout.
        let seq_raw = to_bytes(&[101, 202, 303]);
        assert_eq!(
            extract_sampled_tokens_from_raw("sampled", &seq_raw, 3, 6, &[3, 1, 2]).unwrap(),
            vec![101, 202, 303]
        );

        // Per-token `[tokens]` layout must extract the last token of each sequence (`[2, 3, 5]`),
        // NOT the first `num_seqs` tokens (`[0, 1, 2]`).
        let tok_raw = to_bytes(&[10, 11, 12, 20, 30, 31]);
        assert_eq!(
            extract_sampled_tokens_from_raw("sampled", &tok_raw, 3, 6, &[3, 1, 2]).unwrap(),
            vec![12, 20, 31]
        );

        // Mismatched count (neither seqs nor tokens) and unaligned byte count must fail closed.
        let bad_count = to_bytes(&[1, 2, 3, 4]);
        assert!(extract_sampled_tokens_from_raw("sampled", &bad_count, 3, 6, &[3, 1, 2]).is_err());
        assert!(extract_sampled_tokens_from_raw("sampled", &[0u8; 5], 1, 1, &[1]).is_err());
    }

    #[test]
    fn discover_sampled_tokens_binding_tracks_exact_writing_programs() {
        use veriengine_contract::{BatchRole, InputRole};
        use veriengine_step::{DimExpr, KernelArg, ModuleKind, StepBuilder};

        let mut b = StepBuilder::new();
        let v_tok = b.var("tokens", 16);
        let v_seq = b.var("seqs", 4);
        let tok = b.input("tok", DType::U32, [v_tok]);
        let logits = b.output("logits", DType::F32, [DimExpr::from(v_seq), 8.into()]);
        let sampled = b.output("sampled", DType::U32, [v_seq]);
        let m = b.module("m", "0".repeat(64), "m.cubin", ModuleKind::Cubin, "sm_120");
        let emit_logits = b.op("emit_logits", |o| {
            let in_tok = o.buf("in_tok", DType::U32, Access::In);
            let out = o.buf("out", DType::F32, Access::Out);
            o.kernel_1d(
                m,
                "k_logits",
                1,
                32,
                vec![KernelArg::param(in_tok), KernelArg::param(out)],
            );
        });
        let emit_sampled = b.op("emit_sampled", |o| {
            let in_tok = o.buf("in_tok", DType::U32, Access::In);
            let out = o.buf("out", DType::U32, Access::Out);
            o.kernel_1d(
                m,
                "k_sampled",
                1,
                32,
                vec![KernelArg::param(in_tok), KernelArg::param(out)],
            );
        });
        b.step_program("ingest_only_logits", false, |p| {
            p.call(emit_logits, |c| {
                c.buf(tok).buf(logits);
            });
        });
        b.step_program("step_with_sampled", true, |p| {
            p.call(emit_logits, |c| {
                c.buf(tok).buf(logits);
            });
            p.call(emit_sampled, |c| {
                c.buf(tok).buf(sampled);
            });
        });
        let graph = b.build();

        let serving = ServingBindings::new()
            .input(InputRole::TokenIds, "tok")
            .output(OutputRole::Logits, "logits")
            .output(OutputRole::SampledTokens, "sampled")
            .program_batch(
                "ingest_only_logits",
                BatchRole::tokens_and_seqs("tokens", "seqs"),
            )
            .program_batch(
                "step_with_sampled",
                BatchRole::tokens_and_seqs("tokens", "seqs"),
            );

        let (buf, _, writers) = discover_sampled_tokens_binding(graph_ir(&graph), &serving)
            .expect("sampled_tokens binding");
        assert_eq!(buf, "sampled");
        assert_eq!(
            writers.get("step_with_sampled"),
            Some(&SampledTokensLayout::PerSeq)
        );
        assert!(!writers.contains_key("ingest_only_logits"));
    }

    #[test]
    fn step_custom_inputs_attach_prefix_tail_only_at_the_hydration_cursor() {
        let empty = Arc::default();
        let media = Arc::new(BTreeMap::from([("payload".to_owned(), vec![4])]));
        let short = PrefixTail::from_prefix(&[0x1234_5678]);
        let long = PrefixTail::from_prefix(&[1, 0x0102_0304, 0x0506_0708]);
        let cold = PrefixTail::from_prefix(&[]);
        let item = |lease, start_pos, generated_so_far, custom_inputs| StepItem {
            id: veriengine_contract::RequestId(1),
            lease,
            chunk_tokens: &[8],
            start_pos,
            produces_output: true,
            sampling: SamplingParams::greedy(),
            generated_so_far,
            draft_tokens: &[],
            media_spans: &[],
            custom_inputs,
        };
        let batch = [
            item(&cold, 0, 0, &empty),
            item(&short, 1, 0, &empty),
            item(&long, 3, 0, &media),
            item(&long, 4, 1, &empty),
        ];
        let inputs = step_custom_inputs(&batch, |lease| *lease);
        assert_eq!(inputs.len(), batch.len());
        assert!(inputs[0].is_empty());
        assert_eq!(
            inputs[1]["prefix_tail_tokens_u32"],
            [255, 255, 255, 255, 0x78, 0x56, 0x34, 0x12]
        );
        assert_eq!(
            inputs[2]["prefix_tail_tokens_u32"],
            [4, 3, 2, 1, 8, 7, 6, 5]
        );
        assert_eq!(inputs[2]["payload"], [4]);
        assert_eq!(media.len(), 1);
        assert!(inputs[3].is_empty());
        let continued = [item(&long, 4, 0, &empty), item(&cold, 2, 0, &empty)];
        assert!(step_custom_inputs(&continued, |lease| *lease).is_empty());
        // Post-checkpoint COW slot rotation at start_pos == 3 attaches on that transition step,
        // while subsequent steady-state decode (start_pos == 4) and P/D handoff (`cold` = None)
        // stay empty to preserve decode CUDA Graph capture.
        let rotated = [item(&long, 3, 1, &empty)];
        let rotated_inputs = step_custom_inputs(&rotated, |lease| *lease);
        assert_eq!(
            rotated_inputs[0]["prefix_tail_tokens_u32"],
            [4, 3, 2, 1, 8, 7, 6, 5]
        );
        let steady_decode = [item(&long, 4, 2, &empty), item(&cold, 3, 1, &empty)];
        assert!(step_custom_inputs(&steady_decode, |lease| *lease).is_empty());
    }

    #[test]
    fn settle_speculative_handles_partial_accept_per_token_and_per_seq_and_stochastic_clear() {
        let empty_custom = Arc::new(BTreeMap::new());
        let dummy_lease = ();
        let chunk = [10u32, 1, 2, 3];
        let items = [StepItem {
            id: veriengine_contract::RequestId(1),
            lease: &dummy_lease,
            chunk_tokens: &chunk,
            start_pos: 4,
            produces_output: true,
            sampling: SamplingParams::greedy(),
            generated_so_far: 0,
            draft_tokens: &[1, 2, 3],
            media_spans: &[],
            custom_inputs: &empty_custom,
        }];
        // Vocab = 4; target argmax rows: [1 (accept), 0 (reject 2 -> bonus 0), 3, 2].
        let target_logits = vec![
            0.0, 5.0, 0.0, 0.0, // row 0 -> 1
            5.0, 0.0, 0.0, 0.0, // row 1 -> 0
            0.0, 0.0, 0.0, 5.0, // row 2 -> 3
            0.0, 0.0, 5.0, 0.0, // row 3 -> 2
        ];
        // PerToken drafts (4 tokens x K=2): token index 1 (`accepted_len - 1 = 1`) proposes [7, 8].
        let per_tok_drafts = vec![9, 9, 7, 8, 6, 6, 5, 5];
        let mut pending = BTreeMap::new();
        let settled = settle_speculative_step_outputs(
            &items,
            &[42],
            &mut pending,
            VerifyStepInput {
                vocab_size: 4,
                sampled_tokens: None,
                target_logits_flat: Some(&target_logits),
                draft_tokens_out: Some((DraftLayout::PerToken { k: 2 }, &per_tok_drafts)),
                draft_logits_out: None,
            },
        )
        .expect("per-token settle");
        assert_eq!(settled.accepted_chunk_lens, vec![2]);
        assert_eq!(
            settled.emitted_tokens[0]
                .iter()
                .map(|t| t.token_id)
                .collect::<Vec<_>>(),
            vec![1, 0]
        );
        assert_eq!(settled.next_draft_tokens, vec![vec![7, 8]]);

        // PerSeq drafts on partial rejection (`accepted_drafts = 1 < K = 3`) must clear drafts.
        let per_seq_drafts = vec![7, 8];
        let settled_ps = settle_speculative_step_outputs(
            &items,
            &[42],
            &mut pending,
            VerifyStepInput {
                vocab_size: 4,
                sampled_tokens: None,
                target_logits_flat: Some(&target_logits),
                draft_tokens_out: Some((DraftLayout::PerSeq { k: 2 }, &per_seq_drafts)),
                draft_logits_out: None,
            },
        )
        .expect("per-seq settle");
        assert_eq!(settled_ps.accepted_chunk_lens, vec![2]);
        assert!(settled_ps.next_draft_tokens[0].is_empty());

        // Zero-logits greedy MTP fast-path: `sampled_tokens` + `DraftLayout::PerToken` with `target_logits_flat: None`.
        let sampled_tail = [1u32, 0u32, 3u32, 2u32];
        let settled_fast = settle_speculative_step_outputs(
            &items,
            &[42],
            &mut pending,
            VerifyStepInput {
                vocab_size: 4,
                sampled_tokens: Some(&sampled_tail),
                target_logits_flat: None,
                draft_tokens_out: Some((DraftLayout::PerToken { k: 2 }, &per_tok_drafts)),
                draft_logits_out: None,
            },
        )
        .expect("zero-logits greedy speculative settle");
        assert_eq!(settled_fast.accepted_chunk_lens, vec![2]);
        assert_eq!(
            settled_fast.emitted_tokens[0]
                .iter()
                .map(|t| t.token_id)
                .collect::<Vec<_>>(),
            vec![1, 0]
        );
        assert_eq!(settled_fast.next_draft_tokens, vec![vec![7, 8]]);

        // `extract_tail_sampled_tokens_u32` extracts trailing `tail_counts` across padded PerToken batches.
        let mut raw_st = Vec::new();
        for tok in [100u32, 101, 102, 200, 201, 999, 999] {
            raw_st.extend_from_slice(&tok.to_le_bytes());
        }
        let st_shape = OutputBatchShape {
            seq_count: 3,
            actual_seq_count: 2,
            total_tokens: 7,
            query_lens: &[3, 2, 2],
        };
        let extracted = extract_tail_sampled_tokens_u32(
            "sampled",
            SampledTokensLayout::PerToken,
            &raw_st,
            st_shape,
            &[2, 1],
        )
        .expect("per-token tail sampled extract");
        assert_eq!(extracted, vec![101, 102, 201]);

        // PerToken draft extractors slice strictly to `tail_counts` (e.g. 512-token prefill -> 1 row).
        let q_len = 512usize;
        let k = 3usize;
        let vocab = 4usize;
        let mut raw_dt = Vec::with_capacity(q_len * k * 4);
        let mut raw_dl = Vec::with_capacity(q_len * k * vocab);
        for row in 0..q_len {
            for j in 0..k {
                let tok = u32::try_from(row * 10 + j).unwrap_or(0);
                raw_dt.extend_from_slice(&tok.to_le_bytes());
                for v_i in 0..vocab {
                    raw_dl.push((row * 100 + j * 10 + v_i) as f32);
                }
            }
        }
        let shape = OutputBatchShape {
            seq_count: 1,
            actual_seq_count: 1,
            total_tokens: q_len,
            query_lens: &[u32::try_from(q_len).unwrap_or(u32::MAX)],
        };
        let dt_tail = extract_draft_tokens_u32(
            "out_draft_tokens",
            DraftLayout::PerToken { k },
            &raw_dt,
            shape,
            &[1],
        )
        .expect("tail draft tokens");
        assert_eq!(dt_tail, vec![5110, 5111, 5112]);
        let dl_tail = extract_draft_logits_f32(
            "out_draft_logits",
            DraftLayout::PerToken { k },
            vocab,
            &raw_dl,
            shape,
            &[1],
        )
        .expect("tail draft logits");
        assert_eq!(dl_tail.len(), k * vocab);
        assert_eq!(dl_tail[0], 51100.0);

        // Non-output chunks (`produces_output = false`) MUST retain cached `pending_draft_logits`.
        pending.insert(
            42,
            (vec![1, 2], vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
        );
        let non_out_chunk = [10u32, 11];
        let non_out_items = [StepItem {
            id: veriengine_contract::RequestId(1),
            lease: &dummy_lease,
            chunk_tokens: &non_out_chunk,
            start_pos: 4,
            produces_output: false,
            sampling: SamplingParams {
                temperature: 0.8,
                top_p: 1.0,
                top_k: 0,
                seed: 7,
            },
            generated_so_far: 1,
            draft_tokens: &[],
            media_spans: &[],
            custom_inputs: &empty_custom,
        }];
        let _ = settle_speculative_step_outputs(
            &non_out_items,
            &[42],
            &mut pending,
            VerifyStepInput {
                vocab_size: 4,
                sampled_tokens: None,
                target_logits_flat: Some(&target_logits[..4]),
                draft_tokens_out: None,
                draft_logits_out: None,
            },
        )
        .expect("non-output settle");
        assert!(
            pending.contains_key(&42),
            "pending_draft_logits must survive intermediate !produces_output chunk"
        );
    }
}
