//! Isolated debug tensor inspection driver (`GpuModelRunner::dump_prompt_call_tensors`).
//!
//! Separated from production execution in `driver.rs` so synchronous debug readback APIs
//! (`Engine::run_call_range_eager`, `Engine::read_buffer_debug`, `Engine::zero_workspaces`)
//! remain strictly confined outside the inference hot path.

use std::fs;
use std::path::Path;

use makos_contract::StepInputs;
use makos_cuda::{CudaError, ResidentCacheConfig};
use makos_verify::VerifyError;

use crate::driver::{
    CallTensorDump, GpuModelRunner, bytes_to_f32_vec, map_cuda_err, validate_dispatch_graph_name,
    verify_to_cuda_err,
};

impl GpuModelRunner<'_> {
    /// Runs a prompt eagerly call-by-call, dumping requested intermediate output/workspace tensors
    /// (converted to little-endian `f32` `.bin` files + `manifest.json`) alongside final logits.
    pub fn dump_prompt_call_tensors(
        &mut self,
        prompt: &[u32],
        dump_dir: &Path,
        call_indices: &[usize],
    ) -> Result<(Vec<f32>, Vec<CallTensorDump>), VerifyError> {
        if prompt.is_empty() || prompt.len() > self.bundle.max_batch_tokens {
            return Err(VerifyError::caller_api(
                "dump_prompt_call_tensors.prompt",
                format!("1..={} tokens", self.bundle.max_batch_tokens),
                prompt.len().to_string(),
                "prompt length out of single-step dump range",
            ));
        }
        fs::create_dir_all(dump_dir).map_err(|err| {
            VerifyError::caller_api(
                dump_dir.display().to_string(),
                "creatable dump directory",
                err.to_string(),
                "failed to create tensor dump directory",
            )
        })?;

        let resident = self.engine.resident_arc();
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let (lease, plan) = self
                    .pool
                    .lease(session.ledger(), prompt.len())
                    .map_err(CudaError::from)?;
                self.engine.resident().apply_copy_plan(&plan)?;

                let batch = self.build_single_prompt_batch(&lease, prompt, 0);
                let mut staged = StepInputs::default();
                let dispatch = self.bundle.package.plan_step(&batch, &mut staged);
                validate_dispatch_graph_name(&self.bundle.default_graph_name, &dispatch)
                    .map_err(verify_to_cuda_err)?;

                self.engine.zero_workspaces()?;
                for (buf_name, payload) in &staged.buffers {
                    self.engine.write_input(buf_name, payload)?;
                }

                let prog_handle = self.engine.program_handle(&dispatch.program_name)?;
                let graph = self.engine.active_graph().clone();
                let prog_decl = graph.programs.get(&dispatch.program_name).ok_or_else(|| {
                    CudaError::verify(
                        format!("programs.{}", dispatch.program_name),
                        "declared program",
                        &dispatch.program_name,
                        "dispatched program missing from active graph",
                    )
                })?;
                let total_calls = prog_decl.calls.len();

                let mut sorted_targets: Vec<usize> = call_indices.to_vec();
                sorted_targets.sort_unstable();
                sorted_targets.dedup();
                for &cidx in &sorted_targets {
                    if cidx >= total_calls {
                        return Err(CudaError::caller_api(
                            "dump_calls",
                            format!("call index < {total_calls}"),
                            cidx.to_string(),
                            "requested dump call index out of range",
                        ));
                    }
                }

                let mut dumps = Vec::new();
                let mut cursor = 0usize;
                for &target_call in &sorted_targets {
                    let end = target_call + 1;
                    self.engine
                        .run_call_range_eager(prog_handle, &staged.vars, cursor..end)?;
                    cursor = end;

                    let call_decl = &prog_decl.calls[target_call];
                    if let Some(op_decl) = graph.ops.get(&call_decl.op) {
                        for param in &op_decl.params {
                            if !param.access.is_write() {
                                continue;
                            }
                            if let Some(makos_step::CallArg::Buffer { name, .. }) =
                                call_decl.args.get(&param.name)
                                && let Some(bdecl) = graph.buffers.get(name)
                            {
                                let active_bytes =
                                    bdecl.size_bytes.eval(&staged.vars).map_err(|err| {
                                        CudaError::verify(
                                            format!("buffers.{name}.size_bytes"),
                                            "evaluatable active byte size",
                                            err.clone(),
                                            err,
                                        )
                                    })? as usize;
                                let mut raw = vec![0u8; active_bytes];
                                self.engine.read_buffer_debug(name, 0, &mut raw)?;
                                let f32_vals = bytes_to_f32_vec(&raw, bdecl.dtype)
                                    .map_err(verify_to_cuda_err)?;
                                let fname = format!(
                                    "call_{target_call:04}_{}_{name}.f32.bin",
                                    call_decl.op
                                );
                                let mut out_bytes = Vec::with_capacity(f32_vals.len() * 4);
                                for v in &f32_vals {
                                    out_bytes.extend_from_slice(&v.to_le_bytes());
                                }
                                fs::write(dump_dir.join(&fname), &out_bytes).map_err(|err| {
                                    CudaError::caller_api(
                                        dump_dir.join(&fname).display().to_string(),
                                        "writable tensor dump file",
                                        err.to_string(),
                                        "failed to write tensor dump file",
                                    )
                                })?;
                                dumps.push(CallTensorDump {
                                    call_index: target_call,
                                    op: call_decl.op.clone(),
                                    buffer: name.clone(),
                                    dtype: format!("{:?}", bdecl.dtype),
                                    num_elements: f32_vals.len(),
                                    file_name: fname,
                                });
                            }
                        }
                    }
                }

                if cursor < total_calls {
                    self.engine.run_call_range_eager(
                        prog_handle,
                        &staged.vars,
                        cursor..total_calls,
                    )?;
                }

                let logits = self
                    .read_logits_for_batch(&batch, &staged.vars)
                    .map_err(verify_to_cuda_err)?;
                let last_logits = logits.into_iter().next().ok_or_else(|| {
                    CudaError::cuda_driver(
                        "dump_prompt_call_tensors",
                        "1 logits row",
                        "0 rows",
                        "missing logits row after eager execution",
                    )
                })?;

                let manifest_bytes = serde_json::to_vec_pretty(&dumps).map_err(|err| {
                    CudaError::verify(
                        "dump_manifest",
                        "serializable JSON",
                        err.to_string(),
                        "failed to serialize tensor dump manifest",
                    )
                })?;
                fs::write(dump_dir.join("manifest.json"), manifest_bytes).map_err(|err| {
                    CudaError::caller_api(
                        dump_dir.join("manifest.json").display().to_string(),
                        "writable manifest file",
                        err.to_string(),
                        "failed to write tensor dump manifest",
                    )
                })?;

                drop(lease);
                let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                Ok((last_logits, dumps))
            })
            .map_err(map_cuda_err)
    }
}
