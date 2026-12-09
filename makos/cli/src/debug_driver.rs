//! Isolated debug tensor inspection driver ([`dump_prompt_call_tensors`]).
//!
//! Separated from production execution in `makos-runtime` so synchronous debug readback APIs
//! (`Engine::run_call_range_eager`, `Engine::read_buffer_debug`, `Engine::zero_workspaces`)
//! remain strictly confined outside the inference hot path.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use makos_contract::StepInputs;
use makos_cuda::{CudaError, Engine, ResidentCacheConfig};
use makos_pool::Lease;
use makos_runtime::{GpuModelRunner, bytes_to_f32_vec, map_pool_err, validate_dispatch_graph_name};
use makos_step::BufferKind;
use makos_verify::VerifyError;

use crate::logits_runner::CallTensorDump;

/// Snapshot of mutable `PerSeq` state slots and `Carry` buffers restored before each in-situ
/// benchmark sample so repeated iterations always start from identical writable state.
pub(crate) struct BenchStateSnapshot {
    per_seq_slots: Vec<(String, u32, Vec<u8>)>,
    carry_buffers: BTreeMap<String, Vec<u8>>,
}

impl BenchStateSnapshot {
    pub(crate) fn capture(
        engine: &Engine,
        per_seq_state_names: &[String],
        leases: &[Lease],
    ) -> Result<Self, VerifyError> {
        let mut per_seq_slots = Vec::new();
        for sname in per_seq_state_names {
            if let Some(pool) = engine.resident().state(sname) {
                for lease in leases {
                    if let Some(slot_id) = lease.slot_id() {
                        let bytes = pool.read_plane_slot_to_host(sname, slot_id)?;
                        per_seq_slots.push((sname.clone(), slot_id, bytes));
                    }
                }
            }
        }
        let mut carry_buffers = BTreeMap::new();
        for (bname, bdecl) in &engine.active_graph().buffers {
            if matches!(bdecl.kind, BufferKind::Carry) {
                let len = engine.buffer_size_bytes(bname)?;
                let mut raw = vec![0u8; len];
                engine.read_buffer_debug(bname, 0, &mut raw)?;
                carry_buffers.insert(bname.clone(), raw);
            }
        }
        Ok(Self {
            per_seq_slots,
            carry_buffers,
        })
    }

    pub(crate) fn restore(&self, engine: &Engine) -> Result<(), VerifyError> {
        for (sname, slot_id, bytes) in &self.per_seq_slots {
            if let Some(pool) = engine.resident().state(sname) {
                pool.write_plane_slot_slice_from_host(sname, *slot_id, 0, bytes)?;
            }
        }
        for (bname, bytes) in &self.carry_buffers {
            engine.write_buffer_debug(bname, 0, bytes)?;
        }
        Ok(())
    }
}

/// Runs a prompt eagerly call-by-call on `runner`, dumping requested intermediate output/workspace
/// tensors (converted to little-endian `f32` `.bin` files + `manifest.json`) alongside final
/// logits.
pub fn dump_prompt_call_tensors(
    runner: &mut GpuModelRunner<'_>,
    prompt: &[u32],
    dump_dir: &Path,
    call_indices: &[usize],
) -> Result<(Vec<f32>, Vec<CallTensorDump>), VerifyError> {
    let max_bt = runner.bundle().max_batch_tokens;
    if prompt.is_empty() || prompt.len() > max_bt {
        return Err(VerifyError::caller_api(
            "dump_prompt_call_tensors.prompt",
            format!("1..={max_bt} tokens"),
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

    let resident = runner.cuda_engine().resident_arc();
    resident.with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
        let (lease, plan) = runner
            .pool()
            .lease(session.cache_mut(), prompt.len())
            .map_err(map_pool_err)?;
        runner.cuda_engine().resident().apply_copy_plan(&plan)?;

        let batch = runner.build_single_prompt_batch(&lease, prompt, 0);
        let mut staged = StepInputs::default();
        let dispatch = runner.bundle().package.plan_step(&batch, &mut staged);
        validate_dispatch_graph_name(&runner.bundle().default_graph_name, &dispatch)?;

        runner.cuda_engine().zero_workspaces()?;
        for (buf_name, payload) in &staged.buffers {
            runner.cuda_engine().write_input(buf_name, payload)?;
        }

        let prog_handle = runner
            .cuda_engine()
            .program_handle(&dispatch.program_name)?;
        let graph = runner.cuda_engine().active_graph().clone();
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
            runner.cuda_engine_mut().run_call_range_eager(
                prog_handle,
                &staged.vars,
                cursor..end,
            )?;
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
                        let active_bytes = bdecl.size_bytes.eval(&staged.vars).map_err(|err| {
                            CudaError::verify(
                                format!("buffers.{name}.size_bytes"),
                                "evaluatable active byte size",
                                err.clone(),
                                err,
                            )
                        })? as usize;
                        let mut raw = vec![0u8; active_bytes];
                        runner.cuda_engine().read_buffer_debug(name, 0, &mut raw)?;
                        let f32_vals = bytes_to_f32_vec(&raw, bdecl.dtype)?;
                        let fname =
                            format!("call_{target_call:04}_{}_{name}.f32.bin", call_decl.op);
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
            runner.cuda_engine_mut().run_call_range_eager(
                prog_handle,
                &staged.vars,
                cursor..total_calls,
            )?;
        }

        let logits = runner.read_logits_for_batch(&batch, &staged.vars)?;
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
        let _ = runner
            .pool()
            .poll(session.cache_mut())
            .map_err(map_pool_err)?;
        Ok((last_logits, dumps))
    })
}
