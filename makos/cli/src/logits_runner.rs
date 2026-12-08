//! [`makos_verify::LogitsRunner`] adapter over [`makos_runtime::GpuModelRunner`] and call
//! tensor dump metadata.

use makos_cuda::ResidentCacheConfig;
use makos_pool::Lease;
use makos_runtime::{GpuModelRunner, map_pool_err};
use makos_verify::{
    GeneratedTrajectory, LogitsRunner, RecordSampling, TeacherForceItem, TeacherForceResult,
    TeacherForceStep, TopKStep, VerifyError, log_softmax_teacher_force, log_softmax_top_k,
    sample_from_logits,
};
use serde::{Deserialize, Serialize};

/// Metadata entry written alongside each dumped intermediate call tensor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallTensorDump {
    pub call_index: usize,
    pub op: String,
    pub buffer: String,
    pub dtype: String,
    pub num_elements: usize,
    pub file_name: String,
}

/// Thin offline verification adapter implementing [`LogitsRunner`] over a borrowed
/// [`GpuModelRunner`], keeping `makos-runtime` strictly free of `makos-verify` dependencies.
#[must_use]
pub struct GpuLogitsRunner<'r, 'b> {
    runner: &'r mut GpuModelRunner<'b>,
}

impl<'r, 'b> GpuLogitsRunner<'r, 'b> {
    /// Wraps `runner` for `e2e-logits` recording, evaluation, or batch-invariance replay.
    pub fn new(runner: &'r mut GpuModelRunner<'b>) -> Self {
        Self { runner }
    }
}

impl LogitsRunner for GpuLogitsRunner<'_, '_> {
    fn manifest_sha256(&self) -> &str {
        self.runner.manifest_sha256()
    }

    fn vocab_size(&self) -> usize {
        self.runner.bundle().vocab_size
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.runner.bundle().eos_token_ids
    }

    fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        max_output_tokens: &[usize],
        sampling: &RecordSampling,
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
        if prompts.len() != max_output_tokens.len() {
            return Err(VerifyError::caller_api(
                "generate_batch",
                "prompts.len() == max_output_tokens.len()",
                format!(
                    "prompts={}, max_out={}",
                    prompts.len(),
                    max_output_tokens.len()
                ),
                "mismatched slice lengths",
            ));
        }
        let req_lens: Vec<usize> = prompts
            .iter()
            .zip(max_output_tokens.iter())
            .map(|(p, &m)| p.len().saturating_add(m))
            .collect();
        let eos: Vec<u32> = self.runner.bundle().eos_token_ids.clone();

        let resident = self.runner.cuda_engine().resident_arc();
        let mut results: Vec<Option<GeneratedTrajectory>> = vec![None; prompts.len()];
        resident.with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
            let mut cursor = 0usize;
            while cursor < prompts.len() {
                let win_end =
                    self.runner
                        .plan_window_end(session.cache(), cursor, &req_lens, batch_size)?;
                let win_len = win_end - cursor;

                let mut leases = Vec::with_capacity(win_len);
                let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); win_len];
                let mut steps_vec: Vec<Vec<TopKStep>> = vec![Vec::new(); win_len];
                let mut done = vec![false; win_len];
                let mut next_tok = vec![0u32; win_len];
                let mut next_pos = vec![0u32; win_len];

                for local in 0..win_len {
                    let global = cursor + local;
                    let (lease, plan) = self
                        .runner
                        .pool()
                        .lease(session.cache_mut(), req_lens[global])
                        .map_err(map_pool_err)?;
                    self.runner.cuda_engine().apply_copy_plan_async(&plan)?;
                    leases.push(lease);
                }

                let win_prompts = &prompts[cursor..win_end];
                let first_logits_rows =
                    self.runner
                        .prefill_window_packed(&mut leases, win_prompts, batch_size)?;

                for (local, logits0) in first_logits_rows.into_iter().enumerate() {
                    let global = cursor + local;
                    let top0 = log_softmax_top_k(&logits0, top_k)?;
                    let tok0 = sample_from_logits(
                        &logits0,
                        sampling.temperature,
                        sampling.seed,
                        (global as u64) << 32,
                    )?;
                    steps_vec[local].push(top0);
                    outputs[local].push(tok0);
                    next_tok[local] = tok0;
                    next_pos[local] = prompts[global].len() as u32;
                    if eos.contains(&tok0) || max_output_tokens[global] <= 1 {
                        done[local] = true;
                    }
                }

                let mut step_idx = 1usize;
                loop {
                    let active: Vec<usize> = (0..win_len).filter(|&i| !done[i]).collect();
                    if active.is_empty() {
                        break;
                    }
                    let active_leases: Vec<&Lease> = active.iter().map(|&i| &leases[i]).collect();
                    let active_toks: Vec<u32> = active.iter().map(|&i| next_tok[i]).collect();
                    let active_pos: Vec<u32> = active.iter().map(|&i| next_pos[i]).collect();

                    let batch = self.runner.build_single_token_batch(
                        &active_leases,
                        &active_toks,
                        &active_pos,
                    );
                    let logits_rows = self.runner.exec_batch_logits(&batch)?;

                    for (row_idx, &local) in active.iter().enumerate() {
                        let global = cursor + local;
                        let fed_tok = next_tok[local];
                        leases[local]
                            .advance_filled_tokens(&[fed_tok])
                            .map_err(map_pool_err)?;
                        let logits = &logits_rows[row_idx];
                        let top = log_softmax_top_k(logits, top_k)?;
                        let tok = sample_from_logits(
                            logits,
                            sampling.temperature,
                            sampling.seed,
                            ((global as u64) << 32) | (step_idx as u64),
                        )?;
                        steps_vec[local].push(top);
                        outputs[local].push(tok);
                        next_tok[local] = tok;
                        next_pos[local] += 1;
                        if eos.contains(&tok) || outputs[local].len() >= max_output_tokens[global] {
                            done[local] = true;
                        }
                    }
                    step_idx += 1;
                }

                drop(leases);
                let _ = self
                    .runner
                    .pool()
                    .poll(session.cache_mut())
                    .map_err(map_pool_err)?;
                for local in 0..win_len {
                    results[cursor + local] = Some(GeneratedTrajectory {
                        output_tokens: std::mem::take(&mut outputs[local]),
                        steps: std::mem::take(&mut steps_vec[local]),
                    });
                }
                cursor = win_end;
            }
            Ok(())
        })?;

        results
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    VerifyError::cuda_driver(
                        "generate_batch",
                        "populated trajectory",
                        "None",
                        "internal error: missing trajectory entry",
                    )
                })
            })
            .collect()
    }

    fn teacher_force_batch(
        &mut self,
        items: &[TeacherForceItem<'_>],
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<TeacherForceResult>, VerifyError> {
        let req_lens: Vec<usize> = items
            .iter()
            .map(|it| it.prompt.len().saturating_add(it.output.len()))
            .collect();

        let resident = self.runner.cuda_engine().resident_arc();
        let mut results: Vec<Option<TeacherForceResult>> = vec![None; items.len()];
        resident.with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
            let mut cursor = 0usize;
            while cursor < items.len() {
                let win_end =
                    self.runner
                        .plan_window_end(session.cache(), cursor, &req_lens, batch_size)?;
                let win_len = win_end - cursor;

                let mut leases = Vec::with_capacity(win_len);
                let mut steps_vec: Vec<Vec<TeacherForceStep>> = vec![Vec::new(); win_len];

                for local in 0..win_len {
                    let global = cursor + local;
                    let (lease, plan) = self
                        .runner
                        .pool()
                        .lease(session.cache_mut(), req_lens[global])
                        .map_err(map_pool_err)?;
                    self.runner.cuda_engine().apply_copy_plan_async(&plan)?;
                    leases.push(lease);
                }

                let win_prompts: Vec<&[u32]> =
                    items[cursor..win_end].iter().map(|it| it.prompt).collect();
                let first_logits_rows =
                    self.runner
                        .prefill_window_packed(&mut leases, &win_prompts, batch_size)?;

                for (local, logits0) in first_logits_rows.into_iter().enumerate() {
                    let item = &items[cursor + local];
                    steps_vec[local].push(log_softmax_teacher_force(
                        &logits0,
                        &item.reference_top_ids[0],
                        top_k,
                    )?);
                }

                let max_steps = items[cursor..win_end]
                    .iter()
                    .map(|it| it.output.len())
                    .max()
                    .unwrap_or(0);
                for step_idx in 1..max_steps {
                    let active: Vec<usize> = (0..win_len)
                        .filter(|&local| step_idx < items[cursor + local].output.len())
                        .collect();
                    if active.is_empty() {
                        break;
                    }
                    let active_leases: Vec<&Lease> = active.iter().map(|&i| &leases[i]).collect();
                    let active_toks: Vec<u32> = active
                        .iter()
                        .map(|&i| items[cursor + i].output[step_idx - 1])
                        .collect();
                    let active_pos: Vec<u32> = active
                        .iter()
                        .map(|&i| (items[cursor + i].prompt.len() + step_idx - 1) as u32)
                        .collect();

                    let batch = self.runner.build_single_token_batch(
                        &active_leases,
                        &active_toks,
                        &active_pos,
                    );
                    let logits_rows = self.runner.exec_batch_logits(&batch)?;

                    for (row_idx, &local) in active.iter().enumerate() {
                        let global = cursor + local;
                        let fed_tok = items[global].output[step_idx - 1];
                        leases[local]
                            .advance_filled_tokens(&[fed_tok])
                            .map_err(map_pool_err)?;
                        steps_vec[local].push(log_softmax_teacher_force(
                            &logits_rows[row_idx],
                            &items[global].reference_top_ids[step_idx],
                            top_k,
                        )?);
                    }
                }

                drop(leases);
                let _ = self
                    .runner
                    .pool()
                    .poll(session.cache_mut())
                    .map_err(map_pool_err)?;
                for local in 0..win_len {
                    results[cursor + local] = Some(TeacherForceResult {
                        steps: std::mem::take(&mut steps_vec[local]),
                    });
                }
                cursor = win_end;
            }
            Ok(())
        })?;

        results
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    VerifyError::cuda_driver(
                        "teacher_force_batch",
                        "populated TeacherForceResult",
                        "None",
                        "internal error: missing teacher-force entry",
                    )
                })
            })
            .collect()
    }

    fn eval_raw_logits_batch(
        &mut self,
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        let req_lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let resident = self.runner.cuda_engine().resident_arc();
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
        resident.with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
            let mut cursor = 0usize;
            while cursor < prompts.len() {
                let win_end =
                    self.runner
                        .plan_window_end(session.cache(), cursor, &req_lens, batch_size)?;
                let win_prompts = &prompts[cursor..win_end];

                let mut leases = Vec::with_capacity(win_prompts.len());
                for &p in win_prompts {
                    let (lease, plan) = self
                        .runner
                        .pool()
                        .lease(session.cache_mut(), p.len())
                        .map_err(map_pool_err)?;
                    self.runner.cuda_engine().apply_copy_plan_async(&plan)?;
                    leases.push(lease);
                }

                let rows =
                    self.runner
                        .prefill_window_packed(&mut leases, win_prompts, batch_size)?;
                out.extend(rows);

                drop(leases);
                let _ = self
                    .runner
                    .pool()
                    .poll(session.cache_mut())
                    .map_err(map_pool_err)?;
                cursor = win_end;
            }
            Ok(())
        })?;
        Ok(out)
    }

    fn eval_step_raw_logits_batch(
        &mut self,
        items: &[(&[u32], u32)],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        let req_lens: Vec<usize> = items
            .iter()
            .map(|(p, _)| p.len().saturating_add(1))
            .collect();
        let resident = self.runner.cuda_engine().resident_arc();
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(items.len());
        resident.with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
            let mut cursor = 0usize;
            while cursor < items.len() {
                let win_end =
                    self.runner
                        .plan_window_end(session.cache(), cursor, &req_lens, batch_size)?;
                let win_items = &items[cursor..win_end];

                let mut leases = Vec::with_capacity(win_items.len());
                let mut dec_toks = Vec::with_capacity(win_items.len());
                let mut dec_pos = Vec::with_capacity(win_items.len());
                for &(prefix, tok) in win_items {
                    let (mut lease, plan) = self
                        .runner
                        .pool()
                        .lease(session.cache_mut(), prefix.len().saturating_add(1))
                        .map_err(map_pool_err)?;
                    self.runner.cuda_engine().apply_copy_plan_async(&plan)?;
                    // Isolate single-token step invariance by populating each prefix at bs=1.
                    let _ = self.runner.ingest_prompt_chunks(&mut lease, prefix, 0)?;
                    leases.push(lease);
                    dec_toks.push(tok);
                    dec_pos.push(prefix.len() as u32);
                }

                let lease_refs: Vec<&Lease> = leases.iter().collect();
                let batch = self
                    .runner
                    .build_single_token_batch(&lease_refs, &dec_toks, &dec_pos);
                let rows = self.runner.exec_batch_logits(&batch)?;
                out.extend(rows);

                drop(leases);
                let _ = self
                    .runner
                    .pool()
                    .poll(session.cache_mut())
                    .map_err(map_pool_err)?;
                cursor = win_end;
            }
            Ok(())
        })?;
        Ok(out)
    }
}
