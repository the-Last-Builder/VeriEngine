//! [`makos_verify::LogitsRunner`] implementation for [`GpuModelRunner`] and call tensor dump metadata.

use makos_cuda::{CudaError, ResidentCacheConfig};
use makos_pool::Lease;
use makos_verify::{
    GeneratedTrajectory, LogitsRunner, RecordSampling, TeacherForceItem, TeacherForceResult,
    VerifyError, log_softmax_teacher_force, log_softmax_top_k, sample_from_logits,
};
use serde::{Deserialize, Serialize};

use super::{GpuModelRunner, map_cuda_err, verify_to_cuda_err};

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

impl LogitsRunner for GpuModelRunner<'_> {
    fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    fn vocab_size(&self) -> usize {
        self.bundle.tokenizer.vocab_size()
    }

    fn eos_token_ids(&self) -> &[u32] {
        self.bundle.tokenizer.eos_token_ids()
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
        let eos: Vec<u32> = self.bundle.tokenizer.eos_token_ids().to_vec();

        let resident = self.engine.resident_arc();
        let mut results: Vec<Option<GeneratedTrajectory>> = vec![None; prompts.len()];
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < prompts.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_len = win_end - cursor;

                    let mut leases = Vec::with_capacity(win_len);
                    let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); win_len];
                    let mut steps_vec: Vec<Vec<makos_verify::TopKStep>> = vec![Vec::new(); win_len];
                    let mut done = vec![false; win_len];
                    let mut next_tok = vec![0u32; win_len];
                    let mut next_pos = vec![0u32; win_len];

                    for local in 0..win_len {
                        let global = cursor + local;
                        let (lease, plan) = self
                            .pool
                            .lease(session.ledger(), req_lens[global])
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        leases.push(lease);
                    }

                    let win_prompts = &prompts[cursor..win_end];
                    let first_logits_rows =
                        self.prefill_window_packed(&mut leases, win_prompts, batch_size)?;

                    for (local, logits0) in first_logits_rows.into_iter().enumerate() {
                        let global = cursor + local;
                        let top0 =
                            log_softmax_top_k(&logits0, top_k).map_err(verify_to_cuda_err)?;
                        let tok0 = sample_from_logits(
                            &logits0,
                            sampling.temperature,
                            sampling.seed,
                            (global as u64) << 32,
                        )
                        .map_err(verify_to_cuda_err)?;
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
                        let active_leases: Vec<&Lease> =
                            active.iter().map(|&i| &leases[i]).collect();
                        let active_toks: Vec<u32> = active.iter().map(|&i| next_tok[i]).collect();
                        let active_pos: Vec<u32> = active.iter().map(|&i| next_pos[i]).collect();

                        let batch = self.build_single_token_batch(
                            &active_leases,
                            &active_toks,
                            &active_pos,
                        );
                        let logits_rows =
                            self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;

                        for (row_idx, &local) in active.iter().enumerate() {
                            let global = cursor + local;
                            let fed_tok = next_tok[local];
                            leases[local]
                                .advance_filled_tokens(&[fed_tok])
                                .map_err(CudaError::from)?;
                            let logits = &logits_rows[row_idx];
                            let top =
                                log_softmax_top_k(logits, top_k).map_err(verify_to_cuda_err)?;
                            let tok = sample_from_logits(
                                logits,
                                sampling.temperature,
                                sampling.seed,
                                ((global as u64) << 32) | (step_idx as u64),
                            )
                            .map_err(verify_to_cuda_err)?;
                            steps_vec[local].push(top);
                            outputs[local].push(tok);
                            next_tok[local] = tok;
                            next_pos[local] += 1;
                            if eos.contains(&tok)
                                || outputs[local].len() >= max_output_tokens[global]
                            {
                                done[local] = true;
                            }
                        }
                        step_idx += 1;
                    }

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    for local in 0..win_len {
                        results[cursor + local] = Some(GeneratedTrajectory {
                            output_tokens: std::mem::take(&mut outputs[local]),
                            steps: std::mem::take(&mut steps_vec[local]),
                        });
                    }
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;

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

        let resident = self.engine.resident_arc();
        let mut results: Vec<Option<TeacherForceResult>> = vec![None; items.len()];
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < items.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_len = win_end - cursor;

                    let mut leases = Vec::with_capacity(win_len);
                    let mut steps_vec: Vec<Vec<makos_verify::TeacherForceStep>> =
                        vec![Vec::new(); win_len];

                    for local in 0..win_len {
                        let global = cursor + local;
                        let (lease, plan) = self
                            .pool
                            .lease(session.ledger(), req_lens[global])
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        leases.push(lease);
                    }

                    let win_prompts: Vec<&[u32]> =
                        items[cursor..win_end].iter().map(|it| it.prompt).collect();
                    let first_logits_rows =
                        self.prefill_window_packed(&mut leases, &win_prompts, batch_size)?;

                    for (local, logits0) in first_logits_rows.into_iter().enumerate() {
                        let item = &items[cursor + local];
                        steps_vec[local].push(
                            log_softmax_teacher_force(&logits0, &item.reference_top_ids[0], top_k)
                                .map_err(verify_to_cuda_err)?,
                        );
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
                        let active_leases: Vec<&Lease> =
                            active.iter().map(|&i| &leases[i]).collect();
                        let active_toks: Vec<u32> = active
                            .iter()
                            .map(|&i| items[cursor + i].output[step_idx - 1])
                            .collect();
                        let active_pos: Vec<u32> = active
                            .iter()
                            .map(|&i| (items[cursor + i].prompt.len() + step_idx - 1) as u32)
                            .collect();

                        let batch = self.build_single_token_batch(
                            &active_leases,
                            &active_toks,
                            &active_pos,
                        );
                        let logits_rows =
                            self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;

                        for (row_idx, &local) in active.iter().enumerate() {
                            let global = cursor + local;
                            let fed_tok = items[global].output[step_idx - 1];
                            leases[local]
                                .advance_filled_tokens(&[fed_tok])
                                .map_err(CudaError::from)?;
                            steps_vec[local].push(
                                log_softmax_teacher_force(
                                    &logits_rows[row_idx],
                                    &items[global].reference_top_ids[step_idx],
                                    top_k,
                                )
                                .map_err(verify_to_cuda_err)?,
                            );
                        }
                    }

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    for local in 0..win_len {
                        results[cursor + local] = Some(TeacherForceResult {
                            steps: std::mem::take(&mut steps_vec[local]),
                        });
                    }
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;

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
        let resident = self.engine.resident_arc();
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < prompts.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_prompts = &prompts[cursor..win_end];

                    let mut leases = Vec::with_capacity(win_prompts.len());
                    for &p in win_prompts {
                        let (lease, plan) = self
                            .pool
                            .lease(session.ledger(), p.len())
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        leases.push(lease);
                    }

                    let rows = self.prefill_window_packed(&mut leases, win_prompts, batch_size)?;
                    out.extend(rows);

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;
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
        let resident = self.engine.resident_arc();
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(items.len());
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < items.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_items = &items[cursor..win_end];

                    let mut leases = Vec::with_capacity(win_items.len());
                    let mut dec_toks = Vec::with_capacity(win_items.len());
                    let mut dec_pos = Vec::with_capacity(win_items.len());
                    for &(prefix, tok) in win_items {
                        let (mut lease, plan) = self
                            .pool
                            .lease(session.ledger(), prefix.len().saturating_add(1))
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        // Isolate single-token decode invariance by populating each prefix at bs=1.
                        let _ = self
                            .ingest_prompt_chunks(&mut lease, prefix, 0)
                            .map_err(verify_to_cuda_err)?;
                        leases.push(lease);
                        dec_toks.push(tok);
                        dec_pos.push(prefix.len() as u32);
                    }

                    let lease_refs: Vec<&Lease> = leases.iter().collect();
                    let batch = self.build_single_token_batch(&lease_refs, &dec_toks, &dec_pos);
                    let rows = self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;
                    out.extend(rows);

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;
        Ok(out)
    }
}
