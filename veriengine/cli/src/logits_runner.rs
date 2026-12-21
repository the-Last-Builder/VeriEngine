//! [`veriengine_verify::LogitsRunner`] adapters over single-GPU [`GpuModelRunner`] and multi-GPU
//! [`ClusterRunner`], plus intermediate call tensor dump metadata.

use serde::{Deserialize, Serialize};
use veriengine_cuda::{CacheSession, CacheSessionConfig};
use veriengine_pool::Lease;
use veriengine_runtime::{
    ClusterLease, ClusterRunner, GpuModelRunner, cluster_plan_window_end, map_pool_err,
};
use veriengine_step::Diagnostic;
use veriengine_verify::{
    GeneratedTrajectory, LogitsRunner, RecordSampling, TeacherForceItem, TeacherForceResult,
    TeacherForceStep, TopKStep, log_softmax_teacher_force, log_softmax_top_k, sample_from_logits,
};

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

/// Private abstraction unifying single-GPU (`GpuModelRunner` + ephemeral `CacheSession`) and
/// multi-GPU (`ClusterRunner`) offline verification windows with guaranteed lease cleanup.
trait LogitsBatchDriver {
    type Lease;

    fn eos_token_ids(&self) -> &[u32];

    fn plan_window_end(
        &mut self,
        cursor: usize,
        req_lens: &[usize],
        batch_size: usize,
    ) -> Result<usize, Diagnostic>;

    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, Diagnostic>;

    fn ingest_window_packed(
        &mut self,
        leases: &mut [Self::Lease],
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic>;

    fn ingest_single_prompt(
        &mut self,
        lease: &mut Self::Lease,
        prompt: &[u32],
    ) -> Result<(), Diagnostic>;

    fn exec_single_token_step(
        &mut self,
        leases: &[&Self::Lease],
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<Vec<f32>>, Diagnostic>;

    fn advance_lease(&mut self, lease: &mut Self::Lease, tokens: &[u32]) -> Result<(), Diagnostic>;

    fn release_leases(&mut self, leases: Vec<Self::Lease>) -> Result<(), Diagnostic>;
}

fn with_window_leases<D, T, F>(
    driver: &mut D,
    capacities: &[usize],
    body: F,
) -> Result<T, Diagnostic>
where
    D: LogitsBatchDriver,
    F: FnOnce(&mut D, &mut [D::Lease]) -> Result<T, Diagnostic>,
{
    let mut leases = Vec::with_capacity(capacities.len());
    for &cap in capacities {
        match driver.lease_cold(cap) {
            Ok(lease) => leases.push(lease),
            Err(err) => {
                let _ = driver.release_leases(leases);
                return Err(err);
            }
        }
    }
    let res = body(driver, &mut leases);
    let release_res = driver.release_leases(leases);
    let val = res?;
    release_res?;
    Ok(val)
}

fn run_generate_batch<D: LogitsBatchDriver>(
    driver: &mut D,
    prompts: &[&[u32]],
    max_output_tokens: &[usize],
    sampling: &RecordSampling,
    batch_size: usize,
    top_k: usize,
) -> Result<Vec<GeneratedTrajectory>, Diagnostic> {
    if prompts.len() != max_output_tokens.len() {
        return Err(Diagnostic::caller_api(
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
    let eos: Vec<u32> = driver.eos_token_ids().to_vec();
    let mut results = Vec::with_capacity(prompts.len());
    let mut cursor = 0usize;

    while cursor < prompts.len() {
        let win_end = driver.plan_window_end(cursor, &req_lens, batch_size)?;
        let win_len = win_end - cursor;
        let win_prompts = &prompts[cursor..win_end];
        let win_caps = &req_lens[cursor..win_end];

        let win_out = with_window_leases(driver, win_caps, |drv, leases| {
            let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); win_len];
            let mut steps_vec: Vec<Vec<TopKStep>> = vec![Vec::new(); win_len];
            let mut done = vec![false; win_len];
            let mut next_tok = vec![0u32; win_len];
            let mut next_pos = vec![0u32; win_len];

            let first_rows = drv.ingest_window_packed(leases, win_prompts, batch_size)?;
            for (local, logits0) in first_rows.into_iter().enumerate() {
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
                let active_leases: Vec<&D::Lease> = active.iter().map(|&i| &leases[i]).collect();
                let active_toks: Vec<u32> = active.iter().map(|&i| next_tok[i]).collect();
                let active_pos: Vec<u32> = active.iter().map(|&i| next_pos[i]).collect();
                let logits_rows =
                    drv.exec_single_token_step(&active_leases, &active_toks, &active_pos)?;

                for (row_idx, &local) in active.iter().enumerate() {
                    let global = cursor + local;
                    let fed_tok = next_tok[local];
                    drv.advance_lease(&mut leases[local], &[fed_tok])?;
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

            let mut trajs = Vec::with_capacity(win_len);
            for local in 0..win_len {
                trajs.push(GeneratedTrajectory {
                    output_tokens: std::mem::take(&mut outputs[local]),
                    steps: std::mem::take(&mut steps_vec[local]),
                });
            }
            Ok(trajs)
        })?;
        results.extend(win_out);
        cursor = win_end;
    }
    Ok(results)
}

fn run_teacher_force_batch<D: LogitsBatchDriver>(
    driver: &mut D,
    items: &[TeacherForceItem<'_>],
    batch_size: usize,
    top_k: usize,
) -> Result<Vec<TeacherForceResult>, Diagnostic> {
    let req_lens: Vec<usize> = items
        .iter()
        .map(|it| it.prompt.len().saturating_add(it.output.len()))
        .collect();
    let mut results = Vec::with_capacity(items.len());
    let mut cursor = 0usize;

    while cursor < items.len() {
        let win_end = driver.plan_window_end(cursor, &req_lens, batch_size)?;
        let win_len = win_end - cursor;
        let win_caps = &req_lens[cursor..win_end];
        let win_prompts: Vec<&[u32]> = items[cursor..win_end].iter().map(|it| it.prompt).collect();

        let win_out = with_window_leases(driver, win_caps, |drv, leases| {
            let mut steps_vec: Vec<Vec<TeacherForceStep>> = vec![Vec::new(); win_len];
            let first_rows = drv.ingest_window_packed(leases, &win_prompts, batch_size)?;
            for (local, logits0) in first_rows.into_iter().enumerate() {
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
                let active_leases: Vec<&D::Lease> = active.iter().map(|&i| &leases[i]).collect();
                let active_toks: Vec<u32> = active
                    .iter()
                    .map(|&i| items[cursor + i].output[step_idx - 1])
                    .collect();
                let active_pos: Vec<u32> = active
                    .iter()
                    .map(|&i| (items[cursor + i].prompt.len() + step_idx - 1) as u32)
                    .collect();
                let logits_rows =
                    drv.exec_single_token_step(&active_leases, &active_toks, &active_pos)?;

                for (row_idx, &local) in active.iter().enumerate() {
                    let global = cursor + local;
                    let fed_tok = items[global].output[step_idx - 1];
                    drv.advance_lease(&mut leases[local], &[fed_tok])?;
                    steps_vec[local].push(log_softmax_teacher_force(
                        &logits_rows[row_idx],
                        &items[global].reference_top_ids[step_idx],
                        top_k,
                    )?);
                }
            }

            Ok(steps_vec
                .into_iter()
                .map(|steps| TeacherForceResult { steps })
                .collect::<Vec<_>>())
        })?;
        results.extend(win_out);
        cursor = win_end;
    }
    Ok(results)
}

fn run_eval_raw_logits_batch<D: LogitsBatchDriver>(
    driver: &mut D,
    prompts: &[&[u32]],
    batch_size: usize,
) -> Result<Vec<Vec<f32>>, Diagnostic> {
    let req_lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let mut out = Vec::with_capacity(prompts.len());
    let mut cursor = 0usize;

    while cursor < prompts.len() {
        let win_end = driver.plan_window_end(cursor, &req_lens, batch_size)?;
        let win_prompts = &prompts[cursor..win_end];
        let win_caps = &req_lens[cursor..win_end];
        let rows = with_window_leases(driver, win_caps, |drv, leases| {
            drv.ingest_window_packed(leases, win_prompts, batch_size)
        })?;
        out.extend(rows);
        cursor = win_end;
    }
    Ok(out)
}

fn run_eval_step_raw_logits_batch<D: LogitsBatchDriver>(
    driver: &mut D,
    items: &[(&[u32], u32)],
    batch_size: usize,
) -> Result<Vec<Vec<f32>>, Diagnostic> {
    let req_lens: Vec<usize> = items
        .iter()
        .map(|(p, _)| p.len().saturating_add(1))
        .collect();
    let mut out = Vec::with_capacity(items.len());
    let mut cursor = 0usize;

    while cursor < items.len() {
        let win_end = driver.plan_window_end(cursor, &req_lens, batch_size)?;
        let win_items = &items[cursor..win_end];
        let win_caps = &req_lens[cursor..win_end];
        let rows = with_window_leases(driver, win_caps, |drv, leases| {
            let mut step_toks = Vec::with_capacity(win_items.len());
            let mut step_pos = Vec::with_capacity(win_items.len());
            for (local, &(prefix, tok)) in win_items.iter().enumerate() {
                // Isolate single-token step invariance by populating each prefix at bs=1.
                drv.ingest_single_prompt(&mut leases[local], prefix)?;
                step_toks.push(tok);
                step_pos.push(prefix.len() as u32);
            }
            let lease_refs: Vec<&D::Lease> = leases.iter().collect();
            drv.exec_single_token_step(&lease_refs, &step_toks, &step_pos)
        })?;
        out.extend(rows);
        cursor = win_end;
    }
    Ok(out)
}

struct SingleGpuBatchDriver<'r, 'b> {
    runner: &'r mut GpuModelRunner<'b>,
    session: CacheSession,
}

impl<'r, 'b> SingleGpuBatchDriver<'r, 'b> {
    fn open(runner: &'r mut GpuModelRunner<'b>) -> Result<Self, Diagnostic> {
        let session = CacheSession::open(
            runner.cuda_engine().state_pools_arc(),
            CacheSessionConfig::ephemeral(),
        )?;
        Ok(Self { runner, session })
    }

    fn shutdown(self) -> Result<(), Diagnostic> {
        self.session.shutdown()
    }
}

impl LogitsBatchDriver for SingleGpuBatchDriver<'_, '_> {
    type Lease = Lease;

    fn eos_token_ids(&self) -> &[u32] {
        &self.runner.bundle().eos_token_ids
    }

    fn plan_window_end(
        &mut self,
        cursor: usize,
        req_lens: &[usize],
        batch_size: usize,
    ) -> Result<usize, Diagnostic> {
        self.runner
            .plan_window_end(self.session.cache(), cursor, req_lens, batch_size)
    }

    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, Diagnostic> {
        let (lease, plan) = self
            .runner
            .pool()
            .lease(self.session.cache_mut(), capacity_tokens)
            .map_err(map_pool_err)?;
        self.runner.cuda_engine().apply_copy_plan_async(&plan)?;
        Ok(lease)
    }

    fn ingest_window_packed(
        &mut self,
        leases: &mut [Self::Lease],
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        self.runner
            .prefill_window_packed(leases, prompts, batch_size)
    }

    fn ingest_single_prompt(
        &mut self,
        lease: &mut Self::Lease,
        prompt: &[u32],
    ) -> Result<(), Diagnostic> {
        let _ = self.runner.ingest_prompt_chunks(lease, prompt, 0)?;
        Ok(())
    }

    fn exec_single_token_step(
        &mut self,
        leases: &[&Self::Lease],
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        let batch = self
            .runner
            .build_single_token_batch(leases, tokens, positions);
        self.runner.exec_batch_logits(&batch)
    }

    fn advance_lease(&mut self, lease: &mut Self::Lease, tokens: &[u32]) -> Result<(), Diagnostic> {
        lease.advance_filled_tokens(tokens).map_err(map_pool_err)
    }

    fn release_leases(&mut self, leases: Vec<Self::Lease>) -> Result<(), Diagnostic> {
        drop(leases);
        let _ = self
            .runner
            .pool()
            .poll(self.session.cache_mut())
            .map_err(map_pool_err)?;
        Ok(())
    }
}

/// Thin offline verification adapter implementing [`LogitsRunner`] over a borrowed
/// [`GpuModelRunner`], keeping `veriengine-runtime` strictly free of `veriengine-verify` dependencies.
#[must_use]
pub struct GpuLogitsRunner<'r, 'b> {
    runner: &'r mut GpuModelRunner<'b>,
}

impl<'r, 'b> GpuLogitsRunner<'r, 'b> {
    /// Wraps `runner` for `e2e-logits` recording, evaluation, or batch-invariance replay.
    pub fn new(runner: &'r mut GpuModelRunner<'b>) -> Self {
        Self { runner }
    }

    fn with_driver<T, F>(&mut self, body: F) -> Result<T, Diagnostic>
    where
        F: FnOnce(&mut SingleGpuBatchDriver<'_, 'b>) -> Result<T, Diagnostic>,
    {
        let mut drv = SingleGpuBatchDriver::open(self.runner)?;
        let res = body(&mut drv);
        let shut = drv.shutdown();
        let val = res?;
        shut?;
        Ok(val)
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
    ) -> Result<Vec<GeneratedTrajectory>, Diagnostic> {
        self.with_driver(|drv| {
            run_generate_batch(drv, prompts, max_output_tokens, sampling, batch_size, top_k)
        })
    }

    fn teacher_force_batch(
        &mut self,
        items: &[TeacherForceItem<'_>],
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<TeacherForceResult>, Diagnostic> {
        self.with_driver(|drv| run_teacher_force_batch(drv, items, batch_size, top_k))
    }

    fn eval_raw_logits_batch(
        &mut self,
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        self.with_driver(|drv| run_eval_raw_logits_batch(drv, prompts, batch_size))
    }

    fn eval_step_raw_logits_batch(
        &mut self,
        items: &[(&[u32], u32)],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        self.with_driver(|drv| run_eval_step_raw_logits_batch(drv, items, batch_size))
    }
}

/// Offline verification adapter implementing [`LogitsRunner`] over a multi-GPU [`ClusterRunner`]
/// driving `W` isolated 1-GPU worker OS processes.
#[must_use]
pub struct ClusterLogitsRunner<'r, 'b> {
    cluster: &'r mut ClusterRunner<'b>,
}

impl<'r, 'b> ClusterLogitsRunner<'r, 'b> {
    /// Wraps `cluster` for distributed `.logits` recording, evaluation, or batch-invariance checks.
    pub fn new(cluster: &'r mut ClusterRunner<'b>) -> Self {
        Self { cluster }
    }
}

impl LogitsBatchDriver for ClusterLogitsRunner<'_, '_> {
    type Lease = ClusterLease;

    fn eos_token_ids(&self) -> &[u32] {
        &self.cluster.bundle().eos_token_ids
    }

    fn plan_window_end(
        &mut self,
        cursor: usize,
        req_lens: &[usize],
        batch_size: usize,
    ) -> Result<usize, Diagnostic> {
        cluster_plan_window_end(self.cluster, cursor, req_lens, batch_size)
    }

    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, Diagnostic> {
        self.cluster.lease_cold(capacity_tokens)
    }

    fn ingest_window_packed(
        &mut self,
        leases: &mut [Self::Lease],
        prompts: &[&[u32]],
        _batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        let n = prompts.len();
        let max_toks = self.cluster.bundle().max_batch_tokens.max(1);
        let mut cursors = vec![0usize; n];
        let mut final_rows: Vec<Option<Vec<f32>>> = vec![None; n];
        loop {
            let mut active = Vec::new();
            let mut rem_budget = max_toks;
            for i in 0..n {
                if cursors[i] < prompts[i].len() && rem_budget > 0 {
                    let take = (prompts[i].len() - cursors[i]).min(rem_budget);
                    active.push((i, cursors[i], take));
                    rem_budget -= take;
                }
            }
            if active.is_empty() {
                break;
            }
            let lease_refs: Vec<&ClusterLease> =
                active.iter().map(|&(i, _, _)| &leases[i]).collect();
            let chunks: Vec<(&[u32], usize)> = active
                .iter()
                .map(|&(i, start, len)| (&prompts[i][start..start + len], start))
                .collect();
            let rows = self
                .cluster
                .exec_multi_prompt_logits(&lease_refs, &chunks)?;
            for ((i, start, len), row) in active.into_iter().zip(rows) {
                self.cluster
                    .advance_lease(&mut leases[i], &prompts[i][start..start + len])?;
                cursors[i] = start + len;
                if cursors[i] == prompts[i].len() {
                    final_rows[i] = Some(row);
                }
            }
        }
        final_rows
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    Diagnostic::cuda_driver(
                        "ClusterLogitsRunner::ingest_window_packed",
                        "populated logits row for every prompt",
                        "None",
                        "missing logits row after distributed prompt ingestion",
                    )
                })
            })
            .collect()
    }

    fn ingest_single_prompt(
        &mut self,
        lease: &mut Self::Lease,
        prompt: &[u32],
    ) -> Result<(), Diagnostic> {
        let max_toks = self.cluster.bundle().max_batch_tokens.max(1);
        let mut pos = 0usize;
        while pos < prompt.len() {
            let take = (prompt.len() - pos).min(max_toks);
            let chunk = &prompt[pos..pos + take];
            let _ = self
                .cluster
                .exec_multi_prompt_logits(&[&*lease], &[(chunk, pos)])?;
            self.cluster.advance_lease(lease, chunk)?;
            pos += take;
        }
        Ok(())
    }

    fn exec_single_token_step(
        &mut self,
        leases: &[&Self::Lease],
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        let tok_slices: Vec<[u32; 1]> = tokens.iter().map(|&t| [t]).collect();
        let chunks: Vec<(&[u32], usize)> = tok_slices
            .iter()
            .zip(positions.iter())
            .map(|(s, &p)| (s.as_slice(), p as usize))
            .collect();
        self.cluster.exec_multi_prompt_logits(leases, &chunks)
    }

    fn advance_lease(&mut self, lease: &mut Self::Lease, tokens: &[u32]) -> Result<(), Diagnostic> {
        self.cluster.advance_lease(lease, tokens)
    }

    fn release_leases(&mut self, leases: Vec<Self::Lease>) -> Result<(), Diagnostic> {
        let mut first_err: Option<Diagnostic> = None;
        for lease in leases {
            if let Err(err) = self.cluster.release_lease(lease)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl LogitsRunner for ClusterLogitsRunner<'_, '_> {
    fn manifest_sha256(&self) -> &str {
        self.cluster.manifest_sha256()
    }

    fn vocab_size(&self) -> usize {
        self.cluster.bundle().vocab_size
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.cluster.bundle().eos_token_ids
    }

    fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        max_output_tokens: &[usize],
        sampling: &RecordSampling,
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<GeneratedTrajectory>, Diagnostic> {
        run_generate_batch(
            self,
            prompts,
            max_output_tokens,
            sampling,
            batch_size,
            top_k,
        )
    }

    fn teacher_force_batch(
        &mut self,
        items: &[TeacherForceItem<'_>],
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<TeacherForceResult>, Diagnostic> {
        run_teacher_force_batch(self, items, batch_size, top_k)
    }

    fn eval_raw_logits_batch(
        &mut self,
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        run_eval_raw_logits_batch(self, prompts, batch_size)
    }

    fn eval_step_raw_logits_batch(
        &mut self,
        items: &[(&[u32], u32)],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        run_eval_step_raw_logits_batch(self, items, batch_size)
    }
}
