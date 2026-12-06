use std::fs;

use crate::corpus::{CorpusTier, load_builtin_corpus};
use crate::parquet_io::{read_baseline_parquet, write_baseline_parquet};
use crate::report::Verdict;
use crate::runner::{
    GeneratedTrajectory, LogitsRunner, TeacherForceItem, TeacherForceResult,
    log_softmax_teacher_force, log_softmax_top_k, sample_from_logits,
};

use super::*;

struct FakeLogitsRunner {
    manifest: String,
    vocab_size: usize,
    eos: Vec<u32>,
    /// Perturbation added proportional to `batch_size` (simulates natural BF16 reduction jitter).
    batch_jitter: f32,
    /// Systematic candidate bug magnitude added to logits.
    bug_bias: f32,
    /// Inject NaN on a specific token if true.
    inject_nan: bool,
}

impl FakeLogitsRunner {
    fn logits_for(&self, seq: &[u32], batch_size: usize) -> Vec<f32> {
        let mut h = 0x517cc1b727220a95u64;
        for &tok in seq {
            h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(tok);
        }
        let mut out = Vec::with_capacity(self.vocab_size);
        for v in 0..self.vocab_size {
            let x = h.wrapping_add((v as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            let mixed = (x ^ (x >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let base = (((mixed >> 40) as f32) / ((1u32 << 24) as f32)) * 8.0 - 4.0;
            let jitter = if batch_size > 1 {
                self.batch_jitter * ((((v % 7) as f32) - 3.0) / 3.0)
            } else {
                0.0
            };
            let bug = if v == ((h as usize + 3) % self.vocab_size) {
                self.bug_bias
            } else {
                0.0
            };
            out.push(base + jitter + bug);
        }
        if self.inject_nan {
            out[0] = f32::NAN;
        }
        out
    }
}

impl LogitsRunner for FakeLogitsRunner {
    fn manifest_sha256(&self) -> &str {
        &self.manifest
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        max_output_tokens: &[usize],
        sampling: &RecordSampling,
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
        let mut out = Vec::with_capacity(prompts.len());
        for (idx, (&prompt, &max_out)) in prompts.iter().zip(max_output_tokens.iter()).enumerate() {
            let mut seq = prompt.to_vec();
            let mut output_tokens = Vec::with_capacity(max_out);
            let mut steps = Vec::with_capacity(max_out);
            for s in 0..max_out {
                let logits = self.logits_for(&seq, batch_size);
                let top = log_softmax_top_k(&logits, top_k)?;
                let tok = sample_from_logits(
                    &logits,
                    sampling.temperature,
                    sampling.seed,
                    ((idx as u64) << 32) | (s as u64),
                )?;
                steps.push(top);
                output_tokens.push(tok);
                seq.push(tok);
                if self.eos.contains(&tok) {
                    break;
                }
            }
            out.push(GeneratedTrajectory {
                output_tokens,
                steps,
            });
        }
        Ok(out)
    }

    fn teacher_force_batch(
        &mut self,
        items: &[TeacherForceItem<'_>],
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<TeacherForceResult>, VerifyError> {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let mut seq = item.prompt.to_vec();
            let mut steps = Vec::with_capacity(item.output.len());
            for (s, &tok) in item.output.iter().enumerate() {
                let logits = self.logits_for(&seq, batch_size);
                steps.push(log_softmax_teacher_force(
                    &logits,
                    &item.reference_top_ids[s],
                    top_k,
                )?);
                seq.push(tok);
            }
            out.push(TeacherForceResult { steps });
        }
        Ok(out)
    }

    fn eval_raw_logits_batch(
        &mut self,
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        Ok(prompts
            .iter()
            .map(|p| self.logits_for(p, batch_size))
            .collect())
    }

    fn eval_step_raw_logits_batch(
        &mut self,
        items: &[(&[u32], u32)],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        Ok(items
            .iter()
            .map(|&(prefix, tok)| {
                let mut seq = prefix.to_vec();
                seq.push(tok);
                self.logits_for(&seq, batch_size)
            })
            .collect())
    }
}

#[test]
fn record_parquet_roundtrip_and_self_calibrated_pass_fail_and_batch_invariant() {
    let corpus = load_builtin_corpus(CorpusTier::Smoke).unwrap();
    let prompts: Vec<Vec<u32>> = corpus
        .entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let len = 8 + (i * 19) % 300;
            (0..len)
                .map(|j| ((i * 31 + j * 13 + e.id.len()) % 64) as u32)
                .collect()
        })
        .collect();

    let mut ref_side = FakeLogitsRunner {
        manifest: std::iter::repeat_n('a', 64).collect(),
        vocab_size: 64,
        eos: vec![63],
        batch_jitter: 0.02,
        bug_bias: 0.0,
        inject_nan: false,
    };

    let rec = record_baseline(
        &mut ref_side,
        &corpus,
        &prompts,
        &RecordConfig {
            top_k: 20,
            sampling: RecordSampling {
                temperature: 0.0,
                seed: 7,
                record_batch_size: 4,
                noise_batch_size: 1,
            },
            max_output_tokens_override: Some(12),
        },
    )
    .unwrap();
    assert!(
        rec.noise_mean > 0.0,
        "self-calibrated noise must be non-zero"
    );

    // Parquet roundtrip + pinned SHA-256 verification.
    let tmp = std::env::temp_dir().join(format!("makos-verify-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let pq_path = tmp.join("ref.parquet");
    let file_sha = write_baseline_parquet(&pq_path, &rec.baseline).unwrap();
    let (loaded, loaded_sha) = read_baseline_parquet(&pq_path, Some(&file_sha)).unwrap();
    assert_eq!(loaded_sha, file_sha);
    assert_eq!(loaded.rows.len(), 16);
    assert_eq!(loaded.meta.corpus_sha256, corpus.sha256);

    // Corrupted expected sha must fail cleanly.
    let bad_sha = format!(
        "{}{}",
        if file_sha.starts_with('a') { "b" } else { "a" },
        &file_sha[1..]
    );
    assert!(read_baseline_parquet(&pq_path, Some(&bad_sha)).is_err());

    // 1. Equivalent candidate (same rounding jitter band) -> PASS!
    let mut good_cand = FakeLogitsRunner {
        manifest: std::iter::repeat_n('b', 64).collect(),
        vocab_size: 64,
        eos: vec![63],
        batch_jitter: 0.015,
        bug_bias: 0.0,
        inject_nan: false,
    };
    let pass_rep = evaluate_e2e_logits(
        &mut good_cand,
        &loaded,
        &E2eEvalConfig {
            batch_size: 1,
            kl_budget: None,
        },
    )
    .unwrap();
    assert_eq!(pass_rep.verdict, Verdict::Pass);
    assert!(!pass_rep.by_context_depth.is_empty());
    assert!(!pass_rep.by_step_index.is_empty());

    // 2. Tampered candidate (injected bias) -> FAIL with non-zero flip regret!
    let mut bad_cand = FakeLogitsRunner {
        manifest: std::iter::repeat_n('c', 64).collect(),
        vocab_size: 64,
        eos: vec![63],
        batch_jitter: 0.02,
        bug_bias: 6.0,
        inject_nan: false,
    };
    let fail_rep = evaluate_e2e_logits(&mut bad_cand, &loaded, &E2eEvalConfig::default()).unwrap();
    assert_eq!(fail_rep.verdict, Verdict::Fail);
    assert!(fail_rep.mean_kl > fail_rep.threshold_kl);
    assert!(fail_rep.flip_regret.total_flips > 0);
    assert!(fail_rep.flip_regret.max_regret_nats > 0.5);

    // 3. Explicit cross-precision --kl budget passes when mean_kl <= budget.
    let budgeted = evaluate_e2e_logits(
        &mut bad_cand,
        &loaded,
        &E2eEvalConfig {
            batch_size: 4,
            kl_budget: Some(fail_rep.mean_kl + 0.1),
        },
    )
    .unwrap();
    assert_eq!(budgeted.verdict, Verdict::Pass);

    // 4. NaN candidate -> immediate FAIL.
    let mut nan_cand = FakeLogitsRunner {
        manifest: std::iter::repeat_n('d', 64).collect(),
        vocab_size: 64,
        eos: vec![63],
        batch_jitter: 0.0,
        bug_bias: 0.0,
        inject_nan: true,
    };
    let nan_rep = evaluate_e2e_logits(&mut nan_cand, &loaded, &E2eEvalConfig::default()).unwrap();
    assert_eq!(nan_rep.verdict, Verdict::Fail);
    assert!(nan_rep.non_finite_steps > 0);

    // 5. Strict batch_invariant gate fails on jittered side, passes on zero-jitter side.
    let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let bi_fail = evaluate_batch_invariant(
        &mut ref_side,
        &prompt_refs,
        &BatchInvariantConfig::default(),
    )
    .unwrap();
    assert_eq!(bi_fail.verdict, Verdict::Fail);
    assert!(bi_fail.mismatch_elements_mixed > 0);

    let mut det_side = FakeLogitsRunner {
        manifest: std::iter::repeat_n('e', 64).collect(),
        vocab_size: 64,
        eos: vec![63],
        batch_jitter: 0.0,
        bug_bias: 0.0,
        inject_nan: false,
    };
    let bi_pass = evaluate_batch_invariant(
        &mut det_side,
        &prompt_refs,
        &BatchInvariantConfig::default(),
    )
    .unwrap();
    assert_eq!(bi_pass.verdict, Verdict::Pass);
    assert_eq!(bi_pass.mismatch_elements_mixed, 0);
    assert_eq!(bi_pass.mismatch_elements_reversed, 0);
    assert_eq!(bi_pass.step_mismatch_elements_mixed, 0);
    assert_eq!(bi_pass.step_mismatch_elements_reversed, 0);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn identical_logits_yield_exact_zero_kl_and_localized_outlier_always_fails() {
    // 1. Identical top-k logits must yield exact 0.0 KL even when top_k == vocab_size
    //    or when tail mass is present.
    let logits: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37).sin() * 4.0).collect();
    for &k in &[10usize, 20, 64] {
        let base = log_softmax_top_k(&logits, k).unwrap();
        let cand = log_softmax_teacher_force(&logits, &base.top_ids, k).unwrap();
        let (kl, flip) = compute_step_kl_and_regret(&base, &cand).unwrap();
        assert_eq!(kl, 0.0, "identical logits must yield exact 0.0 KL (k={k})");
        assert!(flip.is_none());
    }

    // 2. Adversarial localized corruption: corrupt 1 of 16 conversations (and 6 of 16)
    //    with massive KL -> must NEVER inflate threshold to pass!
    let corpus = load_builtin_corpus(CorpusTier::Smoke).unwrap();
    let prompts: Vec<Vec<u32>> = corpus
        .entries
        .iter()
        .enumerate()
        .map(|(i, _)| vec![(i % 32) as u32, ((i * 7 + 3) % 32) as u32])
        .collect();
    let mut ref_side = FakeLogitsRunner {
        manifest: std::iter::repeat_n('a', 64).collect(),
        vocab_size: 64,
        eos: vec![63],
        batch_jitter: 0.01,
        bug_bias: 0.0,
        inject_nan: false,
    };
    let rec = record_baseline(
        &mut ref_side,
        &corpus,
        &prompts,
        &RecordConfig {
            top_k: 20,
            sampling: RecordSampling {
                temperature: 0.0,
                seed: 1,
                record_batch_size: 4,
                noise_batch_size: 1,
            },
            max_output_tokens_override: Some(8),
        },
    )
    .unwrap();

    struct LocalizedBugSide {
        inner: FakeLogitsRunner,
        corrupt_first_n: usize,
    }
    impl LogitsRunner for LocalizedBugSide {
        fn manifest_sha256(&self) -> &str {
            self.inner.manifest_sha256()
        }
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn eos_token_ids(&self) -> &[u32] {
            self.inner.eos_token_ids()
        }
        fn generate_batch(
            &mut self,
            prompts: &[&[u32]],
            max_output_tokens: &[usize],
            sampling: &RecordSampling,
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
            self.inner
                .generate_batch(prompts, max_output_tokens, sampling, batch_size, top_k)
        }
        fn teacher_force_batch(
            &mut self,
            items: &[TeacherForceItem<'_>],
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<TeacherForceResult>, VerifyError> {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let mut seq = item.prompt.to_vec();
                let mut steps = Vec::with_capacity(item.output.len());
                for (s, &tok) in item.output.iter().enumerate() {
                    let mut logits = self.inner.logits_for(&seq, batch_size);
                    if idx < self.corrupt_first_n {
                        logits.reverse();
                        logits[0] += 12.0;
                    }
                    steps.push(log_softmax_teacher_force(
                        &logits,
                        &item.reference_top_ids[s],
                        top_k,
                    )?);
                    seq.push(tok);
                }
                out.push(TeacherForceResult { steps });
            }
            Ok(out)
        }
        fn eval_raw_logits_batch(
            &mut self,
            prompts: &[&[u32]],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            self.inner.eval_raw_logits_batch(prompts, batch_size)
        }
        fn eval_step_raw_logits_batch(
            &mut self,
            items: &[(&[u32], u32)],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            self.inner.eval_step_raw_logits_batch(items, batch_size)
        }
    }

    for &corrupt_n in &[1usize, 6] {
        let mut buggy = LocalizedBugSide {
            inner: FakeLogitsRunner {
                manifest: std::iter::repeat_n('f', 64).collect(),
                vocab_size: 64,
                eos: vec![63],
                batch_jitter: 0.0,
                bug_bias: 0.0,
                inject_nan: false,
            },
            corrupt_first_n: corrupt_n,
        };
        let rep =
            evaluate_e2e_logits(&mut buggy, &rec.baseline, &E2eEvalConfig::default()).unwrap();
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "corrupting {corrupt_n}/16 conversations must FAIL (mean_kl={}, threshold={})",
            rep.mean_kl,
            rep.threshold_kl
        );
        assert!(rep.candidate_se > rep.combined_se);
    }

    // 3. Baseline::validate collects all errors in one pass (including duplicate ids & order).
    let mut bad = rec.baseline.clone();
    bad.rows[0].top_ids[0][1] = bad.rows[0].top_ids[0][0]; // duplicate id
    bad.rows[0].top_logprobs[0][1] = bad.rows[0].top_logprobs[0][0] + 0.5; // non-descending
    bad.rows[1].source.clear(); // empty source
    let err = bad.validate().unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("duplicate token id"), "{msg}");
    assert!(msg.contains("not sorted descending"), "{msg}");
    assert!(msg.contains("must not be empty"), "{msg}");

    // 4. Non-finite aligned_logprobs with non_finite_count == 0 must still fail cleanly.
    struct SilentNanSide(FakeLogitsRunner);
    impl LogitsRunner for SilentNanSide {
        fn manifest_sha256(&self) -> &str {
            self.0.manifest_sha256()
        }
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn eos_token_ids(&self) -> &[u32] {
            self.0.eos_token_ids()
        }
        fn generate_batch(
            &mut self,
            prompts: &[&[u32]],
            max_output_tokens: &[usize],
            sampling: &RecordSampling,
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
            self.0
                .generate_batch(prompts, max_output_tokens, sampling, batch_size, top_k)
        }
        fn teacher_force_batch(
            &mut self,
            items: &[TeacherForceItem<'_>],
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<TeacherForceResult>, VerifyError> {
            let mut res = self.0.teacher_force_batch(items, batch_size, top_k)?;
            res[0].steps[0].aligned_logprobs[0] = f32::NAN;
            Ok(res)
        }
        fn eval_raw_logits_batch(
            &mut self,
            prompts: &[&[u32]],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            self.0.eval_raw_logits_batch(prompts, batch_size)
        }
        fn eval_step_raw_logits_batch(
            &mut self,
            items: &[(&[u32], u32)],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            self.0.eval_step_raw_logits_batch(items, batch_size)
        }
    }
    let mut silent_nan = SilentNanSide(FakeLogitsRunner {
        manifest: std::iter::repeat_n('9', 64).collect(),
        vocab_size: 64,
        eos: vec![63],
        batch_jitter: 0.0,
        bug_bias: 0.0,
        inject_nan: false,
    });
    let nan_eval =
        evaluate_e2e_logits(&mut silent_nan, &rec.baseline, &E2eEvalConfig::default()).unwrap();
    assert_eq!(nan_eval.verdict, Verdict::Fail);
    assert_eq!(nan_eval.non_finite_steps, 1);

    // 5. evaluate_batch_invariant interleaves short+long prompts and catches single-token step drift.
    struct StepDriftAndOrderSide {
        inner: FakeLogitsRunner,
        seen_mixed_lens: Vec<usize>,
    }
    impl LogitsRunner for StepDriftAndOrderSide {
        fn manifest_sha256(&self) -> &str {
            self.inner.manifest_sha256()
        }
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn eos_token_ids(&self) -> &[u32] {
            self.inner.eos_token_ids()
        }
        fn generate_batch(
            &mut self,
            prompts: &[&[u32]],
            max_output_tokens: &[usize],
            sampling: &RecordSampling,
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
            self.inner
                .generate_batch(prompts, max_output_tokens, sampling, batch_size, top_k)
        }
        fn teacher_force_batch(
            &mut self,
            items: &[TeacherForceItem<'_>],
            batch_size: usize,
            top_k: usize,
        ) -> Result<Vec<TeacherForceResult>, VerifyError> {
            self.inner.teacher_force_batch(items, batch_size, top_k)
        }
        fn eval_raw_logits_batch(
            &mut self,
            prompts: &[&[u32]],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            if batch_size > 1 && self.seen_mixed_lens.is_empty() {
                self.seen_mixed_lens = prompts.iter().map(|p| p.len()).collect();
            }
            self.inner.eval_raw_logits_batch(prompts, 1)
        }
        fn eval_step_raw_logits_batch(
            &mut self,
            items: &[(&[u32], u32)],
            batch_size: usize,
        ) -> Result<Vec<Vec<f32>>, VerifyError> {
            let mut rows = self.inner.eval_step_raw_logits_batch(items, 1)?;
            if batch_size > 1 {
                rows[0][0] += 0.25;
            }
            Ok(rows)
        }
    }
    let varied: Vec<Vec<u32>> = [2usize, 4, 8, 12, 20, 40, 80, 160]
        .iter()
        .map(|&n| (0..n as u32).map(|x| x % 32).collect())
        .collect();
    let varied_refs: Vec<&[u32]> = varied.iter().map(Vec::as_slice).collect();
    let mut step_drift = StepDriftAndOrderSide {
        inner: FakeLogitsRunner {
            manifest: std::iter::repeat_n('8', 64).collect(),
            vocab_size: 64,
            eos: vec![63],
            batch_jitter: 0.0,
            bug_bias: 0.0,
            inject_nan: false,
        },
        seen_mixed_lens: Vec::new(),
    };
    let step_rep = evaluate_batch_invariant(
        &mut step_drift,
        &varied_refs,
        &BatchInvariantConfig {
            max_prompts: 8,
            mixed_batch_size: 4,
        },
    )
    .unwrap();
    // First mixed batch window [0..4] must contain both shortest (2) and longest (160).
    assert_eq!(step_drift.seen_mixed_lens[0], 2);
    assert_eq!(step_drift.seen_mixed_lens[1], 160);
    // Prompt step passed, but single-token step drift caused overall FAIL!
    assert_eq!(step_rep.mismatch_elements_mixed, 0);
    assert_eq!(step_rep.mismatch_elements_reversed, 0);
    assert!(step_rep.step_mismatch_elements_mixed > 0);
    assert_eq!(step_rep.verdict, Verdict::Fail);
}
