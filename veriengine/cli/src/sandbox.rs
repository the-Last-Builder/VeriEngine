//! Lightweight subprocess sandbox isolating untrusted or newly authored kernel candidates from
//! the parent GPU context.
//!
//! Spawns a disposable child worker process (`sandbox-worker`) that loads a minimal standalone
//! single-op probe [`StepGraph`] with [`veriengine_cuda::EmptyTensors`] (zero model-weight disk I/O),
//! runs ELF/ABI/SASS checks, exercises boundary shapes, and checks outputs for `NaN`/`Inf`.
//! Hardware traps, illegal memory accesses, crashes (`SIGSEGV`/`SIGABRT`), and infinite-loop
//! hangs are contained inside the child process and terminated via `SIGKILL` on timeout without
//! poisoning the parent process's CUDA context.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use veriengine_contract::{InputRole, ServingBindings};
use veriengine_cuda::{
    CudaContext, EmptyTensors, Engine, EngineConfig, RankAssignment, StatePoolCapacity,
};
use veriengine_opt::OpCandidate;
use veriengine_step::{DType, Diagnostic, StepGraph, graph_ir};
use veriengine_verify::{
    SandboxOutcome, SandboxReport, boundary_var_assignments, build_isolated_op_probe_graph,
    check_buffer_bytes_finite, fill_finite_sandbox_bytes,
};

/// Single-line stdout marker prefix used by `sandbox-worker` to report structured JSON outcomes
/// unambiguously even when third-party drivers print banners.
pub const SANDBOX_OUTCOME_PREFIX: &str = "VERIENGINE_SANDBOX_OUTCOME:";

static SANDBOX_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Runs an arbitrary worker executable inside a timeout-guarded subprocess and classifies its
/// termination into [`SandboxOutcome`].
pub fn run_sandbox_subprocess(
    exe_path: &Path,
    args: &[String],
    mode: &str,
    target_op: Option<String>,
    timeout_secs: u64,
) -> Result<SandboxReport, Diagnostic> {
    let timeout_ms = timeout_secs.max(1).saturating_mul(1000);
    run_sandbox_subprocess_ms(exe_path, args, mode, target_op, timeout_ms)
}

/// Millisecond-precision variant of [`run_sandbox_subprocess`] (useful for deterministic fast
/// timeout tests).
pub fn run_sandbox_subprocess_ms(
    exe_path: &Path,
    args: &[String],
    mode: &str,
    target_op: Option<String>,
    timeout_ms: u64,
) -> Result<SandboxReport, Diagnostic> {
    let start = Instant::now();
    let deadline = Duration::from_millis(timeout_ms.max(10));

    let mut child = Command::new(exe_path)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            Diagnostic::caller_api(
                exe_path.display().to_string(),
                "spawnable sandbox worker binary",
                err.to_string(),
                "failed to spawn sandbox worker subprocess",
            )
        })?;

    // Drain stdout and stderr concurrently on dedicated threads BEFORE polling `try_wait` so a
    // chatty child emitting >64 KiB of driver/compiler diagnostics can never deadlock on a full
    // OS pipe buffer and trigger a false timeout.
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if start.elapsed() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(Diagnostic::caller_api(
                    "sandbox.try_wait",
                    "pollable child process status",
                    err.to_string(),
                    "failed while monitoring sandbox worker subprocess",
                ));
            }
        }
    };

    let duration_ms = start.elapsed().as_millis() as u64;

    let Some(status) = exit_status else {
        // Do NOT block joining `stdout_reader`/`stderr_reader` on timeout: if the killed child
        // spawned a grandchild that inherited pipe FDs, joining would block until that grandchild
        // exits. Return `Timeout` immediately.
        return Ok(SandboxReport {
            mode: mode.to_owned(),
            target_op,
            outcome: SandboxOutcome::Timeout {
                timeout_secs: timeout_ms.div_ceil(1000),
            },
            duration_ms,
        });
    };

    let stdout_bytes = stdout_reader.join().unwrap_or_default();
    let stderr_bytes = stderr_reader.join().unwrap_or_default();

    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return Ok(SandboxReport {
                mode: mode.to_owned(),
                target_op,
                outcome: SandboxOutcome::Crashed { signal: sig },
                duration_ms,
            });
        }
    }

    let stdout_str = String::from_utf8_lossy(&stdout_bytes);
    if let Some(outcome) = parse_sandbox_outcome_from_stdout(&stdout_str) {
        return Ok(SandboxReport {
            mode: mode.to_owned(),
            target_op,
            outcome,
            duration_ms,
        });
    }

    let stderr_snippet = String::from_utf8_lossy(&stderr_bytes)
        .lines()
        .take(8)
        .collect::<Vec<_>>()
        .join(" | ");
    let code = status.code().unwrap_or(-1);
    Ok(SandboxReport {
        mode: mode.to_owned(),
        target_op,
        outcome: SandboxOutcome::Rejected {
            category: "CudaDriver".to_owned(),
            subject: "sandbox_worker".to_owned(),
            detail: format!(
                "worker exited with status {code} without structured outcome (stderr: {stderr_snippet})"
            ),
        },
        duration_ms,
    })
}

/// Spawns `worker_exe` (or `std::env::current_exe()` when `None`) in `sandbox-worker` mode to
/// screen `candidate_path` against `base_graph` without loading full model weights.
pub fn run_candidate_sandbox_subprocess(
    base_graph: &StepGraph,
    candidate_path: &Path,
    artifact_roots: &[PathBuf],
    device_ordinal: i32,
    timeout_secs: u64,
    worker_exe: Option<&Path>,
) -> Result<SandboxReport, Diagnostic> {
    let exe = match worker_exe {
        Some(p) => p.to_path_buf(),
        None => std::env::current_exe().map_err(|err| {
            Diagnostic::caller_api(
                "sandbox.current_exe",
                "resolvable current executable path",
                err.to_string(),
                "failed to resolve current binary path for sandbox subprocess",
            )
        })?,
    };

    let seq = SANDBOX_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_graph_path = std::env::temp_dir().join(format!(
        "veriengine-sandbox-base-{}-{seq}.json",
        std::process::id()
    ));
    let serialized = serde_json::to_vec(base_graph).map_err(|err| {
        Diagnostic::verify(
            "sandbox.base_graph",
            "serializable StepGraph",
            err.to_string(),
            "failed to serialize base StepGraph for sandbox worker",
        )
    })?;
    fs::write(&tmp_graph_path, serialized).map_err(|err| {
        Diagnostic::caller_api(
            tmp_graph_path.display().to_string(),
            "writable temporary StepGraph file",
            err.to_string(),
            "failed to write temporary base graph for sandbox worker",
        )
    })?;
    let _guard = TempFileGuard {
        path: tmp_graph_path.clone(),
    };

    let mut args = vec![
        "sandbox-worker".to_owned(),
        "--graph".to_owned(),
        tmp_graph_path.display().to_string(),
        "--candidate".to_owned(),
        candidate_path.display().to_string(),
        "--device".to_owned(),
        device_ordinal.to_string(),
    ];
    for root in artifact_roots {
        args.push("--artifact-root".to_owned());
        args.push(root.display().to_string());
    }

    let target_op = fs::read_to_string(candidate_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<OpCandidate>(&raw).ok())
        .map(|cand| cand.op);

    run_sandbox_subprocess(&exe, &args, "isolated_op", target_op, timeout_secs)
}

/// Executes isolated single-op candidate screening inside the current (child) process using
/// [`EmptyTensors`] (zero model-weight loading), testing boundary shapes and floating-point
/// finiteness.
pub fn run_isolated_op_sandbox_in_process(
    base: &StepGraph,
    candidate: &OpCandidate,
    serving: Option<&ServingBindings>,
    artifact_roots: &[PathBuf],
    device_ordinal: i32,
) -> SandboxOutcome {
    let probe = match build_isolated_op_probe_graph(base, candidate) {
        Ok(p) => p,
        Err(errs) => {
            return SandboxOutcome::Rejected {
                category: "Verify".to_owned(),
                subject: "sandbox.probe".to_owned(),
                detail: errs.to_string(),
            };
        }
    };

    let shapes = boundary_var_assignments(&probe.var_maxes);
    let ctx = match CudaContext::new(device_ordinal) {
        Ok(c) => c,
        Err(err) => {
            let detail = err.to_string();
            return SandboxOutcome::Rejected {
                category: err.category.to_string(),
                subject: err.subject,
                detail,
            };
        }
    };

    let mut engine = match Engine::load(
        ctx,
        probe.verified_graph,
        &StatePoolCapacity::new(16, 8),
        &EmptyTensors,
        EngineConfig {
            artifact_roots: artifact_roots.to_vec(),
            ranks: RankAssignment::single_gpu(),
            eager_mode: true,
            disable_workspace_reuse: true,
            ..EngineConfig::default()
        },
    ) {
        Ok(e) => e,
        Err(err) => {
            let detail = err.to_string();
            return SandboxOutcome::Rejected {
                category: err.category.to_string(),
                subject: err.subject,
                detail,
            };
        }
    };

    let prog_handle = match engine.program_handle(&probe.program_name) {
        Ok(h) => h,
        Err(err) => {
            let detail = err.to_string();
            return SandboxOutcome::Rejected {
                category: err.category.to_string(),
                subject: err.subject,
                detail,
            };
        }
    };

    let ones_bufs: std::collections::BTreeSet<&str> = serving
        .map(|s| {
            s.inputs
                .iter()
                .filter_map(|(role, bname)| {
                    matches!(
                        role,
                        InputRole::SeqLens | InputRole::QueryLens | InputRole::SlotIds { .. }
                    )
                    .then_some(bname.as_str())
                })
                .collect()
        })
        .unwrap_or_default();

    for (shape_idx, vars) in shapes.iter().enumerate() {
        let active_ir = graph_ir(engine.active_graph());
        let var_vals: Vec<u64> = active_ir
            .vars
            .iter()
            .map(|v| vars.get(&v.name).copied().unwrap_or(0))
            .collect();
        for (buf_name, dtype) in &probe.input_buffers {
            let active_ir = graph_ir(engine.active_graph());
            let Some(buf_decl) = active_ir.buf_id(buf_name).and_then(|id| active_ir.buf(id)) else {
                continue;
            };
            let byte_len = match buf_decl.eval_bytes(&var_vals) {
                Ok(n) => n as usize,
                Err(err) => {
                    return SandboxOutcome::Rejected {
                        category: "Verify".to_owned(),
                        subject: format!("buffers.{buf_name}.shape"),
                        detail: err.to_string(),
                    };
                }
            };
            if byte_len == 0 {
                continue;
            }
            let payload = if ones_bufs.contains(buf_name.as_str())
                && matches!(*dtype, DType::U32 | DType::I32)
            {
                // Valid non-zero length / active slot 1 (avoids `seq_len - 1` underflow and
                // exercises active `PerSeq` kernel logic instead of `NULL_SLOT_ID == 0` no-op).
                let mut ones = vec![0u8; byte_len];
                for chunk in ones.as_chunks_mut::<4>().0 {
                    *chunk = 1u32.to_le_bytes();
                }
                ones
            } else {
                fill_finite_sandbox_bytes(*dtype, byte_len, shape_idx as u32)
            };
            if let Err(err) = engine.stage_input(buf_name, &payload) {
                let detail = err.to_string();
                return SandboxOutcome::Rejected {
                    category: err.category.to_string(),
                    subject: err.subject,
                    detail,
                };
            }
        }

        let pending = match engine.enqueue(prog_handle, vars) {
            Ok(p) => p,
            Err(err) => {
                let detail = err.to_string();
                return SandboxOutcome::Rejected {
                    category: err.category.to_string(),
                    subject: err.subject,
                    detail,
                };
            }
        };
        if let Err(err) = engine.synchronize(pending) {
            let detail = err.to_string();
            return SandboxOutcome::Rejected {
                category: err.category.to_string(),
                subject: err.subject,
                detail,
            };
        }

        for (buf_name, dtype) in &probe.output_buffers {
            let active_ir = graph_ir(engine.active_graph());
            let Some(buf_decl) = active_ir.buf_id(buf_name).and_then(|id| active_ir.buf(id)) else {
                continue;
            };
            let byte_len = match buf_decl.eval_bytes(&var_vals) {
                Ok(n) => n as usize,
                Err(err) => {
                    return SandboxOutcome::Rejected {
                        category: "Verify".to_owned(),
                        subject: format!("buffers.{buf_name}.shape"),
                        detail: err.to_string(),
                    };
                }
            };
            if byte_len == 0 {
                continue;
            }
            let mut raw = vec![0u8; byte_len];
            if let Err(err) = engine.read_output(buf_name, &mut raw) {
                let detail = err.to_string();
                return SandboxOutcome::Rejected {
                    category: err.category.to_string(),
                    subject: err.subject,
                    detail,
                };
            }
            if let Err((_, detail)) = check_buffer_bytes_finite(&raw, *dtype) {
                return SandboxOutcome::Rejected {
                    category: "Verify".to_owned(),
                    subject: format!("sandbox.output.{buf_name}"),
                    detail: format!("shape #{shape_idx} ({vars:?}): {detail}"),
                };
            }
        }
    }

    SandboxOutcome::Passed {
        shapes_tested: shapes.len(),
    }
}

fn parse_sandbox_outcome_from_stdout(stdout: &str) -> Option<SandboxOutcome> {
    for line in stdout.lines().rev() {
        if let Some(json_str) = line.strip_prefix(SANDBOX_OUTCOME_PREFIX)
            && let Ok(parsed) = serde_json::from_str::<SandboxOutcome>(json_str.trim())
        {
            return Some(parsed);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_subprocess_kills_hung_worker_on_timeout() {
        let rep = run_sandbox_subprocess_ms(
            Path::new("/bin/sh"),
            &["-c".to_owned(), "sleep 10".to_owned()],
            "test_timeout",
            Some("hung_op".to_owned()),
            150,
        )
        .expect("spawn timeout worker");

        assert!(matches!(rep.outcome, SandboxOutcome::Timeout { .. }));
        assert!(
            rep.duration_ms < 2000,
            "hung worker must be killed promptly, took {} ms",
            rep.duration_ms
        );
    }

    #[cfg(unix)]
    #[test]
    fn sandbox_subprocess_detects_crash_signal() {
        let rep = run_sandbox_subprocess_ms(
            Path::new("/bin/sh"),
            &["-c".to_owned(), "kill -11 $$".to_owned()],
            "test_crash",
            Some("segfault_op".to_owned()),
            2000,
        )
        .expect("spawn crashing worker");

        assert_eq!(rep.outcome, SandboxOutcome::Crashed { signal: 11 });
    }

    #[test]
    fn sandbox_subprocess_parses_structured_passed_and_rejected_outcomes() {
        let passed_json = serde_json::to_string(&SandboxOutcome::Passed { shapes_tested: 3 })
            .expect("serialize passed");
        let pass_cmd = format!("printf 'driver banner\\n{SANDBOX_OUTCOME_PREFIX}{passed_json}\\n'");
        let rep = run_sandbox_subprocess_ms(
            Path::new("/bin/sh"),
            &["-c".to_owned(), pass_cmd],
            "test_pass",
            None,
            2000,
        )
        .expect("spawn passing worker");
        assert_eq!(rep.outcome, SandboxOutcome::Passed { shapes_tested: 3 });

        let rej = SandboxOutcome::Rejected {
            category: "Verify".to_owned(),
            subject: "out".to_owned(),
            detail: "non-finite F32 value `NaN`".to_owned(),
        };
        let rej_json = serde_json::to_string(&rej).expect("serialize rejected");
        let rej_cmd = format!("printf '{SANDBOX_OUTCOME_PREFIX}{rej_json}\\n'; exit 1");
        let rep_rej = run_sandbox_subprocess_ms(
            Path::new("/bin/sh"),
            &["-c".to_owned(), rej_cmd],
            "test_reject",
            None,
            2000,
        )
        .expect("spawn rejecting worker");
        assert_eq!(rep_rej.outcome, rej);
    }

    #[test]
    fn sandbox_subprocess_drains_large_stdout_without_pipe_deadlock() {
        let passed_json = serde_json::to_string(&SandboxOutcome::Passed { shapes_tested: 2 })
            .expect("serialize passed");
        // Emit >128 KiB to stdout (larger than Linux 64 KiB pipe buffer) before outcome line.
        let noisy_cmd = format!(
            "head -c 131072 /dev/zero | tr '\\0' 'x'; printf '\\n{SANDBOX_OUTCOME_PREFIX}{passed_json}\\n'"
        );
        let rep = run_sandbox_subprocess_ms(
            Path::new("/bin/sh"),
            &["-c".to_owned(), noisy_cmd],
            "test_large_stdout",
            None,
            3000,
        )
        .expect("spawn noisy worker");
        assert_eq!(rep.outcome, SandboxOutcome::Passed { shapes_tested: 2 });
    }
}
