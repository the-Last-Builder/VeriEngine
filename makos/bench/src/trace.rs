//! Lightweight JSONL writer and reader for online scheduled step shapes
//! `(step, program, q_lens, seq_lens, step_us)`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use makos_contract::StepTraceSink;
use makos_step::Diagnostic;
use serde::{Deserialize, Serialize};

/// One scheduled execution step shape recorded for offline workload synthesis and fidelity checks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTraceRow {
    pub step: u64,
    pub program: String,
    pub q_lens: Vec<u32>,
    pub seq_lens: Vec<u32>,
    pub step_us: u64,
}

/// Buffered JSONL writer recording per-step `(step, program, q_lens, seq_lens, step_us)` shapes
/// with minimal per-step CPU overhead.
pub struct StepTraceWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    written_rows: u64,
}

impl StepTraceWriter {
    /// Creates a new step-trace JSONL file at `path` (creating parent directories if needed).
    pub fn create(path: impl Into<PathBuf>) -> Result<Self, Diagnostic> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                Diagnostic::caller_api(
                    parent.display().to_string(),
                    "creatable trace directory",
                    err.to_string(),
                    "failed to create step trace output directory",
                )
            })?;
        }
        let file = File::create(&path).map_err(|err| {
            Diagnostic::caller_api(
                path.display().to_string(),
                "writable JSONL step trace file",
                err.to_string(),
                "failed to create step trace JSONL file",
            )
        })?;
        Ok(Self {
            path,
            writer: Some(BufWriter::new(file)),
            written_rows: 0,
        })
    }

    /// Creates `step_trace.jsonl` inside `dir`.
    pub fn create_in_dir(dir: &Path) -> Result<Self, Diagnostic> {
        Self::create(dir.join("step_trace.jsonl"))
    }

    /// Output JSONL file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total rows written so far.
    pub fn total_rows(&self) -> u64 {
        self.written_rows
    }

    /// Appends one scheduled step shape as a JSONL line.
    pub fn record_step(
        &mut self,
        step: u64,
        program: &str,
        q_lens: &[u32],
        seq_lens: &[u32],
        step_us: u64,
    ) -> Result<(), Diagnostic> {
        let Some(ref mut w) = self.writer else {
            return Err(Diagnostic::caller_api(
                "StepTraceWriter::record_step",
                "open StepTraceWriter before finish()",
                "already finalized",
                "cannot record step rows after StepTraceWriter::finish()",
            ));
        };
        if q_lens.len() != seq_lens.len() {
            return Err(Diagnostic::caller_api(
                "StepTraceWriter::record_step",
                format!("q_lens.len() == seq_lens.len() ({})", seq_lens.len()),
                q_lens.len().to_string(),
                "step trace q_lens and seq_lens length mismatch",
            ));
        }
        let row = StepTraceRow {
            step,
            program: program.to_owned(),
            q_lens: q_lens.to_vec(),
            seq_lens: seq_lens.to_vec(),
            step_us,
        };
        let line = serde_json::to_string(&row).map_err(|err| {
            Diagnostic::verify(
                "step_trace.row",
                "serializable StepTraceRow",
                err.to_string(),
                "failed to serialize step trace row",
            )
        })?;
        writeln!(w, "{line}").map_err(|err| {
            Diagnostic::caller_api(
                self.path.display().to_string(),
                "writable step trace JSONL stream",
                err.to_string(),
                "failed to write step trace row",
            )
        })?;
        self.written_rows = self.written_rows.saturating_add(1);
        Ok(())
    }

    /// Flushes buffered lines to disk.
    pub fn flush(&mut self) -> Result<(), Diagnostic> {
        if let Some(ref mut w) = self.writer {
            w.flush().map_err(|err| {
                Diagnostic::caller_api(
                    self.path.display().to_string(),
                    "flushed step trace JSONL file",
                    err.to_string(),
                    "failed to flush step trace JSONL file",
                )
            })?;
        }
        Ok(())
    }

    /// Flushes remaining rows, closes the file, and returns total recorded rows.
    pub fn finish(mut self) -> Result<u64, Diagnostic> {
        self.finish_in_place()
    }

    fn finish_in_place(&mut self) -> Result<u64, Diagnostic> {
        if let Some(mut w) = self.writer.take() {
            w.flush().map_err(|err| {
                Diagnostic::caller_api(
                    self.path.display().to_string(),
                    "flushed step trace JSONL file",
                    err.to_string(),
                    "failed to finalize step trace JSONL file",
                )
            })?;
        }
        Ok(self.written_rows)
    }
}

impl StepTraceSink for StepTraceWriter {
    fn record_step(
        &mut self,
        step: u64,
        program: &str,
        q_lens: &[u32],
        seq_lens: &[u32],
        step_us: u64,
    ) -> Result<(), Diagnostic> {
        StepTraceWriter::record_step(self, step, program, q_lens, seq_lens, step_us)
    }

    fn finish(&mut self) -> Result<(), Diagnostic> {
        self.finish_in_place().map(|_| ())
    }
}

impl Drop for StepTraceWriter {
    fn drop(&mut self) {
        let _ = self.finish_in_place();
    }
}

/// Reads back all [`StepTraceRow`] records written to a JSONL step-trace file.
pub fn read_step_trace(path: &Path) -> Result<Vec<StepTraceRow>, Diagnostic> {
    let file = File::open(path).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            "readable step_trace.jsonl file",
            err.to_string(),
            "failed to open step trace JSONL file",
        )
    })?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|err| {
            Diagnostic::caller_api(
                format!("{}:{}", path.display(), idx + 1),
                "valid UTF-8 JSONL line",
                err.to_string(),
                "failed to read step trace JSONL line",
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: StepTraceRow = serde_json::from_str(trimmed).map_err(|err| {
            Diagnostic::verify(
                format!("{}:{}", path.display(), idx + 1),
                "valid StepTraceRow JSON object",
                err.to_string(),
                "failed to parse step trace JSONL line",
            )
        })?;
        if row.q_lens.len() != row.seq_lens.len() {
            return Err(Diagnostic::verify(
                format!("{}:{}", path.display(), idx + 1),
                format!("q_lens.len() == seq_lens.len() ({})", row.seq_lens.len()),
                row.q_lens.len().to_string(),
                "step trace row q_lens and seq_lens length mismatch",
            ));
        }
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_trace_jsonl_roundtrip_and_sink_trait() {
        let tmp = crate::test_util::TestTempDir::new("trace");
        let path = tmp.join("step_trace.jsonl");
        let mut writer = StepTraceWriter::create(&path).expect("create");
        writer
            .record_step(1, "forward", &[16, 1], &[16, 128], 420)
            .expect("row 1");
        writer
            .record_step(2, "forward", &[1, 1], &[17, 129], 180)
            .expect("row 2");
        assert_eq!(writer.total_rows(), 2);
        assert_eq!(writer.finish().expect("finish"), 2);

        let rows = read_step_trace(&path).expect("read");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].q_lens, vec![16, 1]);
        assert_eq!(rows[1].step_us, 180);

        let dir_path = tmp.join("dir_sink");
        {
            let mut sink: Box<dyn StepTraceSink> =
                Box::new(StepTraceWriter::create_in_dir(&dir_path).expect("create_in_dir"));
            sink.record_step(1, "step", &[4], &[4], 90).expect("record");
            sink.finish().expect("finish");
        }
        let dir_rows = read_step_trace(&dir_path.join("step_trace.jsonl")).expect("read dir");
        assert_eq!(dir_rows.len(), 1);
    }
}
