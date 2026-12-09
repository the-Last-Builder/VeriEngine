//! Low-overhead Apache Parquet writer/reader for online scheduled step shapes
//! `(step, program, q_lens, seq_lens, step_us)` and anonymized JSONL request-trace recording.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder, UInt32Builder, UInt64Builder};
use arrow_array::{Array, ListArray, RecordBatch, StringArray, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use makos_contract::{AnonymizedRequestEvent, RequestTraceSink, StepTraceSink};
use makos_step::Diagnostic;

use crate::error::VerifyError;

const DEFAULT_FLUSH_ROWS: usize = 4096;

/// One scheduled execution step shape recorded for offline workload synthesis and fidelity checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepTraceRow {
    pub step: u64,
    pub program: String,
    pub q_lens: Vec<u32>,
    pub seq_lens: Vec<u32>,
    pub step_us: u64,
}

fn step_trace_schema() -> Arc<Schema> {
    let u32_item = Arc::new(Field::new("item", DataType::UInt32, false));
    Arc::new(Schema::new(vec![
        Field::new("step", DataType::UInt64, false),
        Field::new("program", DataType::Utf8, false),
        Field::new("q_lens", DataType::List(Arc::clone(&u32_item)), false),
        Field::new("seq_lens", DataType::List(u32_item), false),
        Field::new("step_us", DataType::UInt64, false),
    ]))
}

/// Buffered Parquet writer recording per-step `(step, program, q_lens, seq_lens, step_us)` shapes
/// with minimal per-step CPU overhead.
pub struct StepTraceWriter {
    path: PathBuf,
    schema: Arc<Schema>,
    writer: Option<ArrowWriter<File>>,
    flush_rows: usize,
    pending: Vec<StepTraceRow>,
    written_rows: u64,
}

impl StepTraceWriter {
    /// Creates a new step-trace Parquet file at `path` (creating parent directories if needed).
    pub fn create(path: impl Into<PathBuf>) -> Result<Self, VerifyError> {
        Self::create_with_flush_rows(path, DEFAULT_FLUSH_ROWS)
    }

    /// Creates a new step-trace Parquet file inside `dir` named `step_trace.parquet`.
    pub fn create_in_dir(dir: &Path) -> Result<Self, VerifyError> {
        Self::create(dir.join("step_trace.parquet"))
    }

    /// Creates a new step-trace Parquet file with an explicit row-group flush threshold.
    pub fn create_with_flush_rows(
        path: impl Into<PathBuf>,
        flush_rows: usize,
    ) -> Result<Self, VerifyError> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                VerifyError::caller_api(
                    parent.display().to_string(),
                    "creatable trace directory",
                    err.to_string(),
                    "failed to create step trace output directory",
                )
            })?;
        }
        let file = File::create(&path).map_err(|err| {
            VerifyError::caller_api(
                path.display().to_string(),
                "writable Parquet file",
                err.to_string(),
                "failed to create step trace Parquet file",
            )
        })?;
        let schema = step_trace_schema();
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).map_err(|e| {
            VerifyError::verify(
                path.display().to_string(),
                "valid Parquet writer",
                e.to_string(),
                "failed to initialize step trace Parquet writer",
            )
        })?;
        let cap = flush_rows.max(1);
        Ok(Self {
            path,
            schema,
            writer: Some(writer),
            flush_rows: cap,
            pending: Vec::with_capacity(cap.min(DEFAULT_FLUSH_ROWS)),
            written_rows: 0,
        })
    }

    /// Output Parquet file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total rows recorded (flushed + buffered).
    pub fn total_rows(&self) -> u64 {
        self.written_rows
            .saturating_add(u64::try_from(self.pending.len()).unwrap_or(u64::MAX))
    }

    /// Appends one scheduled step shape, flushing automatically once the in-memory batch fills.
    pub fn record_step(
        &mut self,
        step: u64,
        program: &str,
        q_lens: &[u32],
        seq_lens: &[u32],
        step_us: u64,
    ) -> Result<(), VerifyError> {
        if self.writer.is_none() {
            return Err(VerifyError::caller_api(
                "StepTraceWriter::record_step",
                "open StepTraceWriter before finish()",
                "already finalized",
                "cannot record step rows after StepTraceWriter::finish() has closed the Parquet file",
            ));
        }
        if q_lens.len() != seq_lens.len() {
            return Err(VerifyError::caller_api(
                "StepTraceWriter::record_step",
                format!("q_lens.len() == seq_lens.len() ({})", seq_lens.len()),
                q_lens.len().to_string(),
                "step trace q_lens and seq_lens length mismatch",
            ));
        }
        self.pending.push(StepTraceRow {
            step,
            program: program.to_owned(),
            q_lens: q_lens.to_vec(),
            seq_lens: seq_lens.to_vec(),
            step_us,
        });
        if self.pending.len() >= self.flush_rows {
            self.flush()?;
        }
        Ok(())
    }

    /// Flushes all buffered step rows into a Parquet row group.
    pub fn flush(&mut self) -> Result<(), VerifyError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let Some(ref mut writer) = self.writer else {
            return Ok(());
        };
        let batch = build_trace_batch(&self.schema, &self.pending)?;
        writer.write(&batch).map_err(|err| {
            VerifyError::verify(
                self.path.display().to_string(),
                "writable Parquet row group",
                err.to_string(),
                "failed to write step trace batch",
            )
        })?;
        self.written_rows = self
            .written_rows
            .saturating_add(u64::try_from(self.pending.len()).unwrap_or(u64::MAX));
        self.pending.clear();
        Ok(())
    }

    /// Flushes remaining rows, writes the Parquet footer, and returns total recorded rows.
    pub fn finish(mut self) -> Result<u64, VerifyError> {
        self.finish_in_place()
    }

    fn finish_in_place(&mut self) -> Result<u64, VerifyError> {
        self.flush()?;
        if let Some(writer) = self.writer.take() {
            writer.close().map_err(|err| {
                VerifyError::verify(
                    self.path.display().to_string(),
                    "valid Parquet footer",
                    err.to_string(),
                    "failed to finalize step trace Parquet file",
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
        let _ = self.flush();
        if let Some(writer) = self.writer.take() {
            let _ = writer.close();
        }
    }
}

fn build_trace_batch(
    schema: &Arc<Schema>,
    rows: &[StepTraceRow],
) -> Result<RecordBatch, VerifyError> {
    let mut step_b = UInt64Builder::with_capacity(rows.len());
    let mut prog_b = StringBuilder::with_capacity(rows.len(), rows.len() * 16);
    let u32_field = Arc::new(Field::new("item", DataType::UInt32, false));
    let mut q_b = ListBuilder::new(UInt32Builder::new()).with_field(Arc::clone(&u32_field));
    let mut s_b = ListBuilder::new(UInt32Builder::new()).with_field(u32_field);
    let mut us_b = UInt64Builder::with_capacity(rows.len());

    for row in rows {
        step_b.append_value(row.step);
        prog_b.append_value(&row.program);
        for &q in &row.q_lens {
            q_b.values().append_value(q);
        }
        q_b.append(true);
        for &s in &row.seq_lens {
            s_b.values().append_value(s);
        }
        s_b.append(true);
        us_b.append_value(row.step_us);
    }

    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(step_b.finish()),
            Arc::new(prog_b.finish()),
            Arc::new(q_b.finish()),
            Arc::new(s_b.finish()),
            Arc::new(us_b.finish()),
        ],
    )
    .map_err(|err| {
        VerifyError::verify(
            "StepTraceWriter",
            "valid Arrow RecordBatch",
            err.to_string(),
            "failed to build step trace Arrow RecordBatch",
        )
    })
}

/// Reads back all [`StepTraceRow`] records written by [`StepTraceWriter`] (backward-compatible
/// with older 3-column `(step, q_lens, seq_lens)` trace files).
pub fn read_step_trace_parquet(path: &Path) -> Result<Vec<StepTraceRow>, VerifyError> {
    let file = File::open(path).map_err(|err| {
        VerifyError::caller_api(
            path.display().to_string(),
            "readable Parquet file",
            err.to_string(),
            "failed to open step trace Parquet file",
        )
    })?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .and_then(|b| b.build())
        .map_err(|err| {
            VerifyError::verify(
                path.display().to_string(),
                "valid Parquet trace file",
                err.to_string(),
                "failed to build step trace Parquet reader",
            )
        })?;

    let mut rows = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|err| {
            VerifyError::verify(
                path.display().to_string(),
                "readable Parquet batch",
                err.to_string(),
                "failed to read step trace batch",
            )
        })?;
        let schema = batch.schema();
        let step_idx = schema.index_of("step").map_err(|err| {
            VerifyError::verify(
                "step_trace.step",
                "step column",
                err.to_string(),
                "missing step column in step trace Parquet",
            )
        })?;
        let q_idx = schema.index_of("q_lens").map_err(|err| {
            VerifyError::verify(
                "step_trace.q_lens",
                "q_lens column",
                err.to_string(),
                "missing q_lens column in step trace Parquet",
            )
        })?;
        let s_idx = schema.index_of("seq_lens").map_err(|err| {
            VerifyError::verify(
                "step_trace.seq_lens",
                "seq_lens column",
                err.to_string(),
                "missing seq_lens column in step trace Parquet",
            )
        })?;
        let prog_idx = schema.index_of("program").ok();
        let us_idx = schema.index_of("step_us").ok();

        let steps = batch
            .column(step_idx)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                VerifyError::verify(
                    "step_trace.step",
                    "UInt64Array",
                    format!("{:?}", batch.column(step_idx).data_type()),
                    "unexpected step column type",
                )
            })?;
        let q_col = batch
            .column(q_idx)
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| {
                VerifyError::verify(
                    "step_trace.q_lens",
                    "ListArray<UInt32>",
                    format!("{:?}", batch.column(q_idx).data_type()),
                    "unexpected q_lens column type",
                )
            })?;
        let s_col = batch
            .column(s_idx)
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| {
                VerifyError::verify(
                    "step_trace.seq_lens",
                    "ListArray<UInt32>",
                    format!("{:?}", batch.column(s_idx).data_type()),
                    "unexpected seq_lens column type",
                )
            })?;
        let prog_col = match prog_idx {
            Some(idx) => Some(
                batch
                    .column(idx)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| {
                        VerifyError::verify(
                            "step_trace.program",
                            "StringArray",
                            format!("{:?}", batch.column(idx).data_type()),
                            "unexpected program column type",
                        )
                    })?,
            ),
            None => None,
        };
        let us_col = match us_idx {
            Some(idx) => Some(
                batch
                    .column(idx)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| {
                        VerifyError::verify(
                            "step_trace.step_us",
                            "UInt64Array",
                            format!("{:?}", batch.column(idx).data_type()),
                            "unexpected step_us column type",
                        )
                    })?,
            ),
            None => None,
        };

        for row_idx in 0..batch.num_rows() {
            let step = steps.value(row_idx);
            let program = prog_col
                .map(|c| c.value(row_idx).to_owned())
                .unwrap_or_else(|| "default".to_owned());
            let step_us = us_col.map_or(0, |c| c.value(row_idx));
            let q_arr = q_col.value(row_idx);
            let q_vals = q_arr
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    VerifyError::verify(
                        "step_trace.q_lens.item",
                        "UInt32Array",
                        format!("{:?}", q_arr.data_type()),
                        "unexpected q_lens element type",
                    )
                })?;
            let s_arr = s_col.value(row_idx);
            let s_vals = s_arr
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| {
                    VerifyError::verify(
                        "step_trace.seq_lens.item",
                        "UInt32Array",
                        format!("{:?}", s_arr.data_type()),
                        "unexpected seq_lens element type",
                    )
                })?;
            rows.push(StepTraceRow {
                step,
                program,
                q_lens: (0..q_vals.len()).map(|i| q_vals.value(i)).collect(),
                seq_lens: (0..s_vals.len()).map(|i| s_vals.value(i)).collect(),
                step_us,
            });
        }
    }
    Ok(rows)
}

/// Buffered JSONL writer implementing [`RequestTraceSink`] for anonymized request traces.
pub struct AnonymizedRequestTraceWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    written_rows: u64,
}

impl AnonymizedRequestTraceWriter {
    /// Creates an anonymized request-trace JSONL file at `path`.
    pub fn create(path: impl Into<PathBuf>) -> Result<Self, VerifyError> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                VerifyError::caller_api(
                    parent.display().to_string(),
                    "creatable request trace directory",
                    err.to_string(),
                    "failed to create request trace output directory",
                )
            })?;
        }
        let file = File::create(&path).map_err(|err| {
            VerifyError::caller_api(
                path.display().to_string(),
                "writable JSONL file",
                err.to_string(),
                "failed to create anonymized request trace file",
            )
        })?;
        Ok(Self {
            path,
            writer: Some(BufWriter::new(file)),
            written_rows: 0,
        })
    }

    /// Creates `request_trace.jsonl` inside `dir`.
    pub fn create_in_dir(dir: &Path) -> Result<Self, VerifyError> {
        Self::create(dir.join("request_trace.jsonl"))
    }

    /// Output file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total anonymized request rows written.
    pub fn total_rows(&self) -> u64 {
        self.written_rows
    }

    fn finish_in_place(&mut self) -> Result<u64, VerifyError> {
        if let Some(mut w) = self.writer.take() {
            w.flush().map_err(|err| {
                VerifyError::caller_api(
                    self.path.display().to_string(),
                    "flushed request trace file",
                    err.to_string(),
                    "failed to flush anonymized request trace file",
                )
            })?;
        }
        Ok(self.written_rows)
    }
}

impl RequestTraceSink for AnonymizedRequestTraceWriter {
    fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic> {
        let Some(ref mut w) = self.writer else {
            return Err(VerifyError::caller_api(
                "AnonymizedRequestTraceWriter::record_request",
                "open writer before finish()",
                "already finalized",
                "cannot record request events after finish()",
            ));
        };
        let line = serde_json::to_string(event).map_err(|err| {
            VerifyError::verify(
                "request_trace.row",
                "serializable AnonymizedRequestEvent",
                err.to_string(),
                "failed to serialize request trace row",
            )
        })?;
        writeln!(w, "{line}").map_err(|err| {
            VerifyError::caller_api(
                self.path.display().to_string(),
                "writable JSONL stream",
                err.to_string(),
                "failed to write request trace row",
            )
        })?;
        self.written_rows = self.written_rows.saturating_add(1);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Diagnostic> {
        self.finish_in_place().map(|_| ())
    }
}

impl Drop for AnonymizedRequestTraceWriter {
    fn drop(&mut self) {
        let _ = self.finish_in_place();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use makos_contract::parse_request_trace_jsonl;

    #[test]
    fn step_trace_parquet_round_trip_with_program_and_step_us() {
        let dir = crate::test_util::TestTempDir::new("step-trace");
        let path = dir.join("trace.parquet");

        let mut writer = StepTraceWriter::create_with_flush_rows(&path, 2).expect("create");
        writer
            .record_step(1, "forward_step", &[64], &[64], 850)
            .expect("step 1");
        writer
            .record_step(2, "forward_step", &[1, 32], &[65, 32], 620)
            .expect("step 2");
        writer
            .record_step(3, "forward_step", &[1, 1], &[66, 33], 180)
            .expect("step 3");
        let total = writer.finish().expect("finish");
        assert_eq!(total, 3);

        let rows = read_step_trace_parquet(&path).expect("read");
        assert_eq!(
            rows,
            vec![
                StepTraceRow {
                    step: 1,
                    program: "forward_step".to_owned(),
                    q_lens: vec![64],
                    seq_lens: vec![64],
                    step_us: 850,
                },
                StepTraceRow {
                    step: 2,
                    program: "forward_step".to_owned(),
                    q_lens: vec![1, 32],
                    seq_lens: vec![65, 32],
                    step_us: 620,
                },
                StepTraceRow {
                    step: 3,
                    program: "forward_step".to_owned(),
                    q_lens: vec![1, 1],
                    seq_lens: vec![66, 33],
                    step_us: 180,
                },
            ]
        );

        let req_path = dir.join("request_trace.jsonl");
        let mut r_sink: Box<dyn RequestTraceSink> =
            Box::new(AnonymizedRequestTraceWriter::create(&req_path).expect("create req writer"));
        let ev = AnonymizedRequestEvent {
            request_id: 9,
            arrival_us: 1200,
            tenant_id: "tenant-a".to_owned(),
            prompt_tokens: 48,
            output_tokens: 16,
            shared_prefix_id: Some(3),
            shared_prefix_tokens: 24,
            turn_end_tokens: vec![24],
            abort_after_tokens: None,
        };
        r_sink.record_request(&ev).expect("record req");
        r_sink.finish().expect("finish req");
        let raw = fs::read_to_string(&req_path).expect("read req jsonl");
        let parsed = parse_request_trace_jsonl(&raw, "request_trace.jsonl").expect("parse");
        assert_eq!(parsed, vec![ev]);
    }
}
