//! Low-overhead Apache Parquet writer and reader for online scheduled step shapes
//! `(step, q_lens, seq_lens)`.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, UInt32Builder, UInt64Builder};
use arrow_array::{Array, ListArray, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use makos_contract::StepTraceSink;
use makos_step::Diagnostic;

use crate::error::VerifyError;

const DEFAULT_FLUSH_ROWS: usize = 4096;

/// One scheduled execution step shape recorded for offline workload synthesis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepTraceRow {
    pub step: u64,
    pub q_lens: Vec<u32>,
    pub seq_lens: Vec<u32>,
}

fn step_trace_schema() -> Arc<Schema> {
    let u32_item = Arc::new(Field::new("item", DataType::UInt32, false));
    Arc::new(Schema::new(vec![
        Field::new("step", DataType::UInt64, false),
        Field::new("q_lens", DataType::List(Arc::clone(&u32_item)), false),
        Field::new("seq_lens", DataType::List(u32_item), false),
    ]))
}

/// Buffered Parquet writer recording per-step `(step, q_lens, seq_lens)` shapes with minimal
/// per-step CPU overhead.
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
        q_lens: &[u32],
        seq_lens: &[u32],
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
            q_lens: q_lens.to_vec(),
            seq_lens: seq_lens.to_vec(),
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
        q_lens: &[u32],
        seq_lens: &[u32],
    ) -> Result<(), Diagnostic> {
        StepTraceWriter::record_step(self, step, q_lens, seq_lens)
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
    let u32_field = Arc::new(Field::new("item", DataType::UInt32, false));
    let mut q_b = ListBuilder::new(UInt32Builder::new()).with_field(Arc::clone(&u32_field));
    let mut s_b = ListBuilder::new(UInt32Builder::new()).with_field(u32_field);

    for row in rows {
        step_b.append_value(row.step);
        for &q in &row.q_lens {
            q_b.values().append_value(q);
        }
        q_b.append(true);
        for &s in &row.seq_lens {
            s_b.values().append_value(s);
        }
        s_b.append(true);
    }

    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(step_b.finish()),
            Arc::new(q_b.finish()),
            Arc::new(s_b.finish()),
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

/// Reads back all [`StepTraceRow`] records written by [`StepTraceWriter`].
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
        let steps = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| {
                VerifyError::verify(
                    "step_trace.step",
                    "UInt64Array",
                    format!("{:?}", batch.column(0).data_type()),
                    "unexpected step column type",
                )
            })?;
        let q_col = batch
            .column(1)
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| {
                VerifyError::verify(
                    "step_trace.q_lens",
                    "ListArray<UInt32>",
                    format!("{:?}", batch.column(1).data_type()),
                    "unexpected q_lens column type",
                )
            })?;
        let s_col = batch
            .column(2)
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| {
                VerifyError::verify(
                    "step_trace.seq_lens",
                    "ListArray<UInt32>",
                    format!("{:?}", batch.column(2).data_type()),
                    "unexpected seq_lens column type",
                )
            })?;

        for row_idx in 0..batch.num_rows() {
            let step = steps.value(row_idx);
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
                q_lens: (0..q_vals.len()).map(|i| q_vals.value(i)).collect(),
                seq_lens: (0..s_vals.len()).map(|i| s_vals.value(i)).collect(),
            });
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_trace_parquet_round_trip_with_multi_flush_and_drop() {
        let dir = crate::test_util::TestTempDir::new("step-trace");
        let path = dir.join("trace.parquet");

        let mut writer = StepTraceWriter::create_with_flush_rows(&path, 2).expect("create");
        writer.record_step(1, &[64], &[64]).expect("step 1");
        writer.record_step(2, &[1, 32], &[65, 32]).expect("step 2");
        writer.record_step(3, &[1, 1], &[66, 33]).expect("step 3");
        let total = writer.finish().expect("finish");
        assert_eq!(total, 3);

        let rows = read_step_trace_parquet(&path).expect("read");
        assert_eq!(
            rows,
            vec![
                StepTraceRow {
                    step: 1,
                    q_lens: vec![64],
                    seq_lens: vec![64],
                },
                StepTraceRow {
                    step: 2,
                    q_lens: vec![1, 32],
                    seq_lens: vec![65, 32],
                },
                StepTraceRow {
                    step: 3,
                    q_lens: vec![1, 1],
                    seq_lens: vec![66, 33],
                },
            ]
        );

        // Verify Drop also produces a valid Parquet file without explicit finish().
        let drop_path = dir.join("drop_trace.parquet");
        {
            let mut w = StepTraceWriter::create_with_flush_rows(&drop_path, 16).expect("create");
            w.record_step(7, &[4, 1], &[4, 10]).expect("step 7");
        }
        let drop_rows = read_step_trace_parquet(&drop_path).expect("read dropped");
        assert_eq!(drop_rows.len(), 1);
        assert_eq!(drop_rows[0].step, 7);

        // Verify StepTraceSink trait object path records and finalizes cleanly.
        let sink_path = dir.join("sink_trace.parquet");
        let mut sink: Box<dyn StepTraceSink> =
            Box::new(StepTraceWriter::create_with_flush_rows(&sink_path, 4).expect("create"));
        sink.record_step(11, &[8, 1], &[8, 32]).expect("sink step");
        sink.finish().expect("sink finish");
        sink.finish().expect("sink finish is idempotent");
        let after_finish_err = sink
            .record_step(12, &[1], &[9])
            .expect_err("record_step after finish must fail explicitly");
        assert_eq!(
            after_finish_err.category,
            makos_step::ErrorCategory::CallerApi
        );
        let sink_rows = read_step_trace_parquet(&sink_path).expect("read sink");
        assert_eq!(
            sink_rows,
            vec![StepTraceRow {
                step: 11,
                q_lens: vec![8, 1],
                seq_lens: vec![8, 32],
            }]
        );
    }
}
