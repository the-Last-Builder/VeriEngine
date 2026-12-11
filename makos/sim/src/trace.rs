//! Buffered JSONL writer implementing [`RequestTraceSink`] for anonymized request traces.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use makos_contract::{AnonymizedRequestEvent, RequestTraceSink};
use makos_step::Diagnostic;

/// Buffered JSONL writer implementing [`RequestTraceSink`] for anonymized request traces.
pub struct AnonymizedRequestTraceWriter {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    written_rows: u64,
}

impl AnonymizedRequestTraceWriter {
    /// Creates an anonymized request-trace JSONL file at `path`.
    pub fn create(path: impl Into<PathBuf>) -> Result<Self, Diagnostic> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                Diagnostic::caller_api(
                    parent.display().to_string(),
                    "creatable request trace directory",
                    err.to_string(),
                    "failed to create request trace output directory",
                )
            })?;
        }
        let file = File::create(&path).map_err(|err| {
            Diagnostic::caller_api(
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
    pub fn create_in_dir(dir: &Path) -> Result<Self, Diagnostic> {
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

    fn finish_in_place(&mut self) -> Result<u64, Diagnostic> {
        if let Some(mut w) = self.writer.take() {
            w.flush().map_err(|err| {
                Diagnostic::caller_api(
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
            return Err(Diagnostic::caller_api(
                "AnonymizedRequestTraceWriter::record_request",
                "open writer before finish()",
                "already finalized",
                "cannot record request events after finish()",
            ));
        };
        let line = serde_json::to_string(event).map_err(|err| {
            Diagnostic::verify(
                "request_trace.row",
                "serializable AnonymizedRequestEvent",
                err.to_string(),
                "failed to serialize request trace row",
            )
        })?;
        writeln!(w, "{line}").map_err(|err| {
            Diagnostic::caller_api(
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
    fn anonymized_request_trace_writer_roundtrips() {
        let tmp = crate::test_util::TestTempDir::new("req_trace");
        let path = tmp.join("request_trace.jsonl");
        {
            let mut sink: Box<dyn RequestTraceSink> =
                Box::new(AnonymizedRequestTraceWriter::create(&path).expect("create"));
            sink.record_request(&AnonymizedRequestEvent {
                request_id: 1,
                arrival_us: 100,
                tenant_id: "t1".to_owned(),
                prompt_tokens: 32,
                output_tokens: 8,
                shared_prefix_id: Some(42),
                shared_prefix_tokens: 16,
                turn_end_tokens: vec![16],
                abort_after_tokens: None,
            })
            .expect("record");
            sink.finish().expect("finish");
        }
        let raw = fs::read_to_string(&path).expect("read");
        let events = parse_request_trace_jsonl(&raw, "request_trace.jsonl").expect("parse");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].shared_prefix_id, Some(42));
    }
}
