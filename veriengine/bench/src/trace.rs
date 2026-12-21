//! Lightweight JSONL writer and reader for online scheduled step shapes
//! `(step, program, q_lens, seq_lens, step_us)` re-exported from `veriengine-contract`.

pub use veriengine_contract::{StepTraceRow, StepTraceWriter, read_step_trace};

#[cfg(test)]
mod tests {
    use super::*;
    use veriengine_contract::StepTraceSink;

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
