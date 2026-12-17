//! Buffered JSONL writer implementing [`veriengine_contract::RequestTraceSink`] for anonymized
//! request traces, re-exported from `veriengine-contract`.

pub use veriengine_contract::AnonymizedRequestTraceWriter;

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use veriengine_contract::{
        AnonymizedRequestEvent, RequestTraceSink, parse_request_trace_jsonl,
    };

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
                media_spans: Vec::new(),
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
