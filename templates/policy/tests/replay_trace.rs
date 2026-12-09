#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Deterministic trace-replay benchmark gate comparing tuned `src/params.toml`
//! ([`StarterSchedulerFactory`]) against an unchunked [`BaselineSchedulerFactory`] configuration
//! via [`makos_verify::policy_sim::run_trace_replay`].

use makos_contract::{
    BaselineParams, BaselineSchedulerFactory, BenchLatencyTable, VeriCacheCurve,
    parse_request_trace_jsonl,
};
use makos_policy_template::StarterSchedulerFactory;
use makos_pool::StateSpec;
use makos_verify::policy_sim::{SimRunConfig, run_trace_replay};

const SAMPLE_BENCH_TABLE: &str = include_str!("../data/sample_bench_table.json");
const SAMPLE_TRACE_JSONL: &str = include_str!("../data/sample_trace.jsonl");

fn replay_cfg(with_per_seq: bool) -> SimRunConfig {
    let table = BenchLatencyTable::from_json_str(SAMPLE_BENCH_TABLE, "sample_bench_table.json")
        .expect("parse bench table");
    let mut specs = vec![StateSpec::Paged {
        name: "kv".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 16,
    }];
    if with_per_seq {
        specs.push(StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 4096,
        });
    }
    SimRunConfig::new(
        specs,
        64,
        if with_per_seq { 12 } else { 0 },
        512,
        table,
        VeriCacheCurve::default(),
    )
}

#[test]
fn starter_scheduler_replay_is_deterministic_hits_dram_prefix_and_beats_unchunked_tpot_p99() {
    let events =
        parse_request_trace_jsonl(SAMPLE_TRACE_JSONL, "sample_trace.jsonl").expect("parse trace");
    let cfg = replay_cfg(false);

    // 1. Run StarterScheduler twice -> verify exact bit-identical replay determinism.
    let rep_a = run_trace_replay(
        StarterSchedulerFactory::default_starter().expect("starter params"),
        &events,
        &cfg,
    )
    .expect("replay A");
    let rep_b = run_trace_replay(
        StarterSchedulerFactory::default_starter().expect("starter params"),
        &events,
        &cfg,
    )
    .expect("replay B");

    assert_eq!(rep_a, rep_b, "pure-CPU policy replay must be bit-identical");
    assert_eq!(rep_a.completed, events.len());
    assert_eq!(rep_a.rejected, 0);
    assert_eq!(rep_a.leaked_pages, 0);
    assert_eq!(rep_a.leaked_slots, 0);
    assert!(
        rep_a.dram_hit_pages > 0,
        "shared prefix trace should achieve real VeriCache DRAM prefix hits"
    );

    // 2. Compare against an unchunked BaselineScheduler configuration (max_prompt_chunk_tokens=512)
    // which stalls interactive generation behind full 256-token prompt batches.
    let unchunked_factory = BaselineSchedulerFactory::new(BaselineParams {
        max_batch_tokens: 512,
        max_batch_seqs: 16,
        max_prompt_chunk_tokens: 512,
        ..BaselineParams::default()
    })
    .expect("unchunked params");
    let rep_unchunked =
        run_trace_replay(unchunked_factory, &events, &cfg).expect("replay unchunked");

    assert_eq!(rep_unchunked.completed, events.len());
    assert!(
        rep_a.tpot_p99_us < rep_unchunked.tpot_p99_us,
        "chunked starter scheduler TPOT p99 ({:.1} us) must beat unchunked ({:.1} us)",
        rep_a.tpot_p99_us,
        rep_unchunked.tpot_p99_us
    );

    // 3. Also verify hybrid Paged + PerSeq replay finishes cleanly with zero slot/page leaks.
    let hybrid_cfg = replay_cfg(true);
    let rep_hybrid = run_trace_replay(
        StarterSchedulerFactory::default_starter().expect("starter params"),
        &events,
        &hybrid_cfg,
    )
    .expect("hybrid replay");
    assert_eq!(rep_hybrid.completed, events.len());
    assert_eq!(rep_hybrid.leaked_pages, 0);
    assert_eq!(rep_hybrid.leaked_slots, 0);
}
