#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Pure-CPU seeded randomized property tests for [`StarterScheduler`] powered by
//! [`veriengine_testing::sim`].
//!
//! Asserts zero deadlocks/livelocks, zero page/slot leaks, and bit-exact determinism across
//! tight pools, multi-tenant arrivals, `PerSeq` turn boundaries, and random mid-flight aborts —
//! with automatic minimal counterexample shrinking on failure.

use std::collections::BTreeMap;

use veriengine::policy::StateSpec;
use veriengine_policy_template::{STARTER_PARAMS_TOML, StarterParams, StarterSchedulerFactory};
use veriengine_testing::sim::{
    AnonymizedRequestEvent, BenchLatencyTable, PropertySuiteConfig, SimRunConfig, VeriCacheCurve,
    run_scheduler_property_suite, run_trace_replay,
};

#[test]
fn seeded_stress_has_zero_deadlocks_leaks_or_nondeterminism() {
    let cfg = PropertySuiteConfig::default_tight_hybrid();
    let report = run_scheduler_property_suite(StarterSchedulerFactory::default_starter, &cfg)
        .unwrap_or_else(|failure| {
            panic!(
                "{failure}\nminimal counterexample: {:?}",
                failure.minimal_counterexample
            )
        });
    assert_eq!(report.seeds_passed, 20);
    assert!(report.total_completed > 0);
    assert!(report.total_aborted > 0);
}

#[test]
fn oversized_context_requests_are_rejected_without_starving_valid_queue() {
    let events = vec![
        AnonymizedRequestEvent {
            request_id: 1,
            arrival_us: 0,
            tenant_id: "t0".to_owned(),
            prompt_tokens: 200, // Exceeds max_context_tokens=128 -> must be rejected cleanly
            output_tokens: 8,
            shared_prefix_id: None,
            shared_prefix_tokens: 0,
            turn_end_tokens: Vec::new(),
            abort_after_tokens: None,
            media_spans: Vec::new(),
        },
        AnonymizedRequestEvent {
            request_id: 2,
            arrival_us: 100,
            tenant_id: "t1".to_owned(),
            prompt_tokens: 24,
            output_tokens: 6,
            shared_prefix_id: None,
            shared_prefix_tokens: 0,
            turn_end_tokens: Vec::new(),
            abort_after_tokens: None,
            media_spans: Vec::new(),
        },
    ];
    let cfg = SimRunConfig::new(
        vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            },
            StateSpec::PerSeq {
                name: "rec".to_owned(),
                bytes_per_seq: 4096,
            },
        ],
        16,
        4,
        128,
        BenchLatencyTable {
            target_sm: "sm_90a".to_owned(),
            profile_name: "reject-test".to_owned(),
            entries: Vec::new(),
        },
        VeriCacheCurve::default(),
    );
    let factory = StarterSchedulerFactory::default_starter().unwrap();
    let rep = run_trace_replay(factory, &events, &cfg).unwrap();
    assert_eq!(rep.rejected, 1);
    assert_eq!(rep.completed, 1);
    assert_eq!(rep.leaked_pages, 0);
    assert_eq!(rep.leaked_slots, 0);
}

#[test]
fn custom_params_toml_validates_and_hot_reloads_atomically_in_simulation() {
    let parsed =
        StarterParams::from_toml_str(STARTER_PARAMS_TOML, "src/params.toml").expect("starter toml");
    assert_eq!(parsed.max_prompt_chunk_tokens, 64);
    assert!(parsed.prefer_prefix_hit_admission);

    // Reject unknown fields and out-of-range bounds strictly.
    assert!(
        StarterParams::from_toml_str(
            &format!("{STARTER_PARAMS_TOML}\nunknown_field = 1\n"),
            "unknown"
        )
        .is_err()
    );
    assert!(
        StarterParams::from_toml_str(
            &STARTER_PARAMS_TOML.replace("max_batch_tokens = 256", "max_batch_tokens = 0"),
            "zero"
        )
        .is_err()
    );

    // Mid-run invalid TOML followed by valid custom-knob TOML completes cleanly with zero leaks.
    let updated_toml = STARTER_PARAMS_TOML
        .replace(
            "max_prompt_chunk_tokens = 64",
            "max_prompt_chunk_tokens = 32",
        )
        .replace(
            "prefer_prefix_hit_admission = true",
            "prefer_prefix_hit_admission = false",
        );
    let mut cfg = SimRunConfig::new(
        vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 16,
        }],
        32,
        0,
        256,
        BenchLatencyTable::default(),
        VeriCacheCurve::default(),
    );
    cfg.scheduled_params_toml =
        BTreeMap::from([(1, "max_batch_tokens = 0\n".to_owned()), (2, updated_toml)]);
    let events = vec![AnonymizedRequestEvent {
        request_id: 1,
        arrival_us: 0,
        tenant_id: "t0".to_owned(),
        prompt_tokens: 96,
        output_tokens: 4,
        shared_prefix_id: None,
        shared_prefix_tokens: 0,
        turn_end_tokens: Vec::new(),
        abort_after_tokens: None,
        media_spans: Vec::new(),
    }];
    let factory = StarterSchedulerFactory::default_starter().unwrap();
    let rep = run_trace_replay(factory, &events, &cfg).unwrap();
    assert_eq!(rep.completed, 1);
    assert_eq!(rep.leaked_pages, 0);
}

#[test]
fn lpm_admission_never_starves_aged_zero_hit_request_under_per_tenant_cap() {
    // Seed a shared prefix first so subsequent prefix-hit requests get 32-token cache hits,
    // while an older 0-hit request from a capped tenant ages past `max_waiting_steps_before_boost`.
    // With `max_batch_seqs = 1`, once both the older 0-hit request and newer prefix-hit requests
    // become boosted, the older 0-hit request MUST be admitted strictly oldest-first (bounded wait).
    let mut events = vec![
        AnonymizedRequestEvent {
            request_id: 1,
            arrival_us: 0,
            tenant_id: "t-seed".to_owned(),
            prompt_tokens: 48,
            output_tokens: 8,
            shared_prefix_id: Some(4242),
            shared_prefix_tokens: 32,
            turn_end_tokens: Vec::new(),
            abort_after_tokens: None,
            media_spans: Vec::new(),
        },
        // Arrives right after seed: 0 prefix hits, must wait behind seed and NOT be starved!
        AnonymizedRequestEvent {
            request_id: 2,
            arrival_us: 100,
            tenant_id: "t-seed".to_owned(),
            prompt_tokens: 40,
            output_tokens: 4,
            shared_prefix_id: None,
            shared_prefix_tokens: 0,
            turn_end_tokens: Vec::new(),
            abort_after_tokens: None,
            media_spans: Vec::new(),
        },
    ];
    // Flood with many later prefix-hit requests from another tenant.
    for idx in 3..=12u64 {
        events.push(AnonymizedRequestEvent {
            request_id: idx,
            arrival_us: idx * 100,
            tenant_id: "t-hot".to_owned(),
            prompt_tokens: 48,
            output_tokens: 6,
            shared_prefix_id: Some(4242),
            shared_prefix_tokens: 32,
            turn_end_tokens: Vec::new(),
            abort_after_tokens: None,
            media_spans: Vec::new(),
        });
    }

    let mut params =
        StarterParams::from_toml_str(STARTER_PARAMS_TOML, "starter").expect("starter params");
    params.max_batch_seqs = 1;
    params.per_tenant_max_active = 1;
    params.max_waiting_steps_before_boost = 4;
    params.prefer_prefix_hit_admission = true;
    params.min_prefix_cache_tokens = 16;

    let cfg = SimRunConfig::new(
        vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 16,
        }],
        32,
        0,
        256,
        BenchLatencyTable::default(),
        VeriCacheCurve::default(),
    );
    let rep = run_trace_replay(StarterSchedulerFactory::new(params).unwrap(), &events, &cfg)
        .expect("anti-starvation replay");
    assert_eq!(rep.completed, events.len());
    assert_eq!(rep.rejected, 0);
    assert_eq!(rep.leaked_pages, 0);
    assert!(rep.dram_hit_pages > 0);
    // Without oldest-first ordering among boosted entries, request 2 would sit behind all 10
    // prefix-hit requests (~70+ steps). With oldest-first boosted ordering, max wait stays tight.
    assert!(
        rep.max_wait_steps <= 65,
        "aged 0-hit request must not starve behind younger boosted prefix-hit flood (max_wait={})",
        rep.max_wait_steps
    );
}
