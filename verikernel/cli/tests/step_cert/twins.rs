use super::fixtures::{Case, guard};
use serde_json::{Value, json};
use std::fs;
use verikernel_check::step_cert::Issue;
use verikernel_cli::step_graph::{Error, verify_step};

fn reject(change: impl FnOnce(&mut Value), stage: usize, expected: Issue) {
    let mut case = Case::new();
    verify_step(&case.save()).unwrap();
    change(&mut case.input);
    let err = verify_step(&case.save()).unwrap_err();
    let Error::Check(failure) = err else {
        panic!("unexpected rejection {err:?}")
    };
    assert_eq!((failure.stage, failure.issue), (stage, expected));
}

#[test]
fn pass_across_consecutive_steps_with_distinct_active_pages() {
    let mut case = Case::new();
    for page in [0, 2, 5, 2, 7] {
        case.input["stages"][3]["bindings"][1]["page"] = json!(page);
        case.input["writes"][0]["index"] = json!(page);
        let report = verify_step(&case.save()).unwrap();
        assert_eq!((report.calls, report.slots, report.buckets), (4, 7, 5));
        assert_eq!(report.target_sm, "sm_120");
    }
}

#[test]
fn gap_overlap_outside_and_empty_domain_fail() {
    reject(
        |s| s["stages"][0]["buckets"] = json!([guard("copy1", 1, 1)]),
        0,
        Issue::Gap { bucket: 1 },
    );
    reject(
        |s| s["stages"][0]["buckets"][1]["min"] = json!(1),
        0,
        Issue::Conflict { bucket: 1 },
    );
    reject(
        |s| s["stages"][0]["buckets"][1]["max"] = json!(3),
        0,
        Issue::OutOfDomain { bucket: 1 },
    );
    reject(|s| s["domains"][0]["max"] = json!(0), 0, Issue::InvalidAxis);
    reject(
        |s| s["stages"][1]["buckets"] = json!([guard("copy4", 2, 2)]),
        1,
        Issue::Gap { bucket: 0 },
    );
}

#[test]
fn complete_guards_must_refine_the_actual_kernel_shape() {
    reject(
        |s| s["stages"][0]["buckets"][1] = guard("copy1", 2, 2),
        0,
        Issue::Contract { bucket: 1 },
    );
    reject(
        |s| s["stages"][0]["buckets"] = json!([guard("copy1", 1, 2)]),
        0,
        Issue::Contract { bucket: 0 },
    );
    reject(
        |s| s["slots"][1]["dtype"] = json!("Bf16"),
        1,
        Issue::Contract { bucket: 0 },
    );
}

#[test]
fn frame_write_set_cannot_be_dropped_enlarged_or_redirected() {
    reject(|s| s["writes"] = json!([]), 3, Issue::Frame { slot: 3 });
    reject(
        |s| {
            s["writes"]
                .as_array_mut()
                .unwrap()
                .push(json!({"slot":3,"index":4}))
        },
        4,
        Issue::Frame { slot: 3 },
    );
    reject(
        |s| {
            s["writes"]
                .as_array_mut()
                .unwrap()
                .push(json!({"slot":3,"index":2}))
        },
        4,
        Issue::Frame { slot: 3 },
    );
    for bad in [8, u32::MAX] {
        reject(
            |s| {
                s["stages"][3]["bindings"][1]["page"] = json!(bad);
                s["writes"][0]["index"] = json!(bad);
            },
            3,
            Issue::Frame { slot: 3 },
        );
    }
    reject(
        |s| s["stages"][3]["bindings"][1]["page"] = json!(3),
        3,
        Issue::Frame { slot: 3 },
    );
    reject(
        |s| s["stages"][3]["bindings"][1]["access"] = json!("Out"),
        3,
        Issue::Frame { slot: 3 },
    );
    reject(
        |s| {
            s["stages"][3]["bindings"][1]["access"] = json!("In");
            s["writes"] = json!([])
        },
        3,
        Issue::Contract { bucket: 0 },
    );
}

#[test]
fn shared_scratch_has_an_ordered_producer_and_no_aliases() {
    reject(
        |s| s["stages"].as_array_mut().unwrap().swap(1, 2),
        1,
        Issue::Uninitialized { slot: 1 },
    );
    reject(
        |s| s["stages"][1]["bindings"][1]["slot"] = json!(0),
        1,
        Issue::Access { slot: 0 },
    );
    reject(
        |s| s["stages"][2]["bindings"][1]["slot"] = json!(1),
        2,
        Issue::Aliased { slot: 1 },
    );
    reject(
        |s| {
            s["slots"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":"missing","role":"Output",
        "dtype":"F32","shape":[{"Fixed":1}]}))
        },
        4,
        Issue::OutputMissing { slot: 7 },
    );
}

#[test]
fn reject_shard_gaps_and_wrong_rank_count() {
    for ends in [json!([1, 4]), json!([2, 5]), json!([2]), json!([2, 2, 4])] {
        reject(
            |s| s["stages"][2]["reduction"]["ends"] = ends,
            2,
            Issue::ShardPartition,
        );
    }
    reject(
        |s| s["stages"][2]["reduction"]["world_size"] = json!(0),
        2,
        Issue::ShardPartition,
    );
}

#[test]
fn same_abi_different_certified_formula_is_not_a_partial_sum() {
    reject(
        |s| s["stages"][2]["buckets"][0] = guard("first", 1, 2),
        2,
        Issue::ShardSum { bucket: 0 },
    );
}

#[test]
fn reduction_checks_combined_error_overflow_and_local_policy() {
    reject(
        |s| s["stages"][2]["reduction"]["total_error"] = json!(2),
        2,
        Issue::ErrorBudget,
    );
    reject(
        |s| s["stages"][2]["reduction"]["add_error"] = json!(u64::MAX),
        2,
        Issue::ErrorBudget,
    );
    reject(
        |s| s["stages"][2]["reduction"]["local_error"] = json!(0),
        2,
        Issue::ShardSum { bucket: 0 },
    );
    reject(
        |s| s["stages"][2]["reduction"]["exponent"] = json!(-19),
        2,
        Issue::ShardSum { bucket: 0 },
    );
}

#[test]
fn fp32_rounding_must_fit_the_per_addition_budget() {
    reject(
        |s| s["stages"][2]["reduction"]["add_error"] = json!(0),
        2,
        Issue::ErrorBudget,
    );
    for (ranks, add, pass) in [
        (1u64, 0u64, true),
        (3, 1, true),
        (32, 1, false),
        (32, 2, true),
    ] {
        let mut case = Case::new();
        let mut stage = case.input["stages"][2].clone();
        stage["bindings"] = json!([{"slot":0,"access":"In"},{"slot":1,"access":"Out"}]);
        let split = &mut stage["reduction"];
        split["ends"] = json!((1..=ranks).map(|i| 2 * i).collect::<Vec<_>>());
        split["world_size"] = json!(ranks);
        split["add_error"] = json!(add);
        split["total_error"] = json!(ranks + (ranks - 1) * add);
        case.input["stages"] = json!([stage]);
        case.input["slots"] = json!([
            {"name":"data","dtype":"F32","shape":[{"Fixed":2*ranks}],"role":"Input"},
            {"name":"result","dtype":"F32","shape":[{"Fixed":1}],"role":"Output"}
        ]);
        case.input["writes"] = json!([]);
        let result = verify_step(&case.save());
        if pass {
            result.unwrap();
        } else {
            assert!(matches!(result,Err(Error::Check(e)) if e.issue==Issue::ErrorBudget));
        }
    }
}

#[test]
fn mismatched_architecture_and_damaged_frames_fail_closed() {
    reject(
        |s| s["target_sm"] = json!("sm_120a"),
        0,
        Issue::WrongTarget { bucket: 0 },
    );
    let case = Case::new();
    fs::write(case.dir.join("copy2.p"), b"invalid program").unwrap();
    let err = verify_step(&case.save()).unwrap_err();
    assert!(matches!(err,Error::Check(e) if e.issue == Issue::InvalidKernel { bucket:1 }));
}
