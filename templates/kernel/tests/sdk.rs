#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Check the packaged wire format using only the public SDK and test facade.
//! The same canonical frames exercise the CLI's independent negative controls.

#[path = "../../../verikernel/cli/tests/step_cert/fixtures.rs"]
mod fixtures;

use serde_json::{Value, json};
use std::fs;
use veriengine::step::{StepGraph, verify, verify_swap_graph_compatible};
use veriengine_testing::opt::{OpCandidate, apply_patch, program_call_schedule};
use verikernel_cli::step_graph::package_step;

fn check(case: &fixtures::Case) {
    let out = case.dir.join("bundle");
    let report = package_step(&case.save(), &out, "ptxas").unwrap();
    let graph: StepGraph =
        serde_json::from_slice(&fs::read(report.graph.unwrap()).unwrap()).unwrap();
    let record: Value =
        serde_json::from_slice(&fs::read(out.join("bindings.json")).unwrap()).unwrap();
    assert_eq!(
        graph.paged_frame_bytes().unwrap(),
        record["frame_bytes"].as_u64()
    );
    for (plane, state) in record["pages"].as_array().unwrap().iter().enumerate() {
        assert_eq!(state["plane_offset"], plane * 128);
    }
    let verified = verify(graph).unwrap();
    let base = verified.graph();
    let schedule = program_call_schedule(base, "evaluate").unwrap();
    assert_eq!(schedule.len(), report.calls);
    assert!(
        schedule
            .iter()
            .all(|(_, lane, after)| *lane == 0 && after.is_empty())
    );
    for path in report.candidates {
        let c: OpCandidate = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let replacement = apply_patch(base, &c.op, &c.patch).unwrap();
        verify_swap_graph_compatible(base, replacement.graph()).unwrap();
    }
}

#[test]
fn mixed_step_and_all_bucket_patches_pass_sdk_verification() {
    let mut case = fixtures::Case::new();
    case.input["stages"][2]["buckets"] = json!([
        fixtures::guard("reduce", 1, 1),
        fixtures::guard("reduce", 2, 2)
    ]);
    check(&case);
}

#[test]
fn more_than_one_page_plane_shares_an_aligned_frame() {
    let mut case = fixtures::Case::new();
    let spec = &mut case.input;
    // 33 scalar planes each consume 128 bytes. The next physical page
    // starts at byte 8192 under the SDK's frame alignment.
    for i in 1..33 {
        let mut extra = spec["slots"][3].clone();
        extra["name"] = json!(format!("plane_{i}"));
        let mut prior = spec["slots"][4].clone();
        prior["name"] = json!(format!("before_{i}"));
        let slots = spec["slots"].as_array_mut().unwrap();
        let index = slots.len();
        slots.extend([extra, prior]);
        let mut layer = spec["stages"][3].clone();
        layer["name"] = json!(format!("write_{i}"));
        layer["bindings"][1] = json!({"slot":index,"page":i%8,"access":"InOut"});
        layer["bindings"][2]["slot"] = json!(index + 1);
        spec["stages"].as_array_mut().unwrap().push(layer);
        spec["writes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"slot":index,"index":i%8}));
    }
    check(&case);
    let g: Value =
        serde_json::from_slice(&fs::read(case.dir.join("bundle/step_graph.json")).unwrap())
            .unwrap();
    assert_eq!(
        g["programs"][0]["calls"][3]["args"][1]["State"]["byte_offset"]["Const"],
        16384
    );
}

#[test]
fn wide_read_only_plane_can_cross_an_alignment_boundary() {
    let mut case = fixtures::Case::new();
    let state = json!({"name":"source","role":{"Paged":{"capacity":4}},
        "dtype":"F32","shape":[{"Fixed":1025}]});
    let result = json!({"name":"result","role":"Output","dtype":"F32","shape":[{"Fixed":1}]});
    case.input["slots"] = json!([state, result]);
    case.input["stages"] = json!([{"name":"first","axis":0,
        "bindings":[{"slot":0,"access":"In","page":3},{"slot":1,"access":"Out"}],
        "buckets":[fixtures::guard("wide",1,2)]}]);
    case.input["writes"] = json!([]);
    check(&case);
    let g: Value =
        serde_json::from_slice(&fs::read(case.dir.join("bundle/step_graph.json")).unwrap())
            .unwrap();
    assert_eq!(
        g["programs"][0]["calls"][0]["args"][0]["State"]["byte_offset"]["Const"],
        3 * 8192
    );
}

#[test]
fn different_axes_can_tile_a_producer_and_a_consumer() {
    let mut case = fixtures::Case::new();
    case.input["domains"] = json!([{"name":"rows","max":2},{"name":"span","max":u32::MAX}]);
    case.input["stages"][1]["axis"] = json!(1);
    case.input["stages"][1]["buckets"] = json!([
        fixtures::guard("copy4", 1, 7),
        fixtures::guard("copy4", 8, u64::from(u32::MAX))
    ]);
    case.input["stages"][2]["buckets"] = json!([
        fixtures::guard("reduce", 1, 1),
        fixtures::guard("reduce", 2, 2)
    ]);
    check(&case);
}
