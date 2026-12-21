use super::file;
use super::fixtures::{Case, guard};
use serde_json::json;
use verikernel_check::step_cert::{Issue, StepError};
use verikernel_cli::step_graph::{Error, package_step, verify_step};

#[test]
fn sdk_layout_rejects_unused_storage_and_invalid_identifiers() {
    for role in [
        json!("Input"),
        json!("Scratch"),
        json!({"Paged":{"capacity":1}}),
    ] {
        let mut case = Case::new();
        case.input["slots"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"unreferenced","role":role,"dtype":"F32","shape":[{"Fixed":1}]}));
        assert!(
            matches!(verify_step(&case.save()),Err(Error::Input(e)) if e.contains("never bound"))
        );
    }
    for name in ["", "../other", "total", "specialize"] {
        let mut case = Case::new();
        case.input["stages"][1]["name"] = json!(name);
        assert!(matches!(verify_step(&case.save()), Err(Error::Input(_))));
    }
}

#[test]
fn repeated_updates_to_one_page_compose_with_a_second_state() {
    let mut case = Case::new();
    let spec = &mut case.input;
    let mut extra = spec["slots"][3].clone();
    extra["name"] = json!("auxiliary");
    spec["slots"].as_array_mut().unwrap().push(extra);
    for (index, slot, page) in [(8, 3, 2), (9, 7, 0)] {
        let mut out = spec["slots"][4].clone();
        out["name"] = json!(format!("observation_{index}"));
        spec["slots"].as_array_mut().unwrap().push(out);
        let mut layer = spec["stages"][3].clone();
        layer["name"] = json!(format!("update_{index}"));
        layer["bindings"][1] = json!({"slot":slot,"page":page,"access":"InOut"});
        layer["bindings"][2]["slot"] = json!(index);
        spec["stages"].as_array_mut().unwrap().push(layer);
    }
    spec["writes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"slot":7,"index":0}));
    let out = case.dir.join("bundle");
    let report = package_step(&case.save(), &out, "ptxas").unwrap();
    let graph = file(report.graph.unwrap());
    let calls = &graph["programs"][0]["calls"];
    assert_eq!(calls[3]["args"][1], calls[4]["args"][1]);
    assert_eq!(
        calls[5]["args"][1],
        json!({"State":{"state":1,"byte_offset":{"Const":0}}})
    );
    let record = file(out.join("bindings.json"));
    assert_eq!(record["pages"].as_array().unwrap().len(), 2);
    assert_eq!(record["writes"], case.input["writes"]);
    case.input["writes"].as_array_mut().unwrap().pop();
    assert!(matches!(verify_step(&case.save()), Err(Error::Check(_))));
}

#[test]
fn dynamic_grid_requires_an_exact_reconstruction_of_the_entire_launch_table() {
    let mut case = Case::new();
    let out = case.dir.join("bundle");
    // Both static tables are valid. The original changes the block size,
    // so a single expression for grid.x cannot reconstruct it.
    case.input["stages"][0]["grid_from_axis"] = json!(true);
    let bad = case.save();
    assert!(matches!(
        package_step(&bad, &out, "missing-assembler"),
        Err(Error::Check(StepError {
            stage: 0,
            issue: Issue::NonuniformGrid
        }))
    ));
    assert!(!out.exists());
    case.input["stages"][0]["buckets"] = json!([guard("grid1", 1, 1), guard("grid2", 2, 2)]);
    let report = package_step(&case.save(), &out, "ptxas").unwrap();
    let graph = file(report.graph.unwrap());
    let candidate = file(&report.candidates[0]);
    assert_eq!(candidate["launches"], graph["ops"][0]["launches"]);
    assert_eq!(candidate["launches"].as_array().unwrap().len(), 1);
    let launch = &candidate["launches"][0];
    assert!(launch["when"].is_null());
    assert_eq!(launch["action"]["Kernel"]["grid"][0], json!({"Param":2}));
    let record = file(out.join("bindings.json"));
    let pair = &record["kernels"];
    assert_ne!(pair[0]["launch"], pair[1]["launch"]);
    assert_eq!(pair[0]["ptx"], pair[1]["ptx"]);
    assert_eq!(pair[0]["cubin"], pair[1]["cubin"]);

    // Same shape and same grid with two different programs.
    case.input["stages"][0]["buckets"][0] = guard("copy1", 1, 1);
    assert!(matches!(
        verify_step(&case.save()),
        Err(Error::Check(StepError {
            issue: Issue::NonuniformGrid,
            ..
        }))
    ));
    // A constant grid cannot be generalized over a non-singleton interval.
    case.input["stages"][0]["grid_from_axis"] = json!(false);
    case.input["stages"][1]["grid_from_axis"] = json!(true);
    assert!(matches!(
        verify_step(&case.save()),
        Err(Error::Check(StepError {
            stage: 1,
            issue: Issue::NonuniformGrid
        }))
    ));
}

#[test]
fn each_rank_executes_one_collective_for_every_dispatch_shape() {
    let mut case = Case::new();
    case.input["stages"][2]["buckets"] = json!([guard("reduce", 1, 1), guard("reduce", 2, 2)]);
    let out = case.dir.join("bundle");
    let report = package_step(&case.save(), &out, "ptxas").unwrap();
    let graph = file(report.graph.unwrap());
    let candidate = file(&report.candidates[2]);
    assert_eq!(graph["programs"][0]["calls"][2]["lane"], 0);
    for op in [&graph["ops"][2], &candidate] {
        let launches = op["launches"].as_array().unwrap();
        assert_eq!(launches.len(), 4);
        for (i, pair) in launches.as_chunks::<2>().0.iter().enumerate() {
            let n = i + 1;
            assert_eq!(pair[0]["when"], json!({"min":n,"max":n,"param":2}));
            assert_eq!(pair[1]["when"], pair[0]["when"]);
            assert_eq!(pair[0]["action"]["Kernel"]["entry"], "sum_columns");
            assert_eq!(pair[1]["action"]["Collective"]["op"], "AllReduce");
        }
    }
}

fn packed() -> Case {
    let mut case = Case::new();
    let s = &mut case.input;
    s["slots"][0]["shape"] = json!([{"Fixed":2}]);
    s["slots"][1]["shape"] = json!([{"Fixed":2}]);
    let slots = s["slots"].as_array_mut().unwrap();
    slots.push(json!({"name":"right","role":"Scratch","dtype":"F32","shape":[{"Fixed":2}]}));
    slots.push(json!({"name":"pair","role":{"Concat":{"left":1,"right":7}},
        "dtype":"F32","shape":[{"Fixed":4}]}));
    s["stages"][1]["buckets"] = json!([guard("copy2", 1, 2)]);
    s["stages"][2]["bindings"][0]["slot"] = json!(8);
    let mut second = s["stages"][1].clone();
    second["name"] = json!("second");
    second["bindings"][1]["slot"] = json!(7);
    s["stages"].as_array_mut().unwrap().insert(2, second);
    case
}

#[test]
fn packed_scratch_preserves_distinct_offsets_through_reduction() {
    let case = packed();
    let out = case.dir.join("bundle");
    let bundle = package_step(&case.save(), &out, "ptxas").unwrap();
    let graph = file(bundle.graph.unwrap());
    let calls = &graph["programs"][0]["calls"];
    let a = &calls[1]["args"][1]["Buffer"];
    let b = &calls[2]["args"][1]["Buffer"];
    assert_eq!(a["buf"], b["buf"]);
    assert_eq!(a, &calls[3]["args"][0]["Buffer"]);
    assert_eq!(a["byte_offset"], json!({"Const":0}));
    assert_eq!(b["byte_offset"], json!({"Mul":[{"Const":4},{"Const":2}]}));
}

#[test]
fn packed_scratch_requires_both_producers_and_exclusive_equal_halves() {
    let mut case = packed();
    verify_step(&case.save()).unwrap();
    let original = case.input.clone();
    for (pointer, invalid) in [
        ("/slots/8/role/Concat/right", json!(1)),
        ("/slots/8/role/Concat/left", json!(0)),
        ("/slots/8/shape/0/Fixed", json!(3)),
        ("/slots/7/dtype", json!("Bf16")),
        ("/slots/7/shape/0/Fixed", json!(1)),
        ("/slots/8/role/Concat/right", json!(9)),
    ] {
        case.input = original.clone();
        *case.input.pointer_mut(pointer).unwrap() = invalid;
        assert!(
            matches!(verify_step(&case.save()), Err(Error::Check(e))
            if e.issue == Issue::InvalidSlot {slot: 8}),
            "{pointer}"
        );
    }
    case.input = original;
    case.input["stages"].as_array_mut().unwrap().swap(2, 3);
    assert!(matches!(verify_step(&case.save()), Err(Error::Check(e))
        if e.issue == Issue::Uninitialized {slot: 8}));
}
