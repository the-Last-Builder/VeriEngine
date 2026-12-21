use super::fixtures::{Case, guard};
use serde_json::{Value as Json, json};
use std::{fs, process::Command};
use verikernel::{Launch, SwizzleKind, TargetArch, build};
use verikernel_check::step_cert::Issue;
use verikernel_cli::step_graph::{Error, package_step, verify_step};
use verimath::{Contract, Real, Tensor, Value, function};

#[test]
fn independent_axes_dispatch_to_their_own_dimension_parameters() {
    let mut case = Case::new();
    let max = u64::from(u32::MAX);
    case.input["domains"] = json!([{"name":"rows","max":2},{"name":"span","max":max}]);
    let st = &mut case.input["stages"][1];
    st["axis"] = json!(1);
    st["buckets"] = json!([guard("copy4", 1, max - 1), guard("copy4", max, max)]);
    let dir = case.dir.join("bundle");
    package_step(&case.save(), &dir, "ptxas").unwrap();
    let graph: Json =
        serde_json::from_slice(&fs::read(dir.join("step_graph.json")).unwrap()).unwrap();
    let ops = &graph["ops"];
    assert_eq!(ops[0]["launches"][0]["when"]["param"], 2);
    assert_eq!(
        ops[1]["launches"][1]["when"],
        json!({"min":max,"max":max,"param":3})
    );
    case.input["stages"][1]["buckets"][0]["max"] = json!(max - 2);
    let err = verify_step(&case.save()).unwrap_err();
    assert!(matches!(err,Error::Check(e) if e.stage==1 && e.issue==Issue::Gap{bucket:1}));
    case.input["domains"][1]["max"] = json!(max + 1);
    assert!(
        matches!(verify_step(&case.save()), Err(Error::Check(e)) if e.issue==Issue::InvalidAxis)
    );
}

#[test]
fn malformed_guard_and_undeclared_predicate_are_not_ignored() {
    let mut case = Case::new();
    case.input["stages"][0]["buckets"][0]["when"] = json!({"param":1,"min":1,"max":1});
    assert!(
        matches!(verify_step(&case.save()), Err(Error::Input(e)) if e.contains("unknown field"))
    );
    for (lo, hi) in [(0, 1), (2, 1), (1, u64::MAX)] {
        case.input["stages"][0]["buckets"][0] = guard("copy1", lo, hi);
        assert!(
            matches!(verify_step(&case.save()), Err(Error::Check(e)) if e.issue==Issue::OutOfDomain{bucket:0})
        );
    }
}

#[test]
fn capacity_and_address_space_must_cover_full_physical_pages() {
    let mut case = Case::new();
    case.input["slots"][3]["shape"] = json!([{"Fixed":1u64<<32}]);
    case.input["slots"][3]["role"] = json!({"Paged":{"capacity":u32::MAX}});
    assert!(
        matches!(verify_step(&case.save()), Err(Error::Check(e)) if e.issue==Issue::Frame{slot:3})
    );
    case.input["slots"][3]["shape"] = json!([{"Fixed":u64::MAX}]);
    assert!(
        matches!(verify_step(&case.save()), Err(Error::Check(e)) if e.issue==Issue::Frame{slot:3})
    );
}

#[function(outputs(y))]
fn matrix(x: Value<Real, 2>) -> Value<Real, 2> {
    x
}

#[test]
fn inconclusive_kernel_is_never_packaged() {
    let mut case = Case::new();
    let t = Tensor::f32([16, 16]);
    let formula = matrix::freeze(matrix::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let kernel = build(
        &formula,
        Launch::scalar("tiled", TargetArch::Sm120),
        |k, op| {
            let _map = k.tensor_map_2d(op.ports().x, [16, 16], SwizzleKind::Linear, false)?;
            Ok(())
        },
    )
    .unwrap();
    let (s, p, l) = kernel.frames();
    for (ext, bytes) in [("s", s), ("p", p), ("l", l)] {
        fs::write(case.dir.join(format!("matrix.{ext}")), bytes).unwrap();
    }
    let shape = json!([{"Fixed":16},{"Fixed":16}]);
    case.input["slots"] = json!([
        {"name":"source","role":"Input","shape":shape,"dtype":"F32"},
        {"name":"result","role":"Output","shape":shape,"dtype":"F32"}
    ]);
    case.input["stages"] = json!([{"name":"tiled","bindings":[
        {"slot":0,"access":"In"},{"slot":1,"access":"Out"}],
        "axis":0,"buckets":[guard("matrix",1,2)]}]);
    case.input["writes"] = json!([]);
    let out = case.dir.join("bundle");
    let result = Command::new(env!("CARGO_BIN_EXE_verikernel"))
        .args(["package-step", "--manifest"])
        .arg(case.save())
        .arg("--out-dir")
        .arg(&out)
        .args(["--ptxas", "unavailable", "--json"])
        .output()
        .unwrap();
    let report: Json = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(result.status.code(), Some(2), "{report}");
    assert_eq!(report["verdict"], "INCONCLUSIVE");
    assert!(!out.exists());
}
