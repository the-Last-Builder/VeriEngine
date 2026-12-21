//! Execute the published launch tables and rank offsets against their
//! actual canonical PTX. The CPU collective uses a left-to-right FP32 sum.
#[path = "../../../../verikernel/cli/tests/step_cert/fixtures.rs"]
mod fixtures;

use super::{
    catalog::{Entry, layout},
    execution::{count, execute},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use verikernel_check::{Verdict, verify};
use verikernel_cli::{sha256_hex, step_graph::package_step};
use verikernel_sim::ptx::parse_ptx;

fn entries(dir: &Path, binding: &Value) -> BTreeMap<String, Entry> {
    let mut table = BTreeMap::new();
    for record in binding["kernels"].as_array().unwrap() {
        let frame = |key: &str| {
            let digest = record[key].as_str().unwrap();
            let bytes = fs::read(dir.join("proof/frames").join(digest)).unwrap();
            assert_eq!(sha256_hex(&bytes), digest);
            bytes
        };
        let (s, p, l) = (frame("spec"), frame("program"), frame("launch"));
        let Verdict::Pass(k) = verify(&s, &p, &l, None).verdict else {
            panic!("invalid published kernel")
        };
        assert_eq!(sha256_hex(k.emit()), record["ptx"]);
        let (geometry, ports) = layout(&s, &l);
        let module = parse_ptx(std::str::from_utf8(k.emit()).unwrap()).unwrap();
        let digest = record["cubin"].as_str().unwrap().to_owned();
        assert_eq!(sha256_hex(&fs::read(dir.join(&digest)).unwrap()), digest);
        let entry = table.entry(digest).or_insert_with(|| Entry {
            module,
            launches: BTreeMap::new(),
        });
        entry.launches.insert(geometry, ports);
    }
    table
}

#[test]
fn published_starters_match_the_cli_and_execute_every_specialization() {
    let case = fixtures::Case::new();
    for (task, artifact, expected) in [
        (
            "step",
            "step_graph.json",
            &include_bytes!("../../../step-graph/starter_graph.json")[..],
        ),
        (
            "residual",
            "candidates/residual_add.json",
            &include_bytes!("../../candidate.json")[..],
        ),
    ] {
        let dir = case.dir.join(task);
        let status = std::process::Command::new(env!("CARGO_BIN_EXE_kernel-artifacts"))
            .args([task, "sm_120"])
            .arg(&dir)
            .status()
            .unwrap();
        assert!(status.success());
        let out = dir.join("bundle");
        assert_eq!(fs::read(out.join(artifact)).unwrap(), expected);
        let load = |file: &str| {
            serde_json::from_slice::<Value>(&fs::read(out.join(file)).unwrap()).unwrap()
        };
        let graph = load("step_graph.json");
        let record = load("bindings.json");
        let ops = graph["ops"].as_array().unwrap();
        assert_eq!(record["kernels"].as_array().unwrap().len(), 64 * ops.len());
        assert!(
            ops.iter()
                .all(|op| op["launches"].as_array().unwrap().len() == 1)
        );
        let table = entries(&out, &record);
        for rows in 1..=64 {
            let size = 32 * rows;
            let data: Vec<_> = (0..size * 2)
                .map(|i| f32::from(u16::try_from(i % 103).unwrap()) / 16. - 3.)
                .collect();
            let (left, right) = data.split_at(size);
            let mut mem = if task == "step" {
                vec![
                    left.to_vec(),
                    vec![f32::NAN; size * 2],
                    vec![f32::NAN; size],
                ]
            } else {
                vec![data.clone(), vec![f32::NAN; size]]
            };
            execute(&graph, false, &table, &[rows], &mut mem);
            let actual = mem.last().unwrap();
            for (i, &v) in actual.iter().enumerate() {
                let result = left[i] + if task == "step" { left[i] } else { right[i] };
                assert_eq!(
                    v.to_bits(),
                    result.to_bits(),
                    "{task} row count {rows} element {i}"
                );
            }
        }
    }
}

#[test]
fn column_products_and_rank_reductions_match_the_unpartitioned_projection() {
    for (ranks, add) in [(1usize, 0), (3, 1), (32, 2)] {
        let mut case = fixtures::Case::new();
        let mut op = case.input["stages"][2].clone();
        op["bindings"] = json!([{"slot":0,"access":"In"},{"slot":1,"access":"Out"}]);
        let columns = ranks * 2;
        let budget = ranks + (ranks - 1) * add;
        let split = &mut op["reduction"];
        split["ends"] = json!((1..=ranks).map(|r| r * 2).collect::<Vec<_>>());
        split["world_size"] = json!(ranks);
        split["add_error"] = json!(add);
        split["total_error"] = json!(budget);
        case.input["stages"] = json!([op]);
        case.input["slots"] = json!([
            {"name":"terms","dtype":"F32","shape":[{"Fixed":columns}],"role":"Input"},
            {"name":"result","dtype":"F32","shape":[{"Fixed":1}],"role":"Output"}
        ]);
        case.input["writes"] = json!([]);
        let out = case.dir.join("projection");
        package_step(&case.save(), &out, "ptxas").unwrap();
        let binding =
            serde_json::from_slice(&fs::read(out.join("bindings.json")).unwrap()).unwrap();
        let graph = fs::read(out.join("step_graph.json")).unwrap();
        let validated = veriengine::step::verify(serde_json::from_slice(&graph).unwrap()).unwrap();
        let graph = serde_json::to_value(validated.graph()).unwrap();
        let table = entries(&out, &binding);

        // One row of X and one column of V. Both the sharded FP32
        // products and the independent FP64 reference use these weights.
        let column_error = 2f64.powi(-20);
        let product_error = 2f64.powi(-23);
        let mut exact = 0.;
        let mut products = Vec::new();
        for j in 0..columns {
            let v = f32::from(u16::try_from((j * 11 + 7) % 47).unwrap()) / 24. - 1.;
            let mut local = 0f32;
            let mut ideal = 0f64;
            for (d, x) in [0.173f32, -0.381, 0.769].into_iter().enumerate() {
                let w = f32::from(u16::try_from((j * 13 + 7 * d) % 37).unwrap()) / 37. - 0.5;
                local += x * w;
                ideal += f64::from(x) * f64::from(w);
            }
            assert!((f64::from(local) - ideal).abs() <= column_error);
            let product = local * v;
            assert!((f64::from(product) - f64::from(local) * f64::from(v)).abs() <= product_error);
            products.push(product);
            exact += ideal * f64::from(v);
        }
        let serial = products
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| s[0] + s[1])
            .reduce(|a, b| a + b)
            .unwrap();
        let mut mem = vec![products, vec![f32::NAN]];
        execute(&graph, false, &table, &[1], &mut mem);
        let actual = mem[1][0];
        assert_eq!(actual.to_bits(), serial.to_bits());
        let allowed = f64::from(u32::try_from(budget).unwrap()) * 2f64.powi(-18)
            + f64::from(u32::try_from(columns).unwrap()) * (column_error + product_error);
        assert!((f64::from(actual) - exact).abs() <= allowed);
    }
}

#[test]
fn bucketed_partial_sums_feed_consecutive_page_updates() {
    let mut case = fixtures::Case::new();
    let stride = 4096 / 4;
    let mut state: Vec<_> = (0..stride * 8)
        .map(|i| f32::from_bits(0x7fc00001 | u32::try_from(i).unwrap()))
        .collect();
    for page in 0..8 {
        state[page * stride] = -0.0;
    }
    // Revisit page 2 to check both the previous value and the next one.
    for (i, page) in [2, 7, 0, 2].into_iter().enumerate() {
        let rows = 1 + i % 2;
        if i == 2 {
            // Change both the implementation and dispatch between steps.
            case.input["stages"][0]["grid_from_axis"] = json!(true);
            case.input["stages"][0]["buckets"] = json!([
                fixtures::guard("grid1", 1, 1),
                fixtures::guard("grid2", 2, 2)
            ]);
        }
        case.input["stages"][2]["buckets"] = json!([
            fixtures::guard("reduce", 1, 1),
            fixtures::guard("reduce", 2, 2)
        ]);
        case.input["stages"][3]["bindings"][1]["page"] = json!(page);
        case.input["writes"][0]["index"] = json!(page);
        let out = case.dir.join(format!("step-{i}"));
        package_step(&case.save(), &out, "ptxas").unwrap();
        let json = |path: &str| {
            serde_json::from_slice::<Value>(&fs::read(out.join(path)).unwrap()).unwrap()
        };
        let binding = json("bindings.json");
        assert_eq!(binding["frame_bytes"], 4 * stride);
        let g = json("step_graph.json");
        let table = entries(&out, &binding);
        let shift = f32::from(u16::try_from(i).unwrap()) / 16.;
        let source = vec![0.1f32 + shift, -0.0625, 0.75, -0.35];
        let ideal = source.iter().map(|&x| f64::from(x)).sum::<f64>();
        let values = vec![-0.0f32, 0.75][..rows].to_vec();
        let mut mem: Vec<_> = g["buffers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| match b["name"].as_str().unwrap() {
                "source" => source.clone(),
                "values" => values.clone(),
                _ => vec![f32::NAN; count(b, &[rows])],
            })
            .collect();
        mem.push(state.clone());
        execute(&g, false, &table, &[rows], &mut mem);
        let out = mem.pop().unwrap();
        assert_eq!(mem[3][0].to_bits(), state[page * stride].to_bits());
        assert!(
            mem[5]
                .iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(mem[2][0].to_bits(), out[page * stride].to_bits());
        assert!((f64::from(out[page * stride]) - ideal).abs() <= 3. * 2f64.powi(-18));
        for (index, (old, new)) in state.iter().zip(&out).enumerate() {
            if index != page * stride {
                assert_eq!(old.to_bits(), new.to_bits(), "step {i}, word {index}");
            }
        }
        state = out;
    }
}
