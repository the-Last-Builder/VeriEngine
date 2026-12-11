#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde::Deserialize;
use std::path::PathBuf;
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid};

#[derive(Debug, Deserialize)]
struct SiliconReport {
    device_name: String,
    compute_capability: String,
    driver_version: i32,
    cases: Vec<SiliconCase>,
}

#[derive(Debug, Deserialize)]
struct SiliconCase {
    name: String,
    out_bytes: usize,
    ptx: String,
    u32_words: Vec<u32>,
}

#[test]
fn simulator_matches_real_sm120_silicon_bit_for_bit() {
    let json_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sm120_silicon_vectors.json");
    let raw = std::fs::read_to_string(&json_path)
        .expect("missing golden sm_120 silicon calibration vectors JSON");
    let report: SiliconReport =
        serde_json::from_str(&raw).expect("valid sm_120 silicon calibration JSON");

    assert!(
        report.compute_capability.starts_with("12."),
        "expected Blackwell sm_120 silicon (12.x), got {} ({}, driver {})",
        report.compute_capability,
        report.device_name,
        report.driver_version
    );
    assert_eq!(
        report.cases.len(),
        7,
        "expected all 7 calibrated micro-kernels"
    );

    for case in &report.cases {
        let module = parse_ptx(&case.ptx)
            .unwrap_or_else(|e| panic!("failed to parse silicon PTX `{}`: {e:?}", case.name));

        let mut cfg = SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            ..Default::default()
        };
        cfg.buffers
            .insert("out_ptr".to_string(), vec![0u8; case.out_bytes]);

        let sim_out = simulate_grid(&module, &case.name, &cfg)
            .unwrap_or_else(|e| panic!("simulator trapped on silicon case `{}`: {e}", case.name));
        let bytes = &sim_out.buffers["out_ptr"];
        assert_eq!(bytes.len(), case.out_bytes);

        let sim_words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(sim_words.len(), case.u32_words.len());

        let mut mismatches = Vec::new();
        for (idx, (&hw, &sim)) in case.u32_words.iter().zip(sim_words.iter()).enumerate() {
            if hw != sim {
                mismatches.push(format!(
                    "word[{idx}] (lane {}, reg {}): hw=0x{hw:08x} ({:.6}) vs sim=0x{sim:08x} ({:.6})",
                    idx / (sim_words.len() / 32),
                    idx % (sim_words.len() / 32),
                    f32::from_bits(hw),
                    f32::from_bits(sim)
                ));
                if mismatches.len() >= 12 {
                    break;
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "BIT-EXACT SILICON MISMATCH on `{}` ({} CC {}):\n{}",
            case.name,
            report.device_name,
            report.compute_capability,
            mismatches.join("\n")
        );
    }
}
