//! This is a measurement, not a proof gate. Run with --nocapture and time the
//! BEGIN/REPLAY pairs from the caller so no clocks enter the pure Rust crate.
//! END also includes individual replay of the failed programs for diagnostics.
use super::*;
use std::{collections::BTreeMap, fs, path::Path};
use verikernel_certified::general::{
    check_general_program_with_context_and_certs, check_program_obligation_cert,
};

#[derive(Default, Debug)]
struct Counts {
    emitted: usize,
    checked: usize,
    missing: usize,
}

#[derive(Default)]
struct Report {
    kinds: BTreeMap<&'static str, Counts>,
    gaps: BTreeMap<(&'static str, &'static str), usize>,
    nodes: BTreeMap<&'static str, usize>,
    lifted: usize,
    emitted: usize,
    passed: usize,
    verified: usize,
}

impl Report {
    fn node(&mut self, cert: &Cert) {
        let name = match cert {
            Cert::FastProve => "FastProve",
            Cert::Farkas { .. } => "Farkas",
            Cert::CaseSplit {
                le_branch,
                gt_branch,
                ..
            } => {
                self.node(le_branch);
                self.node(gt_branch);
                "CaseSplit"
            }
            Cert::EuclideanDef { inner, .. } => {
                self.node(inner);
                "EuclideanDef"
            }
            Cert::Conjunction { parts } => {
                for p in parts {
                    self.node(p);
                }
                "Conjunction"
            }
            Cert::DisjElim { branches, .. } => {
                for b in branches {
                    self.node(b);
                }
                "DisjElim"
            }
            Cert::WitnessInst { inner, .. } => {
                self.node(inner);
                "WitnessInst"
            }
        };
        *self.nodes.entry(name).or_default() += 1;
    }

    fn run(&mut self, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) -> Result<String, String> {
        let (program, domain) = lift_ptx_with_context(ptx, spec, launch)?;
        self.lifted += 1;
        let p = domain.program_arith_context()?;
        let threads = program.launch.block_threads;
        let ctx = program_domain(&p, threads).ok_or("invalid arithmetic contract")?;
        let obs = emit_verified_obligations(&program.body, &program.launch)
            .map_err(|e| format!("structural: {e:?}"))?;
        self.emitted += 1;
        let certs = obs
            .iter()
            .map(|ob| program_candidate(ob, &ctx, &p, threads).unwrap_or(Cert::FastProve))
            .collect();
        let result = check_general_program_with_context_and_certs(&program, &p, &certs);
        eprintln!("REPLAY {} {result:?}", launch.entry);
        if let Ok(n) = result {
            assert_eq!(n, obs.len());
            self.passed += 1;
            self.verified += n;
        }
        let mut holes = BTreeMap::<_, usize>::new();
        for (ob, cert) in obs.iter().zip(certs) {
            let kind = describe(ob).0;
            let count = self.kinds.entry(kind).or_default();
            count.emitted += 1;
            if result.is_ok() || check_program_obligation_cert(ob, &p, threads, &cert) {
                count.checked += 1;
                self.node(&cert);
            } else {
                count.missing += 1;
                let gap = gap_class(ob, Some(&domain));
                *self.gaps.entry((kind, gap)).or_default() += 1;
                let misses = holes.entry((kind, gap)).or_default();
                if *misses == 0 && std::env::var_os("VK_ARITH_DIAGNOSTICS").is_some() {
                    eprintln!("GAP {kind} {gap} {ob:?} {cert:?}");
                    if holes.len() == 1 {
                        eprintln!("DOMAIN {p:?}");
                    }
                }
                *holes.entry((kind, gap)).or_default() += 1;
            }
        }
        Ok(format!(
            "replay={result:?} emitted={} missing={holes:?}",
            obs.len()
        ))
    }
}

// Classify the syntax of missing proofs, not the truth of any extra assumptions.
fn gap_class(ob: &ArithObligation, domain: Option<&LiftedSafetyContext>) -> &'static str {
    use ArithObligation::*;
    let expressions: Vec<&LinearExpr> = match ob {
        GlobalAccessDisjoint {
            site_id,
            other_site_id,
            ..
        } if site_id == other_site_id => return "two-thread self-store",
        GlobalAccessDisjoint { .. } => return "global pair",
        SharedAccessDisjoint {
            swizzle,
            other_swizzle,
            ..
        } if *swizzle != SwizzleKind::Linear || *other_swizzle != SwizzleKind::Linear => {
            return "shared swizzle pair";
        }
        SharedAccessDisjoint { .. } => return "shared pair",
        SharedReadInitialized { swizzle, .. } if *swizzle != SwizzleKind::Linear => {
            return "swizzled writer";
        }
        SharedReadInitialized { .. } => return "linear writer",
        SharedInBounds { byte_offset, .. } => vec![byte_offset],
        GlobalInBounds { coords, dims, .. } | U32OffsetNoOverflow { coords, dims, .. } => {
            coords.iter().chain(dims).collect()
        }
        Int32NoOverflow { expr, .. } => vec![expr],
        LoopTerminates { bound, .. } => vec![&bound.init, &bound.bound],
        NullSlotExcluded { slot_expr, .. } => vec![slot_expr],
        _ => return "other",
    };
    if let Some(domain) = domain {
        let ids: Vec<_> = expressions
            .iter()
            .flat_map(|e| e.terms.iter().map(|t| t.var_id))
            .collect();
        if domain
            .arithmetic
            .definitions
            .iter()
            .any(|d| ids.contains(&d.q_var) || ids.contains(&d.r_var))
        {
            return "Euclidean variables";
        }
        if ids.iter().any(|id| *id != THREAD_ID) {
            return "non-thread variables";
        }
    }
    "other"
}

#[cfg(test)]
#[test]
fn external_corpus() {
    let Some(dir) = std::env::var_os("VK_EXTERNAL_CORPUS_DIR") else {
        return;
    };
    let root = Path::new(&dir);
    let read =
        |file: &str| fs::read_to_string(root.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    let manifest: serde_json::Value = serde_json::from_str(&read("manifest.json")).unwrap();
    let kernels = manifest["kernels"].as_array().unwrap();
    assert!(kernels.len() >= 100);
    let mut report = Report::default();
    for k in kernels {
        let name = k["symbol"].as_str().unwrap();
        let ptx = read(&format!("{name}.ptx"));
        let spec = OpSpec::from_json_str(&read(&format!("{name}.spec.json")));
        let launch = LaunchBinding::from_json_str(&read(&format!("{name}.launch.json")));
        eprintln!("BEGIN {name}");
        let result = match (spec, launch) {
            (Ok(s), Ok(l)) => report.run(&ptx, &s, &l),
            (Err(e), _) | (_, Err(e)) => Err(e.to_string()),
        };
        eprintln!(
            "END {name} {}",
            result.unwrap_or_else(|e| format!("ERROR {e}"))
        );
    }
    eprintln!(
        "corpus: {}/{} PASS, lifted={}, emitted={}, verified={} obligations",
        report.passed,
        kernels.len(),
        report.lifted,
        report.emitted,
        report.verified
    );
    for name in [
        "FastProve",
        "Farkas",
        "CaseSplit",
        "EuclideanDef",
        "Conjunction",
        "DisjElim",
        "WitnessInst",
    ] {
        report.nodes.entry(name).or_default();
    }
    eprintln!("candidate nodes: {:?}", report.nodes);
    eprintln!("missing by syntax: {:?}", report.gaps);
    assert_eq!(report.lifted, kernels.len());
    assert_eq!(report.emitted, kernels.len());
    let mut emitted = 0;
    let mut discharged = 0;
    for (kind, counts) in report.kinds {
        let confirmed = counts.checked;
        assert_eq!(confirmed + counts.missing, counts.emitted);
        emitted += counts.emitted;
        discharged += confirmed;
        eprintln!("{kind}: {confirmed}/{} {counts:?}", counts.emitted);
    }
    eprintln!("diagnostic replay or certified fast discharge: {discharged}/{emitted}");
}
