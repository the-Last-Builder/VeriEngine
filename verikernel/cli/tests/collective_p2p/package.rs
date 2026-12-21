//! Assemble only immutable artifacts from a successful group verdict.
//! Use the CLI report parser and candidate builder on the exact checked bytes.
use super::scan;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use verikernel_check::collective::{CertifiedRank, CheckedExchange};
use verikernel_cli::{
    DimExprJson, KernelArgJson, LaunchActionJson, ModuleKindJson, OpCandidateJson,
    ResourceSliceJson, build_candidate, parse_ptxas_report, sha256_hex, target_arch_str,
};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assemble(rank: &CertifiedRank, file: &Path, target: &str) -> u32 {
    let mut child = Command::new("ptxas")
        .arg(format!("-arch={target}"))
        .args([
            "--warn-on-spills",
            "--warn-on-local-memory-usage",
            "--warning-as-error",
            "-v",
            "-o",
        ])
        .arg(file)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ptxas is required");
    child.stdin.take().unwrap().write_all(rank.emit()).unwrap();
    let output = child.wait_with_output().expect("wait for ptxas");
    let log = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{target} assembly failed\n{log}");
    let report = parse_ptxas_report(target, &log).expect("zero spill stores, loads and stack");
    assert!(
        report
            .stderr
            .contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
    );
    report.registers.expect("ptxas register count")
}

fn disassemble(file: &Path, entry: &str, target: &str, peers: usize) -> usize {
    let output = Command::new("cuobjdump")
        .arg("-sass")
        .arg(file)
        .output()
        .expect("cuobjdump is required");
    assert!(
        output.status.success(),
        "cuobjdump failed\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let sass = String::from_utf8(output.stdout).unwrap();
    let machine = format!("code for {target}");
    assert!(sass.lines().any(|line| line.trim() == machine));
    assert_eq!(
        sass.matches("LDG.E.STRONG.SYS").count(),
        4 * peers,
        "acquire count {target}"
    );
    assert_eq!(
        sass.matches("STG.E.STRONG.SYS").count(),
        peers,
        "release count {target}"
    );
    scan::sass(&sass, entry).expect("decoded unicast SASS")
}

fn candidate(rank: &CertifiedRank, name: &str, digest: &str, dir: &Path) {
    let target = target_arch_str(rank.launch().target_arch);
    let repro =
        "cargo test --offline --locked -p verikernel-cli --test package --release collective_p2p::";
    let metadata = build_candidate(
        rank.spec(),
        rank.launch(),
        "peer_exchange",
        name,
        digest,
        repro,
        &Default::default(),
    )
    .expect("checked candidate");
    let json = dir.join("candidate.json");
    fs::write(&json, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
    let wire: OpCandidateJson = serde_json::from_slice(&fs::read(json).unwrap()).unwrap();
    assert_eq!(wire, metadata);
    assert_eq!(wire.provenance.target_sm, target);
    assert_eq!(wire.modules.len(), 1);
    let module = &wire.modules[0];
    assert_eq!(module.kind, ModuleKindJson::Cubin);
    assert_eq!(module.name, name);
    assert_eq!(module.target_sm, target);
    assert_eq!(module.source, digest);
    let bytes = fs::read(dir.join(&module.source)).unwrap();
    assert!(bytes.starts_with(b"\x7fELF"));
    assert_eq!(module.sha256, sha256_hex(&bytes));
    assert_eq!(wire.launches.len(), 1);
    let LaunchActionJson::Kernel {
        module,
        entry,
        grid,
        block,
        shared_mem,
        cluster,
        pdl,
        args,
    } = &wire.launches[0].action;
    assert_eq!(*module, 0);
    assert_eq!(entry.as_bytes(), rank.launch().entry_name);
    assert_eq!(*grid, [const { DimExprJson::Const(1) }; 3]);
    assert_eq!(*block, [1; 3]);
    assert_eq!(*shared_mem, DimExprJson::Const(0));
    assert!(cluster.is_none() && !pdl);
    assert_eq!(
        args,
        &(0..6)
            .map(|i| KernelArgJson::Slice(ResourceSliceJson::param(i)))
            .collect::<Vec<_>>()
    );
}

pub(super) fn package(group: &CheckedExchange, target: &str) -> usize {
    let plan = group.plan();
    let label = format!(
        "{target}_{:?}_{}_slot{}_word{}",
        plan.family, plan.world_size, plan.epoch.slot, plan.epoch.word
    );
    let dir = std::env::temp_dir().join(format!("peer-{label}-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let _scratch = Scratch(dir.clone());
    let mut instructions = 0;
    let mut registers = 0;
    for (r, rank) in group.ranks().iter().enumerate() {
        assert_eq!(target_arch_str(rank.launch().target_arch), target);
        scan::ptx(
            std::str::from_utf8(rank.emit()).unwrap(),
            target,
            plan.world_size as usize - 1,
        );
        let name = format!("{label}_rank_{r}");
        let package_dir = dir.join(&name);
        fs::create_dir(&package_dir).unwrap();
        let file = package_dir.join("rank.cubin");
        registers = registers.max(assemble(rank, &file, target));
        let digest = sha256_hex(&fs::read(&file).unwrap());
        let cubin = package_dir.join(&digest);
        fs::rename(file, &cubin).unwrap();
        instructions += disassemble(
            &cubin,
            std::str::from_utf8(&rank.launch().entry_name).unwrap(),
            target,
            plan.world_size as usize - 1,
        );
        candidate(rank, &name, &digest, &package_dir);
    }
    eprintln!(
        "{label} ranks={} registers_max={registers} stack=0B spill_loads=0B spill_stores=0B sass={instructions} sys_stores={} sys_loads={} multicast=0",
        group.ranks().len(),
        plan.world_size * (plan.world_size - 1),
        4 * plan.world_size * (plan.world_size - 1)
    );
    instructions
}
