//! Replay only the canonical PTX for the exact size certified by the author.
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::process::Command;
use verikernel_check::{Verdict, verify};
use verikernel_cli::sha256_hex;
use verikernel_format::{read_launch, read_spec};
use verikernel_model::launch::{CoreParamKind, DimExpr};
use verikernel_sim::ptx::{PtxModule, parse_ptx};
use verimath::{CoreDy, Storage};
use verimath_model::opspec::{Access, Extent};

pub struct Entry {
    pub module: PtxModule,
    pub launches: BTreeMap<(u32, u32), Vec<Port>>,
}

pub struct Port {
    pub elements: usize,
    pub mode: Access,
    pub range: Option<(f64, f64)>,
}

fn dyadic(d: CoreDy) -> f64 {
    f64::from(i32::try_from(d.m).unwrap()) * 2f64.powi(i32::try_from(d.e).unwrap())
}

pub(super) fn layout(s: &[u8], l: &[u8]) -> ((u32, u32), Vec<Port>) {
    let spec = read_spec(s).unwrap();
    let launch = read_launch(l).unwrap();
    assert!(spec.domain.dims.is_empty());
    assert!(spec.domain.scalars.is_empty());
    assert_eq!(launch.params.len(), spec.domain.buffers.len());
    let grid = launch.grid.map(|x| match x {
        DimExpr::Const { val } => u32::try_from(val).unwrap(),
        _ => panic!("expected a fixed launch"),
    });
    assert_eq!(&grid[1..], &[1, 1]);
    assert_eq!(&launch.block[1..], &[1, 1]);
    let ports = launch
        .params
        .iter()
        .map(|param| {
            let CoreParamKind::Ptr { buf_id } = param.kind else {
                panic!("expected a pointer")
            };
            let i = usize::try_from(buf_id).unwrap();
            let buf = &spec.domain.buffers[i];
            assert_eq!(buf.dtype, Storage::F32);
            let [Extent::Const { val }] = buf.shape.as_slice() else {
                panic!("expected a fixed vector")
            };
            Port {
                elements: usize::try_from(*val).unwrap(),
                mode: spec.effects.access[i],
                range: buf.value_range.map(|r| (dyadic(r.lo), dyadic(r.hi))),
            }
        })
        .collect();
    ((grid[0], launch.block[0]), ports)
}

pub fn entries() -> &'static BTreeMap<String, Entry> {
    static ENTRIES: std::sync::OnceLock<BTreeMap<String, Entry>> = std::sync::OnceLock::new();
    ENTRIES.get_or_init(build)
}

fn build() -> BTreeMap<String, Entry> {
    let dir = std::env::temp_dir().join(format!("checked-grid-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_kernel-artifacts"))
        .args(["model", "sm_120"])
        .arg(&dir)
        .status()
        .unwrap();
    assert!(status.success());
    let catalog: Value =
        serde_json::from_slice(&fs::read(dir.join("catalog.json")).unwrap()).unwrap();
    let mut entries = BTreeMap::new();
    for (name, item) in catalog.as_object().unwrap() {
        let sizes: BTreeSet<_> = item["sizes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let mut ptx = Vec::new();
        let mut launches = BTreeMap::new();
        for n in &sizes {
            let frame = |ext: &str| fs::read(dir.join(format!("frames/{name}-{n}.{ext}"))).unwrap();
            let (s, p, l) = (frame("s"), frame("p"), frame("l"));
            let Verdict::Pass(k) = verify(&s, &p, &l, None).verdict else {
                panic!("{name}[{n}] failed")
            };
            if ptx.is_empty() {
                ptx = k.emit().to_vec();
            }
            assert_eq!(k.emit(), ptx);
            let (geometry, ports) = layout(&s, &l);
            assert!(launches.insert(geometry, ports).is_none());
        }
        assert_eq!(sha256_hex(&ptx), item["ptx_sha256"]);
        let digest = item["sha256"].as_str().unwrap().to_owned();
        assert_eq!(sha256_hex(&fs::read(dir.join(&digest)).unwrap()), digest);
        let module = parse_ptx(std::str::from_utf8(&ptx).unwrap()).unwrap();
        assert_eq!(module.entries[0].name, *name);
        assert!(entries.insert(digest, Entry { module, launches }).is_none());
    }
    fs::remove_dir_all(dir).unwrap();
    entries
}
