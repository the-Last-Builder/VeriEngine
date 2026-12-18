#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::io::Write;
use std::process::{Command, Stdio};
use verikernel_dsl::{KernelBuilder, Mbarrier, Reg32};
use verikernel_model::launch::SwizzleKind;
use verikernel_sim::ptx::{Operand, PtxInst, PtxStmt, parse_ptx};
use verikernel_sim::sim::SimTensorMap;

pub fn offset(kb: &mut KernelBuilder, base: Reg32, bytes: u32) -> Reg32 {
    if bytes == 0 {
        base
    } else {
        kb.add_u32_imm(base, bytes)
    }
}

// One producer fills each slot; both consumer groups must release it before reuse.
pub fn init_ring_mbarriers(kb: &mut KernelBuilder, full: Reg32, empty: Reg32, slots: u32) {
    for slot in 0..slots {
        let full = offset(kb, full, slot * 8);
        let empty = offset(kb, empty, slot * 8);
        Mbarrier::from_addr(full).init_cta_nofence(kb, 1);
        Mbarrier::from_addr(empty).init_cta_nofence(kb, 256);
    }
}

pub fn advance_ring_slot(kb: &mut KernelBuilder, slot: Reg32, parity: Reg32, slots: u32) {
    let next = kb.add_u32_imm(slot, 1);
    let wrap = kb.setp_eq_u32_imm(next, slots);
    let flipped = kb.const_u32(0);
    kb.xor_b32_imm_into(flipped, parity, 1);
    kb.selp_u32_into(parity, flipped, parity, wrap);
    kb.selp_u32_imm_into(slot, 0, next, wrap);
}

pub fn bf16_map<const R: usize>(buf: &str, dims: [usize; R], tile: [usize; R]) -> SimTensorMap {
    SimTensorMap {
        buf_name: buf.into(),
        elem_bytes: 2,
        dims: dims.into(),
        box_dims: tile.into(),
        elem_strides: vec![1; R],
        swizzle: SwizzleKind::Xor128B,
        oob_zero_fill: false,
    }
}

// Use exactly representable inputs so the reference never needs simulator rounding.
pub fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|x| {
            assert_eq!(x.to_bits() & 0xffff, 0);
            ((x.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

pub fn output_values(bytes: &[u8], count: usize) -> Vec<f64> {
    assert_eq!(bytes.len(), 2 * count);
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .map(|(i, &pair)| {
            let x = f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16);
            assert!(x.is_finite(), "nonfinite or unwritten output[{i}]");
            f64::from(x)
        })
        .collect()
}

// Inspect issue order in the actual flat emission, independent of labels and formatting.
pub fn emitted_instructions(ptx: &str) -> Vec<PtxInst> {
    let mut module = parse_ptx(ptx).unwrap();
    assert_eq!(module.entries.len(), 1);
    module
        .entries
        .pop()
        .unwrap()
        .stmts
        .into_iter()
        .filter_map(|s| match s {
            PtxStmt::Inst(inst) => Some(inst),
            PtxStmt::Label { .. } => None,
            _ => panic!("expected flat emission"),
        })
        .collect()
}

pub fn accumulator_id(op: &Operand) -> u32 {
    let Operand::Reg(name) = op else {
        panic!("expected accumulator")
    };
    name.strip_prefix("%f").unwrap().parse().unwrap()
}

pub fn mma_base(inst: &PtxInst) -> u32 {
    let Operand::Tuple(d) = &inst.operands[0] else {
        panic!("expected MMA tuple")
    };
    assert_eq!(inst.operands[0], inst.operands[3]);
    let base = accumulator_id(&d[0]);
    assert_eq!(
        d.iter().map(accumulator_id).collect::<Vec<_>>(),
        [base, base + 1, base + 2, base + 3]
    );
    base
}

pub fn assemble_without_spills(arch: &str, ptx: &str) {
    assert!(
        ptx.lines()
            .any(|line| line.split_whitespace().eq([".target", arch]))
    );
    let mut child = Command::new("ptxas")
        .arg(format!("-arch={arch}"))
        .args(["-v", "-o", "/dev/null", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ptxas is required for generated PTX");
    let write = child
        .stdin
        .take()
        .expect("ptxas pipe")
        .write_all(ptx.as_bytes());
    let output = child.wait_with_output().expect("wait for ptxas");
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "ptxas {arch}: {log}");
    write.expect("send all PTX to ptxas");
    let frames: Vec<_> = log
        .lines()
        .filter(|line| line.contains("bytes stack frame"))
        .map(str::trim)
        .collect();
    assert_eq!(
        frames,
        ["0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"],
        "ptxas {arch}: {log}"
    );
}
