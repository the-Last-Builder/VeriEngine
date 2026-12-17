//! Untrusted witness inference. Register probes recover candidate layouts, not proofs:
//! only the core checker may establish that a candidate describes the whole program.

use std::collections::{BTreeMap, BTreeSet};
use verikernel_certified::{
    AttentionWitness, AttnRowStateWitness, AxisPartitionWitness, ElementwiseWitness,
    GemmAccBinding, GemmWitness, KernelWitness, RingChannelWitness, StageSliceWitness,
    TilePartitionWitness, TileRole,
};
use verikernel_ptx_semantics::{
    F32Operand, KernelInst as I, KernelProgram, KernelStmt, MbarTarget, Reg32, Reg64, RegF32,
    SpecialReg, U32Operand,
};
use verikernel_spec_io::dy_to_f64_directed;
use verikernel_spec_model::{
    CmpOp, CoreLaunch, CoreOpKind, CoreOpSpec, CoreParamKind, CoreTensorMapDecl, DimExpr,
};

// Evaluate the same expression at lane zero of each possible warpgroup, at thread
// one, at the next ring slot and with one extra CTA along each grid axis. In the
// reference probe `ctaid = 0, nctaid = 1`, even reversed tile origins are zero.
const GROUPS: usize = 8;
const THREAD: usize = GROUPS;
const SLOT: usize = THREAD + 1;
const GRID: usize = SLOT + 1;
const CTA: usize = GRID + 3;
const PROBES: usize = CTA + 3;

#[derive(Clone, Copy, Default, PartialEq)]
enum Base {
    #[default]
    Unknown,
    Scalar,
    Shared(u32),
    Pointer(u32),
    Map(u32),
}

#[derive(Clone, Copy, Default)]
struct Word {
    base: Base,
    sample: [u64; PROBES],
}

impl Word {
    fn number(n: u64) -> Self {
        Self {
            base: Base::Scalar,
            sample: [n; PROBES],
        }
    }

    fn special(reg: SpecialReg) -> Self {
        use SpecialReg::*;
        let mut w = Self::number(0);
        match reg {
            TidX | LaneId => {
                w.sample[THREAD] = 1;
                if reg == TidX {
                    for (i, n) in w.sample[..GROUPS].iter_mut().enumerate() {
                        *n = i as u64 * 128;
                    }
                }
            }
            NCtaIdX | NCtaIdY | NCtaIdZ => {
                w = Self::number(1);
                let axis = if reg == NCtaIdX {
                    0
                } else if reg == NCtaIdY {
                    1
                } else {
                    2
                };
                w.sample[GRID + axis] = 2;
                w.sample[CTA + axis] = 2;
            }
            CtaIdX => w.sample[CTA] = 1,
            CtaIdY => w.sample[CTA + 1] = 1,
            CtaIdZ => w.sample[CTA + 2] = 1,
            TidY | TidZ => {}
        }
        w
    }

    fn reversed(&self, axis: u8) -> bool {
        // Increasing the grid moves the origin, advancing the CTA moves it back.
        self.sample[GRID + axis as usize] > self.sample[0]
            && self.sample[CTA + axis as usize] == self.sample[0]
    }

    fn zip(self, rhs: Self, op: impl Fn(u64, u64) -> u64) -> Self {
        let base = match (self.base, rhs.base) {
            (Base::Scalar, b) | (b, Base::Scalar) => b,
            _ => Base::Unknown,
        };
        Self {
            base,
            sample: std::array::from_fn(|i| op(self.sample[i], rhs.sample[i])),
        }
    }

    fn binary(self, rhs: Self, op: impl Fn(u32, u32) -> u32) -> Self {
        self.zip(rhs, |a, b| u64::from(op(a as u32, b as u32)))
    }

    fn offset(self) -> Result<u32, String> {
        if self.base == Base::Unknown {
            return Err("unresolved integer register".into());
        }
        u32::try_from(self.sample[0]).map_err(|_| "offset exceeds 32 bits".into())
    }

    fn shared(self, group: usize, descriptor: bool) -> Result<(u32, u32), String> {
        let Base::Shared(region) = self.base else {
            return Err("missing shared address provenance".into());
        };
        let offset = self.sample[group] as u32;
        Ok((
            region,
            if descriptor {
                (offset & 0x3fff) << 4
            } else {
                offset
            },
        ))
    }
}

#[derive(Clone, Copy)]
struct Condition {
    tests: [bool; PROBES],
    uniform: bool,
}

impl Condition {
    fn groups(self) -> Option<u8> {
        self.uniform
            .then(|| (0..GROUPS).fold(0, |mask, i| mask | (u8::from(self.tests[i]) << i)))
    }
}

#[derive(Clone, Copy, Default)]
enum Float {
    #[default]
    Unknown,
    Bits(u32),
    Score,
    Max(RegF32),
    Difference(RegF32, bool),
    Alpha(RegF32),
    Rescaled(RegF32),
}

#[derive(Clone, Copy)]
struct Fragment {
    region: u32,
    offset: u32,
    pair: u32,
}

#[derive(Default, Clone)]
struct Registers {
    narrow: BTreeMap<u32, Word>,
    wide: BTreeMap<u32, Word>,
    preds: BTreeMap<u32, Condition>,
    floats: BTreeMap<u32, Float>,
    fragments: BTreeMap<u32, Fragment>,
}

impl Registers {
    fn r(&self, reg: Reg32) -> Word {
        self.narrow.get(&reg.id).copied().unwrap_or_default()
    }

    fn rd(&self, reg: Reg64) -> Word {
        self.wide.get(&reg.id).copied().unwrap_or_default()
    }

    fn operand(&self, arg: U32Operand) -> Word {
        match arg {
            U32Operand::Imm { val } => Word::number(val.into()),
            U32Operand::Reg { reg } => self.r(reg),
        }
    }

    fn f(&self, reg: RegF32) -> Float {
        self.floats.get(&reg.id).copied().unwrap_or_default()
    }

    fn float(&self, arg: F32Operand) -> Float {
        match arg {
            F32Operand::Bits { bits } => Float::Bits(bits),
            F32Operand::Reg { reg } => self.f(reg),
        }
    }

    fn barrier(&self, target: MbarTarget) -> Result<(u32, u32), String> {
        match target {
            MbarTarget::StaticRegion { region_id } => Ok((region_id, 0)),
            MbarTarget::AddrReg { addr } => self.r(addr).shared(0, false),
        }
    }

    fn parameter(spec: &CoreOpSpec, launch: &CoreLaunch, id: u32) -> Word {
        let mut w = Word::default();
        if let Some(param) = launch.params.iter().find(|p| p.param_id == id) {
            match param.kind {
                CoreParamKind::Ptr { buf_id } => w.base = Base::Pointer(buf_id),
                CoreParamKind::TensorMap { map_id } => w.base = Base::Map(map_id),
                CoreParamKind::ScalarDim { dim_id } => {
                    if let Some(dim) = spec.dims.iter().find(|d| d.dim_id == dim_id) {
                        w = Word::number(dim.min);
                    }
                }
            }
        }
        w
    }

    fn integer(&mut self, inst: &I, spec: &CoreOpSpec, launch: &CoreLaunch) {
        let mut fragment = None;
        let (dst, value) = match *inst {
            I::ReadSpecial { dst_r, reg } => (dst_r, Word::special(reg)),
            I::SmemBase { dst_r, region_id } => (
                dst_r,
                Word {
                    base: Base::Shared(region_id),
                    ..Word::default()
                },
            ),
            I::LoadParamU32 { dst_r, param_id } => (dst_r, Self::parameter(spec, launch, param_id)),
            I::MovU32 { dst_r, src_u32 } => {
                if let U32Operand::Reg { reg } = src_u32 {
                    fragment = self.fragments.get(&reg.id).copied();
                }
                (dst_r, self.operand(src_u32))
            }
            I::AddU32 {
                dst_r,
                lhs_r,
                rhs_u32,
            } => (
                dst_r,
                self.r(lhs_r)
                    .binary(self.operand(rhs_u32), u32::wrapping_add),
            ),
            I::SubU32 {
                dst_r,
                lhs_r,
                rhs_u32,
            } => (
                dst_r,
                self.r(lhs_r)
                    .binary(self.operand(rhs_u32), u32::wrapping_sub),
            ),
            I::MulLoU32 {
                dst_r,
                lhs_r,
                rhs_u32,
            } => (
                dst_r,
                self.r(lhs_r)
                    .binary(self.operand(rhs_u32), u32::wrapping_mul),
            ),
            I::MadLoU32 {
                dst_r,
                a_r,
                b_u32,
                c_r,
            } => (
                dst_r,
                self.r(a_r)
                    .binary(self.operand(b_u32), u32::wrapping_mul)
                    .binary(self.r(c_r), u32::wrapping_add),
            ),
            I::MinU32 {
                dst_r,
                lhs_r,
                rhs_r,
            } => (dst_r, self.r(lhs_r).binary(self.r(rhs_r), u32::min)),
            I::AndB32 { dst_r, src_r, mask } => (
                dst_r,
                self.r(src_r)
                    .binary(Word::number(mask.into()), |a, b| a & b),
            ),
            I::XorB32 {
                dst_r,
                lhs_r,
                rhs_u32,
            } => (
                dst_r,
                self.r(lhs_r).binary(self.operand(rhs_u32), |a, b| a ^ b),
            ),
            I::ShlB32 {
                dst_r,
                src_r,
                shift,
            } => (
                dst_r,
                self.r(src_r).binary(Word::number(shift.into()), |a, b| {
                    a.checked_shl(b).unwrap_or(0)
                }),
            ),
            I::ShrU32 {
                dst_r,
                src_r,
                shift,
            } => (
                dst_r,
                self.r(src_r).binary(Word::number(shift.into()), |a, b| {
                    a.checked_shr(b).unwrap_or(0)
                }),
            ),
            I::SelpU32 {
                dst_r,
                a_u32,
                b_u32,
                pred,
            } => {
                let (a, b) = (self.operand(a_u32), self.operand(b_u32));
                let selected = self.preds.get(&pred.id).map(|p| Word {
                    base: if a.base == b.base {
                        a.base
                    } else {
                        Base::Unknown
                    },
                    sample: std::array::from_fn(
                        |i| if p.tests[i] { a.sample[i] } else { b.sample[i] },
                    ),
                });
                (dst_r, selected.unwrap_or_default())
            }
            I::CvtRnBf16x2F32 { dst_r, .. } => (dst_r, Word::default()),
            _ => return self.wide_or_predicate(inst, spec, launch),
        };
        self.narrow.insert(dst.id, value);
        if let Some(src) = fragment {
            self.fragments.insert(dst.id, src);
        } else {
            self.fragments.remove(&dst.id);
        }
    }

    fn wide_or_predicate(&mut self, inst: &I, spec: &CoreOpSpec, launch: &CoreLaunch) {
        let (dst, word) = match *inst {
            I::LoadParamU64 { dst_rd, param_id } | I::LoadParamTensorMap { dst_rd, param_id } => {
                (dst_rd, Self::parameter(spec, launch, param_id))
            }
            I::CvtU64U32 { dst_rd, src_r } => (dst_rd, self.r(src_r)),
            I::OrB64Imm {
                dst_rd,
                src_rd,
                imm64,
            } => (
                dst_rd,
                self.rd(src_rd).zip(Word::number(imm64), |a, b| a | b),
            ),
            I::AddU64 {
                dst_rd,
                lhs_rd,
                rhs_rd,
            } => (
                dst_rd,
                self.rd(lhs_rd).zip(self.rd(rhs_rd), u64::wrapping_add),
            ),
            I::AddU64Imm {
                dst_rd,
                lhs_rd,
                imm64,
            } => (
                dst_rd,
                self.rd(lhs_rd).zip(Word::number(imm64), u64::wrapping_add),
            ),
            I::MulWideU32 {
                dst_rd,
                lhs_r,
                rhs_u32,
            } => (
                dst_rd,
                self.r(lhs_r).zip(self.operand(rhs_u32), u64::wrapping_mul),
            ),
            _ => return self.predicate(inst),
        };
        self.wide.insert(dst.id, word);
    }

    fn predicate(&mut self, inst: &I) {
        let (dst, value) = match *inst {
            I::SetpU32 {
                dst_p,
                op,
                lhs_r,
                rhs_u32,
            } => {
                let (a, b) = (self.r(lhs_r), self.operand(rhs_u32));
                let tests = std::array::from_fn(|i| {
                    let (x, y) = (a.sample[i], b.sample[i]);
                    match op {
                        CmpOp::Eq => x == y,
                        CmpOp::Ne => x != y,
                        CmpOp::Lt => x < y,
                        CmpOp::Le => x <= y,
                        CmpOp::Ge => x >= y,
                        CmpOp::Gt => x > y,
                    }
                });
                // A leader predicate on one thread must not shrink the enclosing
                // warpgroup arm. Only refine branches that vary across groups.
                let uniform = [a, b]
                    .iter()
                    .all(|x| x.base != Base::Unknown && x.sample[0] == x.sample[THREAD])
                    && tests[..GROUPS].contains(&!tests[0]);
                (dst_p, Some(Condition { tests, uniform }))
            }
            I::MbarrierWaitParity { pred: dst_p, .. } => (dst_p, None),
            _ => return,
        };
        if let Some(condition) = value {
            self.preds.insert(dst.id, condition);
        } else {
            self.preds.remove(&dst.id);
        }
    }
}

struct Product {
    lhs: Option<Fragment>,
    rhs: Fragment,
    regs: Vec<RegF32>,
}

#[derive(Default)]
struct Reduction {
    step: u32,
    initial: BTreeMap<u32, u32>,
    rescaled: BTreeMap<u32, RegF32>,
    products: BTreeMap<Vec<u32>, Product>,
}

#[derive(Default)]
struct Evidence {
    barriers: BTreeMap<u32, (u32, BTreeSet<u32>)>,
    transactions: BTreeMap<u32, u32>,
    full: Option<u32>,
    query: Option<u32>,
    slices: Vec<StageSliceWitness>,
    q_slices: Vec<StageSliceWitness>,
    producers: u8,
    consumers: u8,
    step: Option<u32>,
    uses_wgmma: bool,
    reductions: Vec<Reduction>,
    denominators: BTreeSet<u32>,
    mask: Option<u32>,
    score_factor: Option<u32>,
    log2_scores: Option<bool>,
    stores: Vec<Vec<(Word, u32)>>,
    globals: Vec<(Word, u32)>,
}

struct Scan<'a> {
    spec: &'a CoreOpSpec,
    launch: &'a CoreLaunch,
    out: u32,
    facts: Evidence,
}

fn record<T: Eq + Copy>(slot: &mut Option<T>, value: T, name: &str) -> Result<(), String> {
    if slot.is_some_and(|old| old != value) {
        return Err(format!("inconsistent {name}"));
    }
    *slot = Some(value);
    Ok(())
}

impl Scan<'_> {
    fn walk(
        &mut self,
        body: &[KernelStmt],
        regs: &mut Registers,
        groups: u8,
        reduction: Option<usize>,
    ) -> Result<(), String> {
        if groups == 0 {
            return Ok(());
        }
        for stmt in body {
            match stmt {
                KernelStmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    let mask = regs.preds.get(&cond.id).and_then(|c| c.groups());
                    let left = groups & mask.unwrap_or(u8::MAX);
                    let right = groups & mask.map_or(u8::MAX, |m| !m);
                    if else_body.is_empty() || right == 0 {
                        self.walk(then_body, regs, left, reduction)?;
                    } else {
                        self.walk(then_body, &mut regs.clone(), left, reduction)?;
                        self.walk(else_body, regs, right, reduction)?;
                    }
                }
                KernelStmt::WhileLtU32 {
                    iv,
                    step,
                    loop_state_f32,
                    loop_state_u32,
                    body,
                    ..
                } => {
                    let initial = loop_state_f32
                        .iter()
                        .filter_map(|&reg| match regs.f(reg) {
                            Float::Bits(bits) => Some((reg.id, bits)),
                            _ => None,
                        })
                        .collect();
                    let index = self.facts.reductions.len();
                    self.facts.reductions.push(Reduction {
                        step: *step,
                        initial,
                        ..Reduction::default()
                    });
                    // A one-slot perturbation measures the byte stride independently
                    // of packing, padding and the number of boxes in the transfer.
                    for reg in loop_state_u32 {
                        if let Some(word) = regs.narrow.get_mut(&reg.id) {
                            word.sample[SLOT] = word.sample[0].wrapping_add(1);
                        }
                    }
                    let induction = regs.narrow.entry(iv.id).or_insert(Word::number(0));
                    induction.sample[SLOT] = induction.sample[0].wrapping_add((*step).into());
                    self.walk(body, regs, groups, Some(index))?;
                }
                KernelStmt::Inst { site_id, inst } => {
                    self.visit(inst, regs, groups, reduction)
                        .map_err(|e| format!("site {site_id}: {e}"))?;
                }
            }
        }
        Ok(())
    }

    fn map(&self, map_id: u32) -> Result<&CoreTensorMapDecl, String> {
        self.launch
            .tensor_maps
            .iter()
            .find(|m| m.map_id == map_id)
            .ok_or_else(|| format!("unknown tensor map {map_id}"))
    }

    fn load(
        &mut self,
        regs: &Registers,
        map_id: u32,
        dst: Reg32,
        coords: &[Reg32],
        barrier: MbarTarget,
    ) -> Result<TileRole, String> {
        let map = self.map(map_id)?;
        let role = match self.spec.op {
            CoreOpKind::Contract { lhs_buf, .. } if lhs_buf == map.buf_id => TileRole::ContractLhs,
            CoreOpKind::Contract { rhs_buf, .. } if rhs_buf == map.buf_id => TileRole::ContractRhs,
            CoreOpKind::CausalGqaAttention { q_buf, .. } if q_buf == map.buf_id => TileRole::AttnQ,
            CoreOpKind::CausalGqaAttention { k_buf, .. } if k_buf == map.buf_id => TileRole::AttnK,
            CoreOpKind::CausalGqaAttention { v_buf, .. } if v_buf == map.buf_id => TileRole::AttnV,
            _ => return Err(format!("map {map_id} does not describe an input tile")),
        };
        let ([col, row, ..], [cols, rows, ..]) = (coords, map.box_dims.as_slice()) else {
            return Err(format!(
                "missing tile coordinates or shape for map {map_id}"
            ));
        };
        let addr = regs.r(dst);
        let (smem_region_id, base_offset) = addr.shared(0, false)?;
        let (mb, _) = regs.barrier(barrier)?;
        // Both supported Tensor Core operations load BF16 input boxes.
        let tile_bytes = map
            .box_dims
            .iter()
            .try_fold(2u32, |n, d| n.checked_mul(*d))
            .filter(|n| *n > 0)
            .ok_or("invalid BF16 box size")?;
        let slice = StageSliceWitness {
            smem_region_id,
            base_offset,
            stage_stride: addr.sample[SLOT].wrapping_sub(addr.sample[0]) as u32,
            tile_bytes,
            map_id,
            buf_id: map.buf_id,
            swizzle: map.swizzle,
            role,
            logical_rows: *rows,
            logical_cols: *cols,
            row_offset_in_cta: regs.r(*row).offset()?,
            col_offset_in_cta: regs.r(*col).offset()?,
        };
        if role == TileRole::AttnQ {
            record(&mut self.facts.query, mb, "query barrier")?;
            self.facts.q_slices.push(slice);
        } else {
            record(&mut self.facts.full, mb, "ring barrier")?;
            self.facts.slices.push(slice);
        }
        Ok(role)
    }

    fn visit(
        &mut self,
        inst: &I,
        regs: &mut Registers,
        groups: u8,
        reduction: Option<usize>,
    ) -> Result<(), String> {
        let group = groups.trailing_zeros() as usize;
        match *inst {
            I::MbarrierInit {
                target,
                expected_arrivals,
            } => {
                let (region, offset) = regs.barrier(target)?;
                let (arrivals, slots) = self
                    .facts
                    .barriers
                    .entry(region)
                    .or_insert_with(|| (expected_arrivals, BTreeSet::new()));
                if *arrivals != expected_arrivals {
                    return Err(format!("conflicting arrival counts in region {region}"));
                }
                slots.insert(offset);
            }
            I::MbarrierArriveExpectTx { target, tx_bytes } => {
                let (region, _) = regs.barrier(target)?;
                self.facts.transactions.insert(region, tx_bytes);
            }
            I::TmaLoadG2S {
                map_id,
                dst_smem,
                ref coords,
                mbar,
                ..
            } => {
                if self.load(regs, map_id, dst_smem, coords, mbar)? != TileRole::AttnQ {
                    self.facts.producers |= groups;
                    let index = reduction.ok_or("ring transfer outside producer loop")?;
                    record(
                        &mut self.facts.step,
                        self.facts.reductions[index].step,
                        "reduction step",
                    )?;
                }
            }
            I::TmaStoreS2G {
                map_id, ref coords, ..
            } => {
                let map = self.map(map_id)?;
                if map.buf_id == self.out {
                    if coords.len() != map.box_dims.len() {
                        return Err("store rank does not match tensor map".into());
                    }
                    let store = coords
                        .iter()
                        .zip(&map.box_dims)
                        .rev()
                        .map(|(&r, &size)| (regs.r(r), size))
                        .collect();
                    self.facts.stores.push(store);
                }
            }
            I::StGlobalF32 { addr_rd, .. } | I::StGlobalF32AsBf16 { addr_rd, .. } => {
                let ptr = regs.rd(addr_rd);
                if ptr.base == Base::Pointer(self.out) {
                    let bytes = if matches!(inst, I::StGlobalF32 { .. }) {
                        4
                    } else {
                        2
                    };
                    self.facts.globals.push((ptr, bytes));
                }
            }
            I::LdMatrixX4B16 {
                ref dst_r4, addr_r, ..
            } => regs.matrix(dst_r4, addr_r, group)?,
            I::MmaSyncBf16M16N8K16 { .. }
            | I::WgmmaMmaAsyncSsBf16 { .. }
            | I::WgmmaMmaAsyncRsBf16 { .. } => {
                let index = reduction.ok_or("matrix multiply outside consumer loop")?;
                let body = &mut self.facts.reductions[index];
                record(&mut self.facts.step, body.step, "reduction step")?;
                self.facts.consumers |= groups;
                self.facts.uses_wgmma |= !matches!(inst, I::MmaSyncBf16M16N8K16 { .. });
                body.product(
                    inst,
                    regs,
                    group,
                    matches!(self.spec.op, CoreOpKind::Contract { .. }),
                )?;
            }
            I::MovF32 { .. }
            | I::MaxF32 { .. }
            | I::SelpF32 { .. }
            | I::MulF32 { .. }
            | I::SubF32 { .. }
            | I::Ex2ApproxF32 { .. }
            | I::FmaRnF32 { .. }
            | I::RcpApproxFtzF32 { .. }
            | I::AddF32 { .. } => {
                if matches!(self.spec.op, CoreOpKind::CausalGqaAttention { .. }) {
                    self.facts.softmax(inst, regs, reduction)?;
                }
            }
            _ => regs.integer(inst, self.spec, self.launch),
        }
        Ok(())
    }
}

impl Registers {
    fn matrix(&mut self, dst: &[Reg32], addr: Reg32, group: usize) -> Result<(), String> {
        let (region, offset) = self.r(addr).shared(group, false)?;
        for (i, reg) in dst.iter().enumerate() {
            self.narrow.remove(&reg.id);
            self.fragments.insert(
                reg.id,
                Fragment {
                    region,
                    offset,
                    pair: i as u32 / 2,
                },
            );
        }
        Ok(())
    }

    fn fragment(&self, reg: Reg32) -> Result<Fragment, String> {
        self.fragments
            .get(&reg.id)
            .copied()
            .ok_or_else(|| format!("missing matrix load for register {}", reg.id))
    }

    fn descriptor(&self, reg: Reg64, group: usize) -> Result<Fragment, String> {
        let (region, offset) = self.rd(reg).shared(group, true)?;
        Ok(Fragment {
            region,
            offset,
            pair: 0,
        })
    }
}

impl Reduction {
    fn product(
        &mut self,
        inst: &I,
        regs: &mut Registers,
        group: usize,
        contract: bool,
    ) -> Result<(), String> {
        let output = match inst {
            I::MmaSyncBf16M16N8K16 { d_f4, .. } => &d_f4[..],
            I::WgmmaMmaAsyncSsBf16 { d_regs, n_dim, .. }
            | I::WgmmaMmaAsyncRsBf16 { d_regs, n_dim, .. } => {
                if d_regs.is_empty() || d_regs.len() * 2 != *n_dim as usize {
                    return Err("incorrect WGMMA tuple width".into());
                }
                d_regs
            }
            _ => return Err("missing matrix operation".into()),
        };
        // QK accumulators are temporary; PV tuples are carried through the loop.
        if !contract && !output.iter().any(|r| self.initial.contains_key(&r.id)) {
            for reg in output {
                regs.floats.insert(reg.id, Float::Score);
            }
            return Ok(());
        }
        let ids: Vec<_> = output.iter().map(|r| r.id).collect();
        if self.products.contains_key(&ids) {
            return Ok(());
        }
        let (lhs, rhs) = match inst {
            I::MmaSyncBf16M16N8K16 { a_r4, b_r2, .. } => (
                contract.then(|| regs.fragment(a_r4[0])).transpose()?,
                regs.fragment(b_r2[0])?,
            ),
            I::WgmmaMmaAsyncSsBf16 { desc_a, desc_b, .. } => (
                Some(regs.descriptor(*desc_a, group)?),
                regs.descriptor(*desc_b, group)?,
            ),
            I::WgmmaMmaAsyncRsBf16 { desc_b, .. } => (None, regs.descriptor(*desc_b, group)?),
            _ => return Err("missing matrix operands".into()),
        };
        self.products.insert(
            ids,
            Product {
                lhs,
                rhs,
                regs: output.to_vec(),
            },
        );
        Ok(())
    }
}

impl Evidence {
    fn softmax(
        &mut self,
        inst: &I,
        regs: &mut Registers,
        reduction: Option<usize>,
    ) -> Result<(), String> {
        use Float::*;
        let initial =
            |reg: RegF32| reduction.and_then(|i| self.reductions[i].initial.get(&reg.id).copied());
        let (dst, value) = match *inst {
            I::MovF32 { dst_f, src_f32 } => (dst_f, regs.float(src_f32)),
            I::MaxF32 {
                dst_f,
                lhs_f,
                rhs_f,
            } => {
                let max = [lhs_f, rhs_f]
                    .into_iter()
                    .find(|&r| initial(r).is_some_and(|b| f32::from_bits(b) < 0.0));
                (dst_f, max.map_or(Unknown, Max))
            }
            I::SubF32 {
                dst_f,
                lhs_f,
                rhs_f,
            } => {
                let diff = match regs.f(rhs_f) {
                    Max(m) if m == lhs_f => Difference(m, true),
                    _ => Unknown,
                };
                (dst_f, diff)
            }
            I::Ex2ApproxF32 { dst_f, src_f, .. } => {
                let alpha = if let Difference(m, log2) = regs.f(src_f) {
                    record(&mut self.log2_scores, log2, "softmax exponent domain")?;
                    Alpha(m)
                } else {
                    Unknown
                };
                (dst_f, alpha)
            }
            I::SelpF32 {
                dst_f, a_f32, b_f, ..
            } => {
                let (a, b) = (regs.float(a_f32), regs.f(b_f));
                let masked = match (a, b) {
                    (Bits(bits), Score) | (Score, Bits(bits)) if f32::from_bits(bits) < 0.0 => {
                        record(&mut self.mask, bits, "causal mask")?;
                        Score
                    }
                    _ => Unknown,
                };
                (dst_f, masked)
            }
            I::MulF32 {
                dst_f,
                lhs_f,
                rhs_f32,
            } => {
                let value = match (regs.f(lhs_f), regs.float(rhs_f32)) {
                    (Alpha(m), _) | (_, Alpha(m)) => Rescaled(m),
                    (Difference(m, _), Bits(bits)) | (Bits(bits), Difference(m, _))
                        if bits == std::f32::consts::LOG2_E.to_bits() =>
                    {
                        Difference(m, false)
                    }
                    (Score, Bits(factor)) | (Bits(factor), Score) => {
                        record(&mut self.score_factor, factor, "attention score factor")?;
                        Score
                    }
                    _ => Unknown,
                };
                (dst_f, value)
            }
            I::AddF32 {
                dst_f,
                lhs_f,
                rhs_f32,
            } => {
                let value = match (regs.f(lhs_f), regs.float(rhs_f32)) {
                    (Rescaled(m), _) | (_, Rescaled(m)) => Rescaled(m),
                    _ => Unknown,
                };
                (dst_f, value)
            }
            I::FmaRnF32 {
                dst_f, a_f, b_f, ..
            } => {
                let value = match (regs.f(a_f), regs.f(b_f)) {
                    (Alpha(m), _) | (_, Alpha(m)) => Rescaled(m),
                    _ => Unknown,
                };
                (dst_f, value)
            }
            I::RcpApproxFtzF32 { dst_f, src_f } => {
                self.denominators.insert(src_f.id);
                (dst_f, Unknown)
            }
            _ => return Ok(()),
        };
        if let (Some(i), Rescaled(m)) = (reduction, value)
            && initial(dst) == Some(0)
        {
            self.reductions[i].rescaled.insert(dst.id, m);
        }
        regs.floats.insert(dst.id, value);
        Ok(())
    }

    fn transaction(&self, region: u32) -> Result<u32, String> {
        self.transactions
            .get(&region)
            .copied()
            .ok_or_else(|| format!("missing transaction size for barrier {region}"))
    }

    fn ring(&mut self) -> Result<RingChannelWitness, String> {
        let full_mb_region = self.full.ok_or("missing ring loads")?;
        let consumer_threads = self.consumers.count_ones() * 128;
        let (arrivals, slots) = self
            .barriers
            .get(&full_mb_region)
            .ok_or("missing full barrier initialization")?;
        if *arrivals != 1 {
            return Err("full barrier must expect one arrival".into());
        }
        let empty_mb_region = self
            .barriers
            .iter()
            .find_map(|(&id, (count, offsets))| {
                (*count == consumer_threads && offsets == slots).then_some(id)
            })
            .ok_or("missing matching empty barrier slots")?;
        Ok(RingChannelWitness {
            full_mb_region,
            empty_mb_region,
            n_stages: slots.len() as u32,
            consumer_threads,
            stage_tx_bytes: self.transaction(full_mb_region)?,
            slices: std::mem::take(&mut self.slices),
        })
    }

    fn groups(&self) -> Result<(u32, Vec<u32>, u32), String> {
        let step = self
            .step
            .filter(|step| *step != 0)
            .ok_or("missing nonzero reduction step")?;
        if self.producers.count_ones() != 1
            || self.consumers == 0
            || self.producers & self.consumers != 0
        {
            return Err("cannot separate producer and consumer warpgroups".into());
        }
        let consumers = (0..GROUPS as u32)
            .filter(|g| self.consumers & (1 << g) != 0)
            .collect();
        Ok((self.producers.trailing_zeros(), consumers, step))
    }

    fn bindings(&self, transpose_rhs: bool) -> Result<Vec<GemmAccBinding>, String> {
        let mut bindings = Vec::new();
        for body in &self.reductions {
            let first = bindings.len();
            for product in body.products.values() {
                let lhs = product.lhs.ok_or("missing contraction lhs")?;
                let (row, _) = lhs.coordinates(&self.slices, TileRole::ContractLhs)?;
                let (rhs_row, rhs_col) = product
                    .rhs
                    .coordinates(&self.slices, TileRole::ContractRhs)?;
                let col = if transpose_rhs { rhs_row } else { rhs_col };
                bindings.push(GemmAccBinding {
                    m_tile_idx: row / if self.uses_wgmma { 64 } else { 16 },
                    n_tile_idx: col / 8 + product.rhs.pair,
                    regs: product.regs.clone(),
                });
            }
            // One warp body can be shared by many warps. Remove its warp origin;
            // separate WGMMA bodies instead name CTA-local 64-row tiles.
            if !self.uses_wgmma {
                let local = &mut bindings[first..];
                let m = local.iter().map(|b| b.m_tile_idx).min().unwrap_or(0);
                let n = local.iter().map(|b| b.n_tile_idx).min().unwrap_or(0);
                for b in local {
                    b.m_tile_idx -= m;
                    b.n_tile_idx -= n;
                }
            }
        }
        bindings.sort_by_key(|b| (b.m_tile_idx, b.n_tile_idx));
        Ok(bindings)
    }

    fn rows(&self) -> Result<(u32, Vec<AttnRowStateWitness>), String> {
        let mut rows = Vec::new();
        let mut neg = None;
        for body in self.reductions.iter().filter(|b| !b.products.is_empty()) {
            let mut outputs = BTreeMap::<(u32, u32), Vec<(u32, RegF32)>>::new();
            for product in body.products.values() {
                let (_, col) = product.rhs.coordinates(&self.slices, TileRole::AttnV)?;
                for (i, &reg) in product.regs.iter().enumerate() {
                    let m = body
                        .rescaled
                        .get(&reg.id)
                        .ok_or_else(|| format!("missing rescale for output register {}", reg.id))?;
                    let row = (i as u32 / 2) % 2;
                    let column = col
                        .checked_add((product.rhs.pair + i as u32 / 4) * 8 + i as u32 % 2)
                        .ok_or("value column overflow")?;
                    outputs.entry((row, m.id)).or_default().push((column, reg));
                }
            }
            for ((row_in_warp, id), mut columns) in outputs {
                let m_reg = RegF32 { id };
                let bits = body.initial.get(&id).ok_or("missing initial maximum")?;
                record(&mut neg, *bits, "initial maximum")?;
                let l_reg = body
                    .rescaled
                    .iter()
                    .find_map(|(&id, &m)| {
                        (m == m_reg && self.denominators.contains(&id)).then_some(RegF32 { id })
                    })
                    .ok_or("missing reciprocal of row sum")?;
                columns.sort_by_key(|&(col, _)| col);
                rows.push(AttnRowStateWitness {
                    row_in_warp,
                    m_reg,
                    l_reg,
                    o_regs: columns.into_iter().map(|(_, reg)| reg).collect(),
                });
            }
        }
        Ok((neg.ok_or("missing online softmax rows")?, rows))
    }
}

impl Fragment {
    fn coordinates(
        self,
        slices: &[StageSliceWitness],
        role: TileRole,
    ) -> Result<(u32, u32), String> {
        for slice in slices {
            if slice.smem_region_id != self.region || slice.role != role {
                continue;
            }
            let Some(delta) = self.offset.checked_sub(slice.base_offset) else {
                continue;
            };
            if delta >= slice.tile_bytes {
                continue;
            }
            // The first lane of an aligned matrix has no row XOR bits set.
            let row = delta / 2 / slice.logical_cols;
            let col = delta / 2 % slice.logical_cols;
            return Ok((
                slice
                    .row_offset_in_cta
                    .checked_add(row)
                    .ok_or("tile row overflow")?,
                slice
                    .col_offset_in_cta
                    .checked_add(col)
                    .ok_or("tile column overflow")?,
            ));
        }
        Err(format!(
            "no {role:?} slice at region {} offset {}",
            self.region, self.offset
        ))
    }
}

fn axis(
    spec: &CoreOpSpec,
    launch: &CoreLaunch,
    dim_expr: DimExpr,
) -> Result<AxisPartitionWitness, String> {
    let (cta_axis, size) = match dim_expr {
        DimExpr::Const { val } => (None, val),
        DimExpr::Dim { dim_id } => {
            let grid = launch.grid.iter().enumerate().find_map(|(i, &expr)| {
                let size = match expr {
                    DimExpr::Dim { dim_id: d } if d == dim_id => 1,
                    DimExpr::CdivConst { dim_id: d, divisor }
                    | DimExpr::DivConst { dim_id: d, divisor }
                        if d == dim_id =>
                    {
                        divisor
                    }
                    _ => return None,
                };
                Some((Some(i as u8), size))
            });
            grid.or_else(|| {
                spec.dims
                    .iter()
                    .find(|d| d.dim_id == dim_id && d.min == d.max)
                    .map(|d| (None, d.min))
            })
            .ok_or_else(|| format!("missing grid or fixed bound for dimension {dim_id}"))?
        }
        _ => return Err("unsupported divided output dimension".into()),
    };
    let tile_size = u32::try_from(size)
        .ok()
        .filter(|s| *s > 0)
        .ok_or("invalid tile size")?;
    Ok(AxisPartitionWitness {
        dim_expr,
        cta_axis,
        reversed_cta: false,
        tile_size,
        sub_tiles: 0,
        sub_tile_order: Vec::new(),
        sub_tile_inverse: Vec::new(),
    })
}

// First occurrence gives issue order. Sorting by address assigns the logical
// index, for both striped and contiguous per-thread global stores.
fn permutation(axis: &mut AxisPartitionWitness, offsets: &[u64]) -> Result<(), String> {
    let mut positions = BTreeMap::new();
    for &offset in offsets {
        let issue = positions.len() as u32;
        positions.entry(offset).or_insert(issue);
    }
    axis.sub_tiles = positions.len() as u32;
    if axis.sub_tiles == 0 || !axis.tile_size.is_multiple_of(axis.sub_tiles) {
        return Err(format!(
            "cannot partition tile of size {} into {} parts",
            axis.tile_size, axis.sub_tiles
        ));
    }
    axis.sub_tile_inverse = positions.into_values().collect();
    axis.sub_tile_order = vec![0; axis.sub_tile_inverse.len()];
    for (logical, &issue) in axis.sub_tile_inverse.iter().enumerate() {
        axis.sub_tile_order[issue as usize] = logical as u32;
    }
    Ok(())
}

impl Scan<'_> {
    fn partition(&self, dims: &[u32]) -> Result<TilePartitionWitness, String> {
        let output = self.spec.buffers.iter().find(|b| b.buf_id == self.out);
        let mut axes = Vec::new();
        for (i, &dim_id) in dims.iter().enumerate() {
            let dim = output
                .and_then(|b| b.dims.get(i))
                .copied()
                .unwrap_or(DimExpr::Dim { dim_id });
            axes.push(axis(self.spec, self.launch, dim)?);
        }
        for (i, grid) in self.launch.grid.iter().enumerate() {
            if *grid != (DimExpr::Const { val: 1 })
                && !axes.iter().any(|a| a.cta_axis == Some(i as u8))
            {
                return Err(format!("unmapped launch axis {i}"));
            }
        }
        if self.facts.stores.is_empty() {
            self.global_partition(&mut axes)?;
        } else {
            for (i, axis) in axes.iter_mut().enumerate() {
                let mut offsets = Vec::new();
                let mut width = None;
                for store in &self.facts.stores {
                    let &(word, size) = store.get(i).ok_or("missing output coordinate")?;
                    record(&mut width, size, "output box size")?;
                    let offset = word.offset()?;
                    if size == 0 || offset >= axis.tile_size || !offset.is_multiple_of(size) {
                        return Err(format!("invalid output box at offset {offset} on axis {i}"));
                    }
                    if let Some(cta) = axis.cta_axis {
                        axis.reversed_cta |= word.reversed(cta);
                    }
                    offsets.push(u64::from(offset));
                }
                permutation(axis, &offsets)?;
                if width.and_then(|size| size.checked_mul(axis.sub_tiles)) != Some(axis.tile_size) {
                    return Err(format!("incomplete output partition on axis {i}"));
                }
            }
        }
        Ok(TilePartitionWitness {
            out_buf_id: self.out,
            axes,
        })
    }

    fn global_partition(&self, axes: &mut [AxisPartitionWitness]) -> Result<(), String> {
        let mut pitch = 1u64;
        let one_dimensional = axes.len() == 1;
        for axis in axes.iter_mut().rev() {
            let extent = match axis.dim_expr {
                DimExpr::Dim { dim_id } => self
                    .spec
                    .dims
                    .iter()
                    .find(|d| d.dim_id == dim_id)
                    .map(|d| d.min),
                _ => None,
            }
            .unwrap_or(0)
            .max(u64::from(axis.tile_size));
            let mut offsets = Vec::new();
            for &(addr, bytes) in &self.facts.globals {
                offsets.push(addr.sample[0] / u64::from(bytes) / pitch % extent);
                if let Some(cta) = axis.cta_axis {
                    axis.reversed_cta |= addr.reversed(cta);
                }
            }
            permutation(axis, &offsets)?;
            if one_dimensional && axis.sub_tiles as usize != offsets.len() {
                return Err("duplicate per-thread store offset".into());
            }
            pitch = pitch.checked_mul(extent).ok_or("output pitch overflow")?;
        }
        Ok(())
    }
}

/// Infer a candidate certificate from structured PTX alone. An error denotes
/// missing evidence, not a kernel verdict. A successful result is still untrusted.
pub fn synthesize_witness(
    spec: &CoreOpSpec,
    launch: &CoreLaunch,
    prog: &KernelProgram,
) -> Result<KernelWitness, String> {
    let out = match spec.op {
        CoreOpKind::Contract { out_buf, .. }
        | CoreOpKind::CausalGqaAttention { out_buf, .. }
        | CoreOpKind::ElementwiseScaleAdd { out_buf, .. } => out_buf,
    };
    let mut scan = Scan {
        spec,
        launch,
        out,
        facts: Evidence::default(),
    };
    if !(1..=1024).contains(&launch.block[0]) {
        return Err("invalid thread count".into());
    }
    let groups = ((1u16 << launch.block[0].div_ceil(128)) - 1) as u8;
    scan.walk(&prog.body, &mut Registers::default(), groups, None)?;
    match spec.op {
        CoreOpKind::Contract {
            m_dim,
            n_dim,
            transpose_rhs,
            ..
        } => {
            let epilogue_partition = scan.partition(&[m_dim, n_dim])?;
            let facts = &mut scan.facts;
            let (producer_wg, consumer_wgs, tile_k) = facts.groups()?;
            Ok(KernelWitness::Gemm(GemmWitness {
                tile_m: epilogue_partition.axes[0].tile_size,
                tile_n: epilogue_partition.axes[1].tile_size,
                tile_k,
                producer_wg,
                consumer_wgs,
                uses_wgmma: facts.uses_wgmma,
                acc_bindings: facts.bindings(transpose_rhs)?,
                ring: facts.ring()?,
                epilogue_partition,
            }))
        }
        CoreOpKind::CausalGqaAttention {
            batch_dim,
            h_q_dim,
            seq_dim,
            head_dim,
            gqa_group,
            causal,
            scale,
            ..
        } => {
            let epilogue_partition = scan.partition(&[batch_dim, h_q_dim, seq_dim, head_dim])?;
            let query = &epilogue_partition.axes[2];
            let facts = &mut scan.facts;
            let (producer_wg, consumer_wgs, tile_kv) = facts.groups()?;
            let q_mb_region = facts.query.ok_or("missing query barrier")?;
            let (neg_init_bits, row_states) = facts.rows()?;
            let scale = dy_to_f64_directed(scale, true);
            let factor = facts
                .score_factor
                .ok_or("missing attention score multiplier")?;
            // The product can be rounded before or after converting the scale to f32.
            let log2_factor = (scale * std::f64::consts::LOG2_E) as f32;
            let scale_in_log2_domain = facts.log2_scores.ok_or("missing softmax exponent")?
                && factor.abs_diff(log2_factor.to_bits()) <= 1;
            Ok(KernelWitness::Attention(AttentionWitness {
                tile_q: query.tile_size,
                tile_kv,
                head_dim: epilogue_partition.axes[3].tile_size,
                gqa_group,
                producer_wg,
                consumer_wgs,
                q_mb_region,
                q_tx_bytes: facts.transaction(q_mb_region)?,
                q_slices: std::mem::take(&mut facts.q_slices),
                kv_ring: facts.ring()?,
                uses_wgmma: facts.uses_wgmma,
                reverse_q_cta_z: query.cta_axis == Some(2) && query.reversed_cta,
                scale_in_log2_domain,
                causal_mask_neg_bits: if causal {
                    facts.mask.ok_or("missing causal mask")?
                } else {
                    facts.mask.unwrap_or(0)
                },
                neg_init_bits,
                row_states,
                epilogue_partition,
            }))
        }
        CoreOpKind::ElementwiseScaleAdd { len_dim, .. } => {
            let partition = scan.partition(&[len_dim])?;
            Ok(KernelWitness::Elementwise(ElementwiseWitness {
                items_per_thread: scan.facts.globals.len() as u32,
                partition,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_ptx_semantics::{Pred, Reg16};
    use verikernel_spec_model::{
        CoreBufferSpec, CoreDimBound, CoreDy, CoreParamDecl, DType, SwizzleKind, TargetArch,
    };

    fn r(id: u32) -> Reg32 {
        Reg32 { id }
    }
    fn rd(id: u32) -> Reg64 {
        Reg64 { id }
    }
    fn f(id: u32) -> RegF32 {
        RegF32 { id }
    }
    fn p(id: u32) -> Pred {
        Pred { id }
    }
    fn imm(val: u32) -> U32Operand {
        U32Operand::Imm { val }
    }
    fn arg(id: u32) -> U32Operand {
        U32Operand::Reg { reg: r(id) }
    }
    fn bits(x: f32) -> F32Operand {
        F32Operand::Bits { bits: x.to_bits() }
    }
    fn dim(dim_id: u32) -> DimExpr {
        DimExpr::Dim { dim_id }
    }
    fn tiles(dim_id: u32, divisor: u64) -> DimExpr {
        DimExpr::CdivConst { dim_id, divisor }
    }
    fn barrier(region_id: u32) -> MbarTarget {
        MbarTarget::StaticRegion { region_id }
    }
    fn stmt(inst: I) -> KernelStmt {
        KernelStmt::Inst { site_id: 1, inst }
    }
    fn branch(id: u32, then_body: Vec<KernelStmt>, else_body: Vec<KernelStmt>) -> KernelStmt {
        KernelStmt::If {
            site_id: 2,
            cond: p(id),
            then_body,
            else_body,
        }
    }
    fn counted(step: u32, loop_state_f32: Vec<RegF32>, body: Vec<KernelStmt>) -> KernelStmt {
        KernelStmt::WhileLtU32 {
            site_id: 3,
            iv: r(9),
            limit: r(10),
            step,
            cond_pred: p(4),
            loop_state_u32: vec![r(8)],
            loop_state_f32,
            body,
        }
    }
    fn plus(dst: u32, src: u32, n: u32) -> KernelStmt {
        stmt(I::AddU32 {
            dst_r: r(dst),
            lhs_r: r(src),
            rhs_u32: imm(n),
        })
    }
    fn add(dst: u32, a: u32, b: u32) -> KernelStmt {
        stmt(I::AddU32 {
            dst_r: r(dst),
            lhs_r: r(a),
            rhs_u32: arg(b),
        })
    }
    fn constant(dst: u32, val: u32) -> KernelStmt {
        stmt(I::MovU32 {
            dst_r: r(dst),
            src_u32: imm(val),
        })
    }
    fn special(dst: u32, reg: SpecialReg) -> KernelStmt {
        stmt(I::ReadSpecial { dst_r: r(dst), reg })
    }
    fn program(body: Vec<KernelStmt>) -> KernelProgram {
        KernelProgram {
            reg_p_count: 8,
            reg_h_count: 1,
            reg_r_count: 128,
            reg_rd_count: 64,
            reg_f_count: 256,
            body,
        }
    }
    fn spec(op: CoreOpKind) -> CoreOpSpec {
        CoreOpSpec {
            op,
            dims: vec![],
            buffers: vec![],
            min_acc_dtype: DType::F32,
            require_finite: true,
        }
    }
    fn launch(wide: bool, grid: [DimExpr; 3]) -> CoreLaunch {
        CoreLaunch {
            entry_name: b"test".to_vec(),
            target_arch: if wide {
                TargetArch::Sm90a
            } else {
                TargetArch::Sm120a
            },
            block: [384, 1, 1],
            grid,
            static_smem_bytes: 64,
            dynamic_smem_bytes: 32768,
            max_smem_limit: 98304,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        }
    }
    fn map(buf_id: u32, shape: &[u32]) -> CoreTensorMapDecl {
        CoreTensorMapDecl {
            map_id: 50 + buf_id,
            buf_id,
            box_dims: shape.to_vec(),
            elem_strides: vec![1; shape.len()],
            swizzle: SwizzleKind::Xor32B,
            oob_zero: true,
        }
    }
    fn load(buf: u32, addr: u32, coords: &[u32], mb: u32) -> KernelStmt {
        stmt(I::TmaLoadG2S {
            map_id: 50 + buf,
            desc_rd: rd(buf),
            dst_smem: r(addr),
            coords: coords.iter().copied().map(r).collect(),
            mbar: barrier(mb),
        })
    }
    fn store(coords: &[u32]) -> KernelStmt {
        stmt(I::TmaStoreS2G {
            map_id: 54,
            desc_rd: rd(4),
            coords: coords.iter().copied().map(r).collect(),
            src_smem: r(4),
        })
    }
    fn slice(
        buf_id: u32,
        role: TileRole,
        base_offset: u32,
        stage_stride: u32,
        rows: u32,
        cols: u32,
        row_offset_in_cta: u32,
    ) -> StageSliceWitness {
        StageSliceWitness {
            smem_region_id: 90,
            base_offset,
            stage_stride,
            tile_bytes: rows * cols * 2,
            map_id: 50 + buf_id,
            buf_id,
            swizzle: SwizzleKind::Xor32B,
            role,
            logical_rows: rows,
            logical_cols: cols,
            row_offset_in_cta,
            col_offset_in_cta: 0,
        }
    }
    fn expected_axis(
        id: u32,
        cta_axis: Option<u8>,
        reversed_cta: bool,
        tile_size: u32,
        order: &[u32],
    ) -> AxisPartitionWitness {
        AxisPartitionWitness {
            dim_expr: dim(id),
            cta_axis,
            reversed_cta,
            tile_size,
            sub_tiles: order.len() as u32,
            sub_tile_order: order.to_vec(),
            sub_tile_inverse: order.to_vec(),
        }
    }
    fn prologue(producer: u32, arrivals: u32, slots: u32) -> Vec<KernelStmt> {
        let mut code = vec![
            special(0, SpecialReg::TidX),
            special(1, SpecialReg::LaneId),
            stmt(I::ShrU32 {
                dst_r: r(2),
                src_r: r(0),
                shift: 7,
            }),
            stmt(I::SetpU32 {
                dst_p: p(0),
                op: CmpOp::Eq,
                lhs_r: r(2),
                rhs_u32: imm(producer),
            }),
            stmt(I::SetpU32 {
                dst_p: p(1),
                op: CmpOp::Eq,
                lhs_r: r(2),
                rhs_u32: imm(1),
            }),
            stmt(I::SetpU32 {
                dst_p: p(2),
                op: CmpOp::Eq,
                lhs_r: r(0),
                rhs_u32: imm(0),
            }),
            stmt(I::SetpU32 {
                dst_p: p(3),
                op: CmpOp::Eq,
                lhs_r: r(0),
                rhs_u32: imm(128 * producer),
            }),
            stmt(I::SmemBase {
                dst_r: r(4),
                region_id: 90,
            }),
            stmt(I::SmemBase {
                dst_r: r(5),
                region_id: 91,
            }),
            stmt(I::SmemBase {
                dst_r: r(6),
                region_id: 92,
            }),
            constant(7, 0),
            constant(8, 0),
            constant(9, 0),
            constant(10, 128),
        ];
        let mut init = vec![];
        for slot in 0..slots {
            for (base, count) in [(5, 1), (6, arrivals)] {
                init.push(plus(11, base, 8 * slot));
                init.push(stmt(I::MbarrierInit {
                    target: MbarTarget::AddrReg { addr: r(11) },
                    expected_arrivals: count,
                }));
            }
        }
        code.push(branch(2, init, vec![]));
        code
    }
    fn desc(addr: u32, dest: u32) -> [KernelStmt; 4] {
        [
            stmt(I::ShrU32 {
                dst_r: r(60),
                src_r: r(addr),
                shift: 4,
            }),
            stmt(I::AndB32 {
                dst_r: r(61),
                src_r: r(60),
                mask: 0x3fff,
            }),
            stmt(I::CvtU64U32 {
                dst_rd: rd(dest),
                src_r: r(61),
            }),
            stmt(I::OrB64Imm {
                dst_rd: rd(dest),
                src_rd: rd(dest),
                imm64: 1 << 62,
            }),
        ]
    }
    fn mma(d: u32, a: u32, b: u32) -> KernelStmt {
        let regs = [f(d), f(d + 1), f(d + 2), f(d + 3)];
        stmt(I::MmaSyncBf16M16N8K16 {
            d_f4: regs,
            a_r4: [r(a), r(a + 1), r(a + 2), r(a + 3)],
            b_r2: [r(b), r(b + 1)],
            c_f4: regs,
        })
    }
    fn ss(d: u32) -> KernelStmt {
        stmt(I::WgmmaMmaAsyncSsBf16 {
            d_regs: (d..d + 8).map(f).collect(),
            desc_a: rd(10),
            desc_b: rd(11),
            n_dim: 16,
            scale_d: true,
            trans_a: false,
            trans_b: false,
        })
    }
    fn matrix(addr: u32, dst: u32, trans: bool) -> KernelStmt {
        stmt(I::LdMatrixX4B16 {
            dst_r4: [r(dst), r(dst + 1), r(dst + 2), r(dst + 3)],
            addr_r: r(addr),
            trans,
        })
    }

    #[test]
    fn contraction_recovers_matrix_pairs_and_split_descriptors() {
        let spec = spec(CoreOpKind::Contract {
            lhs_buf: 1,
            rhs_buf: 2,
            out_buf: 4,
            m_dim: 11,
            n_dim: 12,
            k_dim: 13,
            transpose_rhs: true,
            out_cast: Some(DType::BF16),
        });
        for wide in [false, true] {
            let mut launch = launch(
                wide,
                [tiles(12, 16), tiles(11, 128), DimExpr::Const { val: 1 }],
            );
            launch.tensor_maps = vec![map(1, &[32, 64]), map(2, &[32, 16]), map(4, &[16, 64])];
            let (producer, threads, groups) = if wide {
                (0, 256, vec![1, 2])
            } else {
                (1, 128, vec![0])
            };
            launch.block[0] = threads + 128;
            let mut code = prologue(producer, threads, 3);
            code.extend([
                special(12, SpecialReg::CtaIdX),
                special(13, SpecialReg::CtaIdY),
                stmt(I::ShlB32 {
                    dst_r: r(14),
                    src_r: r(12),
                    shift: 4,
                }),
                stmt(I::ShlB32 {
                    dst_r: r(15),
                    src_r: r(13),
                    shift: 7,
                }),
                plus(16, 15, 64),
                plus(17, 4, 24576),
            ]);
            let transfers = vec![
                stmt(I::ShlB32 {
                    dst_r: r(18),
                    src_r: r(8),
                    shift: 13,
                }),
                add(19, 4, 18),
                plus(20, 19, 4096),
                stmt(I::MadLoU32 {
                    dst_r: r(21),
                    a_r: r(8),
                    b_u32: imm(1024),
                    c_r: r(17),
                }),
                stmt(I::MbarrierArriveExpectTx {
                    target: barrier(91),
                    tx_bytes: 9216,
                }),
                load(1, 19, &[9, 15], 91),
                load(1, 20, &[9, 16], 91),
                load(2, 21, &[9, 14], 91),
            ];
            let consumer = if wide {
                let half = |offset, dst| {
                    let mut body = vec![plus(18, 4, offset)];
                    body.extend(desc(17, 11));
                    body.extend(desc(18, 10));
                    body.push(ss(dst));
                    for id in [10, 11] {
                        body.push(stmt(I::AddU64Imm {
                            dst_rd: rd(id),
                            lhs_rd: rd(id),
                            imm64: 2,
                        }));
                    }
                    body.push(ss(dst));
                    vec![counted(32, (dst..dst + 8).map(f).collect(), body)]
                };
                vec![branch(1, half(0, 8), half(4096, 0))]
            } else {
                vec![counted(
                    32,
                    (0..16).map(f).collect(),
                    vec![
                        plus(18, 4, 1024),
                        matrix(18, 24, false),
                        matrix(17, 32, false),
                        matrix(4, 28, false),
                        mma(0, 24, 34),
                        mma(12, 28, 34),
                        mma(8, 24, 32),
                        mma(4, 28, 32),
                        plus(18, 18, 32),
                        matrix(18, 24, false),
                        mma(0, 24, 34),
                    ],
                )]
            };
            code.push(branch(
                0,
                vec![counted(32, vec![], vec![branch(3, transfers, vec![])])],
                consumer,
            ));
            if wide {
                code.push(branch(2, vec![store(&[14, 16]), store(&[14, 15])], vec![]));
            } else {
                launch.params.push(CoreParamDecl {
                    param_id: 7,
                    name: vec![],
                    kind: CoreParamKind::Ptr { buf_id: 4 },
                });
                code.extend([
                    stmt(I::LoadParamU64 {
                        dst_rd: rd(5),
                        param_id: 7,
                    }),
                    stmt(I::MadLoU32 {
                        dst_r: r(40),
                        a_r: r(15),
                        b_u32: imm(16),
                        c_r: r(14),
                    }),
                    stmt(I::MulWideU32 {
                        dst_rd: rd(6),
                        lhs_r: r(40),
                        rhs_u32: imm(2),
                    }),
                    stmt(I::AddU64 {
                        dst_rd: rd(7),
                        lhs_rd: rd(5),
                        rhs_rd: rd(6),
                    }),
                    stmt(I::AddU64Imm {
                        dst_rd: rd(8),
                        lhs_rd: rd(7),
                        imm64: 2048,
                    }),
                ]);
                for addr in [8, 7] {
                    code.push(stmt(I::StGlobalF32AsBf16 {
                        addr_rd: rd(addr),
                        tmp_h: Reg16 { id: 0 },
                        val_f: f(0),
                    }));
                }
            }
            let expected_bindings = if wide {
                vec![(0, 0, 8), (1, 0, 0)]
            } else {
                vec![(0, 0, 4), (0, 1, 12), (1, 0, 8), (1, 1, 0)]
            };
            let width = if wide { 8 } else { 4 };
            let expected = KernelWitness::Gemm(GemmWitness {
                tile_m: 128,
                tile_n: 16,
                tile_k: 32,
                producer_wg: producer,
                consumer_wgs: groups,
                uses_wgmma: wide,
                ring: RingChannelWitness {
                    full_mb_region: 91,
                    empty_mb_region: 92,
                    n_stages: 3,
                    consumer_threads: threads,
                    stage_tx_bytes: 9216,
                    slices: vec![
                        slice(1, TileRole::ContractLhs, 0, 8192, 64, 32, 0),
                        slice(1, TileRole::ContractLhs, 4096, 8192, 64, 32, 64),
                        slice(2, TileRole::ContractRhs, 24576, 1024, 16, 32, 0),
                    ],
                },
                acc_bindings: expected_bindings
                    .into_iter()
                    .map(|(m_tile_idx, n_tile_idx, start)| GemmAccBinding {
                        m_tile_idx,
                        n_tile_idx,
                        regs: (start..start + width).map(f).collect(),
                    })
                    .collect(),
                epilogue_partition: TilePartitionWitness {
                    out_buf_id: 4,
                    axes: vec![
                        expected_axis(11, Some(1), false, 128, &[1, 0]),
                        expected_axis(12, Some(0), false, 16, &[0]),
                    ],
                },
            });
            assert_eq!(
                synthesize_witness(&spec, &launch, &program(code)).unwrap(),
                expected
            );
        }
    }

    const NEG: f32 = -1.0e24;
    const MASK: f32 = -1.0e10;
    fn attention_consumer(wide: bool, base: u32) -> Vec<KernelStmt> {
        let mut code = Vec::new();
        let state: Vec<_> = [0, 1, 4, 5]
            .into_iter()
            .chain(8..16)
            .map(|i| f(base + i))
            .collect();
        for &dst_f in &state {
            let value = if dst_f.id < base + 2 { NEG } else { 0.0 };
            code.push(stmt(I::MovF32 {
                dst_f,
                src_f32: bits(value),
            }));
        }
        let mut body = vec![];
        if wide {
            body.extend(desc(4, 10));
            body.extend(desc(22, 11));
            body.push(ss(base + 16));
        } else {
            body.extend([
                matrix(4, 32, false),
                matrix(22, 36, false),
                mma(base + 16, 32, 36),
                mma(base + 20, 32, 38),
            ]);
        }
        let scale = if wide {
            0.25
        } else {
            0.25 * std::f32::consts::LOG2_E
        };
        for row in [1, 0] {
            let (m, l, s) = (f(base + row), f(base + 4 + row), f(base + 16 + row * 2));
            let (new, delta, alpha) = (f(base + 24 + row), f(base + 26 + row), f(base + 28 + row));
            body.extend([
                stmt(I::MulF32 {
                    dst_f: s,
                    lhs_f: s,
                    rhs_f32: bits(scale),
                }),
                stmt(I::SelpF32 {
                    dst_f: s,
                    a_f32: bits(MASK),
                    b_f: s,
                    pred: p(5),
                }),
                stmt(I::MaxF32 {
                    dst_f: new,
                    lhs_f: s,
                    rhs_f: m,
                }),
                stmt(I::SubF32 {
                    dst_f: delta,
                    lhs_f: m,
                    rhs_f: new,
                }),
            ]);
            if wide {
                body.push(stmt(I::MulF32 {
                    dst_f: delta,
                    lhs_f: delta,
                    rhs_f32: bits(std::f32::consts::LOG2_E),
                }));
            }
            body.extend([
                stmt(I::Ex2ApproxF32 {
                    dst_f: alpha,
                    src_f: delta,
                    ftz: true,
                }),
                stmt(I::FmaRnF32 {
                    dst_f: l,
                    a_f: l,
                    b_f: alpha,
                    c_f: s,
                }),
            ]);
            for col in [5, 4, 1, 0] {
                let reg = f(base + 8 + row * 2 + col);
                body.push(stmt(I::MulF32 {
                    dst_f: reg,
                    lhs_f: reg,
                    rhs_f32: F32Operand::Reg { reg: alpha },
                }));
            }
            body.push(stmt(I::MovF32 {
                dst_f: m,
                src_f32: F32Operand::Reg { reg: new },
            }));
        }
        if wide {
            body.extend(desc(23, 12));
            body.push(stmt(I::WgmmaMmaAsyncRsBf16 {
                d_regs: (base + 8..base + 16).map(f).collect(),
                a_r4: [r(40), r(41), r(42), r(43)],
                desc_b: rd(12),
                n_dim: 16,
                scale_d: true,
                trans_b: true,
            }));
        } else {
            body.extend([
                matrix(23, 44, true),
                mma(base + 12, 40, 46),
                mma(base + 8, 40, 44),
            ]);
        }
        code.push(counted(16, state, body));
        for row in [1, 0] {
            code.push(stmt(I::RcpApproxFtzF32 {
                dst_f: f(base + 30 + row),
                src_f: f(base + 4 + row),
            }));
        }
        code
    }

    fn attention(wide: bool, reverse: bool) {
        let mut spec = spec(CoreOpKind::CausalGqaAttention {
            q_buf: 1,
            k_buf: 2,
            v_buf: 3,
            out_buf: 4,
            batch_dim: 11,
            h_q_dim: 12,
            gqa_group: 4,
            seq_dim: 13,
            head_dim: 14,
            scale: CoreDy { m: 1, e: -2 },
            causal: true,
            out_cast: Some(DType::BF16),
        });
        spec.dims.push(CoreDimBound {
            dim_id: 14,
            min: 16,
            max: 16,
            multiple_of: 16,
        });
        spec.buffers.push(CoreBufferSpec {
            buf_id: 4,
            dims: (11..=14).map(dim).collect(),
            dtype: DType::BF16,
            writable: true,
            value_range: None,
            tolerance: None,
        });
        let mut launch = launch(
            wide,
            if reverse {
                [dim(12), dim(11), tiles(13, 128)]
            } else {
                [tiles(13, 128), dim(12), dim(11)]
            },
        );
        launch.tensor_maps = vec![
            map(1, &[16, 64, 1, 1]),
            map(2, &[16, 16, 1, 1]),
            map(3, &[16, 16, 1, 1]),
            map(4, &[8, 64, 1, 1]),
        ];
        let mut code = prologue(0, 256, 2);
        if reverse {
            code.extend([
                special(12, SpecialReg::CtaIdX),
                special(13, SpecialReg::CtaIdY),
                special(14, SpecialReg::CtaIdZ),
                special(15, SpecialReg::NCtaIdZ),
                stmt(I::SubU32 {
                    dst_r: r(16),
                    lhs_r: r(15),
                    rhs_u32: imm(1),
                }),
                stmt(I::SubU32 {
                    dst_r: r(17),
                    lhs_r: r(16),
                    rhs_u32: arg(14),
                }),
            ]);
        } else {
            code.extend([
                special(17, SpecialReg::CtaIdX),
                special(12, SpecialReg::CtaIdY),
                special(13, SpecialReg::CtaIdZ),
            ]);
        }
        code.extend([
            stmt(I::ShlB32 {
                dst_r: r(18),
                src_r: r(17),
                shift: 7,
            }),
            plus(19, 18, 64),
            stmt(I::ShrU32 {
                dst_r: r(20),
                src_r: r(12),
                shift: 2,
            }),
            plus(21, 4, 2048),
            plus(22, 4, 4096),
            plus(23, 22, 512),
            constant(27, 8),
            branch(
                2,
                vec![
                    stmt(I::MbarrierInit {
                        target: barrier(93),
                        expected_arrivals: 1,
                    }),
                    stmt(I::MbarrierArriveExpectTx {
                        target: barrier(93),
                        tx_bytes: 4096,
                    }),
                    load(1, 4, &[7, 18, 12, 13], 93),
                    load(1, 21, &[7, 19, 12, 13], 93),
                ],
                vec![],
            ),
        ]);
        let transfers = vec![
            stmt(I::MulLoU32 {
                dst_r: r(24),
                lhs_r: r(8),
                rhs_u32: imm(1024),
            }),
            add(25, 22, 24),
            add(26, 23, 24),
            stmt(I::MbarrierArriveExpectTx {
                target: barrier(91),
                tx_bytes: 1024,
            }),
            load(3, 26, &[7, 9, 20, 13], 91),
            load(2, 25, &[7, 9, 20, 13], 91),
        ];
        let consumer = if wide {
            vec![branch(
                1,
                attention_consumer(wide, 0),
                attention_consumer(wide, 64),
            )]
        } else {
            attention_consumer(wide, 0)
        };
        code.push(branch(
            0,
            vec![counted(16, vec![], vec![branch(2, transfers, vec![])])],
            consumer,
        ));
        code.push(branch(
            2,
            vec![
                store(&[27, 18, 12, 13]),
                store(&[27, 19, 12, 13]),
                store(&[7, 18, 12, 13]),
                store(&[7, 19, 12, 13]),
            ],
            vec![],
        ));
        let mut row_states = Vec::new();
        for base in (0..if wide { 2 } else { 1 }).map(|i| 64 * i) {
            for row in 0..2 {
                let start = base + 8 + 2 * row;
                row_states.push(AttnRowStateWitness {
                    row_in_warp: row,
                    m_reg: f(base + row),
                    l_reg: f(base + 4 + row),
                    o_regs: vec![f(start), f(start + 1), f(start + 4), f(start + 5)],
                });
            }
        }
        let order = if reverse { [1, 0, 2] } else { [2, 1, 0] };
        let expected = KernelWitness::Attention(AttentionWitness {
            tile_q: 128,
            tile_kv: 16,
            head_dim: 16,
            gqa_group: 4,
            producer_wg: 0,
            consumer_wgs: vec![1, 2],
            q_mb_region: 93,
            q_tx_bytes: 4096,
            q_slices: vec![
                slice(1, TileRole::AttnQ, 0, 0, 64, 16, 0),
                slice(1, TileRole::AttnQ, 2048, 0, 64, 16, 64),
            ],
            kv_ring: RingChannelWitness {
                full_mb_region: 91,
                empty_mb_region: 92,
                n_stages: 2,
                consumer_threads: 256,
                stage_tx_bytes: 1024,
                slices: vec![
                    slice(3, TileRole::AttnV, 4608, 1024, 16, 16, 0),
                    slice(2, TileRole::AttnK, 4096, 1024, 16, 16, 0),
                ],
            },
            uses_wgmma: wide,
            reverse_q_cta_z: reverse,
            scale_in_log2_domain: !wide,
            causal_mask_neg_bits: MASK.to_bits(),
            neg_init_bits: NEG.to_bits(),
            row_states,
            epilogue_partition: TilePartitionWitness {
                out_buf_id: 4,
                axes: vec![
                    expected_axis(11, Some(order[0]), false, 1, &[0]),
                    expected_axis(12, Some(order[1]), false, 1, &[0]),
                    expected_axis(13, Some(order[2]), reverse, 128, &[0, 1]),
                    expected_axis(14, None, false, 16, &[1, 0]),
                ],
            },
        });
        assert_eq!(
            synthesize_witness(&spec, &launch, &program(code)).unwrap(),
            expected
        );
    }

    #[test]
    fn attention_shared_consumer_and_log2_scores() {
        attention(false, false);
        attention(false, true);
    }

    #[test]
    fn attention_split_consumers_and_explicit_log2_conversion() {
        attention(true, false);
        attention(true, true);
    }

    #[test]
    fn elementwise_derives_non_involutive_store_order_and_inverse() {
        let mut spec = spec(CoreOpKind::ElementwiseScaleAdd {
            in_a_buf: 1,
            in_b_buf: None,
            out_buf: 4,
            len_dim: 11,
            scale: verikernel_certified::numerics::core_dy_one(),
            out_cast: None,
        });
        let mut launch = launch(
            false,
            [
                tiles(11, 384),
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
            ],
        );
        spec.dims.push(CoreDimBound {
            dim_id: 11,
            min: 1,
            max: 10000,
            multiple_of: 1,
        });
        launch.block = [128, 1, 1];
        launch.params.push(CoreParamDecl {
            param_id: 7,
            name: vec![],
            kind: CoreParamKind::Ptr { buf_id: 4 },
        });
        let mut code = vec![
            special(0, SpecialReg::TidX),
            special(1, SpecialReg::CtaIdX),
            stmt(I::LoadParamU64 {
                dst_rd: rd(0),
                param_id: 7,
            }),
            stmt(I::MadLoU32 {
                dst_r: r(2),
                a_r: r(1),
                b_u32: imm(384),
                c_r: r(0),
            }),
            stmt(I::MulWideU32 {
                dst_rd: rd(1),
                lhs_r: r(2),
                rhs_u32: imm(4),
            }),
            stmt(I::AddU64 {
                dst_rd: rd(2),
                lhs_rd: rd(0),
                rhs_rd: rd(1),
            }),
        ];
        for imm64 in [1024, 0, 512] {
            code.push(stmt(I::AddU64Imm {
                dst_rd: rd(3),
                lhs_rd: rd(2),
                imm64,
            }));
            code.push(stmt(I::StGlobalF32 {
                addr_rd: rd(3),
                val_f: f(0),
            }));
        }
        let expected = KernelWitness::Elementwise(ElementwiseWitness {
            items_per_thread: 3,
            partition: TilePartitionWitness {
                out_buf_id: 4,
                axes: vec![AxisPartitionWitness {
                    dim_expr: dim(11),
                    cta_axis: Some(0),
                    reversed_cta: false,
                    tile_size: 384,
                    sub_tiles: 3,
                    sub_tile_order: vec![2, 0, 1],
                    sub_tile_inverse: vec![1, 2, 0],
                }],
            },
        });
        assert_eq!(
            synthesize_witness(&spec, &launch, &program(code)).unwrap(),
            expected
        );
        assert!(synthesize_witness(&spec, &launch, &program(vec![])).is_err());
    }
}
