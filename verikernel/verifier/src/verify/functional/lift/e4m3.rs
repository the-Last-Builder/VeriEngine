//! Packed global E4M3 reads. Keep raw bytes opaque to scalar operations until both
//! widening conversions have been matched; `pack2` alone does not encode a format.

use super::{
    IdxExpr, IdxGuard, MmaOperandView, Operand, PtxInst, RegState, TensorExpr, UnaryMathOp,
    spec_buf_dtype,
};
use crate::ptx::lower::{GlobalSiteMeta, LoweredKernel};
use crate::smt::SolverMode;
use crate::spec::{BlockQuantFormat, OpSpec, SpecDType};
use crate::verify::functional::smt_equiv::check_guard_implied_qf_lia;
use std::collections::BTreeSet;
use verikernel_core::ir::CmpOp;

/// The memory domain proves the full N-D box. Also prove the innermost span here
/// so even a functional-only check cannot invent a lane in the following row.
pub(super) fn checked_sites(
    lowered: &LoweredKernel,
    spec: &OpSpec,
    mode: SolverMode,
    timeout_ms: u64,
    extra_smt_checks: &mut usize,
) -> BTreeSet<u32> {
    let vars = &lowered.var_table;
    let mut checked = BTreeSet::new();
    for (&id, site) in &lowered.sites.global_sites {
        if site.is_store
            || !matches!(site.width_bytes, 2 | 4 | 16)
            || site.width_bytes != site.width_elems
            || spec_buf_dtype(&site.buf_name, spec) != Some(SpecDType::E4m3)
        {
            continue;
        }
        let width = i64::from(site.width_bytes);
        let Some(buf) = lowered
            .launch_contract
            .buffers
            .iter()
            .find(|b| b.buf_id == site.buf_id)
        else {
            continue;
        };
        // Core dimensions are innermost first, unlike the functional coordinates.
        let (Some(dim), Some(col)) = (buf.dims.first(), site.coords.last()) else {
            continue;
        };
        if buf.dims.len() != site.coords.len()
            || !site
                .linear_elem_offset
                .as_ref()
                .is_some_and(|off| vars.expr_is_multiple_of(off, width))
        {
            continue;
        }
        let bounded = vars.expr_bounds(col).is_some_and(|(lo, hi)| {
            lo >= 0
                && hi
                    .checked_add(width)
                    .zip(vars.expr_min_val(dim))
                    .is_some_and(|(end, len)| end <= len)
        });
        if !bounded {
            let start = IdxExpr::from_linear(col);
            let mut end = start.clone();
            let Some(limit) = end.constant.checked_add(width) else {
                continue;
            };
            end.constant = limit;
            *extra_smt_checks += 1;
            if check_guard_implied_qf_lia(
                &[
                    IdxGuard::new(start, CmpOp::Ge, IdxExpr::zero()),
                    IdxGuard::new(end, CmpOp::Le, IdxExpr::from_linear(dim)),
                ],
                &site.guards,
                &[],
                vars,
                mode,
                timeout_ms,
            ) != Some(true)
            {
                continue;
            }
        }
        checked.insert(id);
    }
    checked
}

pub(super) fn is_rounded_pair((lo, hi): &(TensorExpr, TensorExpr)) -> bool {
    [lo, hi].into_iter().all(|lane| {
        matches!(
            lane,
            TensorExpr::Unary {
                op: UnaryMathOp::RoundTo(SpecDType::E4m3),
                ..
            } | TensorExpr::QuantizeCode {
                format: BlockQuantFormat::Mxfp8Ue8m0B32,
                ..
            }
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    E4m3x4,
    E4m3x2,
    F16x2,
    F16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PackedLoad {
    buf: String,
    coords: Vec<IdxExpr>,
    format: Format,
}

impl PackedLoad {
    pub(super) fn load(inst: &PtxInst, site: &GlobalSiteMeta, coords: Vec<IdxExpr>) -> RegState {
        if inst.operands.len() != 2 {
            return RegState::opaque("unexpected packed E4M3 load operands");
        }
        let format = match (site.width_bytes, inst.operands.first()) {
            (2, Some(Operand::Reg(_))) if inst.modifiers == ["global", "b16"] => Format::E4m3x2,
            (4, Some(Operand::Reg(_)))
                if inst.modifiers == ["global", "b32"] || inst.modifiers == ["global", "u32"] =>
            {
                Format::E4m3x4
            }
            (16, Some(Operand::Tuple(words)))
                if words.len() == 4 && inst.modifiers == ["global", "v4", "b32"] =>
            {
                Format::E4m3x4
            }
            _ => return RegState::opaque("unsupported packed E4M3 load"),
        };
        Self {
            buf: site.buf_name.clone(),
            coords,
            format,
        }
        .into_reg()
    }

    fn into_reg(self) -> RegState {
        let mut reg = RegState::opaque("packed E4M3 load requires exact widening");
        reg.e4m3_load = Some(Box::new(self));
        reg
    }

    fn into_load(self) -> TensorExpr {
        TensorExpr::Load {
            buf: self.buf,
            coords: self.coords,
        }
    }

    pub(super) fn split(mut self, inst: &PtxInst) -> Option<[RegState; 2]> {
        if inst.modifiers != ["b32"] || inst.operands.len() != 2 {
            return None;
        }
        let (format, stride) = match self.format {
            Format::E4m3x4 => (Format::E4m3x2, 2),
            Format::F16x2 => (Format::F16, 1),
            _ => return None,
        };
        self.format = format;
        let mut hi = self.clone();
        let col = hi.coords.last_mut()?;
        col.constant = col.constant.checked_add(stride)?;
        Some([self.into_reg(), hi.into_reg()])
    }

    pub(super) fn widen(mut self, inst: &PtxInst) -> RegState {
        if inst.operands.len() != 2 {
            return RegState::opaque("unexpected packed E4M3 conversion operands");
        }
        match self.format {
            Format::E4m3x2 if inst.modifiers == ["rn", "f16x2", "e4m3x2"] => {
                self.format = Format::F16x2;
                self.into_reg()
            }
            Format::F16 if inst.modifiers == ["f32", "f16"] => {
                RegState::from_expr(self.into_load())
            }
            _ => RegState::opaque("mismatched packed E4M3 conversion"),
        }
    }
}

impl RegState {
    /// MMA consumes the original four bytes directly, without scalar widening.
    pub(super) fn into_mma_view(self) -> MmaOperandView {
        if let Some(raw) = self.e4m3_load
            && raw.format == Format::E4m3x4
        {
            return MmaOperandView {
                expr: raw.into_load(),
                width_bytes: Some(4),
                ldmatrix_frag: None,
            };
        }
        MmaOperandView {
            expr: self.expr,
            width_bytes: self.load_width_bytes,
            ldmatrix_frag: self.ldmatrix_frag,
        }
    }
}

/// Every path from the loop header to a use must first overwrite the register.
/// Stop each path at its first unconditional definition, never at a guarded write.
pub(super) fn is_loop_scratch(lowered: &LoweredKernel, header: usize, reg: &str) -> bool {
    use crate::ptx::cfg::Terminator;
    fn mentions(op: &Operand, reg: &str) -> bool {
        match op {
            Operand::Reg(r) | Operand::Ident(r) | Operand::Mem { base: r, .. } => r == reg,
            Operand::DualReg(r, p) => r == reg || p == reg,
            Operand::Tuple(items) => items.iter().any(|op| mentions(op, reg)),
            Operand::TensorCoord { base, coords } => {
                base == reg || coords.iter().any(|op| mentions(op, reg))
            }
            _ => false,
        }
    }
    let cfg = &lowered.cfg;
    let mut pending = vec![header];
    let mut seen = BTreeSet::new();
    let mut defined = false;
    'path: while let Some(b) = pending.pop() {
        if !cfg.loops[&header].contains(&b) || !seen.insert(b) {
            continue;
        }
        let block = &cfg.blocks[b];
        for inst in block.insts(&lowered.entry) {
            if inst.guard.as_ref().is_some_and(|g| g.pred_reg == reg)
                || inst.operands.iter().skip(1).any(|op| mentions(op, reg))
            {
                return false;
            }
            if let Some(dst) = inst.operands.first()
                && mentions(dst, reg)
            {
                if inst.guard.is_none()
                    && matches!(inst.opcode.as_str(), "mov" | "add" | "mul" | "mad")
                    && matches!(dst, Operand::Reg(_))
                {
                    defined = true;
                    continue 'path;
                }
                return false;
            }
        }
        if let Terminator::CondBranch { guard, .. } = &block.term
            && guard.pred_reg == reg
        {
            return false;
        }
        pending.extend(block.successors());
    }
    defined
}
