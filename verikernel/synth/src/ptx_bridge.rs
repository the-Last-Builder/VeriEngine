//! Untrusted lifting of canonical PTX into a candidate program. Parsing or lifting does not
//! certify the input: only byte identity with checked emission can transfer a guarantee.

use crate::ptx::{
    Operand, PredGuard, PtxEntry, PtxInst, PtxModule, PtxStmt, PtxTarget, WgmmaDescriptor,
    parse_ptx,
};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_ptx_semantics::{
    F32Operand, KernelInst, KernelProgram, KernelStmt, MbarTarget, ParityOperand, Pred, Reg16,
    Reg32, Reg64, RegF32, SpecialReg, U32Operand,
};
use verikernel_spec_model::{CoreLaunch, CoreParamDecl, CoreParamKind, SharedElemKind, TargetArch};

/// Scope of a guarantee on the emitted bytes, relative to an external PTX file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtxAttribution {
    IdenticalToOriginal,
    EmittedCanonicalOnly { first_diff_byte: usize },
}

/// Compare the original bytes without normalizing whitespace, comments or line endings.
pub fn attribute_emitted_ptx(original_ptx: &str, emitted_ptx_bytes: &[u8]) -> PtxAttribution {
    let original = original_ptx.as_bytes();
    if original == emitted_ptx_bytes {
        return PtxAttribution::IdenticalToOriginal;
    }
    let first_diff_byte = original
        .iter()
        .zip(emitted_ptx_bytes)
        .position(|(a, b)| a != b)
        .unwrap_or(original.len().min(emitted_ptx_bytes.len()));
    PtxAttribution::EmittedCanonicalOnly { first_diff_byte }
}

fn parse(ptx: &str) -> Result<PtxModule, String> {
    parse_ptx(ptx).map_err(|errors| {
        errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    })
}

/// Recover a structured candidate, resolving symbol IDs through the caller's launch contract.
/// Unrecognized control flow or instructions are errors, not omitted statements.
pub fn lift_ptx_to_core_program(ptx: &str, launch: &CoreLaunch) -> Result<KernelProgram, String> {
    let module = parse(ptx)?;
    let target = match launch.target_arch {
        TargetArch::Sm90 => PtxTarget::Sm90,
        TargetArch::Sm90a => PtxTarget::Sm90a,
        TargetArch::Sm120 => PtxTarget::Sm120,
        TargetArch::Sm120a => PtxTarget::Sm120a,
    };
    if module.target != target {
        return Err(format!(
            "expected PTX target {target}, got {}",
            module.target
        ));
    }
    let name =
        std::str::from_utf8(&launch.entry_name).map_err(|e| format!("invalid entry name: {e}"))?;
    let mut entries = module.entries.iter().filter(|e| e.name == name);
    let entry = entries
        .next()
        .ok_or_else(|| format!("missing PTX entry `{name}`"))?;
    if entries.next().is_some() {
        return Err(format!("duplicate PTX entry `{name}`"));
    }
    validate_declarations(&module, entry, launch)?;
    let mut labels = BTreeSet::new();
    for stmt in &entry.stmts {
        if let PtxStmt::Label { name, line } = stmt
            && !labels.insert(name)
        {
            return Err(format!("ptx:{line}: duplicate label `{name}`"));
        }
    }
    let [body @ .., PtxStmt::Inst(ret)] = entry.stmts.as_slice() else {
        return Err(format!("PTX entry `{name}` must end with ret"));
    };
    if !plain(ret, "ret") || !ret.operands.is_empty() {
        return Err(format!("ptx:{}: expected final ret, got `{ret}`", ret.line));
    }
    let mut program = register_file(entry)?;
    let mut bridge = Bridge {
        launch,
        regs: &program,
        next_site: 1,
    };
    program.body = bridge.block(body, &mut Definitions::new(), 0)?;
    Ok(program)
}

fn validate_declarations(
    module: &PtxModule,
    entry: &PtxEntry,
    launch: &CoreLaunch,
) -> Result<(), String> {
    let name = &entry.name;
    if entry.maxnreg != launch.maxnreg {
        return Err(format!(
            "PTX entry `{name}`: expected .maxnreg {:?}, got {:?}",
            launch.maxnreg, entry.maxnreg
        ));
    }
    if entry.params.len() != launch.params.len() {
        return Err(format!(
            "PTX entry `{name}`: expected {} parameters, got {}",
            launch.params.len(),
            entry.params.len()
        ));
    }
    for (actual, expected) in entry.params.iter().zip(&launch.params) {
        let (dtype, align, len) = match expected.kind {
            CoreParamKind::Ptr { .. } => ("u64", None, None),
            CoreParamKind::ScalarDim { .. } => ("u32", None, None),
            CoreParamKind::TensorMap { .. } => ("b8", Some(64), Some(128)),
        };
        if actual.name.as_bytes() != expected.name
            || actual.is_reg
            || actual.is_ptr
            || (actual.dtype.as_str(), actual.align, actual.array_len) != (dtype, align, len)
        {
            return Err(format!(
                "PTX entry `{name}`: expected parameter `{}` .{dtype} align={align:?} length={len:?}, got {actual:?}",
                String::from_utf8_lossy(&expected.name)
            ));
        }
    }

    // Emission moves externs to module scope, preserving order within each storage class.
    let mut externs = launch.shared_regions.iter().filter(|s| s.is_extern);
    let mut statics = launch.shared_regions.iter().filter(|s| !s.is_extern);
    for actual in module.extern_shared.iter().chain(&entry.shared) {
        let expected = if actual.is_extern {
            externs.next()
        } else {
            statics.next()
        }
        .ok_or_else(|| format!("PTX entry `{name}`: unexpected .shared declaration {actual:?}"))?;
        let (dtype, elem_bytes) = match expected.elem_kind {
            SharedElemKind::B8 => ("b8", 1),
            SharedElemKind::B64 => ("b64", 8),
            SharedElemKind::F32 => ("f32", 4),
            SharedElemKind::U32 => ("u32", 4),
        };
        if actual.name.as_bytes() != expected.name
            || actual.align != expected.align_bytes
            || actual.elem_type != dtype
            || elem_bytes != expected.elem_bytes
            || actual.count.is_none() != expected.is_extern
            || actual.count.unwrap_or(0) != expected.count
        {
            return Err(format!(
                "PTX entry `{name}`: expected .shared `{}` .{dtype} ({} bytes) align={} count={} extern={}, got {actual:?}",
                String::from_utf8_lossy(&expected.name),
                expected.elem_bytes,
                expected.align_bytes,
                expected.count,
                expected.is_extern
            ));
        }
    }
    if let Some(missing) = externs.chain(statics).next() {
        return Err(format!(
            "PTX entry `{name}`: missing .shared declaration `{}`",
            String::from_utf8_lossy(&missing.name)
        ));
    }
    Ok(())
}

fn register_file(entry: &PtxEntry) -> Result<KernelProgram, String> {
    let mut program = KernelProgram {
        reg_p_count: 0,
        reg_h_count: 0,
        reg_r_count: 0,
        reg_rd_count: 0,
        reg_f_count: 0,
        body: Vec::new(),
    };
    for decl in &entry.regs {
        let prefix = decl.prefix.trim_end_matches(|c: char| c.is_ascii_digit());
        let count = match (prefix, decl.dtype.as_str()) {
            ("%p", "pred") => &mut program.reg_p_count,
            ("%h", "b16" | "u16") => &mut program.reg_h_count,
            ("%r", "b32" | "u32") => &mut program.reg_r_count,
            ("%rd", "b64" | "u64") => &mut program.reg_rd_count,
            ("%f", "f32") => &mut program.reg_f_count,
            _ => return Err(format!("unsupported register declaration {decl:?}")),
        };
        *count = match decl.count {
            Some(n) if n > 0 && *count == 0 && decl.prefix == prefix => n,
            None if decl.prefix == format!("{prefix}{count}") => {
                count.checked_add(1).ok_or("register count overflow")?
            }
            _ => {
                return Err(format!(
                    "expected a dense register declaration, got {decl:?}"
                ));
            }
        };
    }
    Ok(program)
}

fn index(name: &str, prefix: &str, count: u32) -> Result<u32, String> {
    name.strip_prefix(prefix)
        .filter(|suffix| !suffix.starts_with('0') || *suffix == "0")
        .and_then(|id| id.parse::<u32>().ok())
        .filter(|id| *id < count)
        .ok_or_else(|| format!("expected a declared {prefix} register, got `{name}`"))
}

fn register(op: &Operand) -> Result<&str, String> {
    match op {
        Operand::Reg(name) => Ok(name),
        _ => Err(format!("expected register, got `{op}`")),
    }
}

fn address(op: &Operand) -> Result<&str, String> {
    match op {
        Operand::Mem { base, offset: 0 } => Ok(base),
        _ => Err(format!("expected [base] without offset, got `{op}`")),
    }
}

fn imm(op: &Operand) -> Result<u32, String> {
    if let Operand::ImmInt(n) = op
        && let Ok(val) = u32::try_from(*n)
    {
        return Ok(val);
    }
    Err(format!("expected u32 immediate, got `{op}`"))
}

fn flag(op: &Operand) -> Result<bool, String> {
    match op {
        Operand::ImmInt(0) => Ok(false),
        Operand::ImmInt(1) => Ok(true),
        _ => Err(format!("expected 0 or 1, got `{op}`")),
    }
}

fn tuple<T, const N: usize>(
    op: &Operand,
    read: impl Fn(&str) -> Result<T, String>,
) -> Result<[T; N], String> {
    let Operand::Tuple(items) = op else {
        return Err(format!("expected register tuple, got `{op}`"));
    };
    items
        .iter()
        .map(|item| read(register(item)?))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| format!("expected {N} registers, got {}", items.len()))
}

fn plain(inst: &PtxInst, mnemonic: &str) -> bool {
    inst.guard.is_none() && inst.full_mnemonic() == mnemonic
}

fn branch(inst: &PtxInst) -> Result<(&str, Option<&PredGuard>), String> {
    if inst.opcode == "bra"
        && inst.modifiers.is_empty()
        && let [Operand::Ident(target)] = inst.operands.as_slice()
    {
        return Ok((target, inst.guard.as_ref()));
    }
    Err(format!("expected direct branch, got `{inst}`"))
}

// Only search the enclosing slice. A branch cannot consume a sibling's or parent's label.
fn split_label<'a>(
    stmts: &'a [PtxStmt],
    target: &str,
) -> Result<(&'a [PtxStmt], &'a [PtxStmt]), String> {
    let pos = stmts
        .iter()
        .position(|s| matches!(s, PtxStmt::Label { name, .. } if name == target))
        .ok_or_else(|| format!("missing or out-of-block branch target `{target}`"))?;
    Ok((&stmts[..pos], &stmts[pos + 1..]))
}

// A key means definitely defined; its value, when present, identifies the loaded tensor map.
type Definitions<'a> = BTreeMap<&'a str, Option<u32>>;

// In this subset all register destinations are in operand zero, including matrix tuples.
fn visit_writes<'a>(stmts: &'a [PtxStmt], mut visit: impl FnMut(&'a str)) {
    for stmt in stmts {
        if let PtxStmt::Inst(i) = stmt
            && let Some(dst) = i.operands.first()
        {
            dst.for_each_defined_reg(&mut visit);
        }
    }
}

struct Bridge<'a> {
    launch: &'a CoreLaunch,
    regs: &'a KernelProgram,
    next_site: u32,
}

impl Bridge<'_> {
    fn r(&self, name: &str) -> Result<Reg32, String> {
        Ok(Reg32 {
            id: index(name, "%r", self.regs.reg_r_count)?,
        })
    }

    fn rd(&self, name: &str) -> Result<Reg64, String> {
        Ok(Reg64 {
            id: index(name, "%rd", self.regs.reg_rd_count)?,
        })
    }

    fn f(&self, name: &str) -> Result<RegF32, String> {
        Ok(RegF32 {
            id: index(name, "%f", self.regs.reg_f_count)?,
        })
    }

    fn p(&self, name: &str) -> Result<Pred, String> {
        Ok(Pred {
            id: index(name, "%p", self.regs.reg_p_count)?,
        })
    }

    fn uint(&self, op: &Operand) -> Result<U32Operand, String> {
        match op {
            Operand::Reg(name) => Ok(U32Operand::Reg { reg: self.r(name)? }),
            _ => Ok(U32Operand::Imm { val: imm(op)? }),
        }
    }

    fn float(&self, op: &Operand) -> Result<F32Operand, String> {
        match op {
            Operand::ImmF32Bits(bits) => Ok(F32Operand::Bits { bits: *bits }),
            _ => Ok(F32Operand::Reg {
                reg: self.f(register(op)?)?,
            }),
        }
    }

    fn param(&self, name: &str) -> Result<&CoreParamDecl, String> {
        self.launch
            .params
            .iter()
            .find(|p| p.name == name.as_bytes())
            .ok_or_else(|| format!("unknown launch parameter `{name}`"))
    }

    fn region(&self, name: &str) -> Result<u32, String> {
        self.launch
            .shared_regions
            .iter()
            .find(|s| s.name == name.as_bytes())
            .map(|s| s.region_id)
            .ok_or_else(|| format!("unknown shared region `{name}`"))
    }

    fn mbar(&self, op: &Operand) -> Result<MbarTarget, String> {
        let base = address(op)?;
        if base.starts_with('%') {
            Ok(MbarTarget::AddrReg {
                addr: self.r(base)?,
            })
        } else {
            Ok(MbarTarget::StaticRegion {
                region_id: self.region(base)?,
            })
        }
    }

    fn block<'a>(
        &mut self,
        mut stmts: &'a [PtxStmt],
        defs: &mut Definitions<'a>,
        depth: usize,
    ) -> Result<Vec<KernelStmt>, String> {
        if depth > 32 {
            return Err("PTX control flow exceeds 32 nested blocks".into());
        }
        let mut body = Vec::new();
        while let Some((first, rest)) = stmts.split_first() {
            let site_id = self.next_site;
            self.next_site = site_id.checked_add(1).ok_or("too many PTX statements")?;
            let (stmt, tail) = match first {
                PtxStmt::Label { name, line } => match rest.first() {
                    Some(PtxStmt::Inst(i)) if i.opcode == "setp" => {
                        self.counted_loop(site_id, name, rest, defs, depth)
                    }
                    Some(PtxStmt::Inst(i)) if i.opcode == "mbarrier" => self
                        .wait(name, rest)
                        .map(|(inst, tail)| (KernelStmt::Inst { site_id, inst }, tail)),
                    _ => Err("unexpected label".into()),
                }
                .map_err(|e| format!("ptx:{line}: {name}: {e}"))?,
                PtxStmt::Inst(i) if i.guard.is_some() => self
                    .conditional(site_id, i, rest, defs, depth)
                    .map_err(|e| format!("ptx:{}: {i} {e}", i.line))?,
                PtxStmt::Inst(i) => {
                    let (inst, tail) = self
                        .instruction(i, rest, defs)
                        .map_err(|e| format!("ptx:{}: {i} {e}", i.line))?;
                    (KernelStmt::Inst { site_id, inst }, tail)
                }
                PtxStmt::Pragma { line, .. } => {
                    return Err(format!("ptx:{line}: unsupported pragma"));
                }
                PtxStmt::Scope(scope) => {
                    return Err(format!("ptx:{}: unsupported nested scope", scope.line));
                }
            };
            body.push(stmt);
            stmts = tail;
        }
        Ok(body)
    }

    fn wait<'a>(
        &self,
        label: &str,
        rest: &'a [PtxStmt],
    ) -> Result<(KernelInst, &'a [PtxStmt]), String> {
        let [PtxStmt::Inst(wait), PtxStmt::Inst(back), tail @ ..] = rest else {
            return Err("expected a parity wait and back edge".into());
        };
        let [Operand::Reg(p), target, parity] = wait.operands.as_slice() else {
            return Err(format!("invalid parity wait `{wait}`"));
        };
        let (dest, guard) = branch(back)?;
        if !plain(wait, "mbarrier.try_wait.parity.shared::cta.b64")
            || dest != label
            || !guard.is_some_and(|g| g.negated && g.pred_reg == *p)
        {
            return Err("expected parity wait followed by a retry on its negated predicate".into());
        }
        let parity = match self.uint(parity)? {
            U32Operand::Reg { reg } => ParityOperand::Reg { reg },
            U32Operand::Imm { val } => ParityOperand::Imm { val },
        };
        Ok((
            KernelInst::MbarrierWaitParity {
                target: self.mbar(target)?,
                parity,
                pred: self.p(p)?,
            },
            tail,
        ))
    }

    fn conditional<'a>(
        &mut self,
        site_id: u32,
        inst: &PtxInst,
        rest: &'a [PtxStmt],
        defs: &mut Definitions<'a>,
        depth: usize,
    ) -> Result<(KernelStmt, &'a [PtxStmt]), String> {
        if inst.opcode != "bra" {
            return Err("unsupported PTX instruction: predicated operation".into());
        }
        let (target, guard) = branch(inst)?;
        let guard = guard.ok_or("expected conditional branch")?;
        if !guard.negated {
            return Err("unsupported PTX instruction: positive conditional branch".into());
        }
        let cond = self.p(&guard.pred_reg)?;
        let (before, after) = split_label(rest, target)?;
        let (then_stmts, else_stmts, tail) = if let [then_stmts @ .., PtxStmt::Inst(skip)] = before
            && skip.opcode == "bra"
            && let (end, None) = branch(skip)?
        {
            let (else_stmts, tail) = split_label(after, end)?;
            (then_stmts, else_stmts, tail)
        } else {
            (before, &[][..], after)
        };
        let mut other = defs.clone();
        let then_body = self.block(then_stmts, defs, depth + 1)?;
        let else_body = self.block(else_stmts, &mut other, depth + 1)?;
        defs.retain(|reg, map| {
            let Some(alternative) = other.get(reg) else {
                return false;
            };
            if map != alternative {
                *map = None;
            }
            true
        });
        Ok((
            KernelStmt::If {
                site_id,
                cond,
                then_body,
                else_body,
            },
            tail,
        ))
    }

    fn counted_loop<'a>(
        &mut self,
        site_id: u32,
        label: &str,
        rest: &'a [PtxStmt],
        defs: &mut Definitions<'a>,
        depth: usize,
    ) -> Result<(KernelStmt, &'a [PtxStmt]), String> {
        use Operand::Reg;
        let [PtxStmt::Inst(test), PtxStmt::Inst(exit), rest @ ..] = rest else {
            return Err("missing loop test or exit".into());
        };
        let [Reg(p), Reg(iv), Reg(limit)] = test.operands.as_slice() else {
            return Err(format!("invalid loop test `{test}`"));
        };
        let (target, guard) = branch(exit)?;
        if !plain(test, "setp.lt.u32") || !guard.is_some_and(|g| g.negated && g.pred_reg == *p) {
            return Err("expected setp.lt.u32 and an exit on its negated predicate".into());
        }
        let (inner, tail) = split_label(rest, target)?;
        let [inner @ .., PtxStmt::Inst(add), PtxStmt::Inst(back)] = inner else {
            return Err("missing induction update or back edge".into());
        };
        let [Reg(dst), Reg(src), step] = add.operands.as_slice() else {
            return Err(format!("invalid induction update `{add}`"));
        };
        if !plain(add, "add.u32") || dst != iv || src != iv || branch(back)? != (label, None) {
            return Err(
                "expected in-place induction update and unconditional loop back edge".into(),
            );
        }
        let (iv, limit, step, cond_pred) = (self.r(iv)?, self.r(limit)?, imm(step)?, self.p(p)?);
        // The implicit induction update is outside `inner`. A loop can run zero times, so new
        // body definitions do not escape, and overwritten descriptor bindings are not invariant.
        let mut carried = BTreeSet::new();
        visit_writes(inner, |name| {
            if let Some(map) = defs.get_mut(name) {
                *map = None;
                carried.insert(name);
            }
        });
        let mut loop_state_u32 = Vec::new();
        let mut loop_state_f32 = Vec::new();
        for name in carried {
            if name.starts_with("%r") && !name.starts_with("%rd") {
                loop_state_u32.push(self.r(name)?);
            } else if name.starts_with("%f") {
                loop_state_f32.push(self.f(name)?);
            }
        }
        loop_state_u32.sort_by_key(|r| r.id);
        loop_state_f32.sort_by_key(|f| f.id);
        let body = self.block(inner, &mut defs.clone(), depth + 1)?;
        Ok((
            KernelStmt::WhileLtU32 {
                site_id,
                iv,
                limit,
                step,
                cond_pred,
                loop_state_u32,
                loop_state_f32,
                body,
            },
            tail,
        ))
    }

    fn instruction<'a>(
        &self,
        i: &'a PtxInst,
        mut rest: &'a [PtxStmt],
        defs: &mut Definitions<'a>,
    ) -> Result<(KernelInst, &'a [PtxStmt]), String> {
        use KernelInst::*;
        use Operand::{Ident, ImmInt, Reg};
        let mnemonic = i.full_mnemonic();
        let mut map = None;
        let inst = match (mnemonic.as_str(), i.operands.as_slice()) {
            ("ld.param.u32", [Reg(d), src]) => {
                let param = self.param(address(src)?)?;
                if !matches!(param.kind, CoreParamKind::ScalarDim { .. }) {
                    return Err("expected scalar parameter".into());
                }
                LoadParamU32 {
                    dst_r: self.r(d)?,
                    param_id: param.param_id,
                }
            }
            ("ld.param.u64", [Reg(d), src]) => {
                let param = self.param(address(src)?)?;
                if !matches!(param.kind, CoreParamKind::Ptr { .. }) {
                    return Err("expected pointer parameter".into());
                }
                LoadParamU64 {
                    dst_rd: self.rd(d)?,
                    param_id: param.param_id,
                }
            }
            ("cvta.param.u64", [Reg(d), Ident(name)]) => {
                let param = self.param(name)?;
                let CoreParamKind::TensorMap { map_id } = param.kind else {
                    return Err(format!("`{name}` is not a tensor map"));
                };
                map = Some(map_id);
                LoadParamTensorMap {
                    dst_rd: self.rd(d)?,
                    param_id: param.param_id,
                }
            }
            ("mov.u32", [Reg(d), Ident(name)]) => SmemBase {
                dst_r: self.r(d)?,
                region_id: self.region(name)?,
            },
            ("mov.u32", [Reg(d), Reg(s)]) if !s.starts_with("%r") => ReadSpecial {
                dst_r: self.r(d)?,
                reg: special(s)?,
            },
            ("mov.u32", [Reg(d), src]) => MovU32 {
                dst_r: self.r(d)?,
                src_u32: self.uint(src)?,
            },
            ("mov.f32", [Reg(d), src]) => MovF32 {
                dst_f: self.f(d)?,
                src_f32: self.float(src)?,
            },
            ("add.u32", [Reg(d), Reg(a), b]) => AddU32 {
                dst_r: self.r(d)?,
                lhs_r: self.r(a)?,
                rhs_u32: self.uint(b)?,
            },
            ("sub.u32", [Reg(d), Reg(a), b]) => SubU32 {
                dst_r: self.r(d)?,
                lhs_r: self.r(a)?,
                rhs_u32: self.uint(b)?,
            },
            ("mul.lo.u32", [Reg(d), Reg(a), b]) => MulLoU32 {
                dst_r: self.r(d)?,
                lhs_r: self.r(a)?,
                rhs_u32: self.uint(b)?,
            },
            ("mad.lo.u32", [Reg(d), Reg(a), b, Reg(c)]) => MadLoU32 {
                dst_r: self.r(d)?,
                a_r: self.r(a)?,
                b_u32: self.uint(b)?,
                c_r: self.r(c)?,
            },
            ("min.u32", [Reg(d), Reg(a), Reg(b)]) => MinU32 {
                dst_r: self.r(d)?,
                lhs_r: self.r(a)?,
                rhs_r: self.r(b)?,
            },
            ("shl.b32", [Reg(d), Reg(a), b]) => ShlB32 {
                dst_r: self.r(d)?,
                src_r: self.r(a)?,
                shift: imm(b)?,
            },
            ("shr.u32", [Reg(d), Reg(a), b]) => ShrU32 {
                dst_r: self.r(d)?,
                src_r: self.r(a)?,
                shift: imm(b)?,
            },
            ("and.b32", [Reg(d), Reg(a), b]) => AndB32 {
                dst_r: self.r(d)?,
                src_r: self.r(a)?,
                mask: imm(b)?,
            },
            ("xor.b32", [Reg(d), Reg(a), b]) => XorB32 {
                dst_r: self.r(d)?,
                lhs_r: self.r(a)?,
                rhs_u32: self.uint(b)?,
            },
            ("selp.u32", [Reg(d), a, b, Reg(p)]) => SelpU32 {
                dst_r: self.r(d)?,
                a_u32: self.uint(a)?,
                b_u32: self.uint(b)?,
                pred: self.p(p)?,
            },
            ("cvt.u64.u32", [Reg(d), Reg(a)]) => CvtU64U32 {
                dst_rd: self.rd(d)?,
                src_r: self.r(a)?,
            },
            // The PTX parser carries all 64 bits of integer literals in an i64.
            ("or.b64", [Reg(d), Reg(a), ImmInt(b)]) => OrB64Imm {
                dst_rd: self.rd(d)?,
                src_rd: self.rd(a)?,
                imm64: *b as u64,
            },
            ("add.u64", [Reg(d), Reg(a), ImmInt(b)]) => AddU64Imm {
                dst_rd: self.rd(d)?,
                lhs_rd: self.rd(a)?,
                imm64: *b as u64,
            },
            ("add.u64", [Reg(d), Reg(a), Reg(b)]) => AddU64 {
                dst_rd: self.rd(d)?,
                lhs_rd: self.rd(a)?,
                rhs_rd: self.rd(b)?,
            },
            ("mul.wide.u32", [Reg(d), Reg(a), b]) => MulWideU32 {
                dst_rd: self.rd(d)?,
                lhs_r: self.r(a)?,
                rhs_u32: self.uint(b)?,
            },
            (
                "setp.lt.u32" | "setp.le.u32" | "setp.eq.u32" | "setp.ne.u32" | "setp.ge.u32"
                | "setp.gt.u32",
                [Reg(d), Reg(a), b],
            ) => SetpU32 {
                dst_p: self.p(d)?,
                op: i.parse_setp_cmp().ok_or("missing comparison")?,
                lhs_r: self.r(a)?,
                rhs_u32: self.uint(b)?,
            },
            ("add.f32", [Reg(d), Reg(a), b]) => AddF32 {
                dst_f: self.f(d)?,
                lhs_f: self.f(a)?,
                rhs_f32: self.float(b)?,
            },
            ("sub.f32", [Reg(d), Reg(a), Reg(b)]) => SubF32 {
                dst_f: self.f(d)?,
                lhs_f: self.f(a)?,
                rhs_f: self.f(b)?,
            },
            ("mul.f32", [Reg(d), Reg(a), b]) => MulF32 {
                dst_f: self.f(d)?,
                lhs_f: self.f(a)?,
                rhs_f32: self.float(b)?,
            },
            ("fma.rn.f32", [Reg(d), Reg(a), Reg(b), Reg(c)]) => FmaRnF32 {
                dst_f: self.f(d)?,
                a_f: self.f(a)?,
                b_f: self.f(b)?,
                c_f: self.f(c)?,
            },
            ("max.f32", [Reg(d), Reg(a), Reg(b)]) => MaxF32 {
                dst_f: self.f(d)?,
                lhs_f: self.f(a)?,
                rhs_f: self.f(b)?,
            },
            ("selp.f32", [Reg(d), a, Reg(b), Reg(p)]) => SelpF32 {
                dst_f: self.f(d)?,
                a_f32: self.float(a)?,
                b_f: self.f(b)?,
                pred: self.p(p)?,
            },
            ("ex2.approx.f32" | "ex2.approx.ftz.f32", [Reg(d), Reg(a)]) => Ex2ApproxF32 {
                dst_f: self.f(d)?,
                src_f: self.f(a)?,
                ftz: i.has_modifier("ftz"),
            },
            ("rcp.approx.ftz.f32", [Reg(d), Reg(a)]) => RcpApproxFtzF32 {
                dst_f: self.f(d)?,
                src_f: self.f(a)?,
            },
            ("cvt.rn.bf16x2.f32", [Reg(d), Reg(hi), Reg(lo)]) => CvtRnBf16x2F32 {
                dst_r: self.r(d)?,
                hi_f: self.f(hi)?,
                lo_f: self.f(lo)?,
            },
            ("shfl.sync.bfly.b32", [Reg(d), Reg(a), offset, clamp, mask]) => ShflSyncBflyF32 {
                dst_f: self.f(d)?,
                src_f: self.f(a)?,
                offset: imm(offset)?,
                clamp: imm(clamp)?,
                membermask: imm(mask)?,
            },
            ("ld.global.f32", [Reg(d), addr]) => LdGlobalF32 {
                dst_f: self.f(d)?,
                addr_rd: self.rd(address(addr)?)?,
            },
            ("st.global.f32", [addr, Reg(src)]) => StGlobalF32 {
                addr_rd: self.rd(address(addr)?)?,
                val_f: self.f(src)?,
            },
            ("ld.global.b16" | "cvt.rn.bf16.f32", [Reg(h), src]) => {
                let [PtxStmt::Inst(next), tail @ ..] = rest else {
                    return Err("incomplete BF16 access".into());
                };
                let [dst, Reg(tmp)] = next.operands.as_slice() else {
                    return Err(format!("invalid BF16 access `{next}`"));
                };
                if h != tmp {
                    return Err("BF16 temporary register mismatch".into());
                }
                let tmp_h = Reg16 {
                    id: index(h, "%h", self.regs.reg_h_count)?,
                };
                rest = tail;
                if i.opcode == "ld" && plain(next, "cvt.f32.bf16") {
                    let d = register(dst)?;
                    defs.insert(d, None);
                    LdGlobalBf16ToF32 {
                        dst_f: self.f(d)?,
                        tmp_h,
                        addr_rd: self.rd(address(src)?)?,
                    }
                } else if i.opcode == "cvt" && plain(next, "st.global.b16") {
                    StGlobalF32AsBf16 {
                        addr_rd: self.rd(address(dst)?)?,
                        tmp_h,
                        val_f: self.f(register(src)?)?,
                    }
                } else {
                    return Err(format!("unexpected BF16 access `{next}`"));
                }
            }
            _ => self.collective(i, &mnemonic, defs)?,
        };
        if let Some(dst) = i.operands.first() {
            dst.for_each_defined_reg(|name| {
                defs.insert(name, map);
            });
        }
        Ok((inst, rest))
    }

    fn collective(
        &self,
        i: &PtxInst,
        mnemonic: &str,
        defs: &Definitions<'_>,
    ) -> Result<KernelInst, String> {
        use KernelInst::*;
        use Operand::{Discard, ImmInt, TensorCoord};
        let trans = i.has_modifier("trans");
        Ok(match (mnemonic, i.operands.as_slice()) {
            (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                | "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
                [dst, addr],
            ) => LdMatrixX4B16 {
                dst_r4: tuple(dst, |s| self.r(s))?,
                addr_r: self.r(address(addr)?)?,
                trans,
            },
            (
                "stmatrix.sync.aligned.m8n8.x4.shared.b16"
                | "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
                [addr, src],
            ) => StMatrixX4B16 {
                addr_r: self.r(address(addr)?)?,
                vals_r4: tuple(src, |s| self.r(s))?,
                trans,
            },
            (_, [dst, TensorCoord { base, coords }, mb])
                if mnemonic
                    == format!(
                        "cp.async.bulk.tensor.{}d.shared::cta.global.tile.mbarrier::complete_tx::bytes",
                        coords.len()
                    ) =>
            {
                let (map_id, desc_rd, coords) = self.tensor(base, coords, defs)?;
                TmaLoadG2S {
                    map_id,
                    desc_rd,
                    dst_smem: self.r(address(dst)?)?,
                    coords,
                    mbar: self.mbar(mb)?,
                }
            }
            (_, [TensorCoord { base, coords }, src])
                if mnemonic
                    == format!(
                        "cp.async.bulk.tensor.{}d.global.shared::cta.tile.bulk_group",
                        coords.len()
                    ) =>
            {
                let (map_id, desc_rd, coords) = self.tensor(base, coords, defs)?;
                TmaStoreS2G {
                    map_id,
                    desc_rd,
                    coords,
                    src_smem: self.r(address(src)?)?,
                }
            }
            ("cp.async.bulk.commit_group", []) => BulkCommitGroup,
            ("cp.async.bulk.wait_group" | "cp.async.bulk.wait_group.read", [n]) => BulkWaitGroup {
                max_pending: imm(n)?,
                read_only: i.has_modifier("read"),
            },
            ("fence.proxy.async.shared::cta", []) => FenceProxyAsyncSharedCta,
            ("bar.sync", [ImmInt(0)]) => BarSync,
            ("mbarrier.init.shared::cta.b64", [mb, n]) => MbarrierInit {
                target: self.mbar(mb)?,
                expected_arrivals: imm(n)?,
            },
            ("fence.mbarrier_init.release.cluster", []) => FenceMbarrierInitReleaseCluster,
            ("mbarrier.arrive.expect_tx.shared::cta.b64", [Discard, mb, n]) => {
                MbarrierArriveExpectTx {
                    target: self.mbar(mb)?,
                    tx_bytes: imm(n)?,
                }
            }
            ("mbarrier.arrive.shared::cta.b64", [Discard, mb]) => MbarrierArrive {
                target: self.mbar(mb)?,
            },
            ("setmaxnreg.inc.sync.aligned.u32" | "setmaxnreg.dec.sync.aligned.u32", [n]) => {
                SetMaxNReg {
                    regs: imm(n)?,
                    is_inc: i.has_modifier("inc"),
                }
            }
            ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", [d, a, b, c]) => {
                MmaSyncBf16M16N8K16 {
                    d_f4: tuple(d, |s| self.f(s))?,
                    a_r4: tuple(a, |s| self.r(s))?,
                    b_r2: tuple(b, |s| self.r(s))?,
                    c_f4: tuple(c, |s| self.f(s))?,
                }
            }
            ("wgmma.fence.sync.aligned", []) => WgmmaFence,
            ("wgmma.commit_group.sync.aligned", []) => WgmmaCommitGroup,
            ("wgmma.wait_group.sync.aligned", [n]) => WgmmaWaitGroup {
                max_pending: imm(n)?,
            },
            _ if i.opcode == "wgmma" => self.wgmma(i, mnemonic)?,
            _ => return Err("unsupported PTX instruction or operand form".into()),
        })
    }

    fn tensor(
        &self,
        base: &str,
        coords: &[Operand],
        defs: &Definitions<'_>,
    ) -> Result<(u32, Reg64, Vec<Reg32>), String> {
        let map_id = defs
            .get(base)
            .copied()
            .flatten()
            .ok_or_else(|| format!("no unique tensor map loaded into `{base}`"))?;
        if !(1..=5).contains(&coords.len()) {
            return Err(format!("invalid tensor rank {}", coords.len()));
        }
        let coords = coords
            .iter()
            .map(|op| self.r(register(op)?))
            .collect::<Result<_, _>>()?;
        Ok((map_id, self.rd(base)?, coords))
    }

    fn wgmma(&self, i: &PtxInst, mnemonic: &str) -> Result<KernelInst, String> {
        use Operand::{ImmInt, Reg, Tuple};
        let n_dim = WgmmaDescriptor::parse(i)?.kind.n_dim;
        if mnemonic != format!("wgmma.mma_async.sync.aligned.m64n{n_dim}k16.f32.bf16.bf16") {
            return Err("expected canonical BF16 warpgroup MMA".into());
        }
        let [Tuple(d), a, Reg(b), scale, ImmInt(1), ImmInt(1), trans @ ..] = i.operands.as_slice()
        else {
            return Err("expected warpgroup MMA with unit input scales".into());
        };
        if d.len() != (n_dim / 2) as usize {
            return Err(format!(
                "expected {} accumulators, got {}",
                n_dim / 2,
                d.len()
            ));
        }
        let d_regs = d
            .iter()
            .map(|op| self.f(register(op)?))
            .collect::<Result<_, _>>()?;
        let desc_b = self.rd(b)?;
        let scale_d = flag(scale)?;
        match (a, trans) {
            (Reg(a), [ta, tb]) => Ok(KernelInst::WgmmaMmaAsyncSsBf16 {
                d_regs,
                desc_a: self.rd(a)?,
                desc_b,
                n_dim,
                scale_d,
                trans_a: flag(ta)?,
                trans_b: flag(tb)?,
            }),
            (Tuple(_), [tb]) => Ok(KernelInst::WgmmaMmaAsyncRsBf16 {
                d_regs,
                a_r4: tuple(a, |s| self.r(s))?,
                desc_b,
                n_dim,
                scale_d,
                trans_b: flag(tb)?,
            }),
            _ => Err("warpgroup MMA operands and transpose flags disagree".into()),
        }
    }
}

fn special(name: &str) -> Result<SpecialReg, String> {
    use SpecialReg::*;
    Ok(match name {
        "%tid.x" => TidX,
        "%tid.y" => TidY,
        "%tid.z" => TidZ,
        "%laneid" => LaneId,
        "%ctaid.x" => CtaIdX,
        "%ctaid.y" => CtaIdY,
        "%ctaid.z" => CtaIdZ,
        "%nctaid.x" => NCtaIdX,
        "%nctaid.y" => NCtaIdY,
        "%nctaid.z" => NCtaIdZ,
        _ => return Err(format!("unsupported special register `{name}`")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{corpus_declarations, lower_launch_and_vkir_to_core};
    use verikernel_spec_model::{CoreOpSpec, DimExpr};

    macro_rules! corpus {
        ($path:literal) => {{
            let ptx = include_str!(concat!("../../corpus/", $path, "/kernel.ptx"));
            let (spec, binding, ir) = corpus_declarations(
                include_str!(concat!("../../corpus/", $path, "/spec.json")),
                include_str!(concat!("../../corpus/", $path, "/launch.json")),
                ptx,
            );
            let (spec, launch, _, _) = lower_launch_and_vkir_to_core(&spec, &binding, &ir).unwrap();
            (ptx, launch, spec)
        }};
    }

    fn flatten<'a>(body: &'a [KernelStmt], out: &mut Vec<&'a KernelStmt>) {
        for stmt in body {
            out.push(stmt);
            match stmt {
                KernelStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    flatten(then_body, out);
                    flatten(else_body, out);
                }
                KernelStmt::WhileLtU32 { body, .. } => flatten(body, out),
                KernelStmt::Inst { .. } => {}
            }
        }
    }

    fn check_corpus(
        (ptx, launch, _): (&str, CoreLaunch, CoreOpSpec),
        sites: usize,
        carried_floats: &[usize],
        mma_counts: [usize; 3],
    ) {
        let program = lift_ptx_to_core_program(ptx, &launch).unwrap();
        let mut flat = Vec::new();
        flatten(&program.body, &mut flat);
        assert_eq!(flat.len(), sites);
        let mut carried = Vec::new();
        let mut mma = [0; 3];
        for (expected_site, stmt) in (1u32..).zip(flat) {
            let site = match stmt {
                KernelStmt::WhileLtU32 {
                    site_id,
                    iv,
                    step,
                    loop_state_u32,
                    loop_state_f32,
                    body,
                    ..
                } => {
                    assert_eq!(*step, 64);
                    assert_eq!(
                        loop_state_u32,
                        &[Reg32 { id: iv.id + 1 }, Reg32 { id: iv.id + 2 }]
                    );
                    carried.push(loop_state_f32.len());
                    assert!(body.iter().any(|s| matches!(
                        s,
                        KernelStmt::Inst {
                            inst: KernelInst::MbarrierWaitParity {
                                parity: ParityOperand::Reg { .. },
                                ..
                            },
                            ..
                        }
                    )));
                    site_id
                }
                KernelStmt::Inst { site_id, inst } => {
                    match inst {
                        KernelInst::MmaSyncBf16M16N8K16 { .. } => mma[0] += 1,
                        KernelInst::WgmmaMmaAsyncSsBf16 {
                            n_dim: 64,
                            trans_a: false,
                            trans_b: false,
                            ..
                        } => mma[1] += 1,
                        KernelInst::WgmmaMmaAsyncRsBf16 {
                            n_dim: 64,
                            trans_b: true,
                            ..
                        } => mma[2] += 1,
                        _ => {}
                    }
                    site_id
                }
                KernelStmt::If { site_id, .. } => site_id,
            };
            assert_eq!(*site, expected_site);
        }
        assert_eq!(mma, mma_counts);
        assert_eq!(carried, carried_floats);
    }

    #[test]
    fn lifts_sm120a_tiled_gemm_bf16_mma() {
        check_corpus(
            corpus!("sota_sm120a/tiled_gemm_bf16_mma"),
            614,
            &[0, 128],
            [128, 0, 0],
        );
    }

    #[test]
    fn lifts_sm120a_flash_attention_gqa_mma() {
        check_corpus(
            corpus!("sota_sm120a/flash_attention_gqa_mma"),
            1167,
            &[0, 68],
            [128, 0, 0],
        );
    }

    #[test]
    fn lifts_sm90a_tiled_gemm_bf16_wgmma() {
        check_corpus(
            corpus!("sota_sm90a/tiled_gemm_bf16_wgmma"),
            298,
            &[0, 32, 32],
            [0, 8, 0],
        );
    }

    #[test]
    fn lifts_sm90a_flash_attention_gqa_wgmma() {
        check_corpus(
            corpus!("sota_sm90a/flash_attention_gqa_wgmma"),
            1515,
            &[0, 68, 68],
            [0, 16, 16],
        );
    }

    #[test]
    fn attribute_emitted_ptx_requires_exact_bytes() {
        use PtxAttribution::*;
        let source = "ret;\n";
        assert_eq!(
            attribute_emitted_ptx(source, source.as_bytes()),
            IdenticalToOriginal
        );
        for (bytes, first_diff_byte) in [
            (b"Ret;\n".as_slice(), 0),
            (b"ret!\n", 3),
            (b"ret;", 4),
            (b"ret;\n ", 5),
            (b"ret;\xff", 4),
        ] {
            assert_eq!(
                attribute_emitted_ptx(source, bytes),
                EmittedCanonicalOnly { first_diff_byte }
            );
        }
    }

    fn snippet(body: &str) -> Result<KernelProgram, String> {
        let launch = CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: TargetArch::Sm120a,
            block: [1; 3],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 49152,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        };
        let ptx = format!(
            ".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry k() {{
            .reg .pred %p<2>; .reg .b32 %r<4>; .reg .f32 %f<2>; .reg .b64 %rd<1>; .reg .b16 %h<2>;
            {body} ret; }}"
        );
        lift_ptx_to_core_program(&ptx, &launch)
    }

    #[test]
    fn lifts_checked_emitter_output_without_changing_the_program() {
        use crate::synthesize_witness;
        use verikernel_certified::check_and_emit_certified_ptx;

        let (ptx, launch, spec) = corpus!("sota_sm120a/tiled_gemm_bf16_mma");
        let program = lift_ptx_to_core_program(ptx, &launch).unwrap();
        let witness = synthesize_witness(&spec, &launch, &program).unwrap();
        let (checked, bytes) =
            check_and_emit_certified_ptx(spec, launch, program, witness).unwrap();
        let emitted = std::str::from_utf8(&bytes).unwrap();
        assert!(emitted.contains("L_1:"));
        let lifted = lift_ptx_to_core_program(emitted, checked.launch()).unwrap();
        assert_eq!(&lifted, checked.program());
    }

    #[test]
    fn lifts_nested_control_flow_with_numeric_or_arbitrary_labels() {
        let body = "@!%p0 bra L_0;
            L_2: setp.lt.u32 %p1, %r0, %r1; @!%p1 bra L_3;
            @!%p0 bra L_4;
            L_5: mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r3;
            @!%p1 bra L_5;
            L_4: add.u32 %r0, %r0, 16; bra L_2;
            L_3: bra L_1;
            L_0: mov.u32 %r1, 1;
            L_1:";
        let program = snippet(body).unwrap();
        let mut flat = Vec::new();
        flatten(&program.body, &mut flat);
        assert!(matches!(flat.as_slice(), [
            KernelStmt::If { else_body, .. },
            KernelStmt::WhileLtU32 { step: 16, .. },
            KernelStmt::If { else_body: empty, .. },
            KernelStmt::Inst { inst: KernelInst::MbarrierWaitParity { .. }, .. },
            KernelStmt::Inst { inst: KernelInst::MovU32 { .. }, .. },
        ] if else_body.len() == 1 && empty.is_empty()));
        let renamed = body
            .replace("L_0", "alternate")
            .replace("L_1", "join")
            .replace("L_2", "repeat")
            .replace("L_3", "stop")
            .replace("L_4", "resume")
            .replace("L_5", "retry");
        assert_eq!(snippet(&renamed).unwrap(), program);
    }

    #[test]
    fn lifts_branch_arms_and_wait() {
        let program = snippet(
            "setp.eq.u32 %p0, %r0, 0;
            @!%p0 bra ELSE_0; @!%p0 bra ENDIF_1; mov.u32 %r1, 1; ENDIF_1: bra ENDIF_2;
            ELSE_0: MBWAIT_3: mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], 0;
            @!%p1 bra MBWAIT_3; ENDIF_2:",
        )
        .unwrap();
        let [
            _,
            KernelStmt::If {
                then_body,
                else_body,
                ..
            },
        ] = program.body.as_slice()
        else {
            panic!("unexpected control flow")
        };
        assert!(
            matches!(then_body.as_slice(), [KernelStmt::If { else_body, .. }] if else_body.is_empty())
        );
        assert!(matches!(
            else_body.as_slice(),
            [KernelStmt::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    parity: ParityOperand::Imm { val: 0 },
                    pred: Pred { id: 1 },
                    ..
                },
                ..
            }]
        ));
    }

    #[test]
    fn loop_state_uses_only_prior_definitions_on_all_paths() {
        let program = snippet(
            "mov.u32 %r0, 0; mov.u32 %r1, 6; mov.u32 %r2, 0;
             mov.f32 %f1, 0f3f800000; setp.eq.u32 %p1, %r0, 0;
             @!%p1 bra ENDIF_0; mov.u32 %r3, 1; ENDIF_0:
             LOOP_1: setp.lt.u32 %p0, %r0, %r1; @!%p0 bra EXIT_2;
             mov.u32 %r3, 2; @!%p1 bra ENDIF_3; add.u32 %r2, %r2, %r0; ENDIF_3:
             mov.f32 %f0, 0f00000000; add.f32 %f1, %f1, %f0;
             add.u32 %r0, %r0, 2; bra LOOP_1; EXIT_2:",
        )
        .unwrap();
        let Some(KernelStmt::WhileLtU32 {
            loop_state_u32,
            loop_state_f32,
            step: 2,
            ..
        }) = program.body.last()
        else {
            panic!("expected counted loop")
        };
        assert_eq!(loop_state_u32, &[Reg32 { id: 2 }]);
        assert_eq!(loop_state_f32, &[RegF32 { id: 1 }]);
    }

    #[test]
    fn tensor_load_uses_launch_map_id_and_ptx_coordinate_order() {
        let (ptx, mut launch, _) = corpus!("sota_sm120a/tiled_gemm_bf16_mma");
        launch.params[0].kind = CoreParamKind::TensorMap { map_id: 1 };
        launch.params[1].kind = CoreParamKind::TensorMap { map_id: 0 };
        let program = lift_ptx_to_core_program(ptx, &launch).unwrap();
        let mut flat = Vec::new();
        flatten(&program.body, &mut flat);
        let load = flat.iter().find_map(|stmt| match stmt {
            KernelStmt::Inst {
                inst: inst @ KernelInst::TmaLoadG2S { .. },
                ..
            } => Some(inst),
            _ => None,
        });
        assert_eq!(
            load,
            Some(&KernelInst::TmaLoadG2S {
                map_id: 1,
                desc_rd: Reg64 { id: 0 },
                dst_smem: Reg32 { id: 30 },
                coords: vec![Reg32 { id: 22 }, Reg32 { id: 9 }],
                mbar: MbarTarget::AddrReg {
                    addr: Reg32 { id: 26 }
                },
            })
        );
    }

    #[test]
    fn lift_ptx_to_core_program_rejects_unsupported_instructions() {
        for inst in [
            "max.u32 %r0, %r1, %r2;",
            "setp.eq.f32 %p0, %f0, %f1;",
            "and.pred %p0, %p1, %p0;",
            "or.pred %p0, %p1, %p0;",
            "not.pred %p0, %p1;",
            "min.f32 %f0, %f1, %f0;",
            "ld.shared.u32 %r0, [%r1];",
            "st.shared.u32 [%r1], %r0;",
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r0, %r1}, [%r2];",
            "stmatrix.sync.aligned.m8n8.x2.shared.b16 [%r2], {%r0, %r1};",
            "bar.sync 1, 32;",
            "@%p0 bra done; done:",
            "@%p0 ret;",
        ] {
            let err = snippet(inst).unwrap_err();
            assert!(err.contains("unsupported PTX instruction"), "{inst}: {err}");
        }
    }

    #[test]
    fn rejects_unstructured_control_flow_and_unsupported_operands() {
        for invalid in [
            "@%p0 bra L_DONE;",
            "@%p0 bra earlier; earlier: mov.u32 %r0, 0; final_label:",
            "@!%p0 bra ENDIF_0; @!%p1 bra ENDIF_1; ENDIF_0: ENDIF_1:",
            "bra LOOP_1; LOOP_1: bra LOOP_1;",
            "@!%p0 bra ENDIF_0; ENDIF_0: ENDIF_0:",
            "LOOP_0: setp.lt.u32 %p0, %r0, %r1; @!%p0 bra EXIT_1; add.u32 %r0, %r1, 1; bra LOOP_0; EXIT_1:",
            "MBWAIT_0: mbarrier.try_wait.parity.shared::cta.b64 %p0, [%r0], 0; @!%p1 bra MBWAIT_0;",
            "@%p0 mov.u32 %r0, 1;",
            "unknown.u32 %r0, %r1;",
            "add.s32 %r0, %r0, 1;",
            "mov.u32 %r4, 1;",
            "mov.u32 %r0, 4294967296;",
            "ld.shared.u32 %r0, [%r1 + 4];",
            "ld.global.b16 %h0, [%rd0]; cvt.f32.bf16 %f0, %h1;",
        ] {
            assert!(
                snippet(invalid).is_err(),
                "unexpectedly accepted `{invalid}`"
            );
        }
    }

    #[test]
    fn rejects_mismatched_declarations_even_when_unused() {
        let (source, mut launch, _) = corpus!("sota_sm120a/tiled_gemm_bf16_mma");
        let (declarations, _) = source.split_once("cvta.param").unwrap();
        let ptx = format!("{declarations}ret; }}")
            .replace(".u32 k_dim)", ".u32 k_dim, .param .u64 ptr)\n.maxnreg 96");
        launch.params.push(CoreParamDecl {
            param_id: 4,
            name: b"ptr".to_vec(),
            kind: CoreParamKind::Ptr { buf_id: 0 },
        });
        launch.maxnreg = Some(96);
        launch.shared_regions.rotate_left(1);
        assert!(
            lift_ptx_to_core_program(&ptx, &launch)
                .unwrap()
                .body
                .is_empty()
        );
        for (original, replacement, expected_error) in [
            (".u64 ptr", ".b64 ptr", "parameter"),
            (".u64 ptr", ".u64 ptr[1]", "parameter"),
            (".u32 k_dim", ".u64 k_dim", "parameter"),
            (".align 64 .b8 tmap_a", ".align 32 .b8 tmap_a", "parameter"),
            (".b8 tmap_a[128]", ".u8 tmap_a[128]", "parameter"),
            ("tmap_a[128]", "tmap_a[64]", "parameter"),
            (".align 1024", ".align 512", ".shared"),
            (".b8 smem_ab", ".u8 smem_ab", ".shared"),
            ("smem_ab[]", "smem_ab[0]", ".shared"),
            (".align 16 .b64 full_mb", ".align 8 .b64 full_mb", ".shared"),
            (".b64 full_mb", ".u64 full_mb", ".shared"),
            ("full_mb[2]", "full_mb[1]", ".shared"),
            (".shared .align 16 .b64 full_mb[2];", "", ".shared"),
            ("ret;", ".shared .align 4 .u32 extra[1]; ret;", ".shared"),
            (".maxnreg 96", ".maxnreg 64", ".maxnreg"),
            (".maxnreg 96", "", ".maxnreg"),
        ] {
            let invalid = ptx.replace(original, replacement);
            let error = lift_ptx_to_core_program(&invalid, &launch).unwrap_err();
            assert!(error.contains(expected_error), "{original}: {error}");
        }
    }

    #[test]
    fn rejects_mismatched_launch_and_clobbered_tensor_map() {
        let (ptx, mut launch, _) = corpus!("sota_sm120a/tiled_gemm_bf16_mma");
        let clobbered = ptx.replace(
            "cvta.param.u64 %rd0, tmap_a;",
            "cvta.param.u64 %rd0, tmap_a; add.u64 %rd0, %rd0, 1;",
        );
        assert!(
            lift_ptx_to_core_program(&clobbered, &launch)
                .unwrap_err()
                .contains("tensor map")
        );
        launch.target_arch = TargetArch::Sm120;
        assert!(
            lift_ptx_to_core_program(ptx, &launch)
                .unwrap_err()
                .contains("target")
        );
        launch.target_arch = TargetArch::Sm120a;
        launch.entry_name = b"other".to_vec();
        assert!(
            lift_ptx_to_core_program(ptx, &launch)
                .unwrap_err()
                .contains("entry")
        );
    }
}
